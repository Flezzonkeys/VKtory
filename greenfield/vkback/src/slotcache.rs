//! The words each descriptor slot last resolved to a view with (live's slot cache), by address.
//!
//! A hash map of slot addresses cost a cache miss per lookup, about six million a second in the
//! world (live3-cpu p9: 29 % of the renderer thread in one load). Slots are 16 or 32 bytes apart
//! and a draw reads neighbouring ones, so the cache is paged: a 4 KiB page of title memory is one
//! array of 256 entries, and the 16 pages used last are kept at hand (one per low page-number bits).

use crate::fx::FxMap;

const PAGE: u64 = 4096;
const STEP: u64 = 16;
const PER_PAGE: usize = (PAGE / STEP) as usize;
const RECENT: usize = 16;

/// A value per slot address, paged (see the module), with a direct flat array for the active
/// primary view heap (`set_primary`) so normal 32-byte-strided lookups avoid the hash map.
/// `T::default()` is "nothing".
pub struct Paged<T: Copy + Default + PartialEq> {
    pages: FxMap<u64, Box<[T; PER_PAGE]>>,
    /// Slots not on the 16-byte grid (none expected).
    odd: FxMap<u64, T>,
    /// 16-entry direct-mapped cache of recent pages (`pages` entries are never moved or freed).
    recent: [(u64, *mut [T; PER_PAGE]); RECENT],
    /// Direct table for 32-byte-aligned slots inside `[primary_start, primary_end)`.
    primary_start: u64,
    primary_end: u64,
    primary: Vec<T>,
}

impl<T: Copy + Default + PartialEq> Default for Paged<T> {
    fn default() -> Self {
        Paged {
            pages: Default::default(),
            odd: Default::default(),
            recent: [(u64::MAX, std::ptr::null_mut()); RECENT],
            primary_start: 0,
            primary_end: 0,
            primary: Vec::new(),
        }
    }
}

// SAFETY: `recent` points into boxes owned by `pages`; the map is used by one thread at a time.
unsafe impl<T: Copy + Default + PartialEq + Send> Send for Paged<T> {}

/// The slot cache: the words each slot last resolved to a view with.
pub type SlotCache = Paged<[u32; 3]>;

impl<T: Copy + Default + PartialEq> Paged<T> {
    #[inline]
    fn page_from<'a>(
        pages: &'a mut FxMap<u64, Box<[T; PER_PAGE]>>,
        recent: &mut [(u64, *mut [T; PER_PAGE]); RECENT],
        page: u64,
        make: bool,
    ) -> Option<&'a mut [T; PER_PAGE]> {
        let slot = (page as usize) & (RECENT - 1);
        let (p, ptr) = recent[slot];
        if p == page {
            // SAFETY: `u64::MAX` sentinel entries never match `addr / PAGE` (`<= u64::MAX >> 12`),
            // and boxes in `pages` are never removed or moved while `Paged` lives.
            return Some(unsafe { &mut *ptr });
        }
        let b = if make { pages.entry(page).or_insert_with(|| Box::new([T::default(); PER_PAGE])) } else { pages.get_mut(&page)? };
        let ptr: *mut [T; PER_PAGE] = &mut **b;
        recent[slot] = (page, ptr);
        // SAFETY: as above.
        Some(unsafe { &mut *ptr })
    }

    #[inline]
    fn page(&mut self, page: u64, make: bool) -> Option<&mut [T; PER_PAGE]> {
        Self::page_from(&mut self.pages, &mut self.recent, page, make)
    }

    #[inline]
    fn primary_index(&self, addr: u64) -> Option<usize> {
        if addr >= self.primary_start && addr < self.primary_end && addr.is_multiple_of(32) {
            Some(((addr - self.primary_start) >> 5) as usize)
        } else {
            None
        }
    }

    /// The `[start, end)` address span backed by the flat primary table.
    #[inline]
    pub fn primary_range(&self) -> (u64, u64) {
        (self.primary_start, self.primary_end)
    }

    /// Direct mutable slot access for index `((addr - start) >> 5) as u32` inside `primary_range()`.
    #[inline]
    pub fn primary_slot_mut(&mut self, index: u32) -> Option<&mut T> {
        self.primary.get_mut(index as usize)
    }

    /// Prefetches the value at primary slot `index`.
    #[inline]
    pub fn primary_ahead(&self, index: u32) {
        prefetch(&self.primary, index as usize);
    }

    /// The direct table, for threads that each take slots of their own (`live/slotshare.rs`).
    pub fn primary_mut(&mut self) -> &mut [T] {
        &mut self.primary
    }

    /// The value at primary slot `index`.
    #[inline]
    pub fn primary_at(&self, index: u32) -> Option<&T> {
        self.primary.get(index as usize)
    }

    /// Sets the address range `[start, end)` covered by the direct 32-byte-strided table, migrating
    /// existing entries cleanly between `primary` and `pages`.
    pub fn set_primary(&mut self, start: u64, end: u64) {
        if (start, end) == (self.primary_start, self.primary_end) {
            return;
        }
        let old_start = self.primary_start;
        for (idx, v) in self.primary.drain(..).enumerate() {
            if v != T::default() {
                let addr = old_start + (idx as u64) * 32;
                let i = ((addr % PAGE) / STEP) as usize;
                if let Some(p) = Self::page_from(&mut self.pages, &mut self.recent, addr / PAGE, true) {
                    p[i] = v;
                }
            }
        }
        self.primary_start = 0;
        self.primary_end = 0;
        if start >= end || !start.is_multiple_of(32) || !(end - start).is_multiple_of(32) {
            return;
        }
        let count = ((end - start) >> 5) as usize;
        let mut primary = vec![T::default(); count];
        for (&page, box_arr) in &mut self.pages {
            let p_start = page * PAGE;
            let p_end = p_start + PAGE;
            if p_end <= start || p_start >= end {
                continue;
            }
            for (i, entry) in box_arr.iter_mut().enumerate() {
                if *entry != T::default() {
                    let addr = p_start + (i as u64) * STEP;
                    if addr >= start && addr < end && addr.is_multiple_of(32) {
                        primary[((addr - start) >> 5) as usize] = std::mem::take(entry);
                    }
                }
            }
        }
        self.primary = primary;
        self.primary_start = start;
        self.primary_end = end;
    }

    /// Mutable reference to an already-allocated entry for `addr` (`None` when the page or odd
    /// entry does not exist yet). Lets a caller check a hit and update on a miss in one lookup.
    #[inline]
    pub fn slot_mut(&mut self, addr: u64) -> Option<&mut T> {
        if let Some(i) = self.primary_index(addr) {
            return Some(&mut self.primary[i]);
        }
        if !addr.is_multiple_of(STEP) {
            return self.odd.get_mut(&addr);
        }
        let i = ((addr % PAGE) / STEP) as usize;
        self.page(addr / PAGE, false).map(|p| &mut p[i])
    }

    /// Whether `words` are what the slot at `addr` holds in the cache. (Words of all zeros are
    /// the default: an empty slot is no view, nulled at its first read, so a hit is right.)
    #[inline]
    pub fn holds(&mut self, addr: u64, words: T) -> bool {
        if let Some(i) = self.primary_index(addr) {
            return self.primary[i] == words;
        }
        if !addr.is_multiple_of(STEP) {
            return self.odd.get(&addr) == Some(&words);
        }
        let i = ((addr % PAGE) / STEP) as usize;
        self.page(addr / PAGE, false).is_some_and(|p| p[i] == words)
    }

    #[inline]
    pub fn insert(&mut self, addr: u64, words: T) {
        if let Some(i) = self.primary_index(addr) {
            self.primary[i] = words;
            return;
        }
        if !addr.is_multiple_of(STEP) {
            self.odd.insert(addr, words);
            return;
        }
        let i = ((addr % PAGE) / STEP) as usize;
        if let Some(p) = self.page(addr / PAGE, true) {
            p[i] = words;
        }
    }

    #[inline]
    pub fn remove(&mut self, addr: u64) {
        if let Some(i) = self.primary_index(addr) {
            self.primary[i] = T::default();
            return;
        }
        if !addr.is_multiple_of(STEP) {
            self.odd.remove(&addr);
            return;
        }
        let i = ((addr % PAGE) / STEP) as usize;
        if let Some(p) = self.page(addr / PAGE, false) && p[i] != T::default() {
            p[i] = T::default();
        }
    }

    /// The value at `addr` (`T::default()` when none).
    #[inline]
    pub fn get(&mut self, addr: u64) -> T {
        if let Some(i) = self.primary_index(addr) {
            return self.primary[i];
        }
        if !addr.is_multiple_of(STEP) {
            return self.odd.get(&addr).copied().unwrap_or_default();
        }
        let i = ((addr % PAGE) / STEP) as usize;
        self.page(addr / PAGE, false).map_or(T::default(), |p| p[i])
    }
}

/// Asks the CPU for the cache line of `v[i]` (nothing past the end): a later access finds it there.
#[inline(always)]
pub fn prefetch<T>(v: &[T], i: usize) {
    if i < v.len() {
        // SAFETY: an element of `v`; a prefetch reads nothing.
        unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(v.as_ptr().add(i).cast()) };
    }
}

pub const FLAG_HOOK: u8 = 1 << 0;
pub const FLAG_BUFFER: u8 = 1 << 1;
pub const FLAG_IMAGE: u8 = 1 << 2;
pub const FLAG_RETRY: u8 = 1 << 3;

/// Packed 4-bit per-slot flags (`FLAG_*`): 1 MiB for 2^21 slots so `slot_reset`, `write_slot`,
/// `slot_exit` and `slot_read_at` hit one byte instead of multiple maps or separate bit arrays.
pub struct SlotFlags {
    nibbles: Box<[u8]>,
}

impl SlotFlags {
    pub fn new(count: u64) -> Self {
        Self { nibbles: vec![0u8; count.div_ceil(2) as usize].into_boxed_slice() }
    }

    /// The bytes, two slots each, for threads that each take slots of their own (`live/slotshare.rs`).
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.nibbles
    }

    #[inline]
    pub fn ahead(&self, index: u32) {
        prefetch(&self.nibbles, (index >> 1) as usize);
    }

    #[inline]
    pub fn set(&mut self, index: u32, mask: u8) {
        let idx = (index >> 1) as usize;
        if let Some(b) = self.nibbles.get_mut(idx) {
            let shift = (index & 1) << 2;
            *b |= (mask & 0x0f) << shift;
        }
    }

    #[inline]
    pub fn has(&self, index: u32, mask: u8) -> bool {
        let idx = (index >> 1) as usize;
        self.nibbles.get(idx).is_some_and(|&b| ((b >> ((index & 1) << 2)) & mask) != 0)
    }

    #[inline]
    pub fn clear(&mut self, index: u32, mask: u8) -> bool {
        let idx = (index >> 1) as usize;
        let Some(b) = self.nibbles.get_mut(idx) else { return false };
        let shift = (index & 1) << 2;
        let m = (mask & 0x0f) << shift;
        let was = *b & m != 0;
        *b &= !m;
        was
    }

    #[inline]
    pub fn take_bits(&mut self, index: u32, mask: u8) -> u8 {
        let idx = (index >> 1) as usize;
        let Some(b) = self.nibbles.get_mut(idx) else { return 0 };
        let shift = (index & 1) << 2;
        let m = mask & 0x0f;
        let prev = (*b >> shift) & m;
        *b &= !(m << shift);
        prev
    }
}

#[cfg(test)]
mod bits_tests {
    use super::{FLAG_BUFFER, FLAG_HOOK, FLAG_IMAGE, FLAG_RETRY, Paged, SlotFlags};

    #[test]
    fn slot_flags_even_odd_and_take() {
        let mut f = SlotFlags::new(1 << 21);
        assert!(!f.clear(5, FLAG_HOOK));
        f.set(4, FLAG_HOOK | FLAG_IMAGE);
        f.set(5, FLAG_BUFFER | FLAG_RETRY);
        assert!(f.has(4, FLAG_HOOK) && f.has(4, FLAG_IMAGE) && !f.has(4, FLAG_BUFFER));
        assert!(f.has(5, FLAG_BUFFER) && f.has(5, FLAG_RETRY) && !f.has(5, FLAG_HOOK));
        assert_eq!(f.take_bits(5, FLAG_HOOK | FLAG_IMAGE | FLAG_BUFFER), FLAG_BUFFER);
        assert!(!f.has(5, FLAG_BUFFER) && f.has(5, FLAG_RETRY));
        assert!(f.clear(5, FLAG_RETRY) && !f.clear(5, FLAG_RETRY));
        assert!(f.has(4, FLAG_HOOK | FLAG_IMAGE));
        f.set((1 << 21) - 1, FLAG_HOOK);
        f.set(1 << 21, FLAG_HOOK); // past the count: ignored
        assert!(f.clear((1 << 21) - 1, FLAG_HOOK));
        assert!(!f.has(1 << 21, FLAG_HOOK));
        assert!(!f.clear(1 << 21, FLAG_HOOK));
    }

    #[test]
    fn paged_recent_cache_and_idempotent_remove() {
        let mut c: Paged<[u32; 3]> = Paged::default();
        for p in 0..32u64 {
            let addr = p * 4096 + 32;
            c.insert(addr, [1, p as u32 + 1, 9]);
        }
        for p in 0..32u64 {
            let addr = p * 4096 + 32;
            assert!(c.holds(addr, [1, p as u32 + 1, 9]));
        }
        c.remove(4096 + 32);
        assert!(!c.holds(4096 + 32, [1, 2, 9]));
        c.remove(4096 + 32);
        assert_eq!(c.get(4096 + 32), [0, 0, 0]);
    }

    #[test]
    fn paged_slot_mut_updates_existing_without_allocating_new_pages() {
        let mut c: Paged<[u32; 3]> = Paged::default();
        assert!(c.slot_mut(4096 + 32).is_none());
        c.insert(4096 + 32, [1, 2, 3]);
        let entry = c.slot_mut(4096 + 32).expect("page already allocated");
        assert_eq!(*entry, [1, 2, 3]);
        *entry = [4, 5, 6];
        assert!(c.holds(4096 + 32, [4, 5, 6]));

        // Unaligned (odd) addresses only return Some once present in `odd`.
        assert!(c.slot_mut(4096 + 8).is_none());
        c.insert(4096 + 8, [7, 8, 9]);
        *c.slot_mut(4096 + 8).expect("odd entry exists") = [10, 11, 12];
        assert!(c.holds(4096 + 8, [10, 11, 12]));
    }

    #[test]
    fn primary_table_migrates_and_serves_direct_lookups() {
        let mut c: Paged<[u32; 3]> = Paged::default();
        // Entries inserted before set_primary migrate into the flat table, while 16-byte odd offsets stay in pages.
        c.insert(0x2000, [1, 2, 3]);
        c.insert(0x2010, [4, 5, 6]);
        c.insert(0x1000, [7, 8, 9]); // outside primary range

        c.set_primary(0x2000, 0x2000 + 32 * 4);
        assert_eq!(c.primary_range(), (0x2000, 0x2080));
        assert!(c.holds(0x2000, [1, 2, 3]));
        assert!(c.holds(0x2010, [4, 5, 6]));
        assert!(c.holds(0x1000, [7, 8, 9]));

        *c.primary_slot_mut(1).unwrap() = [11, 12, 13];
        assert_eq!(c.get(0x2020), [11, 12, 13]);
        c.remove(0x2000);
        assert!(!c.holds(0x2000, [1, 2, 3]));
        assert!(c.holds(0x2000, [0, 0, 0]));

        // Switching primary range flushes old entries back to pages.
        c.set_primary(0x4000, 0x4080);
        assert_eq!(c.get(0x2020), [11, 12, 13]);
        assert_eq!(c.get(0x2000), [0, 0, 0]);
        c.insert(0x4040, [21, 22, 23]);
        c.set_primary(0, 0);
        assert_eq!(c.get(0x4040), [21, 22, 23]);
    }
}
