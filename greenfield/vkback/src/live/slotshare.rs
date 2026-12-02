//! An Execute's index slots over several threads. Most are plain: unchanged words, no view, constants, buffer views.
//! Their state is by slot, so threads that take different slots share nothing but what they read, and a slot's
//! descriptor jobs only need their order among themselves. What touches shared state (images, twins, copies, retries,
//! objects not seen yet) is left to the renderer, which does it behind them in the order it came in, as every later
//! read of the same slot.

use super::*;
use crate::descjob::{BufJob, Job};
use crate::slotcache::{FLAG_BUFFER, FLAG_HOOK, FLAG_IMAGE, FLAG_RETRY, prefetch};
use frame::views::ViewRef;
use std::sync::{Mutex, PoisonError};

/// `VKB_SLOT_THREADS`: the threads an Execute's slots are written on, the renderer among them; 1 is the renderer
/// alone, for a comparison. Owner: live/slotshare.rs. Goes when the standard scene was measured with and without.
const THREADS: usize = 3;
/// Parts of a batch: more than threads, so one that wakes late leaves its share to the others.
const PARTS: usize = 12;
/// Slots next to each other that stay in one part (even: two slots share a flag byte).
const BLOCK: usize = 1024;
/// Fewer reads than this are the renderer's alone.
const FEWEST: usize = 2048;

/// A switch that looks at every slot or every write is on.
fn watched() -> bool {
    crate::tlcap::on() || crate::envc!("VKB_DESC_REWRITE_CHECK").is_ok() || crate::envc!("VKB_COVER").is_ok() || crate::envc!("VKB_WATCH_BIND").is_ok() || crate::envc!("VKB_WATCH_SHADER").is_ok()
}

/// What one thread did.
#[derive(Default)]
struct Out {
    jobs: Vec<Job>,
    /// The reads left for the renderer (places in the batch), and their slots.
    rest: Vec<u32>,
    left: crate::fx::FxSet<u32>,
    hits: u64,
    nulls: u64,
    views: u64,
}

/// The tables by slot, `BLOCK` slots of them.
struct Block<'a> {
    cache: &'a mut [[u32; 3]],
    flags: &'a mut [u8],
    addr: &'a mut [u64],
    marks: &'a mut [u16],
}

/// Every `PARTS`th block, and the reads (places in the batch) of their slots.
struct Part<'a> {
    blocks: Vec<Block<'a>>,
    reads: &'a [u32],
}

fn part_of(index: u32) -> usize {
    index as usize / BLOCK % PARTS
}

impl Part<'_> {
    /// The block of slot `index`, and its place there (None: past the tables).
    #[inline(always)]
    fn at(&self, index: u32) -> Option<(usize, usize)> {
        let (block, i) = (index as usize / BLOCK / PARTS, index as usize % BLOCK);
        self.blocks.get(block).is_some_and(|b| i < b.cache.len()).then_some((block, i))
    }
}

/// A buffer view with nothing special about it.
struct Plain {
    kind: u32,
    cbv: bool,
    addr: u64,
    len: u64,
    texel: Option<(bool, u32)>,
    entry: u32,
}

/// What every thread reads.
struct Reads<'a> {
    slots: &'a [SlotRead],
    heaps: &'a [(u64, u64)],
    views: &'a ViewTable,
    known: &'a crate::fx::FxSet<u64>,
    objects: &'a ObjectTable,
    buffers: &'a HashMap<u64, (u64, u64)>,
    stale: &'a HashMap<u64, [u32; 3]>,
    held: &'a crate::fx::HashSet<u64>,
    /// Alignments of a buffer view, of a constant one and of a texel form.
    align: [u64; 3],
    seq: u64,
}

impl Reads<'_> {
    /// The slot of a descriptor address (as `VulkanBackend::slot_index`), and whether the address is the slot's own in
    /// the tables' heap.
    #[inline]
    fn slot(&self, addr: u64) -> Option<(u32, bool)> {
        let heap = self.heaps.iter().position(|&(s, e)| addr >= s && addr < e)?;
        let off = addr - self.heaps[heap].0;
        Some(((off >> 5) as u32, heap == 0 && off & 31 == 0))
    }

    /// As `VulkanBackend::write_buffer_view` and `write_buffer`; None: one for them.
    fn view(&self, srv: bool, base: u64, size: u64, format: u32, (first, num, stride, raw): (u64, u64, u32, bool)) -> Option<Plain> {
        let (esize, entry, typed) = crate::bufview::element(format, stride, raw);
        let off = first * esize;
        let addr = base + off;
        let plain = addr != 0 && addr.is_multiple_of(self.align[0]) && (!typed || addr.is_multiple_of(self.align[2]));
        plain.then(|| Plain { kind: u32::from(!srv), cbv: false, addr, len: (num * esize).min(size.saturating_sub(off)), texel: typed.then_some((srv, format)), entry })
    }

    /// As `VulkanBackend::write_slot_uncounted_at`'s buffer views.
    fn plain(&self, v: ViewRef<'_>) -> Option<Plain> {
        if v.resources().iter().any(|&r| r != 0 && (!self.known.contains(&r) || self.objects.get(r, self.seq).is_none())) {
            return None;
        }
        match v {
            ViewRef::Constant { address, size } => {
                (address != 0 && address.is_multiple_of(self.align[1])).then_some(Plain { kind: 0, cbv: true, addr: address, len: u64::from(size), texel: None, entry: 0 })
            }
            ViewRef::Shader { resource, desc: Some(d) } if d[1] == 1 => {
                let &(base, size) = self.buffers.get(&resource)?;
                self.view(true, base, size, d[0], crate::viewdesc::buffer(true, d))
            }
            ViewRef::Unordered { resource, desc: Some(d), .. } if d[1] == 1 => {
                let &(base, size) = self.buffers.get(&resource)?;
                self.view(false, base, size, d[0], crate::viewdesc::buffer(false, d))
            }
            ViewRef::Placed { unordered, address, resource, desc: d, .. } if resource[0] == 1 && (unordered || d[1] != crate::viewdesc::SRV_STRUCTURE) => {
                let (first, num, stride, raw) = crate::viewdesc::buffer(!unordered, d);
                let size = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                // (A first element is noted there.)
                if first != 0 { None } else { self.view(!unordered, address, size, d[0], (first, num, stride, raw || d[0] == 39)) }
            }
            _ => None,
        }
    }

    fn run(&self, mut part: Part<'_>, out: &mut Out) {
        for (n, &place) in part.reads.iter().enumerate() {
            self.ahead(&part, n);
            let r = &self.slots[place as usize];
            let (index, own) = self.slot(r.addr).expect("sorted into a part by its slot");
            let done = own && part.at(index).is_some_and(|(b, i)| self.one(&mut part.blocks[b], i, index, r, out));
            if !done {
                out.rest.push(place);
                out.left.insert(index);
            }
        }
    }

    /// Asks for the tables of the reads behind the `n`th, as `slot_reads_inner`.
    #[inline(always)]
    fn ahead(&self, part: &Part<'_>, n: usize) {
        let find = |n: usize| {
            let r = &self.slots[*part.reads.get(n)? as usize];
            let (b, i) = part.at(self.slot(r.addr)?.0)?;
            Some((&part.blocks[b], i, r.words))
        };
        if let Some((b, i, _)) = find(n + 2 * slots::AHEAD) {
            prefetch(b.cache, i);
        }
        if let Some((b, i, words)) = find(n + slots::AHEAD) {
            prefetch(b.flags, i / 2);
            if b.cache[i] != words {
                prefetch(b.addr, i);
                prefetch(b.marks, i);
                self.views.ahead(words);
            }
        }
    }

    /// One read of slot `index`, the `i`th of its block; false: the renderer's.
    #[inline(always)]
    fn one(&self, block: &mut Block<'_>, i: usize, index: u32, r: &SlotRead, out: &mut Out) -> bool {
        let (cache, flags, marks, shift) = (&mut block.cache[i], &mut block.flags[i / 2], &mut block.marks[i], (index & 1) * 4);
        let (had, same) = (*flags >> shift, *cache == r.words);
        // Unchanged words only matter to a slot with a twin or a copy, or one held null (`slot_read_at_index`).
        let not_plain = FLAG_HOOK | if same { 0 } else { FLAG_IMAGE | FLAG_RETRY };
        if had & not_plain != 0 || (!out.left.is_empty() && out.left.contains(&index)) || (!self.held.is_empty() && self.held.contains(&r.addr)) {
            return false;
        }
        if same {
            out.hits += 1;
            return true;
        }
        if !self.stale.is_empty() && self.stale.contains_key(&r.addr) {
            return false;
        }
        let view = match self.views.resolve_ref(r.words) {
            ResolvedRef::NotAView(_) => None,
            ResolvedRef::View(v) => match self.plain(v) {
                Some(p) => Some(p),
                None => return false,
            },
            _ => return false,
        };
        *cache = r.words;
        *flags &= !(FLAG_BUFFER << shift);
        let Some(Plain { kind, cbv, addr, len, texel, entry }) = view else {
            out.nulls += 1;
            // The stride entries of the buffer view it held go with it (`slot_reset`).
            let (mask, stride_entry) = (std::mem::take(marks), (had & FLAG_BUFFER != 0).then_some(0));
            if mask != 0 || stride_entry.is_some() {
                out.jobs.push(Job::Null { index, mask, stride_entry });
            }
            return true;
        };
        out.views += 1;
        block.addr[i] = addr;
        if !cbv {
            *flags |= FLAG_BUFFER << shift;
        }
        let job = BufJob { index, kind, cbv, twin: !cbv, addr, len, texel, entry: Some(entry), null_mask: *marks };
        *marks |= job.write_mask();
        out.jobs.push(Job::Buf(job));
        true
    }
}

/// `Live::share`: the threads beside the renderer, and what they work with, kept from batch to batch.
pub(super) struct Share {
    /// None: the renderer alone.
    pool: Option<rayon_core::ThreadPool>,
    lists: Vec<Vec<u32>>,
    outs: Vec<Out>,
}

impl Default for Share {
    fn default() -> Share {
        Share::new(crate::envc!("VKB_SLOT_THREADS").map_or(THREADS, |v| v.parse().ok().filter(|n| (1..=8).contains(n)).unwrap_or_else(|| panic!("VKB_SLOT_THREADS={v}: not 1 to 8"))))
    }
}

impl Share {
    pub(super) fn new(threads: usize) -> Share {
        let pool = (threads > 1).then(|| rayon_core::ThreadPoolBuilder::new().num_threads(threads - 1).thread_name(|_| "vkback-slots".into()).build().expect("the slot threads start"));
        Share { pool, lists: vec![vec![]; PARTS], outs: (0..threads).map(|_| Out::default()).collect() }
    }
}

impl Live {
    /// The plain slots of a large Execute, over several threads: the reads left for the renderer, in order (None: all,
    /// nothing was done).
    pub(super) fn slots_shared(&mut self, slots: &[SlotRead], seq: u64) -> Option<Vec<SlotRead>> {
        let (mut made, rest) = self.slots_made(slots, seq)?;
        self.be.aside_send_made(&mut made);
        // (Emptied vectors, for the next batch.)
        for (o, jobs) in self.share.outs.iter_mut().zip(made) {
            o.jobs = jobs;
        }
        Some(rest)
    }

    /// `slots_shared` up to its jobs, by thread: they go before what the renderer writes next.
    pub(super) fn slots_made(&mut self, slots: &[SlotRead], seq: u64) -> Option<(Vec<Vec<Job>>, Vec<SlotRead>)> {
        let be = &mut self.be;
        let Share { pool: Some(pool), lists, outs } = &mut self.share else { return None };
        // (What looks at every slot, or at every write, stays on one thread.)
        if slots.len() < FEWEST || !be.index_slots || !be.direct || be.strides.is_none() || self.trace.is_some() || be.watch.is_some() || !be.slot_dbg.is_empty() || watched() {
            return None;
        }
        let align = [be.view_align(false), be.view_align(true), be.texel_align()];
        let (start, end) = be.primary_view_heap();
        self.slot_cache.set_primary(start, end);
        let marks = be.aside.get_mut().marks()?;
        let (addr, flags, cache) = (be.view_addr.primary_mut(), be.slot_flags.bytes_mut(), self.slot_cache.primary_mut());
        let len = marks.len().min(addr.len()).min(flags.len() * 2).min(cache.len()).min(crate::layout::HEAP_SLOTS as usize);
        let reads = Reads {
            slots,
            heaps: &be.view_heaps,
            views: &self.table,
            known: &self.known,
            objects: &self.objects,
            buffers: &be.buffers,
            stale: &self.stale_words,
            held: be.arena.held_slots(),
            align,
            seq,
        };
        let mut rest: Vec<u32> = vec![];
        lists.iter_mut().for_each(Vec::clear);
        for (place, r) in slots.iter().enumerate() {
            match reads.slot(r.addr) {
                Some((index, _)) => lists[part_of(index)].push(place as u32),
                None => rest.push(place as u32),
            }
        }
        let mut parts: Vec<Part> = lists.iter().map(|reads| Part { blocks: Vec::with_capacity(len / BLOCK / PARTS + 1), reads }).collect();
        let tables = cache[..len].chunks_mut(BLOCK).zip(flags[..len.div_ceil(2)].chunks_mut(BLOCK / 2)).zip(addr[..len].chunks_mut(BLOCK).zip(marks[..len].chunks_mut(BLOCK)));
        for (n, ((cache, flags), (addr, marks))) in tables.enumerate() {
            parts[n % PARTS].blocks.push(Block { cache, flags, addr, marks });
        }
        let parts = Mutex::new(parts);
        let work = |out: &mut Out| {
            loop {
                let next = parts.lock().unwrap_or_else(PoisonError::into_inner).pop();
                let Some(part) = next else { break };
                reads.run(part, out);
            }
        };
        let (mine, theirs) = outs.split_first_mut().expect("the renderer's own");
        pool.in_place_scope(|s| {
            for out in theirs {
                s.spawn(|_| work(out));
            }
            work(mine);
        });
        let (mut hits, mut nulls, mut views) = (0, 0, 0);
        let mut made = vec![];
        for o in outs {
            rest.append(&mut o.rest);
            o.left.clear();
            hits += std::mem::take(&mut o.hits);
            nulls += std::mem::take(&mut o.nulls);
            views += std::mem::take(&mut o.views);
            made.push(std::mem::take(&mut o.jobs));
        }
        rest.sort_unstable();
        self.ev_counts[4] += (slots.len() - rest.len()) as u64;
        self.ev_counts[6] += hits;
        self.ev_counts[7] += nulls;
        self.ev_counts[8] += nulls;
        if nulls > 0 {
            be.issues.add("slot is not a view", nulls, "(on the slot threads)".into());
        }
        be.slot_writes.0 += views;
        be.pf_count_n("be: write_view (descriptor writes; count only)", nulls + views);
        be.pf_count_n("live: index slots the slot threads left to the renderer (count only)", rest.len() as u64);
        Some((made, rest.iter().map(|&i| slots[i as usize]).collect()))
    }
}
