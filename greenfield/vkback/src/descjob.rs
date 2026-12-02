//! Descriptor bytes made aside: the port of victory-gpu's heap sync thread (descriptor/sync.rs
//! `begin_sync_heaps` / `SyncedHeaps`, `sync_aside`: the per-slot `HostHeap::make_at` work of a
//! submission on a thread of its own, beside the preparing, waited for before the lists go to the
//! queue).
//!
//! `write_view` is split in two. The state part (what the slot shows: `slot_set`, `show_image`,
//! twins, exact homes, the stride table's `buffer_slots` and `view_addr`, placed images made,
//! superseded or refused, `uncache`) stays on the renderer, in slot order. The bytes part becomes
//! a [`Job`]: a descriptor written as given, a slot nulled in every binding, or a buffer view to
//! locate in umem's lookup (`locate_span`, lock-free), cut (`view_range`) and make with
//! vkGetDescriptorEXT. While an Execute's index slots are written (`aside_begin` ..
//! `aside_hand_off`) the jobs are collected; the helper thread runs them while the renderer
//! records the Execute's lists. Every write the renderer makes after that (in-list slots,
//! supersedes, whatever comes between Executes) is collected behind them and goes to the helper
//! as the next batch with the next submission (`flush_held`, every submission goes through it),
//! so the descriptor buffer gets the writes in the renderer's order. The submission thread waits
//! for the helper's round before vkQueueSubmit (`Ticket`); the renderer waits (`aside_join`) only
//! without a submission thread, when the descriptor buffers change, and at teardown. A first try
//! that joined on the renderer at `flush_held` gained little: an Execute records ~0.6 ms after
//! its index slots, the helper took 2.3 ms (perf-8 n1: 9 ms a present waited).
//!
//! The order rule: from the first hand-off on, nothing is written straight into the mapped
//! buffers until a join (`Aside::collecting` goes off only in `aside_join`). The jobs hold bytes
//! made earlier (a snapshot), so a later write that ran ahead of the helper would be overwritten
//! by the batch's older bytes for the same slot. Until 2026-11-28 a submission turned collecting
//! off (`aside_send(false)`), and a setup flush in the middle of an Execute (the fill ring or the
//! setup job full while textures stream in) left the rest of that Execute's slot writes to
//! overtake the helper (audit A0; boat: 619 jobs and 4,282 byte writes in 135 s). victory-gpu
//! needs no such rule: its sync thread and its recording threads each make a host slot from the
//! title's record as it is at that moment, under the slot's lock (`HostHeap::mirror`,
//! descriptor/host.rs:3131, `self.made.lock(index)` at 3170), so whoever writes last writes the
//! newest. vkback's jobs are not made from the record at run time, so the order is kept by one
//! stream instead; joining the helper before each direct write would keep it too, but puts the
//! helper's time back on the renderer in exactly the Executes that stream textures.
//!
//! Guards carried over from victory-gpu: the work is done before the submission that reads it
//! (`SyncedHeaps::drop` waits for the round); nothing of the recording reads the bytes (as there:
//! "nothing of the preparing looks at them"). Left out: victory-gpu's early rounds
//! (`VICTORY_HEAP_SYNC_EARLY`): vkback gets the slots with the Execute, there is nothing to make
//! before it. Image descriptors are made on the renderer (the job holds their bytes): an image
//! view is destroyed by the renderer, a job holding only its handle could outlive it.
//!
//! Only with direct descriptors (`use_direct_descriptors`: the CPU writes the descriptor buffer in
//! place) and batched submission. `VKB_DESC_ASIDE=0`: every job runs at once on the renderer, as
//! before.

use crate::*;
use std::sync::{Arc, Condvar, Mutex};

/// All 9 bindings a slot can write in `dbuf0`: 0..=6 at `index`, plus 4 and 5 at `index + RAW_TWIN`.
pub(crate) const ALL_BINDINGS: u16 = 0x1ff;

/// Per-slot bitmask of bindings in `dbuf0` that may hold a non-null descriptor (`0..RAW_TWIN`).
///
/// Reference & invalidation rules (`AGENTS.md` rule 17):
/// - `victory-gpu` (`HostHeap::make_at` / `null_for`) wrote one D3D12 descriptor per slot; `vkback`
///   fans a console slot across 9 Vulkan descriptor-buffer bindings (`0..=6` at `index`, plus
///   `4`/`5` at `index + RAW_TWIN`), so tracking which bindings were written skips redundant null
///   writes to bindings that still hold `null_blobs[b]`.
/// - Startup state: `null_fill` initializes every slot across all 9 bindings to
///   `null_blobs[b]`, and `use_direct_descriptors` copies `dbuf0` byte-for-byte,
///   so initial mask `0` matches `dbuf0`.
/// - Marking: every non-null descriptor write to `dbuf0` ORs its binding bits via `queue_desc`
///   (-> `aside_mark_desc`) or `run_job` (`BufJob::write_mask`).
/// - Clearing: bits clear only when `write_null_slot` (-> `aside_null_slot`)
///   queues `Job::Null` for all dirty bits, or when a synchronous `BufJob` fails
///   (`Located::Uncommitted` / `Located::Short`) and nulls `j.null_mask`.
/// - Fallback: any `index >= RAW_TWIN` returns `ALL_BINDINGS` (`0x1ff`), never skipping a null write.
/// - Enforced: `queue_write` reports a write to `dbuf0` that comes neither from `queue_desc` nor from a
///   descriptor job (`queue_write_raw`), so a new writer that would bypass the marks is caught loudly.
#[derive(Default)]
pub(crate) struct SlotMasks {
    bits: Vec<u16>,
}

impl SlotMasks {
    #[inline]
    fn bit_of(binding: u32, index: u32) -> Option<(u32, u16)> {
        if index < crate::RAW_TWIN {
            (binding < 7).then_some((index, 1u16 << binding))
        } else {
            let slot = index - crate::RAW_TWIN;
            if slot < crate::RAW_TWIN {
                match binding {
                    4 => Some((slot, 1 << 7)),
                    5 => Some((slot, 1 << 8)),
                    _ => None,
                }
            } else {
                None
            }
        }
    }

    #[inline]
    fn mark(&mut self, index: u32, mask: u16) {
        if mask == 0 || index >= crate::RAW_TWIN {
            return;
        }
        if self.bits.is_empty() {
            self.bits.resize(crate::RAW_TWIN as usize, 0);
        }
        self.bits[index as usize] |= mask;
    }

    #[inline]
    fn mark_desc(&mut self, binding: u32, index: u32) {
        if let Some((slot, bit)) = Self::bit_of(binding, index) {
            self.mark(slot, bit);
        }
    }

    #[inline]
    fn get(&self, index: u32) -> u16 {
        if index >= crate::RAW_TWIN {
            return ALL_BINDINGS;
        }
        self.bits.get(index as usize).copied().unwrap_or(0)
    }

    #[inline]
    fn take(&mut self, index: u32) -> u16 {
        if index >= crate::RAW_TWIN {
            return ALL_BINDINGS;
        }
        self.bits.get_mut(index as usize).map_or(0, std::mem::take)
    }

    #[inline]
    fn clear(&mut self, index: u32) {
        if let Some(m) = self.bits.get_mut(index as usize) {
            *m = 0;
        }
    }
}

/// Calls `f(binding, slot_index)` for each binding set in `mask`.
#[inline]
fn null_bindings(index: u32, mask: u16, mut f: impl FnMut(u32, u32)) {
    let mut m = mask & ALL_BINDINGS;
    while m != 0 {
        let b = m.trailing_zeros();
        m &= m - 1;
        match b {
            0..=6 => f(b, index),
            7 => f(4, index + crate::RAW_TWIN),
            8 => f(5, index + crate::RAW_TWIN),
            _ => {}
        }
    }
}

/// The located part of a buffer view (`write_buffer` after its stride table, address-0 and
/// alignment checks).
#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(crate) struct BufJob {
    pub index: u32,
    /// 0 SRV, 1 UAV (ignored for a CBV).
    pub kind: u32,
    pub cbv: bool,
    /// The raw twin (`write_twin`): buffer views, not CBVs.
    pub twin: bool,
    pub addr: u64,
    pub len: u64,
    /// The texel form (`write_texel`): SRV or UAV, DXGI format.
    pub texel: Option<(bool, u32)>,
    /// The slot's t255 stride entry, written with its view address (`addr`, 0 for a CBV) into
    /// the stride table (`write_buffer`): one job, not two byte jobs beside this one.
    pub entry: Option<u32>,
    /// Bindings dirty for `index` before this job (filled by `run_job`).
    pub null_mask: u16,
}

impl BufJob {
    /// Bindings in `dbuf0` this buffer job can make non-null.
    #[inline]
    pub(crate) fn write_mask(&self) -> u16 {
        let mut m = if self.cbv {
            (1 << 6) | (1 << 7)
        } else if self.kind == 0 {
            1 << 4
        } else {
            (1 << 4) | (1 << 5)
        };
        if self.twin {
            m |= 1 << 7;
            if self.kind != 0 {
                m |= 1 << 8;
            }
        }
        if let Some((srv, _)) = self.texel {
            m |= if srv { 1 << 2 } else { 1 << 3 };
        }
        m
    }
}

#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(crate) enum Job {
    /// Bytes at an offset of buffer `sel` (0 resources, 1 samplers, 2 stride table).
    Bytes { sel: u8, len: u8, off: u64, data: [u8; crate::DESC_MAX] },
    /// Null descriptors in the dirty `mask` bindings of `index` (`write_null_slot`), with an
    /// optional stride+address update fused into the same job.
    Null { index: u32, mask: u16, stride_entry: Option<u32> },
    Buf(BufJob),
}

/// What a buffer job found.
#[derive(PartialEq, Eq)]
pub(crate) enum Located {
    Yes,
    /// Over memory that is not committed: nulled.
    Uncommitted,
    /// Nothing left after the cut: nulled.
    Short,
}

/// The kind a buffer view over memory umem does not back is counted as (one place for the
/// renderer's `write_buffer` and the jobs made aside): readable memory (CPU-attribute allocations,
/// which would need victory-gpu's shadow copy) or no memory at all (stale words, unfilled
/// descriptors: victory-gpu `buffer_srv` finds no shadow and nulls them too; parity-4 7edb71ad).
pub(crate) fn uncommitted_kind(addr: u64) -> &'static str {
    if crate::live::peek_small(addr, &mut [0u8; 4]) {
        "buffer view over memory umem does not back (CPU memory, null)"
    } else {
        "buffer view over no memory (null)"
    }
}

/// A job that found its memory not committed (`Located::Uncommitted`): counted by kind, with the
/// view's address, length and slot (`where`: made aside, collected).
fn note_uncommitted(notes: &mut Notes, j: &Job, at: &str) {
    if let Job::Buf(b) = j {
        let what = if b.cbv { "CBV" } else if b.kind == 0 { "SRV" } else { "UAV" };
        let tl = umem::timeline::hole("buffer view over no title memory (made aside)", b.addr);
        notes.note(uncommitted_kind(b.addr), || format!("{what} {:#x} len {} slot {} ({at}) {tl}", b.addr, b.len, b.index));
    }
}

/// Issues found off the renderer, merged into `issues` later (`aside_begin`).
#[derive(Default)]
pub(crate) struct Notes(Vec<(&'static str, u64, String)>);

impl Notes {
    pub fn note(&mut self, cat: &'static str, ex: impl FnOnce() -> String) {
        match self.0.iter_mut().find(|e| std::ptr::eq(e.0, cat)) {
            Some(e) => e.1 += 1,
            None => self.0.push((cat, 1, ex())),
        }
    }

    fn add(&mut self, other: Notes) {
        for (k, c, d) in other.0 {
            match self.0.iter_mut().find(|e| std::ptr::eq(e.0, k)) {
                Some(e) => e.1 += c,
                None => self.0.push((k, c, d)),
            }
        }
    }
}

/// What the bytes part needs of the backend: fixed once descriptors are direct.
pub(crate) struct Ctx {
    /// Mapped pointers of the resource and sampler descriptor buffers and the stride table.
    ptr: [usize; 3],
    boff: [u64; 7],
    dsz: [u64; 7],
    /// Slots per binding (`desc_counts`).
    cnt: [u32; 7],
    null: [Blob; 7],
    dbx: ash::ext::descriptor_buffer::Device,
    /// maxStorageBufferRange, maxUniformBufferRange, maxTexelBufferElements.
    lim: [u64; 3],
}

/// `binding`: 2 UTB, 3 STB, 4/5 SSBO, 6 UBO. `addr` 0 gives the null descriptor.
#[track_caller]
pub(crate) fn buf_blob(dbx: &ash::ext::descriptor_buffer::Device, dsz: &[u64; 7], binding: u32, addr: u64, range: u64, format: vk::Format) -> Blob {
    // The null descriptor takes VK_WHOLE_SIZE (VUID-VkDescriptorAddressInfoEXT-nullDescriptor-08938).
    let range = if addr == 0 { vk::WHOLE_SIZE } else { range };
    if range == 0 {
        // Callers turn an empty view into the null descriptor (`view_range`, `exact_view`): deliberately unhandled here.
        umem::loud::invariant("buffer descriptor of 0 bytes (deliberately unhandled: callers null empty views)", || format!("binding {binding} {addr:#x}"));
    }
    let ai = vk::DescriptorAddressInfoEXT::default().address(addr).range(range).format(format);
    let (ty, data) = match binding {
        2 => (vk::DescriptorType::UNIFORM_TEXEL_BUFFER, vk::DescriptorDataEXT { p_uniform_texel_buffer: &ai }),
        3 => (vk::DescriptorType::STORAGE_TEXEL_BUFFER, vk::DescriptorDataEXT { p_storage_texel_buffer: &ai }),
        4 | 5 => (vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorDataEXT { p_storage_buffer: &ai }),
        _ => (vk::DescriptorType::UNIFORM_BUFFER, vk::DescriptorDataEXT { p_uniform_buffer: &ai }),
    };
    let mut out = Blob::new(dsz[binding as usize]);
    let g = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
    unsafe { dbx.get_descriptor(&g, &mut out) };
    out
}

type Sink<'a> = dyn FnMut(u8, u64, &[u8]) + 'a;

impl Ctx {
    fn desc(&self, out: &mut Sink, binding: u32, index: u32, blob: &[u8]) {
        // As `queue_desc`: not past the binding's slots (counted, desccheck.rs).
        if !crate::desccheck::check_slot(binding, index, self.cnt[binding as usize]) {
            return;
        }
        out(0, self.boff[binding as usize] + u64::from(index) * self.dsz[binding as usize], blob);
    }

    /// Into the mapped buffers (direct descriptors only).
    fn write(&self, sel: u8, off: u64, bytes: &[u8]) {
        let p = self.ptr[sel as usize];
        if p != 0 {
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (p as *mut u8).add(off as usize), bytes.len()) };
        }
    }

    /// Runs `job`, its bytes going to `out`.
    pub(crate) fn run(&self, job: &Job, mem: Option<&umem::Memory>, out: &mut Sink, notes: &mut Notes) -> Located {
        match job {
            Job::Bytes { sel, len, off, data } => out(*sel, *off, &data[..*len as usize]),
            &Job::Null { index, mask, stride_entry } => {
                Self::run_null_stride(out, index, stride_entry);
                if mask != 0 {
                    self.null_slot(out, index, mask);
                }
            }
            Job::Buf(b) => {
                if let Some(e) = b.entry {
                    let va = if b.cbv { 0 } else { b.addr };
                    out(2, u64::from(b.index) * 4, &e.to_le_bytes());
                    out(2, VIEW_ADDRESSES + u64::from(b.index) * 8, &va.to_le_bytes());
                }
                return self.buf_view(b, mem, out, notes);
            }
        }
        Located::Yes
    }

    fn run_null_stride(out: &mut Sink, index: u32, stride_entry: Option<u32>) {
        if let Some(e) = stride_entry {
            out(2, u64::from(index) * 4, &e.to_le_bytes());
            out(2, VIEW_ADDRESSES + u64::from(index) * 8, &0u64.to_le_bytes());
        }
    }

    /// `write_null_slot`'s bytes: null descriptors in the bindings `mask` names.
    fn null_slot(&self, out: &mut Sink, index: u32, mask: u16) {
        null_bindings(index, mask, |b, slot| {
            let blob = self.null[b as usize];
            self.desc(out, b, slot, &blob);
        });
    }

    /// `write_buffer` from `locate_span` on, then `write_twin` and `write_texel` (moved here from
    /// bufview.rs unchanged but for the sink).
    fn buf_view(&self, j: &BufJob, mem: Option<&umem::Memory>, out: &mut Sink, notes: &mut Notes) -> Located {
        let (index, addr, len) = (j.index, j.addr, j.len);
        crate::maporder::check(addr, len, crate::maporder::DESC);
        let Some(loc) = mem.and_then(|m| m.locate_span(addr as usize, len)) else {
            // Null, not the slot's previous view.
            self.null_slot(out, index, j.null_mask);
            return Located::Uncommitted;
        };
        // Cut at the run and the device's limit, counted (`view_range`); nothing left: null.
        let Some(range) = self.view_range(notes, index, addr, len, &loc, RangeKind::Storage) else {
            self.null_slot(out, index, j.null_mask);
            return Located::Short;
        };
        // The view's descriptors, each made once: an SRV is one storage-buffer descriptor (slot), a
        // UAV the same bytes in bindings 5 and 4 (and its raw twin's, `write_twin`), a CBV a
        // uniform-buffer descriptor plus the storage-buffer one of its raw twin. Bindings 4 and 5
        // are both STORAGE_BUFFER of one size (`dsz`), so their descriptors are the same bytes.
        let ssbo = buf_blob(&self.dbx, &self.dsz, 4, loc.device_address, range, vk::Format::UNDEFINED);
        if j.cbv {
            // (maxUniformBufferRange may be below the storage limit: its own cut.)
            let urange = self.view_range(notes, index, addr, len, &loc, RangeKind::Uniform).unwrap_or(0);
            let ubo = if urange == 0 { self.null[6] } else { buf_blob(&self.dbx, &self.dsz, 6, loc.device_address, urange, vk::Format::UNDEFINED) };
            self.desc(out, 6, index, &ubo);
            self.desc(out, 4, index + RAW_TWIN, &ssbo);
        } else if j.kind == 0 {
            self.desc(out, 4, index, &ssbo);
        } else {
            self.desc(out, 5, index, &ssbo);
            self.desc(out, 4, index, &ssbo);
        }
        if j.twin {
            // `write_twin`: the twin views the same bytes; null binding 5 only if it was dirty.
            self.desc(out, 4, index + RAW_TWIN, &ssbo);
            if j.kind == 1 {
                self.desc(out, 5, index + RAW_TWIN, &ssbo);
            } else if j.null_mask & (1 << 8) != 0 {
                self.desc(out, 5, index + RAW_TWIN, &self.null[5]);
            }
        }
        if let Some((srv, format)) = j.texel {
            // `write_texel` (the view is on 4 bytes and committed).
            if let Some((vf, bytes)) = fmt::dxgi(format, false) {
                let b = if srv { 2 } else { 3 };
                let blob = match self.view_range(notes, index, loc.device_address, len, &loc, RangeKind::Texel(bytes)) {
                    Some(range) => buf_blob(&self.dbx, &self.dsz, b, loc.device_address, range, vf),
                    None => self.null[b as usize],
                };
                self.desc(out, b, index, &blob);
            }
        }
        Located::Yes
    }

    /// The range a buffer view of `len` bytes at `addr` (located at `loc`, `locate_span`) is bound with: cut at the end
    /// of its run, then at the device's limit for its descriptor kind (as vkd3d-proton's resource.c:8401 and 6353).
    /// Every cut is counted (rule 5): past the run the view reads 0 (robustness2), the console's view would read the
    /// title's next bytes; past a device limit it cannot be expressed at all. `None` when nothing is left (a view
    /// shorter than one element): the caller writes a null descriptor, since a range of 0 or one widened to 4 bytes
    /// would read the next object's bytes (spans review #1, #3). The raw twin shares the view's storage descriptor.
    fn view_range(&self, notes: &mut Notes, index: u32, addr: u64, len: u64, loc: &umem::GpuLocation, kind: RangeKind) -> Option<u64> {
        let mut range = len.min(loc.remaining);
        if len > loc.remaining && !matches!(kind, RangeKind::Uniform) {
            let what = match (kind, len > 4 << 20) {
                (RangeKind::Texel(_), _) => "buffer view cut at the end of its buffer object (texel view)",
                (_, true) => "buffer view cut at the end of its buffer object (view over 4 MiB)",
                _ => "buffer view cut at the end of its buffer object",
            };
            notes.note(what, || format!("slot {index} {addr:#x}+{len:#x} kept {:#x}", loc.remaining));
        }
        let (limit, unit) = match kind {
            RangeKind::Storage => (self.lim[0], 4),
            RangeKind::Uniform => (self.lim[1], 4),
            RangeKind::Texel(b) => (self.lim[2] * u64::from(b), u64::from(b)),
        };
        if range > limit {
            notes.note("buffer view clamped to the device's range limit", || format!("slot {index} {addr:#x}+{range:#x} {kind:?} limit {limit:#x}"));
            range = limit - limit % unit;
        }
        if range < unit {
            if !matches!(kind, RangeKind::Uniform) {
                notes.note("buffer view shorter than one element after the cut (null)", || format!("slot {index} {addr:#x}+{len:#x} run {:#x} {kind:?}", loc.remaining));
            }
            return None;
        }
        Some(range)
    }
}

/// One Execute's jobs for the helper.
struct Batch {
    ctx: Arc<Ctx>,
    mem: Option<Arc<umem::Memory>>,
    jobs: Vec<Job>,
}

#[derive(Default)]
struct Shared {
    queue: std::collections::VecDeque<Batch>,
    sent: u64,
    done: u64,
    notes: Notes,
    /// The helper's time on jobs (ns) and the jobs, since the last `aside_begin`.
    busy: (u64, u64),
    /// Emptied job vectors, for the next batch.
    spare: Vec<Vec<Job>>,
    /// Microseconds submissions waited for the helper (`Ticket::wait`).
    waited: u64,
}

type Helper = Arc<(Mutex<Shared>, Condvar)>;

/// A round of the helper a submission waits for (victory-gpu `SyncedHeaps`).
pub(crate) struct Ticket(Helper, u64);

impl Ticket {
    /// Waits until the helper has run the round; the microseconds waited.
    pub(crate) fn wait(&self) -> u64 {
        let t0 = std::time::Instant::now();
        let mut s = lock(&self.0);
        while s.done < self.1 {
            s = self.0.1.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        let us = t0.elapsed().as_micros() as u64;
        s.waited += us;
        us
    }
}

/// The renderer's side (`VulkanBackend::aside`).
#[derive(Default)]
pub(crate) struct Aside {
    /// Jobs go to `jobs` instead of being run: from `aside_begin` to the join, across every
    /// batch sent in between (the order rule in the module's text).
    collecting: bool,
    /// A batch is with the helper.
    sent: bool,
    jobs: Vec<Job>,
    ctx: Option<Arc<Ctx>>,
    helper: Option<Helper>,
    /// The helper could not be started: everything runs on the renderer.
    failed: bool,
    /// Issues of the jobs run at the join, merged at the next `aside_begin`.
    notes: Notes,
    /// Bindings written non-null per slot in `dbuf0` (`0..RAW_TWIN`).
    dirty: SlotMasks,
}

impl Aside {
    /// The dirty-binding marks by slot, while jobs are collected and the helper runs (None: not now).
    pub(crate) fn marks(&mut self) -> Option<&mut [u16]> {
        if !self.collecting || self.helper.is_none() {
            return None;
        }
        if self.dirty.bits.is_empty() {
            self.dirty.bits.resize(crate::RAW_TWIN as usize, 0);
        }
        Some(&mut self.dirty.bits)
    }

    /// `job` is collected (true) or the caller runs it now.
    fn collect(&mut self, job: Job) -> bool {
        if self.collecting {
            self.jobs.push(job);
        }
        self.collecting
    }

    /// Collects a buffer view's job, built where it stays (false: not collecting). A job built on the stack and
    /// copied here is read in other sizes than it was just written in, which waits until every store before it
    /// is in the cache: the misses of the slot tables.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn collect_buf(&mut self, index: u32, kind: u32, cbv: bool, twin: bool, addr: u64, len: u64, texel: Option<(bool, u32)>, entry: Option<u32>) -> bool {
        if !self.collecting {
            return false;
        }
        let null_mask = self.dirty.get(index);
        self.jobs.push(Job::Buf(BufJob { index, kind, cbv, twin, addr, len, texel, entry, null_mask }));
        let Some(Job::Buf(b)) = self.jobs.last() else { unreachable!() };
        let mask = b.write_mask();
        self.dirty.mark(index, mask);
        true
    }

    /// Takes `index`'s dirty mask and collects a fused `Job::Null` when collecting; returns `Some(mask)`
    /// only when there is work to run immediately (`collecting == false`), or `None` for no-op / collected.
    fn collect_null(&mut self, index: u32, stride_entry: Option<u32>) -> Option<u16> {
        let mask = self.dirty.take(index);
        if mask == 0 && stride_entry.is_none() {
            return None;
        }
        if self.collecting {
            self.jobs.push(Job::Null { index, mask, stride_entry });
            return None;
        }
        Some(mask)
    }

    /// The collected jobs as the next batch for the helper (`into`: an emptied vector to collect
    /// into from here on), None when there is nothing to send. Collecting stays as it is: what
    /// is written while the helper has this batch must come after it.
    fn take_batch(&mut self, into: impl FnOnce() -> Vec<Job>) -> Option<Vec<Job>> {
        if !self.collecting || self.jobs.is_empty() {
            return None;
        }
        self.sent = true;
        Some(std::mem::replace(&mut self.jobs, into()))
    }
}


fn lock(h: &Helper) -> std::sync::MutexGuard<'_, Shared> {
    umem::lockwait::lock(&h.0).unwrap_or_else(|e| e.into_inner())
}

fn start_helper() -> Option<Helper> {
    let h: Helper = Arc::new((Mutex::new(Shared::default()), Condvar::new()));
    let h2 = h.clone();
    std::thread::Builder::new()
        .name("vkback-desc".into())
        .spawn(move || loop {
            let batch = {
                let mut s = lock(&h2);
                loop {
                    if let Some(b) = s.queue.pop_front() {
                        break b;
                    }
                    s = h2.1.wait(s).unwrap_or_else(|e| e.into_inner());
                }
            };
            let t0 = std::time::Instant::now();
            let mut notes = Notes::default();
            let ctx = &batch.ctx;
            let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                for j in &batch.jobs {
                    if ctx.run(j, batch.mem.as_deref(), &mut |s, o, b| ctx.write(s, o, b), &mut notes) == Located::Uncommitted {
                        note_uncommitted(&mut notes, j, "made aside");
                    }
                }
            }));
            if run.is_err() {
                notes.note("descriptor bytes aside: the helper panicked (batch cut short)", String::new);
            }
            let mut jobs = batch.jobs;
            let n = jobs.len() as u64;
            jobs.clear();
            let mut s = lock(&h2);
            s.notes.add(notes);
            s.busy.0 += t0.elapsed().as_nanos() as u64;
            s.busy.1 += n;
            s.spare.push(jobs);
            s.done += 1;
            h2.1.notify_all();
        })
        .ok()?;
    Some(h)
}

impl VulkanBackend {
    #[track_caller]
    pub(crate) fn buf_blob(&self, binding: u32, addr: u64, range: u64, format: vk::Format) -> Blob {
        buf_blob(&self.dbx, &self.dsz, binding, addr, range, format)
    }

    fn desc_ctx(&mut self) -> Arc<Ctx> {
        if let Some(c) = &self.aside.borrow().ctx {
            return c.clone();
        }
        let l = &self.d.limits;
        let ctx = Arc::new(Ctx {
            ptr: [self.dbuf0.ptr as usize, self.dbuf1.ptr as usize, self.strides.as_ref().map_or(0, |b| b.ptr as usize)],
            boff: std::array::from_fn(|i| self.boff.get(i).copied().unwrap_or(0)),
            dsz: self.dsz,
            cnt: crate::layout::desc_counts(self.cfg.heap_slots),
            null: self.null_blobs,
            dbx: self.dbx.clone(),
            lim: [u64::from(l.max_storage_buffer_range), u64::from(l.max_uniform_buffer_range), u64::from(l.max_texel_buffer_elements)],
        });
        self.aside.borrow_mut().ctx = Some(ctx.clone());
        ctx
    }

    /// The descriptor buffers or null blobs changed: the next `desc_ctx` is made anew.
    pub(crate) fn desc_ctx_reset(&mut self) {
        self.aside_join();
        self.aside.borrow_mut().ctx = None;
    }

    /// Whether a write goes to the jobs (collected, run aside or at the join).
    #[inline]
    pub(crate) fn collecting(&self) -> bool {
        self.aside.borrow().collecting
    }

    /// Buffer `buf`'s place in `Ctx::ptr` (direct descriptors).
    pub(crate) fn sel_of(&self, buf: vk::Buffer) -> Option<u8> {
        if buf == self.dbuf0.buf {
            Some(0)
        } else if buf == self.dbuf1.buf {
            Some(1)
        } else {
            self.strides.as_ref().filter(|b| b.buf == buf).map(|_| 2)
        }
    }

    /// Whether the helper still has a batch to run (one sent, not done): a write made straight
    /// into the mapped buffers now could be overwritten by that batch's older bytes.
    pub(crate) fn aside_in_flight(&self) -> bool {
        let a = self.aside.borrow();
        if !a.sent {
            return false;
        }
        let Some(h) = &a.helper else { return false };
        let s = lock(h);
        s.done < s.sent
    }

    /// Queues a write the GPU performs in command order. Not for the resource descriptor buffer
    /// (`dbuf0`): its writes go through `queue_desc` or a descriptor job, which keep the per-slot
    /// dirty-binding marks (`SlotMasks`) that `write_null_slot` relies on; one here is reported.
    pub(crate) fn queue_write(&mut self, buf: vk::Buffer, off: u64, bytes: &[u8]) {
        if buf == self.dbuf0.buf {
            umem::loud::invariant("resource descriptor buffer written past the dirty-binding marks", || format!("+{off:#x} len {}: use queue_desc or a descriptor job", bytes.len()));
        }
        self.queue_write_raw(buf, off, bytes);
    }

    /// Asks for what a write of slot `index` touches, ahead of it.
    #[inline]
    pub(crate) fn slot_ahead(&self, index: u32) {
        self.slot_flags.ahead(index);
        self.view_addr.primary_ahead(index);
        slotcache::prefetch(&self.aside.borrow().dirty.bits, index as usize);
    }

    #[inline]
    pub(crate) fn aside_mark_desc(&self, binding: u32, index: u32) {
        self.aside.borrow_mut().dirty.mark_desc(binding, index);
    }

    /// Takes `index`'s dirty-binding mask and pushes a null job (with optional stride+address
    /// update) in one borrow, skipping collection entirely when nothing is dirty or owed.
    pub(crate) fn aside_null_slot(&mut self, index: u32, stride_entry: Option<u32>) {
        let mask = self.aside.borrow_mut().collect_null(index, stride_entry);
        if let Some(mask) = mask {
            self.desc_job(Job::Null { index, mask, stride_entry });
        }
    }

    /// Runs `job` now, or collects it while an Execute's slots are made aside.
    pub(crate) fn desc_job(&mut self, job: Job) -> Located {
        self.run_job(job, false)
    }

    /// `desc_job`; `now`: run here even while collecting (its bytes are still collected, in order).
    pub(crate) fn run_job(&mut self, mut job: Job, now: bool) -> Located {
        {
            let mut a = self.aside.borrow_mut();
            if let Job::Buf(ref mut b) = job {
                b.null_mask = a.dirty.get(b.index);
                a.dirty.mark(b.index, b.write_mask());
            }
            if !now && a.collect(job) {
                return Located::Yes;
            }
        }
        // The order rule's check (audit A0): a job run here while the helper still has a batch can
        // be overwritten by that batch's older bytes for the same slot. (A `now` job while
        // collecting: its bytes are collected by `queue_write`.) 0 since collecting stays on
        // across batches.
        if !self.collecting() && self.aside_in_flight() {
            let (index_slots, in_list) = (self.index_slots, self.cb.is_some());
            self.note("descriptor job run on the renderer while a helper batch is in flight (order lost)", || {
                let what = match &job {
                    Job::Bytes { sel, off, .. } => format!("bytes buffer {sel} +{off:#x}"),
                    Job::Null { index, .. } => format!("null slot {index}"),
                    Job::Buf(b) => format!("buffer view slot {}", b.index),
                };
                format!("{what}; index slots {index_slots}, in a list {in_list}")
            });
        }
        // Without cloning the context's and umem's `Arc`s per job: a locked increment right after
        // descriptor bytes went into the BAR mapping waits for those write-combined stores to
        // drain (perf-9 f2, VKB_DESC_ASIDE=0: 28 ms a present in `lock inc/dec` here; the index
        // slots took 48 ms, twice the code before the helper).
        if self.aside.borrow().ctx.is_none() {
            self.desc_ctx();
        }
        let ctx = self.aside.borrow_mut().ctx.take().expect("made just above");
        // SAFETY: `queue_write` (the sink) neither replaces nor drops `self.tm`: the Memory
        // outlives the call.
        let mem: Option<&umem::Memory> = self.tm.as_ref().map(|t| unsafe { &*Arc::as_ptr(&t.m) });
        let mut notes = Notes::default();
        let bufs = [self.dbuf0.buf, self.dbuf1.buf, self.strides.as_ref().map_or(vk::Buffer::null(), |b| b.buf)];
        let r = ctx.run(&job, mem, &mut |s, o, b| self.queue_write_raw(bufs[s as usize], o, b), &mut notes);
        if r != Located::Yes
            && let Job::Buf(ref b) = job
        {
            self.aside.borrow_mut().dirty.clear(b.index);
        }
        let mut a = self.aside.borrow_mut();
        if a.ctx.is_none() {
            a.ctx = Some(ctx);
        }
        drop(a);
        if !notes.0.is_empty() {
            self.merge_notes(notes);
        }
        r
    }

    fn merge_notes(&mut self, notes: Notes) {
        for (k, c, d) in notes.0 {
            self.issues.add(k, c, d);
        }
    }

    /// Live: an Execute's index slots begin (`index_slots`); their bytes are made aside.
    pub fn index_slots_begin(&mut self) {
        self.index_slots = true;
        self.aside_begin();
    }

    /// Live: the Execute's index slots are written; their bytes go to the helper.
    pub fn index_slots_end(&mut self) {
        self.index_slots = false;
        self.aside_hand_off();
    }

    /// Before an Execute's index slots: their jobs are collected from here on.
    fn aside_begin(&mut self) {
        let (mine, theirs) = {
            let mut a = self.aside.borrow_mut();
            let theirs = a.helper.as_ref().map(|h| {
                let mut s = lock(h);
                let busy = (std::mem::take(&mut s.busy), std::mem::take(&mut s.waited));
                (std::mem::take(&mut s.notes), busy)
            });
            (std::mem::take(&mut a.notes), theirs)
        };
        self.merge_notes(mine);
        if let Some((n, busy)) = theirs {
            self.merge_notes(n);
            if busy.0.1 > 0 {
                self.pf_add("aside: descriptor bytes on the helper thread (not the renderer's time)", std::time::Duration::from_nanos(busy.0.0));
                self.pf_add("aside: the submission thread's wait for them (not the renderer's time)", std::time::Duration::from_micros(busy.1));
            }
        }
        if !(self.direct && self.batch) || self.aside.borrow().failed {
            return;
        }
        // (Made now: the join runs collected jobs with it.)
        self.desc_ctx();
        self.aside.borrow_mut().collecting = true;
    }

    /// Live, after an Execute's index slots: their jobs go to the helper; later writes are
    /// collected behind them and follow with the next submission (`aside_send`).
    fn aside_hand_off(&mut self) {
        {
            let mut a = self.aside.borrow_mut();
            if !a.collecting || a.jobs.is_empty() || a.helper.is_some() {
                drop(a);
                self.aside_send();
                return;
            }
            a.helper = start_helper();
            if a.helper.is_some() {
                drop(a);
                self.aside_send();
                return;
            }
            a.failed = true;
        }
        self.note("descriptor bytes aside: no helper thread (made on the renderer)", String::new);
        self.aside_join();
    }

    /// What is collected goes to the helper as a batch; later writes are collected behind it
    /// (the order rule). The ticket: the submission that reads them waits for it (`flush_held`,
    /// on the submission thread).
    pub(crate) fn aside_send(&self) -> Option<Ticket> {
        let mut a = self.aside.borrow_mut();
        let Some(h) = a.helper.clone() else {
            // No helper yet (no Execute brought index slots so far): what was collected runs now.
            drop(a);
            self.aside_join();
            return None;
        };
        let mut s = lock(&h);
        if let Some(jobs) = a.take_batch(|| s.spare.pop().unwrap_or_default()) {
            let ctx = a.ctx.clone().expect("jobs are collected after desc_ctx");
            let mem = self.tm.as_ref().map(|t| t.m.clone());
            s.queue.push_back(Batch { ctx, mem, jobs });
            s.sent += 1;
            h.1.notify_all();
        }
        drop(s);
        if !a.sent {
            return None;
        }
        let round = lock(&h).sent;
        Some(Ticket(h, round))
    }

    #[cfg(test)]
    pub(crate) fn aside_take_jobs(&mut self) -> Vec<Job> {
        std::mem::take(&mut self.aside.get_mut().jobs)
    }

    /// What was collected so far goes to the helper, then `jobs` of several threads, whose slots are not each
    /// other's, as batches behind it. Each vector comes back empty.
    pub(crate) fn aside_send_made(&self, made: &mut [Vec<Job>]) {
        self.aside_send();
        let mut a = self.aside.borrow_mut();
        let (Some(h), Some(ctx)) = (a.helper.clone(), a.ctx.clone()) else { unreachable!("`Aside::marks` asked") };
        let mem = self.tm.as_ref().map(|t| t.m.clone());
        let mut s = lock(&h);
        for m in made.iter_mut().filter(|m| !m.is_empty()) {
            let jobs = std::mem::replace(m, s.spare.pop().unwrap_or_default());
            s.queue.push_back(Batch { ctx: ctx.clone(), mem: mem.clone(), jobs });
            s.sent += 1;
            a.sent = true;
        }
        drop(s);
        h.1.notify_all();
    }

    /// Waits for the helper and runs what was collected behind its batch on the renderer:
    /// without a submission thread, when the descriptor buffers change, at teardown.
    pub(crate) fn aside_join(&self) {
        let mut a = self.aside.borrow_mut();
        if !a.collecting && !a.sent {
            return;
        }
        if a.sent {
            let t0 = crate::tick::Tick::now();
            let h = a.helper.clone().unwrap();
            let mut s = lock(&h);
            while s.done < s.sent {
                s = h.1.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            drop(s);
            a.sent = false;
            self.pf("aside: wait for the descriptor bytes (join)", t0);
        }
        a.collecting = false;
        if a.jobs.is_empty() {
            return;
        }
        let jobs = std::mem::take(&mut a.jobs);
        let ctx = a.ctx.clone();
        drop(a);
        // Collected only with direct descriptors: into the mapped buffers, as the helper does.
        let ctx = ctx.expect("jobs are collected after desc_ctx");
        let mem = self.tm.as_ref().map(|t| t.m.clone());
        let mut notes = Notes::default();
        for j in &jobs {
            if ctx.run(j, mem.as_deref(), &mut |s, o, b| ctx.write(s, o, b), &mut notes) == Located::Uncommitted {
                note_uncommitted(&mut notes, j, "collected");
            }
        }
        let mut jobs = jobs;
        jobs.clear();
        let mut a = self.aside.borrow_mut();
        if a.jobs.capacity() == 0 {
            a.jobs = jobs;
        }
        a.notes.add(notes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(off: u64) -> Job {
        Job::Bytes { sel: 0, len: 1, off, data: [0; crate::DESC_MAX] }
    }

    /// Audit A0: a batch sent in the middle of an Execute (a setup flush) must not send the
    /// writes after it straight to the mapped buffers, ahead of the helper.
    #[test]
    fn writes_after_a_batch_is_sent_are_collected_behind_it() {
        let mut a = Aside { collecting: true, ..Default::default() };
        assert!(a.collect(bytes(0)));
        let first = a.take_batch(Vec::new).expect("the index slots' batch");
        assert_eq!(first.len(), 1);
        assert!(a.sent);
        // The flush inside the Execute: nothing new to send, and collecting stays on.
        assert!(a.take_batch(Vec::new).is_none());
        assert!(a.collect(bytes(32)), "a write after the flush overtakes the helper's batch");
        assert!(a.collect(bytes(64)));
        let second = a.take_batch(Vec::new).expect("the next submission's batch");
        assert!(matches!(second[..], [Job::Bytes { off: 32, .. }, Job::Bytes { off: 64, .. }]));
        assert!(a.collecting);
    }

    #[test]
    fn nothing_is_collected_before_an_execute_brought_index_slots() {
        let mut a = Aside::default();
        assert!(!a.collect(bytes(0)));
        assert!(a.take_batch(Vec::new).is_none());
        assert!(!a.sent && a.jobs.is_empty());
    }

    #[test]
    fn slot_masks_track_dirty_bindings_and_twins() {
        let mut m = SlotMasks::default();
        assert_eq!(m.get(5), 0);
        assert_eq!(m.take(5), 0);

        // Normal bindings 0..6 and twin bindings 4/5 at index + RAW_TWIN.
        m.mark_desc(0, 5);
        m.mark_desc(4, 5 + crate::RAW_TWIN);
        m.mark_desc(5, 5 + crate::RAW_TWIN);
        assert_eq!(m.get(5), (1 << 0) | (1 << 7) | (1 << 8));
        assert_eq!(m.take(5), (1 << 0) | (1 << 7) | (1 << 8));
        assert_eq!(m.get(5), 0);

        m.mark(7, 1 << 4);
        assert_eq!(m.get(7), 1 << 4);
        m.clear(7);
        assert_eq!(m.get(7), 0);

        // Above RAW_TWIN: conservative fallback returns ALL_BINDINGS.
        assert_eq!(m.get(crate::RAW_TWIN), ALL_BINDINGS);
        assert_eq!(m.take(crate::RAW_TWIN + 42), ALL_BINDINGS);
    }

    #[test]
    fn buf_job_write_mask_and_null_bindings() {
        let srv = BufJob { index: 10, kind: 0, cbv: false, twin: true, addr: 0x1000, len: 64, texel: None, entry: None, null_mask: 0 };
        assert_eq!(srv.write_mask(), (1 << 4) | (1 << 7));
        let uav_texel = BufJob { index: 10, kind: 1, cbv: false, twin: true, addr: 0x1000, len: 64, texel: Some((false, 28)), entry: None, null_mask: 0 };
        assert_eq!(uav_texel.write_mask(), (1 << 3) | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8));
        let cbv = BufJob { index: 10, kind: 0, cbv: true, twin: true, addr: 0x1000, len: 64, texel: None, entry: None, null_mask: 0 };
        assert_eq!(cbv.write_mask(), (1 << 6) | (1 << 7));

        let collect = |mask: u16| {
            let mut out = Vec::new();
            null_bindings(10, mask, |b, s| out.push((b, s)));
            out
        };
        assert_eq!(collect(0), vec![]);
        assert_eq!(collect(1 << 0), vec![(0, 10)]);
        assert_eq!(collect(srv.write_mask()), vec![(4, 10), (4, 10 + crate::RAW_TWIN)]);
        assert_eq!(
            collect(ALL_BINDINGS),
            vec![(0, 10), (1, 10), (2, 10), (3, 10), (4, 10), (5, 10), (6, 10), (4, 10 + crate::RAW_TWIN), (5, 10 + crate::RAW_TWIN)]
        );
    }

    #[test]
    fn collect_null_and_stride_writes_fuse_or_skip_empty() {
        let mut a = Aside { collecting: true, ..Default::default() };
        // Clean slot with no stride update pushes nothing.
        assert_eq!(a.collect_null(5, None), None);
        assert!(a.jobs.is_empty());

        // Clean slot with owed stride zero or addr==0 entry collects a single fused Job::Null.
        assert_eq!(a.collect_null(5, Some(0x8000_0004)), None);
        a.dirty.mark_desc(4, 5);
        assert_eq!(a.collect_null(5, Some(0)), None);
        a.dirty.mark_desc(6, 6);
        assert_eq!(a.collect_null(6, None), None);
        assert!(matches!(
            a.jobs.as_slice(),
            [
                Job::Null { index: 5, mask: 0, stride_entry: Some(0x8000_0004) },
                Job::Null { index: 5, mask: 16, stride_entry: Some(0) },
                Job::Null { index: 6, mask: 64, stride_entry: None },
            ]
        ));

        let mut writes = Vec::new();
        Ctx::run_null_stride(&mut |sel, off, bytes| writes.push((sel, off, bytes.to_vec())), 5, Some(0x8000_0004));
        assert_eq!(writes.len(), 2);
        assert_eq!(writes[0], (2, 20, 0x8000_0004u32.to_le_bytes().to_vec()));
        assert_eq!(writes[1], (2, crate::VIEW_ADDRESSES + 40, 0u64.to_le_bytes().to_vec()));
    }
}
