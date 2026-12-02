//! Buffer views in descriptor slots: the storage/uniform descriptor, its raw twin, its texel form
//! and the t255 stride table (moved out of lib.rs unchanged, 2026-11-27, to keep lib.rs under its
//! allowlisted size).

use crate::*;

/// A buffer view's element: its bytes, its entry in the stride table, and whether it has a texel form.
#[inline]
pub(crate) fn element(format: u32, stride: u32, raw: bool) -> (u64, u32, bool) {
    if raw {
        (4, 1, false)
    } else if stride != 0 && format == 0 {
        (u64::from(stride), stride, false)
    } else {
        let b = fmt::dxgi(format, false).map_or(4, |f| f.1);
        (u64::from(b), b | fmt::view_kind(format), true)
    }
}

impl VulkanBackend {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_buffer_view(&mut self, index: u32, slot_addr: u64, srv: bool, base: u64, rsize: u64, format: u32, first: u64, num: u64, stride: u32, raw: bool) {
        crate::watch::bind(index, slot_addr, srv, base, rsize, first, num, stride, self.rec.cur_pipeline);
        let (esize, entry, typed) = element(format, stride, raw);
        let (off, len) = (first * esize, (num * esize).min(rsize.saturating_sub(first * esize)));
        // VKB_WATCH_SHADER: the decoded view next to its description (`watch_dump`).
        if !self.slot_dbg.is_empty()
            && let Some(d) = self.slot_dbg.get_mut(&index)
        {
            d.push_str(&format!(" => buffer {:#x}+{len:#x} entry {entry:#x}", base + off));
        }
        // One `locate_span` for the view, its raw twin and its texel form (`write_buffer`; where
        // it is not located, address 0, not on 4 bytes or not committed, the twin and the texel
        // form read null with the slot).
        let at = base + off;
        let kind = if srv { 0 } else { 1 };
        if typed && !at.is_multiple_of(self.texel_align()) && at.is_multiple_of(self.view_align(false)) {
            // A texel form off its alignment gets an exact copy, only where the view itself is
            // located: found now, not aside.
            if self.write_buffer(index, slot_addr, kind, at, len, entry, false, true, None, true) {
                self.exact_texel(index, srv, format);
            }
        } else if !self.write_buffer(index, slot_addr, kind, at, len, entry, false, true, typed.then_some((srv, format)), false) && typed && !at.is_multiple_of(self.view_align(false)) {
            self.exact_texel(index, srv, format);
        }
    }

    /// A ray-tracing structure's view: nothing to bind (the walking programs read the structure's
    /// nodes by address, through the views over the title window), but the view's address is the structure's: what a
    /// program gets when it takes the address of the view at this slot (user words 0x101/0x102 and
    /// the stride table's address entries), as for a buffer view (`write_buffer`).
    ///
    /// Mirrors victory-gpu `descriptor/host.rs` `view_address` (fxceless 9a9091d1): a shader or
    /// placed shader view of dimension 11 gives words 4-5, `None` (0) when they are 0; any other
    /// view its buffer range's start. Before, such a view fell to the texture path with resource 0:
    /// a null image view and address 0, so the programs walked title address 0.
    pub(crate) fn write_structure_view(&mut self, index: u32, slot_addr: u64, at: u64, words: &[u32]) {
        self.view_addr.insert(slot_addr, at);
        let st = self.strides.as_ref().map(|b| b.buf).filter(|_| u64::from(index) < SLOT_STRIDES_COUNT);
        if let Some(st) = st {
            // The entries `slot_reset` owed are these.
            if self.stride_owed == Some(index) {
                self.stride_owed = None;
            }
            if at != 0 {
                self.slot_flags.set(index, slotcache::FLAG_BUFFER);
            }
            self.queue_write(st, u64::from(index) * 4, &0u32.to_le_bytes());
            self.queue_write(st, VIEW_ADDRESSES + u64::from(index) * 8, &at.to_le_bytes());
        }
        if at == 0 {
            self.fail("structure view without an address (null)", || format!("slot {index} words {:x?}", &words[..words.len().min(8)]));
        } else {
            self.note("census: structure view, its Location is the view's address", || format!("slot {index} at {at:#x} words {:x?}", &words[..words.len().min(8)]));
        }
        self.write_null_slot(index);
    }

    /// SSBO (binding 4 read-only/5 read-write) or, for a CBV, UBO (6) + raw twin; fills the stride table.
    /// `twin`, `texel`: the raw twin and the texel form too (`descjob::Ctx::buf_view`). Its located part
    /// is a job (`descjob`): made aside while an Execute's slots are, else now (`now`: always now).
    /// False when the slot was nulled (or given an exact copy); true when it wrote a view or the job
    /// was collected.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_buffer(&mut self, index: u32, slot_addr: u64, kind: u32, addr: u64, len: u64, entry: u32, cbv: bool, twin: bool, texel: Option<(bool, u32)>, now: bool) -> bool {
        if let Some(c) = crate::envc!("VKB_COVER").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())
            && !cbv && addr <= c && c < addr + len
        {
            eprintln!("[cover] {} view slot {index} {addr:#x}+{len:#x} covers {c:#x} (pipeline {:#x})", if kind == 0 { "SRV" } else { "UAV" }, self.rec.cur_pipeline);
        }
        self.view_addr.insert(slot_addr, addr);
        // The stride table first: a slot that ends up null below must not keep the previous view's
        // entry (vk18: a null CBV kept 0x80000008, sending its reads down the typed-buffer path).
        // victory-gpu `write_view_address`: a buffer view's title address (where it begins), 0 for a
        // constant view. Written here where the view is nulled or copied below, else by its job.
        let st = self.strides.as_ref().map(|b| b.buf).filter(|_| u64::from(index) < SLOT_STRIDES_COUNT);
        let va = if cbv { 0 } else { addr };
        if st.is_some() {
            // The entries `slot_reset` owed are these.
            if self.stride_owed == Some(index) {
                self.stride_owed = None;
            }
            if va != 0 || entry != 0 {
                self.slot_flags.set(index, slotcache::FLAG_BUFFER);
            }
        }
        let stride_now = |be: &mut Self| {
            if let Some(st) = st {
                be.queue_write(st, u64::from(index) * 4, &entry.to_le_bytes());
                be.queue_write(st, VIEW_ADDRESSES + u64::from(index) * 8, &va.to_le_bytes());
            }
        };
        // A view of address 0 (a null CBV, an unset buffer view) reads as null, as the D3D12 path's
        // "buffer None"; returning without a write left the slot's previous descriptor in place.
        if addr == 0 {
            self.note("buffer view of address 0 (null)", || format!("slot {index} len {len}"));
            self.write_null_slot_with_stride(index, st.map(|_| entry));
            return false;
        }
        // A view that does not start on 4 bytes is no storage buffer the GPU can take (bound in
        // place, its writes landed on the dword below: over the title's objects at 0xd00000000 for
        // the stale words 0xd00000007 ..., the w24/w27 crash). The console reads it from that very
        // byte (a buffer descriptor's base is a byte address): it gets a copy of its bytes, copied
        // before every op that reads it, an unordered one written back where changed
        // (`exact_view`); over no title memory it is null.
        if !addr.is_multiple_of(self.view_align(cbv)) {
            stride_now(self);
            self.write_null_slot(index);
            if u64::from(index) >= SLOT_STRIDES_COUNT {
                self.fail("buffer view not on 4 bytes past the twinned slots (null)", || format!("slot {index} {addr:#x}"));
                return false;
            }
            let kind = if cbv { exact::ExactKind::Constant } else if kind == 0 { exact::ExactKind::Shader } else { exact::ExactKind::Unordered };
            self.slot_flags.set(index, slotcache::FLAG_HOOK);
            self.exact_view(index, exact::Key { addr, len, kind });
            return false;
        }
        let entry = st.map(|_| entry);
        if !now && self.aside.borrow_mut().collect_buf(index, kind, cbv, twin, addr, len, texel, entry) {
            return true;
        }
        let job = descjob::BufJob { index, kind, cbv, twin, addr, len, texel, entry, null_mask: 0 };
        let made = self.run_job(descjob::Job::Buf(job), now);
        if made == descjob::Located::Uncommitted {
            let c = self.tm.as_ref().is_some_and(|t| t.is_committed(addr, 1));
            let (what, pipe) = (if cbv { "CBV" } else if kind == 0 { "SRV" } else { "UAV" }, self.rec.cur_pipeline);
            let tl = umem::timeline::hole("buffer view over no title memory", addr);
            self.note(descjob::uncommitted_kind(addr), || format!("{what} {addr:#x} len {len} tm_committed {c} slot {index} pipeline {pipe:#x} {tl}"));
            if !self.batch {
                eprintln!("[uncommitted-view] {} slot {index} {addr:#x}+{len:#x} (pipeline {:#x})", if kind == 0 { "SRV" } else { "UAV" }, self.rec.cur_pipeline);
            }
        }
        made == descjob::Located::Yes
    }

    /// Offset alignment of a storage buffer view, of a uniform one too for a CBV (binding 6 and its
    /// raw twin). RADV: 4. NVIDIA: 16 and 64.
    pub(crate) fn view_align(&self, cbv: bool) -> u64 {
        let l = &self.d.limits;
        l.min_storage_buffer_offset_alignment.max(if cbv { l.min_uniform_buffer_offset_alignment } else { 4 }).max(4)
    }

    /// Offset alignment of a texel buffer view.
    pub(crate) fn texel_align(&self) -> u64 {
        self.d.limits.min_texel_buffer_offset_alignment.max(4)
    }
}
