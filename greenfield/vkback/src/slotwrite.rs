//! Writing one descriptor slot (`Backend::write_view`): what the slot shows (its image, twin,
//! copy of an unaligned view, stride table entries) and its descriptors, made on the renderer or
//! as jobs (`descjob`). Moved out of lib.rs (AGENTS.md rule 4) unchanged.

use crate::*;

/// Resources destroyed lately, by id: when and in which frame (`destroyed`). A view of an id the
/// backend does not know says whether that id was destroyed before (a stale descriptor) or never
/// seen (its creation not decoded yet), in the rule-32 line (memtimeline 2026-11-29: one hit each
/// of "buffer view of an unknown buffer" and "view of a resource without an image" per gate run).
/// Renderer thread only; cleared when full.
static GONE: std::sync::Mutex<Option<std::collections::HashMap<u64, (std::time::Instant, u64)>>> = std::sync::Mutex::new(None);
const GONE_MAX: usize = 1 << 16;

/// `destroy_object` let go of `id` in frame `frame`.
pub(crate) fn destroyed(id: u64, frame: u64) {
    let mut g = GONE.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(Default::default);
    if m.len() >= GONE_MAX {
        m.clear();
    }
    m.insert(id, (std::time::Instant::now(), frame));
}

/// What is known of an id the backend does not hold, for a rule-32 line.
pub(crate) fn gone_text(id: u64, frame: u64) -> String {
    let g = GONE.lock().unwrap_or_else(|e| e.into_inner());
    match g.as_ref().and_then(|m| m.get(&id)) {
        Some((t, f)) => format!("(destroyed {:.1} ms ago, frame {f}, now {frame})", t.elapsed().as_secs_f64() * 1e3),
        None => format!("(not destroyed lately: creation not seen yet, frame {frame})"),
    }
}

/// How a slot write ended (`write_slot`). Every exit names one, so none leaves live's slot cache
/// holding the words for a view the slot does not show without a reason (AGENTS.md rule 24): the
/// cache skips every later read of the same words, so a slot nulled on a failure and left cached
/// was never written again (audit A2: twelve such exits after the `hold_new` fix 2d4f44a9).
/// `tests::every_exit_of_write_slot_is_named` walks the exits in this file's text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Exit {
    /// The slot shows what its words name (a buffer view: made or nulled by `write_buffer` from
    /// the words' address).
    Written,
    /// Null or untouched, and these words can give nothing else: the reason. The words stay
    /// cached; only other words change the slot.
    Final(&'static str),
    /// Null for a cause that can pass (a resource or image that is not there yet, a creation
    /// that failed): written again from title memory after 1, 2, 4 ... 64 presents (`backoff`,
    /// `take_retry_slots`), uncached then so that the retry really writes. Until it is due the
    /// words stay cached: uncached at once, every read of the slot (each draw's table) would be
    /// a failed write again (tex-r25: 3 million refusals).
    Retry,
    /// Not written; the words leave the cache now, so the next read of the slot writes.
    Uncached,
    /// Null, and another mechanism named here uncaches and writes it again.
    Own(&'static str),
}

/// What an exit asks for (`VulkanBackend::slot_exit`).
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum After {
    /// The words stay cached; a retry owed from an earlier failure is over.
    Keep,
    /// A retry is scheduled (and uncaches when due).
    Retry,
    /// The words leave the cache now.
    Uncache,
    /// Left to the mechanism the exit names.
    Other,
}

impl Exit {
    pub(crate) fn after(self) -> After {
        match self {
            Exit::Written | Exit::Final(_) => After::Keep,
            Exit::Retry => After::Retry,
            Exit::Uncached => After::Uncache,
            Exit::Own(_) => After::Other,
        }
    }
}

impl VulkanBackend {
    pub(crate) fn rebuild_view_heaps(&mut self) {
        self.view_heaps = self.heaps.values().filter(|h| h.kind == 0).map(|h| (h.start, h.start + u64::from(h.count) * 32)).collect();
        self.view_heaps.sort_unstable_by_key(|&(s, e)| std::cmp::Reverse(e - s));
        self.primary_view_heap = self.view_heaps.first().copied().unwrap_or((0, 0));
        let (s, e) = self.primary_view_heap;
        self.view_addr.set_primary(s, e);
    }

    #[inline]
    pub(crate) fn primary_view_heap(&self) -> (u64, u64) {
        self.primary_view_heap
    }

    #[inline]
    pub(crate) fn slot_index(&self, addr: u64) -> Option<u32> {
        let (s, e) = self.primary_view_heap;
        if addr >= s && addr < e {
            return Some(((addr - s) >> 5) as u32);
        }
        self.view_heaps.get(1..)?.iter().find(|&&(s, e)| addr >= s && addr < e).map(|&(s, _)| ((addr - s) >> 5) as u32)
    }

    /// Asks for what every read of slot `index` looks at, ahead of it.
    #[inline]
    pub(crate) fn slot_flag_ahead(&self, index: u32) {
        self.slot_flags.ahead(index);
    }

    /// A slot read whose words are unchanged (live's cache hit): only precise sync's read set.
    #[inline]
    pub fn slot_read_at(&mut self, addr: u64) {
        self.arena.held_read(addr);
        crate::tlcap::slot_read(addr);
        if self.precise && !self.direct {
            self.cur_reads.insert(addr);
        }
        if self.twins.is_empty() && self.exact.is_empty() && self.texback.slots_empty() {
            return;
        }
        let Some(index) = self.slot_index(addr) else { return };
        // Most slots read show neither a twin nor an unaligned copy: one nibble, not three lookups.
        if u64::from(index) < SLOT_STRIDES_COUNT && !self.slot_flags.has(index, slotcache::FLAG_HOOK) {
            return;
        }
        self.slot_read_hook(index);
    }

    /// [`VulkanBackend::slot_read_at`] with a precomputed primary-heap `index`.
    #[inline]
    pub fn slot_read_at_index(&mut self, addr: u64, index: u32) {
        self.arena.held_read(addr);
        if self.precise && !self.direct {
            self.cur_reads.insert(addr);
        }
        if self.twins.is_empty() && self.exact.is_empty() && self.texback.slots_empty() {
            return;
        }
        if u64::from(index) < SLOT_STRIDES_COUNT && !self.slot_flags.has(index, slotcache::FLAG_HOOK) {
            return;
        }
        self.slot_read_hook(index);
    }

    #[cold]
    fn slot_read_hook(&mut self, index: u32) {
        if !self.twins.is_empty() {
            self.twin_read(index);
        }
        if !self.exact.is_empty() {
            self.exact.read(index);
        }
        self.texback_read(index);
    }

    /// `Backend::write_view`: slot `v.addr` shows the view its words resolved to.
    pub(crate) fn write_slot(&mut self, v: &SlotView) {
        self.write_slot_uncounted(v.addr, v.words, &v.resolved.as_ref());
        // Counted, not timed (two clock reads per write were a measurable cost; the time is in
        // live's slot_reads).
        self.pf_count("be: write_view (descriptor writes; count only)");
    }

    pub(crate) fn write_slot_uncounted(&mut self, addr: u64, words: [u32; 3], resolved: &ResolvedRef<'_>) {
        self.write_slot_uncounted_at(addr, None, words, resolved);
    }

    pub(crate) fn write_slot_uncounted_at(&mut self, addr: u64, known_index: Option<u32>, words: [u32; 3], resolved: &ResolvedRef<'_>) {
        if crate::tlcap::on() {
            crate::tlcap::write_start(addr, resolved);
        }
        if self.precise && !self.direct && self.epoch_reads.contains(&addr) {
            self.conflict = true;
        }
        let mut body = || -> Exit {
        let &ResolvedRef::View(view) = resolved else {
            self.note("slot is not a view", || format!("{addr:#x} {words:x?}"));
            // As D3D12: a slot that names no view (any more) reads as null, not as the view it
            // held before.
            if matches!(resolved, ResolvedRef::NotAView(_) | ResolvedRef::Stale)
                && let Some(index) = known_index.or_else(|| self.slot_index(addr))
            {
                // What a view write resets first (below), so the slot is null in every part:
                // as victory-gpu's `HostHeap::make_at` with no view kept (`null_for`, then
                // `twin_made(index, false)`, `keep(index, None)`). Until 2026-11-27 this path
                // left the slot's twin and stride entries, so a nulled slot that had shown a
                // depth texture's twin still marked the twin written at every read.
                self.slot_reset(index);
                self.write_null_slot(index);
            }
            return Exit::Final("the words resolve to no view; live caches words that are no view (the tag) and tries table misses again (live/slots.rs)");
        };
        // The console's sampler description, as victory-gpu's sampler::console turns it into the
        // D3D12 form (filter, address x3, bias, anisotropy, comparison, border x4, min/max LOD).
        let console_sampler = if let ViewRef::ConsoleSampler(c) = view { Some(console_sampler(c)) } else { None };
        let view = match &console_sampler {
            Some(w) => ViewRef::Sampler(w),
            None => view,
        };
        if let ViewRef::Sampler(w) = view {
            let Some(h) = self.heaps.values().find(|h| h.kind == 1 && addr >= h.start && addr < h.start + u64::from(h.count) * 16) else {
                self.fail("sampler slot outside the sampler heap", || format!("{addr:#x}"));
                return Exit::Uncached;
            };
            let idx = ((addr - h.start) / 16) as u32;
            if idx >= 2048 {
                self.fail("sampler slot past the 2048 of the backend's sampler heap (not written)", || format!("{addr:#x} slot {idx}"));
                return Exit::Uncached;
            }
            let q = viewdesc::sampler(w);
            let made = match self.sampler_cache.get(w) {
                Some(&s) => Ok(s),
                None => {
                    let t1 = crate::tick::Tick::now();
                    let made = self.make_sampler(Some(&q), false);
                    self.pf("be:  of which vkCreateSampler (write_view)", t1);
                    if let Ok(s) = made {
                        self.sampler_cache.insert(*w, s);
                    }
                    made
                }
            };
            match made {
                Ok(s) => {
                    let blob = self.sampler_blob(s);
                    let buf = self.dbuf1.buf;
                    let off = u64::from(idx) * self.sampler_size;
                    self.queue_write(buf, off, &blob);
                    return Exit::Written;
                }
                Err(e) => {
                    self.note("sampler creation failed", || e);
                    return Exit::Retry;
                }
            }
        }
        let Some(index) = known_index.or_else(|| self.slot_index(addr)) else {
            self.fail("view slot outside the CBV/SRV/UAV heap", || format!("{addr:#x}"));
            // Not written: the live side must not take these words for written (`slot_cache`).
            return Exit::Uncached;
        };
        // What the slot showed before this write (`supersede_placed`, the idle sweep, twins). A view
        // that cannot be made below reads as null, not as the slot's previous view, as victory-gpu's
        // `HostHeap::make_at` (descriptor/host.rs: `if kept.is_none() { null_for(view, ..) }`).
        self.slot_reset(index);
        self.slot_writes.0 += 1;
        // Replay statistics only: a set of every slot ever written was a cache miss per write live.
        if !self.live && !self.written.insert(index) {
            self.slot_writes.1 += 1;
        }
        if self.watch.is_some() || crate::envc!("VKB_WATCH_SHADER").is_ok() {
            self.slot_dbg.insert(index, format!("{:?}", view.to_owned()).chars().take(400).collect());
        }
        if index >= self.cfg.heap_slots {
            self.fail("slot beyond the descriptor array", || format!("{index}"));
            return Exit::Final("the slot's index is past the backend's descriptor array (cfg.heap_slots), whatever its words");
        }
        match view {
            ViewRef::Constant { address, size } => {
                let _ = self.write_buffer(index, addr, 0, address, u64::from(size), 0, true, false, None, false);
                return Exit::Written;
            }
            ViewRef::Shader { resource, desc: Some(d) } if d[1] == 1 => {
                let (first, num, stride, raw) = viewdesc::buffer(true, d);
                let Some(&(base, rsize)) = self.buffers.get(&resource) else {
                    self.write_null_slot(index);
                    if resource == 0 {
                        return Exit::Final("the words name no buffer (resource 0)");
                    }
                    // Its creation may not have been seen yet.
                    let (r, f) = (resource, self.frame_no);
                    self.fail("buffer view of an unknown buffer", || format!("{r:#x} {}", gone_text(r, f)));
                    return Exit::Retry;
                };
                self.write_buffer_view(index, addr, true, base, rsize, d[0], first, num, stride, raw);
                return Exit::Written;
            }
            ViewRef::Unordered { resource, desc: Some(d), .. } if d[1] == 1 => {
                let (first, num, stride, raw) = viewdesc::buffer(false, d);
                let Some(&(base, rsize)) = self.buffers.get(&resource) else {
                    self.write_null_slot(index);
                    if resource == 0 {
                        return Exit::Final("the words name no buffer (resource 0)");
                    }
                    // Its creation may not have been seen yet.
                    let (r, f) = (resource, self.frame_no);
                    self.fail("buffer view of an unknown buffer", || format!("{r:#x} {}", gone_text(r, f)));
                    return Exit::Retry;
                };
                self.write_buffer_view(index, addr, false, base, rsize, d[0], first, num, stride, raw);
                return Exit::Written;
            }
            // A ray-tracing structure's view has no resource and names its structure by address.
            ViewRef::Shader { desc: Some(d), .. } if d[1] == viewdesc::SRV_STRUCTURE => {
                self.write_structure_view(index, addr, viewdesc::structure(d), d);
                return Exit::Written;
            }
            ViewRef::Placed { unordered: false, desc: d, .. } if d[1] == viewdesc::SRV_STRUCTURE => {
                self.write_structure_view(index, addr, viewdesc::structure(d), d);
                return Exit::Written;
            }
            ViewRef::Placed { unordered, address, resource, desc: d, .. } if resource[0] == 1 => {
                let rsize = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                // Words 0-9 are a plain D3D12 SRV/UAV description (`address` was words 10/11), decoded
                // through the same layout as a resource's buffer view, FirstElement included: as
                // victory-gpu `buffer_range` / `unordered_range` (descriptor/host.rs: `srv_desc` /
                // `uav_desc` start at base + FirstElement * element).
                let (first, num, stride, raw) = viewdesc::buffer(!unordered, d);
                // Format 39 (R32_TYPELESS) reads raw as before, flag or not (the stride table says untyped).
                let raw = raw || d[0] == 39;
                if first != 0 {
                    self.note("placed buffer view with a first element", || format!("slot {index} first {first} num {num} stride {stride} fmt {}", d[0]));
                }
                self.write_buffer_view(index, addr, !unordered, address, rsize, d[0], first, num, stride, raw);
                return Exit::Written;
            }
            _ => {}
        }
        let (srv, resource, desc) = match view {
            ViewRef::Shader { resource, desc } => (true, resource, desc),
            ViewRef::Unordered { resource, desc, .. } => (false, resource, desc),
            ViewRef::Placed { unordered, address, resource: r, desc: d, .. } => {
                self.life.heap = addr - u64::from(index) * 32;
                // Without the filler of the layout (words 1 and 13: what the title's stack held),
                // as victory-gpu's `without_filler`: two views of one texture that differ only
                // there are one texture.
                let mut key_words = *r;
                key_words[1] = 0;
                key_words[13] = 0;
                let r = &key_words;
                // (A counter, not the map's length: superseded keys leave the map.)
                let next = 0x8000_0000_0000_0000u64 | self.placed_next;
                let id = *self.placed_ids.entry((address, *r)).or_insert(next);
                if id == next {
                    self.placed_next += 1;
                }
                // A view placed over a texture the GPU writes (an R9G9B9E5 view of an R32_UINT
                // texture compute writes: the sky, the light probes) shows that texture, through
                // a view of the other format, as victory-gpu's `alias_of` does; a texture filled
                // from title memory, which nothing writes, read black.
                let alias = if self.targets.at(address).is_some() {
                    let rd = ResourceDesc::from_words(r);
                    self.alias_at(address, &rd)
                } else {
                    None
                };
                if address == 0 {
                    // Diagnostic: views at address 0, and those a target registered at 0 answers
                    // (`targets` holds one id per address: a shared key, not an identity).
                    self.at_zero.0 += 1;
                    if alias.is_some() {
                        self.at_zero.1 += 1;
                    }
                }
                let id = alias.unwrap_or(id);
                if alias.is_none() {
                    // The level the view starts at, as victory-gpu's `resource::first_mip`
                    // (resource.rs): shader views of 2D textures (dimension 4) only.
                    let first = if !unordered && d[1] == 4 { d[4].min(15) } else { 0 };
                    let filled = ResourceDesc::flags_of_words(r) & 7 == 0;
                    self.hold_lower(id, first, filled, addr - u64::from(index) * 32, index);
                }
                if alias.is_none() && !self.images.contains_key(&id) {
                    let rd = ResourceDesc::from_words(r);
                    // A copy let go because its source went (srclife.rs), whose memory is not back: null, tried again.
                    if self.lazy_source_gone(id) {
                        self.write_null_slot(index);
                        return Exit::Retry;
                    }
                    // Past the card's line: GTT memory (`texture_place`); past GTT's line too, the slot reads nothing
                    // until room comes back (the D3D12 path's texture queue refuses the same way).
                    let refused = rd.flags & 7 == 0 && address != 0 && self.index_slots && self.texture_place() == crate::srclife::Place::None;
                    if refused {
                        self.let_go.1 += 1;
                        self.lazy.insert(id, (rd, frame::texture::TexKey::Placed { address, desc: *r }));
                        self.note("texture refused (VRAM budget)", || format!("placed {address:#x} {}x{}", rd.width, rd.height));
                        self.write_null_slot(index);
                        self.refused_slots.insert(addr);
                        return Exit::Own("refused_slots: uncached and written again when there is room (room_for_textures)");
                    }
                    self.lazy.remove(&id);
                    let t1 = crate::tick::Tick::now();
                    let made = self.make_image(&rd, id, Some(frame::texture::TexKey::Placed { address, desc: *r }));
                    self.pf("be:  of which placed image creation (write_view)", t1);
                    match made {
                        Ok(i) => {
                            self.image_made(id, i);
                            let ta = crate::tick::Tick::now();
                            self.supersede_placed(id, address, *r, addr - u64::from(index) * 32);
                            self.pf("be:   placed: supersede_placed", ta);
                            if rd.flags & 7 != 0 {
                                if address == 0 {
                                    self.at_zero.2 += 1;
                                }
                                self.targets.insert(address, id);
                            }
                        }
                        Err(e) => {
                            self.note("placed image creation failed", || e);
                            self.write_null_slot(index);
                            return Exit::Retry;
                        }
                    }
                }
                (!unordered, id, Some(d))
            }
            other => {
                self.fail("view kind not supported yet", || format!("{other:?}").chars().take(100).collect());
                self.write_null_slot(index);
                return Exit::Final("the view's kind is its words'");
            }
        };
        let Some(desc) = desc else {
            self.fail("view without description", || format!("{addr:#x}"));
            self.write_null_slot(index);
            return Exit::Final("the words name a view record without a description");
        };
        let binding = if srv { 0 } else { 1 };
        if resource != 0 && !self.images.contains_key(&resource) && self.lazy.contains_key(&resource) {
            match self.ensure_image_or(resource, !self.index_slots) {
                residency::Ensured::Made => {}
                residency::Ensured::NoRoom => {
                    self.write_null_slot(index);
                    self.refused_slots.insert(addr);
                    return Exit::Own("refused_slots: uncached and written again when there is room (room_for_textures)");
                }
                // Not for want of room: `refused_slots` waits for room to come back, which it
                // may never have lacked (noted in `ensure_image_or`).
                residency::Ensured::Failed => {
                    self.write_null_slot(index);
                    return Exit::Retry;
                }
            }
        }
        // D3D12's shader view of resource 0 is a null descriptor, as vkd3d-proton makes it
        // (docs/learnings/parity.md). A robustness2 null descriptor reads zero for every
        // dimension and format; a 1x1 image with no fill reads whatever its memory held.
        if resource == 0 {
            self.write_null_slot(index);
            return Exit::Final("the words name no image (resource 0)");
        }
        let r = {
            let Some(img) = self.images.get(&resource) else {
                let (f, lazy) = (self.frame_no, self.lazy.contains_key(&resource));
                self.fail("view of a resource without an image", || format!("{resource:#x} {} lazy {lazy}", gone_text(resource, f)));
                self.write_null_slot(index);
                return Exit::Retry;
            };
            let (ty, mut mip, mut mips, layer, layers) = match view_range(srv, desc, img) {
                Ok(r) => r,
                Err(NoRange::Dimension) => {
                    let dim = desc[1];
                    self.fail("view dimension not supported", || format!("{dim}"));
                    self.write_null_slot(index);
                    return Exit::Final("the view's dimension is its words'");
                }
                // The image begins above the view's first level (`Img::base`: made from the levels
                // the title held; `hold_lower` lowered `held_from` but could not fill or replace
                // it yet). Until 2026-11-28 counted as "view dimension not supported".
                Err(NoRange::BelowBase) => {
                    let (base, first) = (img.base, viewdesc::range(srv, desc, img.mips + img.base, img.layers).map_or(0, |r| r.1));
                    self.note("view starts below its image's first level (null until the image has that level)", || format!("{resource:#x} view from {first}, image from {base}"));
                    self.write_null_slot(index);
                    return Exit::Retry;
                }
            };
            let vfmt = if desc[0] == 0 || img.depth { img.fmt } else { fmt::dxgi(desc[0], false).map_or(img.fmt, |f| f.0) };
            // ResourceMinLODClamp, as vkd3d-proton's vkd3d_setup_texture_view (resource.c:5806-5830): the clamp
            // is absolute; past the view's last level the view is null; above its first level it becomes the
            // view's minLod (VK_EXT_image_view_min_lod), else the first level rounds down to it. A streaming
            // title clamps sampling above the levels it has not loaded yet: their memory holds other bytes.
            let mut min_lod = 0;
            let clamp = if srv { (viewdesc::srv_min_lod(desc) - img.base as f32).max(0.0) } else { 0.0 };
            if clamp > 0.0 {
                let fixed = |v: f32| (v * 256.0) as i64;
                if fixed(clamp) > fixed((mip + mips).saturating_sub(1) as f32) {
                    self.note("texture view clamped past its last level (null, as vkd3d-proton)", || format!("{resource:#x} clamp {clamp} levels {mip}+{mips}"));
                    self.write_null_slot(index);
                    return Exit::Final("the clamp is the words' and past the view's last level (an image replaced by one with more levels has its slots written again, hold_lower)");
                }
                if clamp > mip as f32 {
                    self.min_lod_views += 1;
                    if self.d.min_lod {
                        min_lod = (fixed(clamp) as f32 / 256.0).to_bits();
                    } else {
                        let first = clamp as u32;
                        mips -= first - mip;
                        mip = first;
                    }
                }
            }
            let key = ViewKey { image: img.image, ty, fmt: vfmt, mip, mips, layer, layers, min_lod, comps: viewdesc::components(srv, desc, img.depth) };
            if !self.slot_dbg.is_empty()
                && let Some(d) = self.slot_dbg.get_mut(&index)
            {
                d.push_str(&format!(" => {ty:?} {vfmt:?} mips {mip}+{mips} layers {layer}+{layers} of {}x{} ({} mips)", img.desc.width, img.desc.height, img.mips));
            }
            let depth = img.depth;
            if depth && !srv {
                // Unordered access to a depth texture: a view of the colour twin of the plane it
                // names (`depth_twin`, victory-gpu `twin_uav`).
                let plane = if viewdesc::uav_stencil(desc) { PLANE_STENCIL } else { PLANE_DEPTH };
                match self.twin_view(resource, plane, key) {
                    Some(r) => {
                        self.twin_slots.insert(index, (resource, plane));
                        self.slot_flags.set(index, slotcache::FLAG_HOOK);
                        r
                    }
                    None => {
                        self.fail("unordered view of a depth texture without a twin", || format!("{resource:#x} {vfmt:?} plane {plane}"));
                        self.write_null_slot(index);
                        return Exit::Retry;
                    }
                }
            } else {
                let key = if srv { Some(key) } else { self.uav_key(key, img.fmt, &{ img.desc }) };
                let Some(key) = key else {
                    self.write_null_slot(index);
                    return Exit::Final("the device cannot store to the view's format, or the image was made without storage usage (noted in uav_key)");
                };
                self.view_for(key, depth)
            }
        };
        match r {
            Ok(view) => {
                let im = if !srv && !self.twin_slots.is_empty() {
                    match self.twin_slots.get(&index) {
                        Some(&k) if k.0 == resource => self.twins.get(&k).map(|t| t.image),
                        _ => self.images.get(&resource).map(|i| i.image),
                    }
                } else {
                    self.images.get(&resource).map(|i| i.image)
                };
                // Before `hold_new`: a slot held null now shows the image later without a write.
                self.texback_slot(index, (!srv).then_some(resource));
                // An image made while earlier batches may still run shows only once they ran
                // (devlost-3, `hold_new`; victory-gpu show_new_later): null until then.
                if self.hold_new(addr, index, im) {
                    self.pf_count("be:   hold_new held a new image's slot (count only)");
                    return Exit::Own("hold_new: uncached there, written again once the GPU passed the batches sent before the image (arena.later)");
                }
                let blob = self.img_blob(binding, view);
                self.queue_desc(binding, index, &blob);
                self.show_image(index, im);
                self.slot_flags.set(index, slotcache::FLAG_IMAGE);
                if self.placed_keys.contains_key(&resource) || self.evictable(resource) {
                    self.slot_set(index, Some(resource));
                }
                Exit::Written
            }
            Err(e) => {
                self.note("view creation failed", || e);
                self.write_null_slot(index);
                Exit::Retry
            }
        }
    };
        let exit = body();
        self.slot_exit(addr, known_index, exit);
        self.stride_zeros_owed();
    }

    pub(crate) fn slot_retry_fail(&mut self, addr: u64) -> u32 {
        self.slot_retry_fail_at(addr, None)
    }

    fn slot_retry_fail_at(&mut self, addr: u64, known_index: Option<u32>) -> u32 {
        self.slot_retry.clock(self.frame_no);
        if let Some(i) = known_index.or_else(|| self.slot_index(addr)) {
            self.slot_flags.set(i, slotcache::FLAG_RETRY);
        }
        self.slot_retry.failed(addr)
    }

    pub(crate) fn slot_retry_done(&mut self, addr: u64) -> Option<u32> {
        self.slot_retry_done_at(addr, None)
    }

    fn slot_retry_done_at(&mut self, addr: u64, known_index: Option<u32>) -> Option<u32> {
        if self.slot_retry.is_empty() {
            return None;
        }
        if let Some(i) = known_index.or_else(|| self.slot_index(addr))
            && u64::from(i) < SLOT_STRIDES_COUNT
            && !self.slot_flags.clear(i, slotcache::FLAG_RETRY)
        {
            return None;
        }
        self.slot_retry.done(addr)
    }

    /// What a slot write's exit asks for (`Exit::after`): the retry of a failure that can pass, the
    /// words out of live's cache, or nothing.
    fn slot_exit(&mut self, addr: u64, known_index: Option<u32>, exit: Exit) {
        match exit.after() {
            After::Retry => {
                if crate::tlcap::on() {
                    crate::tlcap::nulled(addr, None, self.frame_no);
                }
                let tries = self.slot_retry_fail_at(addr, known_index);
                self.note("slot left null for a cause that can pass (written again later)", || format!("{addr:#x} (try {tries})"));
                return;
            }
            After::Uncache => self.uncache.push(addr),
            After::Keep | After::Other => {}
        }
        // VKB_TLCAP: `hold_new` (nulled there) and `refused_slots` leave the slot null until a later write; the rest show their words.
        if crate::tlcap::on() {
            match exit {
                Exit::Own(w) if w.starts_with("hold_new") => {}
                Exit::Own(w) if w.starts_with("refused_slots") => crate::tlcap::nulled(addr, Some(w), self.frame_no),
                _ => crate::tlcap::cleared(addr),
            }
        }
        // Whatever retry the slot owed is over: it is written, or its words changed.
        if let Some(tries) = self.slot_retry_done_at(addr, known_index)
            && exit == Exit::Written
        {
            self.note("slot written at a retry (what it lacked is there now)", || format!("{addr:#x} after {tries} tries"));
        }
    }

    /// A slot due to be written again (`take_retry_slots`) is not written after all: its words
    /// are no longer readable title memory, or Live leaves it null (`Live::stale_words`). Its
    /// retry is over; the title's next write of the slot is an ordinary one.
    pub fn retry_dropped(&mut self, addr: u64, why: &str) {
        self.slot_retry_done(addr);
        self.note(why, || format!("{addr:#x}"));
    }

    /// Before a slot is written (`write_view`): what it showed goes (its image, twin, copy of an
    /// unaligned view, stride table entries).
    pub(crate) fn slot_reset(&mut self, index: u32) {
        let oob = u64::from(index) >= SLOT_STRIDES_COUNT;
        let prev = self.slot_flags.take_bits(index, slotcache::FLAG_HOOK | slotcache::FLAG_IMAGE | slotcache::FLAG_BUFFER);
        if (prev & slotcache::FLAG_HOOK) != 0 || oob {
            self.twin_slots.remove(&index);
            self.texback_slot(index, None);
            self.exact.detach(index, self.serial + 1);
        }
        if (prev & slotcache::FLAG_IMAGE) != 0 || oob {
            self.slot_set(index, None);
            self.show_image(index, None);
        }
        // As victory-gpu's slot write: stride 0 and address 0 unless the new view is a buffer's
        // (`write_buffer` writes those); only for slots that held a buffer view, the rest are 0.
        // Owed until the write ends (`write_slot`): a buffer view written over a buffer view
        // writes its own entries, and the zeros before them were two jobs per slot for nothing.
        self.stride_zeros_owed();
        if (prev & slotcache::FLAG_BUFFER) != 0 {
            self.stride_owed = Some(index);
        }
    }

    /// The zero stride entries `slot_reset` owes, unless `write_buffer` wrote the slot's own.
    pub(crate) fn stride_zeros_owed(&mut self) {
        let Some(index) = self.stride_owed.take() else { return };
        if let Some(st) = self.strides.as_ref().map(|b| b.buf) {
            self.queue_write(st, u64::from(index) * 4, &0u32.to_le_bytes());
            self.queue_write(st, VIEW_ADDRESSES + u64::from(index) * 8, &0u64.to_le_bytes());
        }
    }

    /// Slot `index` shows `new` now (None: no evictable image).
    pub(crate) fn slot_set(&mut self, index: u32, new: Option<u64>) {
        let old = self.slot_img.get_mut(index as usize).map_or(0, std::mem::take);
        if old != 0
            && let Some(n) = self.naming.get_mut(&old)
        {
            *n = n.saturating_sub(1);
            if *n == 0 {
                self.naming.remove(&old);
                self.unnamed_now(old);
            }
        }
        if let Some(id) = new {
            self.slot_flags.set(index, slotcache::FLAG_IMAGE);
            if self.slot_img.len() <= index as usize {
                self.slot_img.resize(index as usize + 1, 0);
            }
            self.slot_img[index as usize] = id;
            if !self.twins.is_empty() && self.has_twin(id) {
                self.slot_flags.set(index, slotcache::FLAG_HOOK);
            }
            let n = self.naming.entry(id).or_insert(0);
            *n += 1;
            let naming = *n as usize;
            let slots = self.img_slots.entry(id).or_default();
            slots.push(index);
            // A list of every slot that ever showed `id` (its readers filter by `slot_img`): the
            // title writes the same views into a ring of slots, so it grew by a push per write
            // without end. Kept to the slots that show it now when it is twice that long.
            if slots.len() > 2 * naming + 16 {
                let img = &self.slot_img;
                slots.retain(|&s| img.get(s as usize) == Some(&id));
                slots.sort_unstable();
                slots.dedup();
            }
            self.unnamed.remove(id);
        }
    }

    /// Null descriptors at a shader-visible slot, across the bindings written non-null (and its
    /// raw twin).
    pub(crate) fn write_null_slot(&mut self, index: u32) {
        self.write_null_slot_with_stride(index, None);
    }

    /// Like [`VulkanBackend::write_null_slot`], fusing either an explicit `stride_entry` update or
    /// any `stride_owed` zeroing into the same descriptor job.
    pub(crate) fn write_null_slot_with_stride(&mut self, index: u32, mut stride_entry: Option<u32>) {
        let oob = u64::from(index) >= SLOT_STRIDES_COUNT;
        if self.slot_flags.has(index, slotcache::FLAG_IMAGE) || oob {
            self.show_image(index, None);
        }
        // Its copy of an unaligned view, if any, is no longer shown here.
        if self.slot_flags.has(index, slotcache::FLAG_HOOK) || oob {
            self.exact.detach(index, self.serial + 1);
        }
        if stride_entry.is_none() && self.stride_owed == Some(index) {
            self.stride_owed = None;
            if !oob && self.strides.is_some() {
                stride_entry = Some(0);
            }
        } else if oob || self.strides.is_none() {
            stride_entry = None;
        }
        self.aside_null_slot(index, stride_entry);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rule 24 for each kind of exit: the words stay in live's cache only where the slot shows
    /// what they name or can show nothing else.
    #[test]
    fn an_exit_that_did_not_write_uncaches_or_says_why_it_is_final() {
        assert_eq!(Exit::Written.after(), After::Keep);
        assert_eq!(Exit::Final("the words name no buffer").after(), After::Keep);
        assert_eq!(Exit::Retry.after(), After::Retry);
        assert_eq!(Exit::Uncached.after(), After::Uncache);
        assert_eq!(Exit::Own("refused_slots").after(), After::Other);
    }

    /// The body of `write_slot`'s closure, from this file's own text.
    fn write_slot_body() -> &'static str {
        let text = include_str!("slotwrite.rs");
        let from = text.find("let mut body = || -> Exit {").expect("write_slot's body");
        let to = from + text[from..].find("let exit = body();").expect("the body's end");
        &text[from..to]
    }

    /// Walks the exits of `write_slot` (audit proposal P1): every `return` names an [`Exit`], every
    /// slot nulled is followed by its exit within a few lines, a final exit gives a reason, an exit
    /// left to another mechanism names it, and nothing uncaches behind the exits' back.
    #[test]
    fn every_exit_of_write_slot_is_named() {
        let body = write_slot_body();
        let lines: Vec<&str> = body.lines().collect();
        let mut returns = 0;
        for (i, l) in lines.iter().enumerate() {
            let code = l.split("//").next().unwrap_or("");
            if code.contains("return") {
                returns += 1;
                assert!(code.contains("return Exit::"), "write_slot line {}: a return without an Exit: {l}", i + 1);
            }
            if code.contains("self.write_null_slot(index)") {
                let exit_follows = lines[i + 1..(i + 8).min(lines.len())].iter().any(|n| n.contains("Exit::"));
                assert!(exit_follows, "write_slot line {}: a slot nulled without an exit named after it", i + 1);
            }
            assert!(!code.contains("self.uncache.push"), "write_slot line {}: uncache through Exit::Uncached, not by hand", i + 1);
            for kind in ["Exit::Final(\"", "Exit::Own(\""] {
                if let Some(at) = code.find(kind) {
                    let reason = code[at + kind.len()..].split('"').next().unwrap_or("");
                    assert!(reason.len() >= 20, "write_slot line {}: {kind} needs its reason: {l}", i + 1);
                }
            }
        }
        // Exits checked for every return in `write_slot`'s body: all buffer/view/image/placed exits
        // (using `ResourceDesc::from_words`, so no parse failure branch exists).
        assert_eq!(returns, 32, "write_slot's returns changed: name the new exit and update this count");
        assert_eq!(body.matches("Exit::Retry").count(), 10, "the exits tried again");
    }
}
