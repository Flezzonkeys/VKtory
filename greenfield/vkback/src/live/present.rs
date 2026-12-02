//! The present step of [`Live`] (moved out of live.rs to keep it under the rule-4 line limit, 2026-11-29).
use super::*;

impl Live {
    pub(super) fn present(&mut self, resources: &[u64]) {
        // The frame's slot reads are done: count the held ones it touched (`heldread`).
        self.be.held_read_present();
        // Debug trigger files are polled by `triggers.rs`, off this thread; take their bits once. A bit can come
        // from a stat made before this thread removed the file (the work can outlast the 20 ms poll), so each
        // use checks its file again; a probe frame in progress ends at the next present whatever the bits say.
        let tr = self.triggers.take();
        let arm = self.frec.at_present(self.stats.presents, self.busy_us, self.be.prof_snap());
        self.store_poll();
        self.be.tlcap_present(self.stats.presents);
        let mark_rdc = self.mark();
        let now = std::time::Instant::now();
        if matches!(self.stats.presents, 1..=3) {
            let gap = now.duration_since(self.frame_started).as_secs_f64() * 1e3;
            (self.log)(&format!("vkback live: present {} after {gap:.0} ms; profile: {}", self.stats.presents, self.be.prof_report()));
            self.frec.prof_cleared();
        }
        self.frame_ms.push(now.duration_since(self.frame_started).as_secs_f64() * 1e3);
        self.frame_started = now;
        if self.frame_ms.len() >= 60 || (now.duration_since(self.last_log).as_secs() >= 5 && !self.frame_ms.is_empty()) {
            self.last_log = now;
            let mut v = std::mem::take(&mut self.frame_ms);
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = v[v.len() / 2];
            let s = &self.stats;
            let line = format!(
                "vkback live: {:.1} fps, {:.1} ms/frame median ({:.1} ms/frame recording and submitting lists) | lists run {} dropped {} | presents {} shown {} | lag {} MB | pipelines built {} | textures {} empty {} refreshed {} ({} MB) | targets unresolved {} | issues {} | slots retried after a refusal {} | {} | {}",
                1000.0 / med.max(0.001),
                med,
                self.gpu_ms / v.len() as f64,
                s.lists_run,
                s.dropped_lists,
                s.presents,
                s.shown,
                self.lag >> 20,
                self.be.pipelines_built(),
                s.textures_uploaded,
                s.textures_empty,
                self.be.refreshed.0,
                self.be.refreshed.1 >> 20,
                s.targets_unresolved,
                self.be.issues.len(),
                s.slots_retried, crate::heldread::report(), self.be.remade.report()
            );
            (self.log)(&line);
            (self.log)(&format!("  profile since the last line: {}", self.be.prof_report()));
            self.frec.prof_cleared();
            for line in crate::lat::thread_lines() {
                (self.log)(&line);
            }
            (self.log)(&format!("  events since the last line: slot-read {} list-call {} view-table {} other-call {}; replayed slot reads {} (slot cache hits {}, misses not a view {} of them {} index slots) list calls {}", self.ev_counts[0], self.ev_counts[1], self.ev_counts[2], self.ev_counts[3], self.ev_counts[4], self.ev_counts[6], self.ev_counts[7], self.ev_counts[8], self.ev_counts[5]));
            self.ev_counts = [0; 9];
            use std::sync::atomic::Ordering::Relaxed;
            let checked = super::DESC_REWRITES[0].swap(0, Relaxed);
            let rewritten = super::DESC_REWRITES[1].swap(0, Relaxed);
            if checked != 0 {
                (self.log)(&format!("  descriptor words at execute (VKB_DESC_REWRITE_CHECK): checked {}, rewritten since the PE recorded them {}", checked, rewritten));
            }
            if let Some(t) = self.be.tm.as_ref() {
                let u = t.m.stats();
                (self.log)(&format!("  umem so far: {} mappings entered, {} runs of earlier mappings rewritten (span_of upkeep), {} sparse bind flushes ({} binds queued, {} sent after merging); lookups answered 'not mapped' for a mapping caught in a change {}; unviews left bound (UMEM_LAZY_UNBIND) {}, replaced by a bind {}, unbound later {}; stray-write detector checks {} (failed {}), changed while shown elsewhere {}, changed while shown nowhere {}; bind log lines dropped {}", u.maps_entered, u.run_updates, u.bind_flushes, u.binds_queued, u.binds_sent, u.lookup_busy, u.unbinds_left, u.unbinds_saved, u.unbinds_late, u.stale_checks, u.stale_checks_failed, u.stale_changed_viewed, u.stale_strays, umem::bindlog_dropped()));
            }
            (self.log)(&format!("  {}", crate::maporder::report()));
            if self.dedupe_check[0] > 0 {
                (self.log)(&format!("  dedupe check so far: {} reads left out by the PE side, {} would have changed the slot, {} would have touched a depth twin", self.dedupe_check[0], self.dedupe_check[1], self.dedupe_check[2]));
            }
            {
                let ss = &self.be.sync_stats;
                (self.log)(&format!("  sync so far: {} ops, {} epochs ({} by descriptor conflicts, {} prologues skipped), {} barriers ({} title, {} attachment), {} indirect clamps in {} prologues ({} checked in line), {} submits; {}", ss.ops, ss.epochs, ss.conflict_epochs, ss.skipped_prologues, ss.barriers, ss.title_barriers, ss.attachment_barriers, ss.clamps, ss.clamp_prologues, ss.clamp_verifies, self.be.submits, self.be.vk.report()));
            }
            (self.log)(&format!(
                "  view table: entries {} shapes {}; events applied {} unparsed {}; textures filled by the GPU {}; submissions held behind waits {}, waits passed unmet at a present {}, wait values unreadable {}, small reads from umem's backing (GPU-only views) {}",
                self.table.entries.len(),
                self.table.shapes.len(),
                self.table_events[0],
                self.table_events[1],
                self.be.gpu_filled,
                self.wait_stats.0,
                self.wait_stats.1,
                self.value_unreadable.get(),
                crate::selfread::backing_reads()
            ));
            {
                let [lin, sw, xor, other, xor_mem] = self.be.tex_tiling;
                let w = &self.be.texw;
                let (shared_n, shared_mb) = self.be.shared_same_desc();
                (self.log)(&format!("  textures watched {} (writes reported {}, textures marked {}, through another view {}); tiling: linear {lin} (in place {}) swizzled {sw} xor {xor} (from title memory {xor_mem}) other {other}; CPU detile errors {}; GPU fills with byte runs {} ({} runs); pipelines queued {} draws dropped being made {}; placed textures superseded {} filled again from lower levels {}; placed views at 0 {} (target answered {}, targets at 0 {}); images from a level above 0 {} replaced {}; views with a min LOD clamp {}; let go idle {} refused (VRAM budget) {}; refills refused {} (put off though written again {}, filled later {}, waiting now {}); shared targets: same description {} ({} MB), displaced {}; not in place: {}", w.len(), w.reports.0, w.reports.1, w.reports.2, self.be.tex_in_place.made, frame::texture::detile_errors(), self.be.byte_run_fills.0, self.be.byte_run_fills.1, self.be.pipe_stats.0, self.be.pipe_stats.1, self.be.placed_gone, self.be.held_refills, self.be.at_zero.0, self.be.at_zero.1, self.be.at_zero.2, self.be.base_images, self.be.base_replaced, self.be.min_lod_views, self.be.let_go.0, self.be.let_go.1, w.put_off.0, w.put_off.1, w.put_off.2, w.refused_now(), shared_n, shared_mb, self.be.targets.displaced(), self.be.linear_skip_report()));
                (self.log)(&self.be.life_report());
            }
            (self.log)(&format!("  shaders so far: cache entries unusable and made again {}; {}", crate::shader::cache_remade_report(), crate::xlate::report()));
            (self.log)(&format!("  {}", self.be.cfg.tools.report()));
            (self.log)(&format!("  memory: {}; {}; {}", self.be.mem_report(), self.be.hold_report(), self.be.store_report()));
            (self.log)(&format!("  pipeline state since the last line: {}", self.be.pstate.report()));
            for l in crate::notes::window_lines(&mut self.be.issues) {
                (self.log)(&l);
            }
            for l in umem::loud::summary().into_iter().chain(umem::timeline::summary()) {
                (self.log)(&l);
            }
            self.gpu_ms = 0.0;
        }
        if let Some(base) = crate::envc!("VKB_LIVE_SHOT").ok().map(std::ffi::OsStr::new).map(std::path::PathBuf::from) {
            // RenderDoc (ENABLE_VULKAN_RENDERDOC_CAPTURE=1): while `<shot>.rdc` exists, one frame
            // (present to present) is captured to `<shot>-rdc*.rdc`. A number N in the file: N
            // frames in a row, each its own capture (frame-against-frame comparisons).
            let rdc = base.with_extension("rdc");
            if self.rdc_on {
                rdc_call(21, self.be.d.instance.handle());
                self.rdc_on = false;
                (self.log)("vkback live: RenderDoc frame captured");
                match crate::present::count_left(&rdc) {
                    Some(n) => {
                        let _ = std::fs::write(&rdc, n.to_string());
                        rdc_call(19, self.be.d.instance.handle());
                        self.rdc_on = true;
                    }
                    None => {
                        let _ = std::fs::remove_file(&rdc);
                    }
                }
            } else if let Some(n) = mark_rdc {
                // A mark (hotkey.rs) with the layer loaded: this frame, present to present.
                rdc_template(&format!("{}-mark{n}-rdc", base.display()));
                rdc_call(19, self.be.d.instance.handle());
                self.rdc_on = true;
            } else if tr & crate::triggers::RDC != 0 && rdc.exists() {
                if rdc_template(&format!("{}-rdc", base.display())) {
                    rdc_call(19, self.be.d.instance.handle());
                    self.rdc_on = true;
                } else {
                    let _ = std::fs::remove_file(&rdc);
                    (self.log)("vkback live: RenderDoc is not loaded (ENABLE_VULKAN_RENDERDOC_CAPTURE=1)");
                }
            }
            if tr & crate::triggers::SKIP != 0 {
                self.be.skip_file_at_present(&base, &mut |l| (self.log)(l));
            }
            self.toggles.at_present(&base, tr & crate::triggers::TOGGLE != 0, self.stats.presents, &mut |l| (self.log)(l));
            // `<shot>.gpuprof`: GPU time of the next frame by op class and title pipeline (gpuprof.rs).
            let gp = base.with_extension("gpuprof");
            // `VKB_FREC_ARM` (frec.rs): every frame of a window, reports kept for the slow ones only.
            let windowed = std::mem::take(&mut self.frec_window);
            if std::mem::take(&mut self.gpuprof) {
                let lines = self.be.gpu_prof_report();
                if !windowed || arm.keep_report {
                    (self.log)(&format!("gpuprof: frame of present {} follows", self.stats.presents.saturating_sub(1)));
                    for line in lines {
                        (self.log)(&line);
                    }
                }
                let _ = std::fs::remove_file(&gp);
            }
            if arm.start || (tr & crate::triggers::GPUPROF != 0 && gp.exists()) {
                self.be.gpu_prof_start();
                self.gpuprof = true;
                self.frec_window = arm.start;
            }
            // An in-place texcheck pass compares its buffered readbacks here, once the GPU is done.
            for line in self.be.texcheck_inplace_poll() {
                (self.log)(&line);
            }
            // `<shot>.texcheck`: the texture contents against title memory now (`texcheck`).
            let tc = base.with_extension("texcheck");
            if tr & crate::triggers::TEXCHECK != 0 && tc.exists() {
                let dir = base.parent().map(std::path::Path::to_path_buf).unwrap_or_default();
                for line in self.be.tex_check(&dir) {
                    (self.log)(&line);
                }
                let _ = std::fs::remove_file(&tc);
            }
            // `<shot>.dump`: raw contents of the images it names by description (`dump`).
            let dp = base.with_extension("dump");
            if tr & crate::triggers::DUMP != 0 && let Ok(spec) = std::fs::read_to_string(&dp) {
                for line in self.be.dump_images(&base, &spec) {
                    (self.log)(&line);
                }
                let _ = std::fs::remove_file(&dp);
            }
            let flag = base.with_extension("trace");
            if let Some(mut t) = self.trace.take() {
                use std::io::Write;
                let _ = writeln!(t, "present: call {:x?} hint {:x?} -> {:?}", resources, self.present_hint, self.present_hint.or(resources.first().copied()).and_then(|r| self.be.image_info(r)));
                for line in self.be.target_census() {
                    let _ = writeln!(t, "census {line}");
                }
                self.be.debug_ops(false);
                let _ = std::fs::remove_file(&flag);
            } else if tr & crate::triggers::TRACE != 0 && flag.exists() {
                self.trace = std::fs::File::create(base.with_extension("trace.txt")).ok();
                self.be.debug_ops(true);
                if let Some(t) = self.trace.as_mut() {
                    use std::io::Write;
                    let _ = writeln!(t, "present source {:x?}; issues {:?}", resources, self.be.issues);
                }
            }
        }
        // Per-op frames asked for through `<shot>.watch` or by the structure check (watch.rs, rtcheck.rs).
        if let Some(on) = crate::watch::frame_mode(self.trace.is_some()) {
            self.be.debug_ops(on);
        }
        // What the ExecuteIndirect clamp changed in the title's records since the last present (rule 32).
        self.be.present_no = self.stats.presents;
        for l in self.be.clamp_reports() {
            (self.log)(&l);
        }
        // Title memory reached by address past the title window, per shader (rule 32).
        if let Some(l) = self.be.past_report(self.stats.presents) {
            (self.log)(&l);
        }
        // `<shot>.probe`: one frame's pixel history (pixprobe.rs), in per-op mode.
        if (tr & crate::triggers::PROBE != 0 || self.be.probe.is_some()) && let Some(base) = crate::envc!("VKB_LIVE_SHOT").ok().map(std::ffi::OsStr::new).map(std::path::PathBuf::from) {
            match self.be.probe_at_present(&base, &mut |l| (self.log)(l)) {
                Some(true) => self.be.debug_ops(true),
                Some(false) if self.trace.is_none() => self.be.debug_ops(false),
                _ => {}
            }
        }
        crate::rtcheck::present(self.stats.presents);
        self.be.trim();
        self.be.refresh_dirty();
        let t0 = crate::tick::Tick::now();
        self.be.flush_setup();
        self.be.pf("present: setup flush (incl. waiting for the submission thread)", t0);
        let t0 = crate::tick::Tick::now();
        let complete = self.be.pipelines_at_present(&mut *self.log);
        self.be.pf("present: pipelines (compile hold, collect, warm-up, sweep)", t0);
        let Some(&src) = self.present_hint.as_ref().or(resources.first()) else { return };
        let Some((img, w, h, fmt)) = self.be.image_of(src) else { return };
        if self.lag > self.lag_limit || !complete {
            return;
        }
        let t0 = crate::tick::Tick::now();
        if self.be.show_title(img, w, h, fmt, &mut *self.log) {
            self.stats.shown += 1;
        }
        self.be.pf("present: window show (acquire, record the blit)", t0);
    }
}
