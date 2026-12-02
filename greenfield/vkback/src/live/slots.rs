//! Live's slot reads (`SlotRead`s an Execute or a list call brings): the slot cache, the resolve and
//! `write_view`. Moved out of live.rs (AGENTS.md
//! rule 4).

use super::*;

/// How many slots ahead the tables are asked for.
pub(super) const AHEAD: usize = 12;

impl Live {
    /// The slots the backend did not write as their words say leave the cache (`uncache`); those
    /// nulled by a supersede leave it too and their words are remembered (`stale_words`).
    fn forget_slots(&mut self) {
        if self.be.superseded.is_empty() && self.be.uncache.is_empty() {
            return;
        }
        // (Those first: their words are read from the cache.)
        for a in self.be.superseded.drain(..) {
            let words = self.slot_cache.get(a);
            if words != [0; 3] {
                self.stale_words.insert(a, words);
                self.slot_cache.remove(a);
            }
        }
        for a in self.be.uncache.drain(..) {
            self.slot_cache.remove(a);
        }
    }

    /// The slots to write again at this Execute, with the words title memory holds now: those
    /// refused for want of texture room now there is room, those held back for a new image, and
    /// those left null for a cause that can pass whose retry is due
    /// (`VulkanBackend::take_retry_slots`).
    pub(super) fn retry_slot_reads(&mut self) -> Vec<SlotRead> {
        let retry = self
            .be
            .take_retry_slots()
            .into_iter()
            .filter_map(|addr| {
                let mut b = [0u8; 12];
                if !peek_small(addr, &mut b) {
                    // Counted (rule 5; dropped without a word until 2026-11-28).
                    self.be.retry_dropped(addr, "slot to write again is no longer readable title memory (left as it is)");
                    return None;
                }
                Some(SlotRead { addr, words: std::array::from_fn(|i| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap())) })
            })
            .collect();
        // (The retries that came due are uncached by `take_retry_slots`: out of the cache before
        // they are read, or the read is a cache hit and writes nothing.)
        self.forget_slots();
        retry
    }

    pub(super) fn slot_reads(&mut self, slots: &[SlotRead], seq: u64) {
        if slots.is_empty() {
            return;
        }
        let t0 = crate::tick::Tick::now();
        // Latency trace: the split of a slot read pass that made images (`imgbatch`, image-create).
        let before = (crate::lat::on() && self.be.index_slots).then(|| (self.be.prof_snap(), crate::lat::thread_usage()));
        // The descriptor words the GPU reads at this Execute: a remap changing that page is the
        // own-queue race the map-order counter was missing (PR #128's follow-up). One lock for all.
        crate::maporder::check_all(slots.iter().filter(|r| r.addr & DEDUPED == 0).map(|r| r.addr), 12, crate::maporder::SLOT);
        match self.slots_shared(slots, seq) {
            Some(rest) => self.slot_reads_inner(&rest, seq),
            None => self.slot_reads_inner(slots, seq),
        }
        if let Some((snap, use0)) = before {
            let wall = t0.elapsed();
            crate::lat::split_line("imgbatch", "be:  of which placed image creation (write_view)", 20, slots.len(), &snap, &self.be.prof_snap(), wall, use0);
        }
        // (Two labels: the slots an Execute brings, picked by index, are most of the writes.)
        self.be.pf(if self.be.index_slots { "live: slot_reads at Execute (index slots)" } else { "live: slot_reads in lists (resolve, cache, write_view)" }, t0);
    }

    pub(super) fn slot_reads_inner(&mut self, slots: &[SlotRead], seq: u64) {
        self.ev_counts[4] += slots.len() as u64;
        let (ps, pe) = self.be.primary_view_heap();
        self.slot_cache.set_primary(ps, pe);
        let tracing = self.trace.is_some();
        let index_slots = self.be.index_slots;
        let (mut hits, mut not_view, mut written) = (0u64, 0u64, 0u64);
        // TASKS "Descriptors read at record time": off by default; with the switch, compare the
        // words the PE recorded with what title memory holds when the renderer executes the list.
        // Owner vkback (greenfield/main); reason: decide whether snapshotting differs from the console;
        // remove once the answer is recorded (rule 2, probe).
        static CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let check = *CHECK.get_or_init(|| crate::envc!("VKB_DESC_REWRITE_CHECK").is_ok());
        // The state of a slot is spread over tables of megabytes, which the title's threads push out of the shared
        // cache: waiting for them one after the other is most of a write. Asked for ahead, they come together:
        // the slot's words first, and the rest for slots that will be written.
        let ahead = |i: usize| slots.get(i).filter(|r| r.addr >= ps && r.addr < pe && r.addr & 31 == 0).map(|r| (((r.addr - ps) >> 5) as u32, r.words));
        for (at, r) in slots.iter().enumerate() {
            if let Some((index, _)) = ahead(at + 2 * AHEAD) {
                self.slot_cache.primary_ahead(index);
            }
            if let Some((index, words)) = ahead(at + AHEAD) {
                self.be.slot_flag_ahead(index);
                if self.slot_cache.primary_at(index) != Some(&words) {
                    self.be.slot_ahead(index);
                    self.table.ahead(words);
                }
            }
            if check {
                let mut now = [0u8; 12];
                if peek_small(r.addr, &mut now) {
                    super::DESC_REWRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let w: [u32; 3] = std::array::from_fn(|i| u32::from_le_bytes(now[4 * i..4 * i + 4].try_into().unwrap()));
                    if w != r.words {
                        super::DESC_REWRITES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
            let known_index = if !tracing && r.addr >= ps && r.addr < pe && (r.addr & 31) == 0 {
                let index = ((r.addr - ps) >> 5) as u32;
                if let Some(cached) = self.slot_cache.primary_slot_mut(index)
                    && *cached == r.words
                {
                    hits += 1;
                    self.be.slot_read_at_index(r.addr, index);
                    continue;
                }
                Some(index)
            } else if r.addr & DEDUPED != 0 {
                // A read the PE side left out (`VICTORY_VKBACK_DEDUPE=check`, address bit 63): not
                // processed (as with the dedupe on), only checked: it must neither change the slot
                // nor touch a depth twin.
                let a = r.addr & !DEDUPED;
                crate::tlcap::slot_read(a);
                self.dedupe_check[0] += 1;
                if !self.slot_cache.holds(a, r.words) {
                    self.dedupe_check[1] += 1;
                }
                if self.be.twin_relevant(a) {
                    self.dedupe_check[2] += 1;
                }
                continue;
            } else {
                if !tracing
                    && let Some(cached) = self.slot_cache.slot_mut(r.addr)
                    && *cached == r.words
                {
                    hits += 1;
                    self.be.slot_read_at(r.addr);
                    continue;
                }
                None
            };
            // A slot nulled because its placed texture was superseded, read with the words it had
            // then: left null at the index slots, written again when a list reads it (a draw's
            // table), as victory-gpu makes such a record's texture only at its first use
            // (`VulkanBackend::supersede_placed`). Other words: an ordinary write.
            if !self.stale_words.is_empty() {
                if index_slots && self.stale_words.get(&r.addr) == Some(&r.words) {
                    self.be.retry_dropped(r.addr, "slot of a superseded placed texture read with its old words at the index slots (null until a list reads it)");
                    continue;
                }
                // Counted: how often the reference's "a draw's read makes it again" happens here.
                if self.stale_words.remove(&r.addr) == Some(r.words) {
                    self.be.note("slot of a superseded placed texture read by a list with its old words (written again)", || format!("{:#x}", r.addr));
                }
            }
            let resolved = self.table.resolve_ref(r.words);
            if let Some(t) = self.trace.as_mut() {
                use std::io::Write;
                let mut line = format!("    slot {:#x} {:x?} -> {:?}", r.addr, r.words, resolved);
                line.truncate(400);
                let _ = writeln!(t, "{line}");
            }
            match known_index {
                Some(index) => self.be.slot_read_at_index(r.addr, index),
                None => self.be.slot_read_at(r.addr),
            }
            if tracing && self.slot_cache.holds(r.addr, r.words) {
                continue;
            }
            // Cached: slots that resolved, and slots whose words are no view at all (`NotAView`: the tag alone
            // says so, whatever the view table holds, and the write is the same null each time; ~11.5k index slots a
            // present were resolved and nulled again, prison30.md). A slot whose answer depends on the table (stale
            // generation, past the table, bad shape) is tried again. The backend's own writes to a slot uncache it
            // (`forget_slots`), as for views.
            let cache_words = match resolved {
                ResolvedRef::View(v) => {
                    for res in v.resources() {
                        if res != 0 && !self.known.contains(&res) {
                            ensure_obj(&self.objects, &mut self.known, &mut self.created, &mut self.stats, &mut self.be, res, seq);
                        }
                        // TASKS "Destroy order": a list that runs after the GONE event must not read a
                        // slot naming the old object. Count it with the age so a stale record the shader
                        // never samples can be told from a destroy applied ahead of an earlier list.
                        if res != 0
                            && self.objects.get(res, seq).is_none()
                            && let Some(gone) = self.objects.latest(res).and_then(|o| o.gone)
                        {
                            self.stats.destroyed_slot_reads += 1;
                            self.be.note("slot read names a resource destroyed before this list", || {
                                format!("res {res:#x} gone at {gone}, read at {seq} ({} events earlier)", seq.saturating_sub(gone))
                            });
                        }
                    }
                    true
                }
                ResolvedRef::NotAView(_) => {
                    not_view += 1;
                    true
                }
                _ => {
                    not_view += 1;
                    false
                }
            };
            if let Some(index) = known_index {
                if let Some(cached) = self.slot_cache.primary_slot_mut(index) {
                    *cached = if cache_words { r.words } else { [0; 3] };
                }
            } else {
                match (self.slot_cache.slot_mut(r.addr), cache_words) {
                    (Some(c), true) => *c = r.words,
                    // `remove`, not a zero store: an odd address's entry goes (zeros would read as a hit).
                    (Some(_), false) => self.slot_cache.remove(r.addr),
                    (None, true) => self.slot_cache.insert(r.addr, r.words),
                    (None, false) => {}
                }
            }
            self.be.write_slot_uncounted_at(r.addr, known_index, r.words, &resolved);
            written += 1;
            self.forget_slots();
        }
        self.ev_counts[6] += hits;
        self.ev_counts[7] += not_view;
        if index_slots {
            self.ev_counts[8] += not_view;
        }
        self.be.pf_count_n("be: write_view (descriptor writes; count only)", written);
    }
}
