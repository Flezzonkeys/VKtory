//! The slot path without the title: a real backend, an Execute's index slots in the mix of the city
//! (run 20261202-194624: 41 % placed buffers, 28 % no view, 17 % constants, 14 % buffers of the view table;
//! one slot read in three changed), 16 Executes a frame. Run with `--ignored slot_ --test-threads=1`.

use super::*;
use std::collections::BTreeMap;
use frame::views::{Shape, VIEW_TAG, View};

const COUNT: u32 = 1_000_000;
const HEAP: u64 = 0x70_0000_0000;
/// As frame/src/views.rs packs a slot's words.
const CONSTANT_ADDRESS_BITS: u32 = 47;
const PLACED_ADDRESS_BITS: u32 = 40;

struct Rng(u64);
impl Rng {
    fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// Title memory and its window: one for the process (a second one cannot have the same device addresses).
fn memory() -> (std::sync::Arc<umem::Memory>, usize) {
    static MEMORY: std::sync::OnceLock<(std::sync::Arc<umem::Memory>, usize)> = std::sync::OnceLock::new();
    MEMORY
        .get_or_init(|| {
            let mem = std::sync::Arc::new(umem::Memory::new(umem::Config { full_features: true, ..Default::default() }).expect("umem"));
            let w = (0x10_0000_0000usize..0x1f_0000_0000).step_by(0x1000_0000).find_map(|a| umem::reserve(Some(a), 256 << 20).ok()).expect("window");
            std::mem::forget(mem.commit(umem::Kind::GttCached, w, 256 << 20).expect("commit"));
            (mem, w)
        })
        .clone()
}

fn setup() -> (Live, u64) {
    let (mem, w) = memory();
    let dir = std::env::temp_dir().join("vkback-slotbench");
    let host = crate::shader::Host::of(mem.instance(), mem.physical_device()).expect("host");
    let tools = crate::shader::Tools::live(None, dir.join("tr"), dir.join("none"), dir.join("none"), host);
    let cfg = crate::Config { tools, capture: dir, shaders: vec![], skip_upload: Default::default(), heap_slots: crate::layout::HEAP_SLOTS, heap_addrs: Default::default() };
    let dev = crate::dev::Dev::from_umem(mem.clone()).expect("dev");
    let be = crate::VulkanBackend::with_dev(cfg, dev, Some(crate::tmem::TitleMemory::new(mem))).expect("backend");
    let mut live = Live::new(be, Box::new(|_| {}));
    live.be.heaps.insert(1, crate::Heap { kind: 0, start: HEAP, count: COUNT });
    live.be.rebuild_view_heaps();
    // The view table's buffers, and the shapes of placed ones.
    for i in 0..20_000u64 {
        let res = 0x5000_0000 + i * 64;
        live.be.buffers.insert(res, (w as u64 + i * 8192, 8192));
        live.known.insert(res);
        live.objects.by_id.insert(res, vec![frame::objects::Object { id: res, kind: Kind::Device, entry: None, created: 0, gone: None, in_window: false, addresses: vec![res] }]);
        let mut d = [0u32; 10];
        // Words 4-5 first, 6 count, 7 stride (shader views); 2-3, 4, 5 (unordered).
        let uav = i % 3 == 0;
        if uav { (d[1], d[4], d[5]) = (1, 64, 16) } else { (d[1], d[6], d[7]) = (1, 64, 16) }
        live.table.entries.push((if uav { View::Unordered { resource: res, counter: 0, desc: Some(d) } } else { View::Shader { resource: res, desc: Some(d) } }, 1));
    }
    for i in 0..200u32 {
        let (mut r, mut d) = ([0u32; 14], [0u32; 14]);
        (r[0], r[4]) = (1, 4096 + i * 16);
        (d[1], d[6], d[7]) = (1, 64 + i, 16);
        live.table.shapes.push(shape(false, r, d));
    }
    (live, w as u64)
}

fn shape(unordered: bool, resource: [u32; 14], rest: [u32; 14]) -> Shape {
    (unordered, resource, rest)
}

fn words(r: &mut Rng, w: u64) -> [u32; 3] {
    let at = w + r.next(255 << 20) / 256 * 256;
    match r.next(100) {
        0..41 => {
            let payload = at | r.next(200) << PLACED_ADDRESS_BITS;
            [VIEW_TAG, payload as u32, 2 << 30 | (payload >> 32) as u32]
        }
        41..69 => [r.next(1 << 30) as u32, 7, 7],
        69..86 => {
            let payload = at | 256 << CONSTANT_ADDRESS_BITS;
            [VIEW_TAG, payload as u32, 1 << 30 | (payload >> 32) as u32]
        }
        _ => [VIEW_TAG, r.next(20_000) as u32, 1],
    }
}

/// The Executes of `frames` frames: runs of neighbouring slots, one in three with new words.
fn executes(w: u64, frames: usize, run: u64) -> Vec<Vec<SlotRead>> {
    let mut r = Rng(0x1234_5678_9abc_def1);
    let mut now: Vec<[u32; 3]> = (0..COUNT).map(|_| words(&mut r, w)).collect();
    (0..frames * 16)
        .map(|_| {
            let mut v = vec![];
            while v.len() < 24_000 {
                let start = r.next(u64::from(COUNT) - 64);
                let fresh = r.next(3) == 0;
                for i in start..start + run {
                    if fresh {
                        now[i as usize] = words(&mut r, w);
                    }
                    v.push(SlotRead { addr: HEAP + i * 32, words: now[i as usize] });
                }
            }
            v
        })
        .collect()
}

/// Other cores at work in memory of their own, as the title's: the shared cache is theirs too.
fn busy_memory(threads: u64, stop: &std::sync::Arc<std::sync::atomic::AtomicBool>) -> Vec<std::thread::JoinHandle<u64>> {
    (0..threads)
        .map(|t| {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut m = vec![1u64; 32 << 20];
                let (mut r, mut sum) = (Rng(77 + t), 0);
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    for _ in 0..1000 {
                        let i = r.next(m.len() as u64 - 64) as usize;
                        m[i..i + 64].iter_mut().for_each(|x| { *x += 1; sum += *x });
                    }
                }
                sum
            })
        })
        .collect()
}

#[test]
#[ignore = "timing on the GPU's machine; run in release"]
fn slot_path_speed() {
    let (mut live, w) = setup();
    let mut seq = 1;
    for (slot_threads, run, threads) in [1, 3].into_iter().flat_map(|t| [(32, 0), (4, 0), (1, 0), (32, 6), (4, 6), (1, 6)].map(|(r, b)| (t, r, b))) {
        live.share = slotshare::Share::new(slot_threads);
        let ex = executes(w, 30, run);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let others = busy_memory(threads, &stop);
        let mut best = (f64::MAX, 0.0);
        for round in 0..3 {
            let (mut spent, mut slots) = (std::time::Duration::ZERO, 0);
            let (reads0, hits0) = (live.ev_counts[4], live.ev_counts[6]);
            for e in &ex {
                live.be.index_slots_begin();
                let t0 = std::time::Instant::now();
                live.slot_reads(e, seq);
                spent += t0.elapsed();
                slots += e.len();
                live.be.index_slots_end();
                live.be.aside_join();
                seq += 1;
            }
            let hit = (live.ev_counts[6] - hits0) as f64 / (live.ev_counts[4] - reads0) as f64;
            let ns = spent.as_nanos() as f64 / slots as f64;
            // (The first round finds another cache.)
            if round > 0 && ns < best.0 {
                best = (ns, hit);
            }
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        others.into_iter().for_each(|t| { t.join().unwrap(); });
        println!("slot threads {slot_threads}, runs of {run:2}, {threads} busy cores: {:5.1} ns a read, {:.2} ms an Execute of {}, hits {:.0} %", best.0, best.0 * ex[0].len() as f64 / 1e6, ex[0].len(), 100.0 * best.1);
    }
    std::mem::forget(live);
}

/// Every slot's state and its jobs, in order (by slot; bytes by their place).
type State = (Vec<[u32; 3]>, Vec<u8>, Vec<u64>, Vec<u16>);

fn state(live: &mut Live) -> State {
    (live.slot_cache.primary_mut().to_vec(), live.be.slot_flags.bytes_mut().to_vec(), live.be.view_addr.primary_mut().to_vec(), live.be.aside.get_mut().marks().expect("collecting").to_vec())
}

fn restore(live: &mut Live, s: &State) {
    live.slot_cache.primary_mut().copy_from_slice(&s.0);
    live.be.slot_flags.bytes_mut().copy_from_slice(&s.1);
    live.be.view_addr.primary_mut().copy_from_slice(&s.2);
    live.be.aside.get_mut().marks().expect("collecting").copy_from_slice(&s.3);
}

fn by_slot(jobs: Vec<crate::descjob::Job>) -> BTreeMap<(u8, u64), Vec<crate::descjob::Job>> {
    use crate::descjob::Job;
    let mut m: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for mut j in jobs {
        // A copy of an unaligned view has the next free place, not the same one both times.
        if let Job::Bytes { sel: 0, data, .. } = &mut j {
            data[..4].fill(0);
        }
        let k = match &j {
            Job::Bytes { sel, off, .. } => (1 + sel, *off),
            Job::Null { index, .. } => (0, u64::from(*index)),
            Job::Buf(b) => (0, u64::from(b.index)),
        };
        m.entry(k).or_default().push(j);
    }
    m
}

/// The slot threads and the renderer behind them leave every slot as the renderer alone does, with the same jobs in
/// the same order for each: plain slots, and those that are not (no address, off their alignment, resources and
/// table entries nobody knows), read many times a batch with other words.
#[test]
#[ignore = "GPU required"]
fn slot_threads_write_what_the_renderer_does() {
    let (mut live, w) = setup();
    live.share = slotshare::Share::new(4);
    let mut r = Rng(0x9876_5432_1234_5677);
    let odd = |r: &mut Rng| -> [u32; 3] {
        let constant = |at: u64| [VIEW_TAG, at as u32, 1 << 30 | ((at | 256 << CONSTANT_ADDRESS_BITS) >> 32) as u32];
        match r.next(6) {
            5 => constant(w + 4096 * r.next(20) + 2),
            0 => constant(0),
            1 => constant(w + 4096 * r.next(1000) + 4 * r.next(64)),
            2 => [VIEW_TAG, 20_000 + r.next(50) as u32, 1],
            3 => [VIEW_TAG, r.next(20_000) as u32, 2],
            _ => [VIEW_TAG, 19_990 + r.next(10) as u32, 1],
        }
    };
    // Ten views whose buffers nobody knows.
    for i in 19_990..20_000u64 {
        live.be.buffers.remove(&(0x5000_0000 + i * 64));
    }
    // A smaller heap elsewhere: its slots have the first one's numbers.
    live.be.heaps.insert(2, crate::Heap { kind: 0, start: HEAP + (1 << 38), count: 4_000 });
    live.be.rebuild_view_heaps();
    // The helper starts with the first hand-off.
    live.be.index_slots_begin();
    live.slot_reads_inner(&executes(w, 1, 4)[0], 1);
    live.be.index_slots_end();
    live.be.aside_join();
    let (mut all, mut left) = (0, 0);
    for round in 0..40u64 {
        // Few slots some rounds: read again and again in one batch.
        let span = if round % 2 == 0 { 3_000 } else { 200_000 };
        let batch: Vec<SlotRead> = (0..20_000)
            .map(|_| {
                let words = if r.next(40) == 0 { odd(&mut r) } else { words(&mut r, w) };
                // (Some addresses inside a slot, and some in no heap.)
                let off = match r.next(400) { 0 => 16, 1 => 1 << 40, 2 | 3 => 1 << 38, _ => 0 };
                SlotRead { addr: HEAP + r.next(span) * 32 + off, words }
            })
            .collect();
        let seq = round + 2;
        live.be.index_slots_begin();
        // (The cache of the other addresses is no table: emptied for both.)
        let forget = |live: &mut Live| batch.iter().filter(|r| r.addr % 32 != 0 || r.addr >= HEAP + (1 << 38)).for_each(|r| live.slot_cache.remove(r.addr));
        forget(&mut live);
        let before = state(&mut live);
        live.be.aside_take_jobs();
        live.slot_reads_inner(&batch, seq);
        let (alone, jobs) = (state(&mut live), by_slot(live.be.aside_take_jobs()));
        restore(&mut live, &before);
        forget(&mut live);
        let (made, rest) = live.slots_made(&batch, seq).expect("the slot threads take this batch");
        all += batch.len();
        left += rest.len();
        live.slot_reads_inner(&rest, seq);
        let mut shared: Vec<_> = made.into_iter().flatten().collect();
        shared.extend(live.be.aside_take_jobs());
        let shared = by_slot(shared);
        assert_eq!(jobs.len(), shared.len(), "round {round}: slots with jobs");
        for (k, j) in &jobs {
            assert_eq!(Some(j), shared.get(k), "round {round}: slot {k:?}");
        }
        assert!(alone == state(&mut live), "round {round}: the tables differ");
        live.be.index_slots_end();
        live.be.aside_join();
    }
    println!("{all} reads, {left} of them left to the renderer");
    assert!(left > 0 && left < all / 2);
    std::mem::forget(live);
}
