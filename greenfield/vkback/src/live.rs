//! Live driver: the title's GPU calls as they happen (the recorder's event
//! stream, handed over in batches by the Wine side), replayed on
//! [`VulkanBackend`].
//!
//! Differences to the capture replay, all because the title is running:
//! - Title memory is real: umem maps the title's GPU heaps, so buffers,
//!   root views and indirect arguments are reached in place. Render target
//!   records come with the calls that read them; textures are read from this process's memory
//!   (`process_vm_readv` on ourselves, so an unmapped address is an error,
//!   not a crash).
//! - The view table is victory-gpu's own: its changes come as events (`ViewEntry`,
//!   `ViewShape`, `ViewForget`), sent under its lock, so in stream order [`ViewTable`]
//!   resolves a slot's words as victory-gpu's `view_at` does at that point.
//! - Shader containers come in the pipelines' CREATE events; they are kept in memory
//!   for the translator and handed to the shader store's writer as they arrive.
//! - Lists that would run while the driver lags behind the title (more than
//!   `lag_limit` bytes of events queued) are dropped (`dropped_lists`): state
//!   and objects are still followed.
use crate::VulkanBackend;
use frame::backend::*;
use frame::d3d::*;
use frame::decode::{self, Call, Create};
use frame::objects::{Kind, ObjectTable};
use frame::scan::SlotRead;
use frame::texture::{self, TexKey, TextureInfo};
use frame::views::{ResolvedRef, TargetRecord, ViewTable};
use crate::fx::{FxNew, HashMap};
use std::sync::{Arc, Mutex};
use vicrec::event::{Entry, Event, Parsed};
mod liststage;
mod slots;
mod slotshare;
#[cfg(test)]
mod slotbench;
mod storestart;
mod present;
pub use liststage::{Decoded, Decoder};
use liststage::Item;

/// Runs container jobs in order on one thread (`event_inner`, pipeline creations): the title's
/// containers are hashed there (`shaderstore::write_created`). The thread touches no file.
fn container_queue(job: Box<dyn FnOnce() + Send>) {
    static TX: std::sync::OnceLock<Mutex<std::sync::mpsc::Sender<Box<dyn FnOnce() + Send>>>> = std::sync::OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Box<dyn FnOnce() + Send>>();
        let _ = std::thread::Builder::new().name("vkback-containers".into()).spawn(move || {
            while let Ok(j) = rx.recv() {
                // A panic in one job must not end the thread: every later shader's container
                // would never be known and its pipelines would wait for good (xlate.rs).
                crate::xlate::guarded("container hashing", j);
            }
        });
        Mutex::new(tx)
    });
    let _ = umem::lockwait::lock(tx).unwrap_or_else(|p| p.into_inner()).send(job);
}

/// The mark on a slot read the PE side left out (victory-gpu `record::DEDUPED`).
const DEDUPED: u64 = 1 << 63;

/// A list call's arguments: inline up to 40 bytes (most calls), so a stored call is no heap
/// allocation and a list's calls sit together in memory when it is replayed.
#[derive(Clone)]
enum Args {
    Inline(u8, [u8; 40]),
    Heap(Box<[u8]>),
}

impl Args {
    fn new(b: &[u8]) -> Args {
        if b.len() <= 40 {
            let mut a = [0u8; 40];
            a[..b.len()].copy_from_slice(b);
            Args::Inline(b.len() as u8, a)
        } else {
            Args::Heap(b.into())
        }
    }
}

impl std::ops::Deref for Args {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Args::Inline(n, a) => &a[..*n as usize],
            Args::Heap(b) => b,
        }
    }
}

#[derive(Clone)]
struct Rec {
    seq: u64,
    entry: u16,
    this: u64,
    args: Args,
    slots: Vec<SlotRead>,
    /// Render target and depth records as the call read them (handle, 40 bytes).
    targets: Vec<(u64, [u8; TargetRecord::SIZE])>,
}

/// A list's wait for a memory value (`WaitValue`, `WaitValue64`), as victory-gpu's `ValueWait`.
#[derive(Clone, Copy, Debug)]
struct ValueWait {
    address: u64,
    op: u32,
    value: u64,
    wide: bool,
}

impl ValueWait {
    /// victory-gpu `ValueWait::holds_for`: comparison codes 1 never .. 7 greater-or-equal, any
    /// other code counts as met.
    fn holds_for(&self, v: u64) -> bool {
        let (v, r) = if self.wide { (v, self.value) } else { (v & 0xFFFF_FFFF, self.value & 0xFFFF_FFFF) };
        match self.op {
            1 => false,
            2 => v < r,
            3 => v == r,
            4 => v <= r,
            5 => v > r,
            6 => v != r,
            7 => v >= r,
            _ => true,
        }
    }
}

/// What a queue holds behind a wait not yet met (victory-gpu `queue::Held`): parts of lists cut at
/// their value waits, signals and fence waits, in the order the queue was given them.
enum Held {
    Part { list: u64, src: std::sync::Arc<Vec<Rec>>, cut: Cut, gate: Vec<ValueWait> },
    Signal { fence: u64, value: u64 },
    Wait { fence: u64, value: u64 },
    /// A page-mapping copy (`CopyPageMappingsBatchX`) by its event number: a queue operation on the
    /// console, applied once the queue gets there (maporder.rs).
    /// `released`: handed to the submission thread to release (when, and the renderer's own time
    /// for it); from then on the queue waits until the remapper is done.
    Remap { seq: u64, released: Option<std::time::Instant> },
}

mod listcut;
use listcut::{cut_parts, Cut};

pub use crate::selfread::{peek_small, read_self};
use crate::selfread::UMEM;

/// What the texture provider needs of a resource object.
#[derive(Clone, Copy)]
struct ResMeta {
    desc: ResourceDesc,
    address: Option<u64>,
}

#[derive(Default, Debug)]
pub struct LiveStats {
    pub events: u64,
    pub bytes: u64,
    pub creates: u64,
    pub calls: u64,
    pub lists_run: u64,
    pub dropped_lists: u64,
    pub executes: u64,
    pub presents: u64,
    pub shown: u64,
    pub decode_errors: u64,
    pub targets_unresolved: u64,
    pub textures_uploaded: u64,
    pub textures_empty: u64,
    /// Slots written again after a texture-room refusal (`VulkanBackend::retry_slots`).
    pub slots_retried: u64,
    /// A list read a slot naming a resource the title had already destroyed (`live/slots.rs`).
    pub destroyed_slot_reads: u64,
}

/// TASKS "Descriptors read at record time": slot reads checked against title memory at execute time,
/// and of those the words rewritten since the PE recorded them (`VKB_DESC_REWRITE_CHECK`).
pub(crate) static DESC_REWRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub struct Live {
    pub be: VulkanBackend,
    objects: ObjectTable,
    /// victory-gpu's view table, from its events.
    table: ViewTable,
    /// The list stage (liststage.rs) while it runs on this thread (`batch`); `take_decoder` moves it
    /// to a thread of its own, which then feeds `run`.
    decoder: Option<Decoder>,
    slot_cache: crate::slotcache::SlotCache,
    /// Slots nulled by a supersede, with the words they held then (`forget_slots`,
    /// `VulkanBackend::supersede_placed`): at most one entry per slot.
    stale_words: HashMap<u64, [u32; 3]>,
    /// View-table events: (applied, did not parse).
    table_events: [u64; 2],
    created: crate::fx::FxSet<(u64, u64)>,
    /// Ids whose latest object is made in the backend and not gone (`obj`'s fast path).
    known: crate::fx::FxSet<u64>,
    shaders_known: usize,
    meta: Arc<Mutex<HashMap<u64, ResMeta>>>,
    pub stats: LiveStats,
    /// Events queued behind the one being handled (set by the caller): lists are dropped above `lag_limit`.
    pub lag: u64,
    pub lag_limit: u64,
    frame_started: std::time::Instant,
    last_log: std::time::Instant,
    frame_ms: Vec<f64>,
    gpu_ms: f64,
    pub log: Box<dyn FnMut(&str) + Send>,
    /// Standalone (`VICTORY_VKBACK=2`): called with (serial, fence, value) at each queue signal;
    /// the fence is reached when the timeline passes `serial`.
    pub on_signal: Option<Box<dyn FnMut(u64, u64, u64) + Send>>,
    /// Standalone: called with the serial of each submit.
    pub on_submit: Option<Box<dyn FnMut(u64) + Send>>,
    /// Standalone: timestamps to write again once the timeline reaches the serial.
    pub on_stamps: Option<Box<dyn FnMut(u64, Vec<(u64, u8, u32, u64)>) + Send>>,
    /// Renderer time spent on batches (µs), for the per-frame line.
    pub busy_us: u64,
    /// The last timeline serial handed to `on_submit`.
    reported_serial: u64,
    /// The lost device was logged and its work freed.
    lost_handled: bool,
    /// Value waits whose memory could not be read (counted as met).
    value_unreadable: std::cell::Cell<u64>,
    /// What each queue holds behind a wait.
    held: HashMap<u64, std::collections::VecDeque<Held>>,
    /// Per fence: the highest value signalled so far, by a queue signal submitted in vkback's
    /// order or by the CPU. vkback has one queue in submission order, so a queue wait for a value
    /// already signalled there is met.
    fence_values: HashMap<u64, u64>,
    /// Bottom-of-pipe value writes submitted and not yet completed: address -> (value, serial).
    label_writes: HashMap<u64, (u64, u64)>,
    /// Holds made, waits passed unmet at a present.
    pub wait_stats: (u64, u64),
    /// While `<VKB_LIVE_SHOT>.trace` exists: every list call of the next frame goes to `<shot>.trace.txt`.
    trace: Option<std::fs::File>,
    /// The threads an Execute's index slots are written on.
    share: slotshare::Share,
    /// The texture the frame's last barrier hands to the display (layout 31): what the title
    /// presents. The Present call's own resource is not the image drawn to (live2-d).
    present_hint: Option<u64>,
    rdc_on: bool,
    /// `<shot>.toggle`: runtime switches set mid-run (switches.rs).
    toggles: crate::switches::Toggles,
    /// Debug trigger files, polled off the renderer thread (triggers.rs).
    triggers: crate::triggers::Triggers,
    /// `<shot>.gpuprof`: 1 while the profiled frame records (gpuprof.rs).
    gpuprof: bool,
    /// Frame flight recorder (frec.rs): one record per present.
    frec: crate::frec::Rec,
    /// The frame gpuprof records now was started by the `VKB_FREC_ARM` window.
    frec_window: bool,
    /// Event counts since the last profile line (slot read, list call, view table, other call, replayed slot reads, replayed list calls).
    ev_counts: [u64; 9],
    /// Left-out slot reads checked (`VICTORY_VKBACK_DEDUPE=check`): seen, would have written,
    /// would have touched a depth twin.
    dedupe_check: [u64; 3],
}

/// RenderDoc's in-app API (1.6), if its layer is loaded into this process.
fn rdc_api() -> Option<*const *const libc::c_void> {
    static API: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let a = *API.get_or_init(|| unsafe {
        let lib = libc::dlopen(c"librenderdoc.so".as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD);
        if lib.is_null() {
            return 0;
        }
        let get = libc::dlsym(lib, c"RENDERDOC_GetAPI".as_ptr());
        if get.is_null() {
            return 0;
        }
        let get: extern "C" fn(i32, *mut *mut libc::c_void) -> i32 = std::mem::transmute(get);
        let mut api = std::ptr::null_mut();
        if get(10600, &mut api) == 1 { api as usize } else { 0 }
    });
    (a != 0).then_some(a as *const *const libc::c_void)
}

fn rdc_template(path: &str) -> bool {
    let Some(api) = rdc_api() else { return false };
    let c = std::ffi::CString::new(path).unwrap();
    unsafe {
        let f: extern "C" fn(*const libc::c_char) = std::mem::transmute(*api.add(11));
        f(c.as_ptr());
    }
    true
}

/// Start (19) or End (21) FrameCapture on the device of `instance`.
fn rdc_call(slot: usize, instance: ash::vk::Instance) {
    let Some(api) = rdc_api() else { return };
    use ash::vk::Handle;
    unsafe {
        // RENDERDOC_DEVICEPOINTER_FROM_VKINSTANCE: the dispatch table pointer.
        let dev = *(instance.as_raw() as *const *mut libc::c_void);
        let f: extern "C" fn(*mut libc::c_void, *mut libc::c_void) -> u32 = std::mem::transmute(*api.add(slot));
        f(dev, std::ptr::null_mut());
    }
}

impl Live {
    /// F9 (hotkey.rs `Action::Mark`) at this present: the marker line, the screenshot of the frame shown
    /// next (present.rs), and the mark's number when RenderDoc's layer is loaded (`present` starts its capture).
    fn mark(&mut self) -> Option<u32> {
        let rdc = rdc_api().is_some() && !self.rdc_on && crate::envc!("VKB_LIVE_SHOT").is_ok();
        let (n, line) = crate::hotkey::mark_line(self.stats.presents, self.frame_started, rdc)?;
        (self.log)(&line);
        self.be.tlcap_arm(n, self.stats.presents);
        self.be.hold.window.mark_next(n, self.stats.presents);
        rdc.then_some(n)
    }

    pub fn new(mut be: VulkanBackend, log: Box<dyn FnMut(&str) + Send>) -> Live {
        // The frame decoders' rule-32 errors (short struct reads) go where vkback's do.
        let _ = frame::rd::FAIL.set(|kind, detail| {
            umem::loud::fail(kind, || detail);
        });
        if let Some(t) = be.tm.as_ref() {
            let _ = UMEM.set(t.m.clone());
        }
        let meta: Arc<Mutex<HashMap<u64, ResMeta>>> = Arc::default();
        let m2 = meta.clone();
        be.set_texture_provider(Box::new(move |k| provide(&m2, k)));
        be.live = true;
        be.debug_ops(false);
        crate::watch::start();
        be.use_direct_descriptors();
        be.lat_init();
        be.start_submitter();
        be.warm_init();
        let mut live = Live {
            be,
            objects: ObjectTable::default(),
            table: ViewTable::default(),
            decoder: Some(Decoder::default()),
            slot_cache: Default::default(),
            stale_words: Default::default(),
            table_events: [0; 2],
            created: Default::default(),
            known: Default::default(),
            shaders_known: 0,
            meta,
            stats: LiveStats::default(),
            lag: 0,
            lag_limit: 64 << 20,
            frame_started: std::time::Instant::now(),
            last_log: std::time::Instant::now(),
            frame_ms: vec![],
            gpu_ms: 0.0,
            log,
            on_signal: None,
            on_submit: None,
            on_stamps: None,
            busy_us: 0,
            reported_serial: 0,
            lost_handled: false,
            value_unreadable: std::cell::Cell::new(0),
            held: HashMap::new(),
            fence_values: HashMap::new(),
            label_writes: HashMap::new(),
            wait_stats: (0, 0),
            trace: None,
            share: Default::default(),
            present_hint: None,
            rdc_on: false,
            toggles: Default::default(),
            triggers: crate::triggers::Triggers::new(crate::triggers::base()),
            gpuprof: false,
            frec: crate::frec::Rec::new(),
            frec_window: false,
            ev_counts: [0; 9],
            dedupe_check: [0; 3],
        };
        live.store_start();
        live
    }

    /// Handles a batch: events as in `events.bin` (kind u8, seq u64, len u32, payload). The list
    /// stage runs here too (tools and tests; the game moves it to its own thread, `take_decoder`).
    pub fn batch(&mut self, b: &[u8]) {
        let Some(mut dec) = self.decoder.take() else {
            (self.log)("vkback live: batch() after take_decoder(): the batch is left out");
            return;
        };
        let d = match dec.decode(b.to_vec()) {
            Ok(d) => d,
            Err(e) => {
                (self.log)(&format!("vkback live: invalid renderer event batch: {e}"));
                return;
            }
        };
        self.run(&d);
        dec.reuse(d);
        self.decoder = Some(dec);
    }

    /// The list stage, to run on another thread: its `Decoded` batches go to `run`, in order, and
    /// back to `Decoder::reuse` afterwards.
    pub fn take_decoder(&mut self) -> Option<Decoder> {
        self.decoder.take()
    }

    /// Handles a batch that went through the list stage.
    pub fn run(&mut self, d: &Decoded) {
        let started = crate::tick::Tick::now();
        self.stats.bytes += d.bytes.len() as u64;
        self.stats.events += d.counts[0];
        self.stats.calls += d.counts[1];
        self.ev_counts[0] += d.counts[2];
        self.ev_counts[1] += d.counts[3];
        self.be.pf_add("aside: list stage of the events (liststage.rs, on its own thread: not the renderer's time)", d.took);
        if self.be.held_failed() {
            // The device is gone: nothing more is recorded or allocated. Queue signals are still
            // answered (the watcher's timeline wait fails and answers everything), so the title
            // runs on without a GPU and the run ends on its own terms.
            if !self.lost_handled {
                self.lost_handled = true;
                // Remaps are not waited for any more (the remapper maps what is left in order).
                crate::maporder::stop();
                let fault = self.be.d.keep.as_ref().and_then(|m| m.device_fault()).unwrap_or_else(|| "the driver gives no account".into());
                (self.log)(&format!("vkback live: DEVICE LOST at present {}: {fault}; the renderer stops recording and frees its work (issues: {:?})", self.stats.presents, self.be.issues.iter().filter(|(k, _)| k.contains("lost") || k.contains("failed")).collect::<Vec<_>>()));
                self.be.release_after_loss();
            }
            self.answer_signals(d);
            self.busy_us += started.elapsed().as_micros() as u64;
            return;
        }
        // Latency trace: a batch over 30 ms gets its profile split (what it spent the time on).
        let before = crate::lat::on().then(|| self.be.prof_snap());
        // Timed per batch, not per event (a timer per event cost more than many events).
        let t0 = crate::tick::Tick::now();
        for i in &d.items {
            self.item(&d.bytes, i);
        }
        self.be.pf("live: all events (total, includes the rest)", t0);
        if let Some(before) = before {
            let took = started.elapsed();
            if took > std::time::Duration::from_millis(30) {
                let mut parts = crate::lat::prof_delta(&before, &self.be.prof_snap());
                parts.retain(|p| p.0 > 0.5);
                let text: Vec<String> = parts.iter().take(8).map(|(ms, k, n)| format!("{k}={ms:.1}ms/{n}")).collect();
                crate::lat::ev_text("slowbatch", &format!("{:.1}ms {}", took.as_secs_f64() * 1e3, text.join(" | ")));
            }
        }
        self.busy_us += started.elapsed().as_micros() as u64;
    }

    /// After a lost device: only the queue signals of a batch, handed to the watcher as reached.
    fn answer_signals(&mut self, d: &Decoded) {
        for i in &d.items {
            let Item::Event { kind, seq, at } = i else { continue };
            let e = Event { kind: *kind, seq: *seq, payload: &d.bytes[at.clone()] };
            if let Parsed::Call { entry, this, args } = e.parse()
                && entry == Entry::Signal as u16
                && let Ok(rec) = decode::decode_call(entry, this, args)
                && let Call::Signal { fence, value } = rec.call
            {
                let serial = self.be.submitted_serial();
                if let Some(f) = self.on_signal.as_mut() {
                    f(serial, fence, value);
                }
            }
        }
    }

    fn item(&mut self, bytes: &[u8], i: &Item) {
        match i {
            Item::Event { kind, seq, at } => self.event(Event { kind: *kind, seq: *seq, payload: &bytes[at.clone()] }),
            Item::Execute { seq, at, slots, lists } => {
                if let Parsed::Call { entry, this, args } = (Event { kind: vicrec::event::CALL, seq: *seq, payload: &bytes[at.clone()] }).parse() {
                    self.call(*seq, entry, this, args, slots, lists);
                }
            }
        }
    }

    fn event(&mut self, e: Event<'_>) {
        // Timed by kind where an event can be long: creations, releases, title-memory writes.
        let label = match e.kind {
            vicrec::event::CREATE => Some("live: ev create (objects, pipelines)"),
            vicrec::event::GONE => Some("live: ev gone (destroy)"),
            vicrec::event::WRITTEN => Some("live: ev title memory written (texture watch)"),
            _ => None,
        };
        let t0 = label.map(|_| crate::tick::Tick::now());
        self.event_inner(e);
        if let (Some(l), Some(t0)) = (label, t0) {
            self.be.pf(l, t0);
        }
    }

    fn event_inner(&mut self, e: Event<'_>) {
        if e.kind == vicrec::event::WRITTEN {
            self.be.title_written(&crate::texwatch::parse_written(e.payload));
            return;
        }
        match e.parse() {
            Parsed::Create { entry, this, made, addresses, args } => {
                self.stats.creates += 1;
                match decode::decode_create(entry, this, made, addresses, args) {
                    Ok(c) => {
                        if let Create::Pipeline { shaders, graphics } = &c.create {
                            let t0 = crate::tick::Tick::now();
                            // Hashed on a thread of their own (a burst of creations with new shaders
                            // took 150-230 ms here, g31/g32) and kept in memory; the translation
                            // that reads a container is queued later, at the pipeline's first use.
                            // The shader store's writer gets each new container and state blob
                            // (shaderstore.rs).
                            let jobs: Vec<(String, Vec<u8>)> = shaders.iter().map(|(stage, code)| (stage.to_string(), code.to_vec())).collect();
                            let state = graphics.map(|b| (crate::shaderstore::hash16(b), b.to_vec()));
                            if let Some((h, _)) = &state {
                                self.be.sstore.created(c.made, *h);
                            }
                            let (tools, record) = (self.be.cfg.tools.clone(), self.be.sstore.dir().is_some());
                            container_queue(Box::new(move || crate::shaderstore::write_created(&tools, record, jobs, state)));
                            self.be.pf("live: create: shader containers (queued)", t0);
                        }
                        self.objects.create(e.seq, &c);
                        self.known.remove(&c.made);
                        // A descriptor heap goes to the backend when it is made, not at its first bind:
                        // victory-gpu sends the slots the title writes from its creation on
                        // (`descriptor::sent`), and the backend refuses a slot of a heap it does not know
                        // (51 such writes in heapsync/hs1, the heap's creations).
                        if let Create::DescriptorHeap { .. } = &c.create {
                            self.obj(c.made, e.seq);
                            // The layout is made before the title creates its heap, so `heap_slots` is a constant:
                            // checked here against the title's own count (shader-visible CBV/SRV/UAV heaps).
                            if let Some(Kind::DescriptorHeap { kind: 0, count, flags, .. }) = self.objects.get(c.made, e.seq).map(|o| &o.kind)
                                && flags & 1 != 0 && *count > self.be.cfg.heap_slots
                            {
                                let (count, slots) = (*count, self.be.cfg.heap_slots);
                                self.be.fail("descriptor heap larger than the layout (VKB_HEAP_SLOTS)", || format!("{count} slots, layout {slots}"));
                            }
                        }
                        // The table's shader list grew: the backend's view of it too.
                        self.sync_shaders();
                        if let Create::Pipeline { .. } = &c.create
                            && let Some(Kind::Pipeline(p)) = self.objects.get(c.made, e.seq).map(|o| &o.kind)
                        {
                            let p = p.clone();
                            let t0 = crate::tick::Tick::now();
                            self.be.warm_title_created(c.made, &p);
                            self.be.pf("live: create: warm-up key", t0);
                        }
                        if let Some(o) = self.objects.get(c.made, e.seq) {
                            match &o.kind {
                                Kind::Heap { .. } => {
                                    if let Some(a) = o.addresses.first() {
                                        self.be.cfg.heap_addrs.insert(o.id, *a);
                                    }
                                }
                                Kind::Resource(r) => {
                                    if let Some(desc) = r.desc {
                                        let address = r.address.or(o.addresses.first().copied()).or_else(|| r.heap.and_then(|(h, off)| self.be.cfg.heap_addrs.get(&h).map(|b| b + off)));
                                        umem::lockwait::lock(&self.meta).unwrap().insert(o.id, ResMeta { desc, address });
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    Err(_) => self.stats.decode_errors += 1,
                }
            }
            Parsed::Gone(id) => {
                self.be.warm_gone(id);
                self.be.sstore.gone(id);
                self.known.remove(&id);
                if self.objects.get(id, e.seq).is_some_and(|o| self.created.remove(&(id, o.created))) {
                    self.be.destroy_object(id);
                }
                self.objects.gone(e.seq, id);
                umem::lockwait::lock(&self.meta).unwrap().remove(&id);
            }
            // (An Execute comes with its slots and lists: `item`.)
            Parsed::Call { entry, this, args } => self.call(e.seq, entry, this, args, &[], &[]),
            _ => {}
        }
    }

    /// A call that is not a list's (those stay in the list stage, liststage.rs). `slots`, `lists`: an
    /// Execute's (`Item::Execute`).
    fn call(&mut self, seq: u64, entry: u16, this: u64, args: &[u8], slots: &[SlotRead], lists: &[Option<Arc<Vec<Rec>>>]) {
        let t0 = crate::tick::Tick::now();
        let Ok(rec) = decode::decode_call(entry, this, args) else {
            self.stats.decode_errors += 1;
            return;
        };
        if let Call::PipelineBuilder { pipeline, builder } = rec.call {
            self.be.set_builder(pipeline, builder);
            return;
        }
        if matches!(rec.call, Call::ViewEntry { .. } | Call::ViewShape { .. } | Call::ViewForget { .. }) {
            let ok = self.table.apply(&rec.call);
            self.table_events[usize::from(!ok)] += 1;
            self.ev_counts[2] += 1;
            self.be.pf("live: ev view table (decode+apply)", t0);
            return;
        }
        self.ev_counts[3] += 1;
        self.be.tick(seq);
        let label = match &rec.call {
            Call::Execute { .. } => "live: call Execute (incl. run_list, submit)",
            Call::Signal { .. } => "live: call Signal",
            Call::Wait { .. } => "live: call Wait",
            Call::FenceSignal { .. } => "live: call FenceSignal",
            Call::Present { .. } => "live: call Present (incl. present())",
            // Counted, not timed: ~18,000 a frame in the world holding under 0.5 ms of work, while
            // their timers cost more than that (perf-2 p7/p12: 1.13 M of the 2.1 M timed sections
            // per 60 presents). Their time stays inside "live: all events".
            _ => "",
        };
        if label.is_empty() {
            self.call_inner(seq, this, &rec.call, slots, lists);
            self.be.pf_count("live: call other (queue, device; count only)");
        } else {
            let t0 = crate::tick::Tick::now();
            self.call_inner(seq, this, &rec.call, slots, lists);
            self.be.pf(label, t0);
        }
        // Every serial the timeline will reach goes to the fence watcher, whoever submitted it:
        // an Execute, the setup work a present flushes (`flush_setup`), anything else. A queue
        // signal waits for the last serial; one the watcher never heard of was reached only
        // once a later Execute's serial was (2026-11-26: the boot stalled for good when the
        // title waited for that signal before submitting more).
        let serial = self.be.submitted_serial();
        // The timestamps of what this call submitted go first: the watcher writes them before it
        // moves any fence behind `serial`.
        if !self.be.stamps.is_empty() {
            let stamps = std::mem::take(&mut self.be.stamps);
            if let Some(f) = self.on_stamps.as_mut() {
                f(serial, stamps);
            }
        }
        if serial > self.reported_serial {
            self.reported_serial = serial;
            if let Some(f) = self.on_submit.as_mut() {
                f(serial);
            }
        }
    }

    fn call_inner(&mut self, seq: u64, this: u64, call: &Call, slots: &[SlotRead], recs: &[Option<Arc<Vec<Rec>>>]) {
        match call {
            Call::Execute { lists } => {
                // Each list's recording as closed when the Execute came (liststage.rs), by its place in `lists`.
                let closed = |i: usize| recs.get(i).and_then(|r| r.as_ref());
                crate::lat::ev("exec", seq, lists.len() as u64);
                self.stats.executes += 1;
                self.obj(this, seq);
                // The slots victory-gpu brought its host heaps up to date with before the
                // submission (`resync_title_writes`, slots picked by index: no table read names
                // them), as the D3D12 path's sync_heaps does.
                self.be.index_slots_begin();
                self.slot_reads(slots, seq);
                // Slots written again from title memory (`Live::retry_slot_reads`).
                let retry = self.retry_slot_reads();
                self.stats.slots_retried += retry.len() as u64;
                self.slot_reads(&retry, seq);
                self.be.index_slots_end();
                let drop = self.lag > self.lag_limit;
                // Textures whose memory was written since: filled again ahead of these lists.
                if !drop {
                    self.be.refresh_dirty();
                }
                let t = crate::tick::Tick::now();
                if !drop && (self.held.get(&this).is_some_and(|h| !h.is_empty()) || self.lists_wait(recs)) {
                    // victory-gpu `submit_cut`: the lists are given to the queue part by part,
                    // each part behind the value waits it starts at.
                    self.wait_stats.0 += 1;
                    if self.wait_stats.0 <= 4 {
                        (self.log)(&format!("vkback live: queue {this:#x} holds a submission of {} lists behind waits", lists.len()));
                    }
                    for (i, &l) in lists.iter().enumerate() {
                        if self.obj(l, seq).is_none() {
                            continue;
                        }
                        let Some(v) = closed(i).cloned() else { continue };
                        let parts = cut_parts(&v);
                        let q = self.held.entry(this).or_default();
                        for (gate, cut) in parts {
                            q.push_back(Held::Part { list: l, src: v.clone(), cut, gate });
                        }
                    }
                    self.release(false);
                } else {
                    let (mut ran, mut ran_recs) = (vec![], vec![]);
                    for (i, &l) in lists.iter().enumerate() {
                        // A list stays executable (the title submits some lists again without recording them anew).
                        let Some(v) = closed(i) else { continue };
                        if drop {
                            self.stats.dropped_lists += 1;
                            continue;
                        }
                        if self.obj(l, seq).is_none() {
                            continue;
                        }
                        self.run_list(l, v, (0..v.len()).map(|i| (i, true)));
                        self.stats.lists_run += 1;
                        ran.push(l);
                        ran_recs.push(v);
                    }
                    self.be.submit(this, &ran);
                    let serial = self.be.submitted_serial();
                    for v in ran_recs {
                        for (a, val) in label_writes_of(v.iter()) {
                            self.label_writes.insert(a, (val, serial));
                        }
                    }
                }
                self.gpu_ms += t.elapsed().as_secs_f64() * 1e3;
                crate::lat::ev("execd", seq, self.be.submitted_serial());
            }
            Call::Signal { fence, value } => {
                self.obj(*fence, seq);
                if self.held.get(&this).is_some_and(|h| !h.is_empty()) {
                    self.held.entry(this).or_default().push_back(Held::Signal { fence: *fence, value: *value });
                } else {
                    self.signal_now(this, *fence, *value);
                }
                self.release(false);
            }
            Call::Wait { fence, value } => {
                self.obj(*fence, seq);
                self.be.wait(this, *fence, *value);
                // victory-gpu `queue::wait`: what the queue is given next is held until the fence
                // gets there.
                if self.held.get(&this).is_some_and(|h| !h.is_empty()) || self.fence_values.get(fence).copied().unwrap_or(0) < *value {
                    self.held.entry(this).or_default().push_back(Held::Wait { fence: *fence, value: *value });
                }
            }
            Call::CopyPageMappingsRanges { .. } => {
                // victory-gpu `queue::copy_page_mappings`: what the queue holds runs first; the queue
                // holds what comes after it until it is mapped (`release`, `remap_front`).
                self.held.entry(this).or_default().push_back(Held::Remap { seq, released: None });
                self.release(false);
            }
            Call::FenceSignal { value } => {
                self.be.fence_signal(this, *value);
                let v = self.fence_values.entry(this).or_insert(0);
                *v = (*v).max(*value);
                self.release(false);
            }
            Call::Present { resources, .. } => {
                // victory-gpu: what a queue still holds at a present runs now, whatever it waits
                // for (a wait is not kept across frames).
                let t0 = crate::tick::Tick::now();
                self.release(true);
                self.be.pf("present: release what queues hold behind waits", t0);
                crate::lat::ev("present", self.stats.presents + 1, 0);
                // The presenter's blit and vkQueuePresent follow the frame's work on the submission
                // thread (`queue_call`); the renderer does not wait for it.
                self.be.flush_held();
                self.stats.presents += 1;
                for &r in resources {
                    self.obj(r, seq);
                }
                let t0 = crate::tick::Tick::now();
                self.present(resources);
                self.be.pf("present: total of present()", t0);
                crate::lat::ev("shown", self.stats.presents, 0);
                let t0 = crate::tick::Tick::now();
                crate::lat::flush();
                self.be.pf("lat: trace written (VKB_LAT)", t0);
            }
            Call::CreateSrv { resource, .. } | Call::CreateRtv { resource, .. } | Call::CreateDsv { resource, .. } => {
                if *resource != 0 {
                    self.obj(*resource, seq);
                }
            }
            Call::CreateUav { resource, counter, .. } => {
                for r in [*resource, *counter] {
                    if r != 0 {
                        self.obj(r, seq);
                    }
                }
            }
            _ => {}
        }
    }

    /// The remap at the front of `queue` (everything the queue was given before it is recorded and
    /// handed to the submission thread). A deferred one (maporder.rs) is released on the submission
    /// thread right after those submissions went to the GPU queue (so umem's bind flush waits for
    /// them), and the queue holds everything after it until the remapper is done: the console's order
    /// (40d8ca511). The renderer goes on with other queues meanwhile (not ordered against it on the
    /// console either); signals behind it, and other queues' waits on them, come after it. `all` (a
    /// present): waits for it. Whether it is done (popped).
    fn remap_front(&mut self, queue: u64, all: bool) -> bool {
        let Some(&Held::Remap { seq, released }) = self.held.get(&queue).and_then(|h| h.front()) else { return true };
        match released {
            None if crate::maporder::is_deferred(seq) => {
                let t0 = crate::tick::Tick::now();
                crate::lat::ev("rmhand", seq, 0);
                self.be.queue_call(Box::new(move || crate::maporder::release(seq)));
                self.be.pf("live: remap in queue order: handed to the submission thread", t0);
                if let Some(Held::Remap { released, .. }) = self.held.get_mut(&queue).and_then(|h| h.front_mut()) {
                    *released = Some(std::time::Instant::now());
                }
                return self.remap_front(queue, all);
            }
            None => {}
            Some(at) => {
                if !crate::maporder::is_done(seq) {
                    if !all {
                        return false;
                    }
                    let t0 = crate::tick::Tick::now();
                    if !crate::maporder::wait_done(seq) {
                        (self.log)(&format!("vkback live: ERROR page-mapping copy {seq} of queue {queue:#x} not done after 5 s; its queue goes on without it (map-order)"));
                    }
                    self.be.pf("live: remap in queue order: present waits for the remapper", t0);
                }
                let took = at.elapsed();
                crate::lat::ev("remap", seq, took.as_micros() as u64);
                crate::maporder::finished(took, |l| (self.log)(&format!("vkback live: page-mapping copy {seq} of queue {queue:#x}: {l}")));
            }
        }
        self.held.get_mut(&queue).and_then(|h| h.pop_front());
        crate::maporder::reached(seq);
        true
    }

    /// Runs what queues hold as far as it can (the renderer's idle tick: a remap may be done while no
    /// event comes, e.g. the title waits for a fence behind it).
    pub fn poll_held(&mut self) {
        if !self.held.is_empty() {
            self.release(false);
        }
    }

    fn signal_now(&mut self, queue: u64, fence: u64, value: u64) {
        self.be.signal(queue, fence, value);
        crate::lat::ev("signal", fence, self.be.submitted_serial());
        let v = self.fence_values.entry(fence).or_insert(0);
        *v = (*v).max(value);
        let serial = self.be.submitted_serial();
        if let Some(f) = self.on_signal.as_mut() {
            f(serial, fence, value);
        }
    }

    /// Whether a value wait is met: by memory, or by a bottom-of-pipe write submitted before it
    /// that the GPU has not completed yet (vkback runs one queue in submission order).
    fn value_met(&self, w: &ValueWait, done: u64) -> bool {
        if w.address == 0 {
            return true;
        }
        if let Some(&(v, serial)) = self.label_writes.get(&w.address)
            && serial > done && w.holds_for(v)
        {
            return true;
        }
        let n = if w.wide { 8 } else { 4 };
        let mut raw = [0u8; 8];
        // A value nothing can read (not CPU-mapped and not in umem's mappings, `peek_small` reads both) is
        // an address the title gave that resolves to nothing: rule 32, loud (it was silently "met" until
        // boat30-3). It still counts as met, as victory-gpu does, so the queue goes on rather than hang.
        if !peek_small(w.address, &mut raw[..n]) {
            self.value_unreadable.set(self.value_unreadable.get() + 1);
            let a = w.address;
            umem::loud::fail("vkback live: a wait value cannot be read (counted as met)", || format!("address {a:#x}, {n} bytes"));
            return true;
        }
        w.holds_for(u64::from_le_bytes(raw))
    }

    /// Whether any of the lists has a value wait not met at its place (writes earlier in the
    /// submission count, as they run before it).
    fn lists_wait(&self, lists: &[Option<Arc<Vec<Rec>>>]) -> bool {
        let done = self.be.completed_serial();
        let mut local: HashMap<u64, u64> = HashMap::new();
        for c in lists.iter().flatten().flat_map(|v| v.iter()) {
            // Only the wait and write calls matter; decoding the rest is skipped.
            if !matches!(Entry::from_u16(c.entry), Some(Entry::Write32 | Entry::Write64 | Entry::WaitValue | Entry::WaitValue64)) {
                continue;
            }
            let Ok(rec) = decode::decode_call(c.entry, c.this, &c.args) else { continue };
            match rec.call {
                Call::Write32 { address, value, .. } => {
                    local.insert(address, u64::from(value));
                }
                Call::Write64 { address, value, b: 0, .. } => {
                    local.insert(address, value);
                }
                Call::WaitValue { address, op, value } | Call::WaitValue64 { address, op, value } => {
                    let w = ValueWait { address, op, value, wide: matches!(rec.call, Call::WaitValue64 { .. }) };
                    if local.get(&address).is_some_and(|&v| w.holds_for(v)) {
                        continue;
                    }
                    if !self.value_met(&w, done) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    /// victory-gpu `queue::release_held`: runs what queues hold as far as their waits are met
    /// (`all`: all of it), each queue's in order, until nothing moves.
    fn release(&mut self, all: bool) {
        if self.held.values().all(|h| h.is_empty()) {
            return;
        }
        loop {
            let mut moved = false;
            let queues: Vec<u64> = self.held.keys().copied().collect();
            for q in queues {
                loop {
                    if matches!(self.held.get(&q).and_then(|h| h.front()), Some(Held::Remap { .. })) {
                        if !self.remap_front(q, all) {
                            break;
                        }
                        moved = true;
                        continue;
                    }
                    let done = self.be.completed_serial();
                    let ready = match self.held.get(&q).and_then(|h| h.front()) {
                        None => break,
                        Some(Held::Part { gate, .. }) => {
                            let gate = gate.clone();
                            let mut met = true;
                            for w in &gate {
                                if !self.value_met(w, done) {
                                    met = false;
                                    break;
                                }
                            }
                            if !met && all {
                                self.wait_stats.1 += 1;
                                if self.wait_stats.1 <= 8 {
                                    (self.log)(&format!("vkback live: a wait for a memory value was not met at a present: queue {q:#x} runs on ({gate:x?})"));
                                }
                            }
                            met || all
                        }
                        Some(Held::Wait { fence, value }) => all || self.fence_values.get(fence).copied().unwrap_or(0) >= *value,
                        Some(Held::Signal { .. }) => true,
                        // Handled above.
                        Some(Held::Remap { .. }) => false,
                    };
                    if !ready {
                        break;
                    }
                    moved = true;
                    match self.held.get_mut(&q).and_then(|h| h.pop_front()) {
                        Some(Held::Part { list, src, cut, .. }) => {
                            self.run_list(list, &src, cut.picks());
                            self.stats.lists_run += 1;
                            self.be.submit(q, &[list]);
                            let serial = self.be.submitted_serial();
                            for (a, v) in label_writes_of(cut.picks().map(|(i, _)| &src[i])) {
                                self.label_writes.insert(a, (v, serial));
                            }
                        }
                        Some(Held::Signal { fence, value }) => self.signal_now(q, fence, value),
                        Some(Held::Wait { .. }) | Some(Held::Remap { .. }) | None => {}
                    }
                }
            }
            if !moved {
                break;
            }
        }
        self.held.retain(|_, h| !h.is_empty());
    }

    /// The object alive now, made known to the backend on first use.
    /// Makes the object alive at `seq` in the backend if it is not yet; whether there is one.
    /// (Called for every object a list call names: no clone unless it is new.)
    fn obj(&mut self, id: u64, seq: u64) -> Option<()> {
        ensure_obj(&self.objects, &mut self.known, &mut self.created, &mut self.stats, &mut self.be, id, seq)
    }

    /// The target at `handle` from the record the call read (`records`, sent with it; the slot
    /// itself may hold another record by the time the list runs).
    fn target(&mut self, records: &[(u64, [u8; TargetRecord::SIZE])], handle: u64, depth: bool, seq: u64) -> TargetRef {
        let parsed = records.iter().find(|(h, _)| *h == handle).and_then(|(_, rec)| TargetRecord::parse(rec));
        if let Some(t) = self.trace.as_mut() {
            use std::io::Write;
            let r = parsed.as_ref().map(|r| r.resource);
            let _ = writeln!(t, "    target {handle:#x} -> {r:x?} {:?}", r.and_then(|r| self.be.image_info(r)));
        }
        match parsed {
            Some(r) => {
                self.obj(r.resource, seq);
                TargetRef { handle, resource: r.resource, desc: r.described.then_some(r.desc), depth }
            }
            None => {
                self.stats.targets_unresolved += 1;
                TargetRef { handle, resource: 0, desc: None, depth }
            }
        }
    }

    /// Runs `calls` in the order of `picks` (index, with its slot reads): a whole list, or a part
    /// of a cut one (`Cut::picks`).
    fn run_list(&mut self, list: u64, calls: &[Rec], picks: impl Iterator<Item = (usize, bool)>) {
        let t0 = crate::tick::Tick::now();
        self.run_list_inner(list, calls, picks);
        self.be.pf("live: run_list (total)", t0);
    }

    fn run_list_inner(&mut self, list: u64, calls: &[Rec], picks: impl Iterator<Item = (usize, bool)>) {
        use Stage::*;
        for (i, with_slots) in picks {
            let c = &calls[i];
            let rec = match decode::decode_call(c.entry, c.this, &c.args) {
                Ok(r) => r,
                Err(e) => {
                    // A list call that does not decode is left out (rule 32: logged and counted, not silent).
                    self.be.fail("list call record does not decode (left out)", || format!("entry {:?} this {:#x} list {list:#x} seq {}: {e:?}; args ({} bytes) {:02x?}", c.entry, c.this, c.seq, c.args.len(), &c.args[..c.args.len().min(64)]));
                    continue;
                }
            };
            self.ev_counts[5] += 1;
            if let Some(t) = self.trace.as_mut() {
                use std::io::Write;
                let mut line = format!("{list:#x} {:?}", rec.call);
                line.truncate(400);
                if let Call::SetPipeline(p) = rec.call {
                    line.push_str(&format!(" = {}", self.be.pipeline_desc(p)));
                }
                if let Call::VertexBuffers { views, .. } = &rec.call {
                    for v in views.iter().take(1) {
                        let mut b = [0u8; 96];
                        if read_self(v.address, &mut b) {
                            let f: Vec<String> = b.chunks_exact(4).map(|c| { let x = f32::from_le_bytes(c.try_into().unwrap()); format!("{x:.3}") }).collect();
                            line.push_str(&format!(" data {}", f.join(" ")));
                        }
                    }
                }
                let _ = writeln!(t, "{line}");
            }
            let seq = c.seq;
            self.be.tick(seq);
            if with_slots {
                self.slot_reads(&c.slots, seq);
            }
            let be = &mut self.be;
            match rec.call {
                Call::ListReset { allocator, pipeline } => {
                    if pipeline != 0 {
                        self.obj(pipeline, seq);
                    }
                    self.be.begin_list(list, allocator, pipeline);
                }
                Call::ListClose => be.end_list(list),
                // Companions of the plain record next to them, which carries what a replay runs (frame
                // decode.rs `Call::DispatchX`); their extra words are not decoded yet.
                Call::ListResetX(_) | Call::CopyResourceX(_) | Call::CopyTextureRegionX(_) => {}
                Call::DispatchX(raw) => {
                    let w = |i: usize| raw.get(4 * i..4 * i + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()));
                    if raw.len() >= 16 {
                        be.dispatch_x(w(0), w(1), w(2), w(3));
                    } else {
                        be.note("DispatchX shorter than its four words (dropped)", || format!("{} bytes", raw.len()));
                    }
                }
                Call::Draw { vertex_count, instance_count, start_vertex, start_instance } => be.draw(vertex_count, instance_count, start_vertex, start_instance),
                Call::DrawIndexed { index_count, instance_count, start_index, base_vertex, start_instance } => be.draw_indexed(index_count, instance_count, start_index, base_vertex, start_instance),
                Call::Dispatch { x, y, z } => be.dispatch(x, y, z),
                Call::DispatchMesh { x, y, z } => be.dispatch_mesh(x, y, z),
                Call::DispatchMeshX { groups, a, b, c } => be.dispatch_mesh_x(groups, a, b, c),
                Call::CopyBufferRegion { dst, dst_offset, src, src_offset, len } => {
                    self.obj(dst, seq);
                    self.obj(src, seq);
                    self.be.copy_buffer_region(dst, dst_offset, src, src_offset, len)
                }
                Call::CopyTextureRegion { dst, x, y, z, src, src_box } => {
                    for l in [dst, src].into_iter().flatten() {
                        self.obj(l.resource, seq);
                    }
                    self.be.copy_texture_region(dst, x, y, z, src, src_box)
                }
                Call::CopyResource { dst, src } => {
                    self.obj(dst, seq);
                    self.obj(src, seq);
                    self.be.copy_resource(dst, src)
                }
                Call::Resolve { dst, dst_sub, src, src_sub, format } => {
                    self.obj(dst, seq);
                    self.obj(src, seq);
                    self.be.resolve(dst, dst_sub, src, src_sub, format)
                }
                Call::Topology(t) => be.set_topology(t),
                Call::Viewports(v) => be.set_viewports(&v),
                Call::Scissors(r) => be.set_scissors(&r),
                Call::BlendFactor(f) => be.set_blend_factor(f),
                Call::StencilRef(r) => be.set_stencil_ref(r),
                Call::SetPipeline(p) => {
                    self.obj(p, seq);
                    self.be.set_pipeline(p)
                }
                Call::Barrier(b) => {
                    for x in &b {
                        match *x {
                            ResBarrier::Transition { resource, .. } | ResBarrier::Uav { resource } => {
                                self.obj(resource, seq);
                            }
                            ResBarrier::Aliasing { before, after } => {
                                self.obj(before, seq);
                                self.obj(after, seq);
                            }
                            ResBarrier::Other(_) => {}
                        }
                    }
                    self.be.barrier(&b)
                }
                Call::BarrierGroupsFull { groups } => {
                    for g in &groups {
                        for b in &g.barriers {
                            if let GroupBarrier::Texture { resource, .. } | GroupBarrier::Buffer { resource, .. } = *b {
                                self.obj(resource, seq);
                            }
                            if let GroupBarrier::Texture { resource, layout, .. } = *b
                                && layout[1] == 31
                            {
                                self.present_hint = Some(resource);
                            }
                        }
                    }
                    self.be.barrier_groups(&groups)
                }
                // victory-gpu record.rs records every BarrierGroups call as BarrierGroupsFull; a pointer-only
                // record reaching the live path means its barriers are lost (rule 32).
                Call::BarrierGroups { count } => self.be.fail("BarrierGroups record without its groups (barriers not run)", || format!("list {list:#x} seq {} count {count}", c.seq)),
                Call::Heaps(h) => {
                    for &x in &h {
                        self.obj(x, seq);
                    }
                    self.be.set_heaps(&h)
                }
                Call::ComputeTable { slot, handle } => be.set_root_table(Compute, slot, handle),
                Call::GraphicsTable { slot, handle } => be.set_root_table(Graphics, slot, handle),
                Call::ComputeConstant { slot, value, offset } => be.set_root_constants(Compute, slot, offset, &[value]),
                Call::GraphicsConstant { slot, value, offset } => be.set_root_constants(Graphics, slot, offset, &[value]),
                Call::ComputeConstants { slot, count, values, offset } => with_u32s_n(values, count, |s| be.set_root_constants(Compute, slot, offset, s)),
                Call::GraphicsConstants { slot, count, values, offset } => with_u32s_n(values, count, |s| be.set_root_constants(Graphics, slot, offset, s)),
                Call::ComputeView { slot, address } => be.set_root_view(Compute, slot, address),
                Call::GraphicsView { slot, address } => be.set_root_view(Graphics, slot, address),
                Call::IndexBuffer(v) => be.set_index_buffer(v),
                Call::VertexBuffers { start, views, .. } => be.set_vertex_buffers(start, &views),
                Call::Targets { count, handles, single, depth } => {
                    let given = if single && !handles.is_empty() { count as usize } else { (count as usize).min(handles.len()) };
                    if given > 8 {
                        crate::listrec::beyond_d3d12("more than D3D12's 8 render targets", || format!("{given} targets; the first 8 kept"));
                    }
                    let n = given.min(8);
                    let mut rts = [TargetRef { handle: 0, resource: 0, desc: None, depth: false }; 8];
                    for (i, slot) in rts[..n].iter_mut().enumerate() {
                        let h = if single { handles[0] + i as u64 * 128 } else { handles[i] };
                        *slot = self.target(&c.targets, h, false, seq);
                    }
                    let d = depth.map(|h| self.target(&c.targets, h, true, seq));
                    self.be.set_targets(&rts[..n], d)
                }
                Call::ClearRtv { handle, color, rects } => {
                    let t = self.target(&c.targets, handle, false, seq);
                    self.be.clear_rtv(t, color, &rects)
                }
                Call::ClearDsv { handle, flags, depth, stencil, rects } => {
                    let t = self.target(&c.targets, handle, true, seq);
                    self.be.clear_dsv(t, flags, depth, stencil, &rects)
                }
                Call::ExecuteIndirect { signature, max, args, offset, count, count_offset } => {
                    self.obj(signature, seq);
                    self.obj(args, seq);
                    self.obj(count, seq);
                    self.be.execute_indirect(signature, max, args, offset, count, count_offset)
                }
                Call::CopyMemory { dst, src, len, flags } => be.copy_memory(dst, src, len, flags),
                Call::DepthBounds { min, max } => be.set_depth_bounds(min, max),
                Call::Write32 { address, value, .. } => be.write_value(address, u64::from(value), 32),
                Call::Write64 { address, value, b: flags, .. } => {
                    // Flag 1: the GPU timestamp (100 MHz), 2: the system timestamp (the title's
                    // QPC, 10 MHz). Written now, and again by the CPU once the GPU has run the list
                    // (`stamps`), as the D3D12 path writes them when the list has run.
                    let v = match flags {
                        1 => gpu_clock(),
                        2 => system_clock(),
                        _ => value,
                    };
                    be.write_value(address, v, 64);
                    if flags == 1 || flags == 2 {
                        be.stamps.push((address, flags as u8, 1, 8));
                    }
                }
                Call::WaitValue { address, op, value } => be.wait_value(address, op, value, 32),
                Call::WaitValue64 { address, op, value } => be.wait_value(address, op, value, 64),
                Call::QueryMark { heap, a, b } => be.query_mark(heap, a, b),
                Call::ResolveQueries { heap, kind, first, count, buffer, offset } => {
                    self.obj(buffer, seq);
                    self.be.gpu_clock = gpu_clock();
                    self.be.resolve_queries(heap, kind, first, count, buffer, offset)
                }
                Call::Sync { a, b, c, d } => be.sync(a, b, c, d),
                Call::AllocateUpload { size, alignment, address } => be.allocate_upload(size, alignment, address),
                other => {
                    // A list call this match does not run (rule 32: was a silent `_ => {}`).
                    be.fail("list call not handled by the live path (left out)", || {
                        let mut d = format!("list {list:#x} seq {}: {other:?}", c.seq);
                        d.truncate(400);
                        d
                    })
                }
            }
        }
    }
}

/// The GPU clock as the D3D12 path keeps it: 100 MHz ticks since the clock was first read.
pub fn gpu_clock() -> u64 {
    static START: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let now = monotonic_ns();
    (now - *START.get_or_init(|| now)) / 10
}

/// The title's QueryPerformanceCounter: Wine counts CLOCK_MONOTONIC_RAW in 100 ns ticks.
pub fn system_clock() -> u64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC_RAW, &mut t) };
    t.tv_sec as u64 * 10_000_000 + t.tv_nsec as u64 / 100
}


fn monotonic_ns() -> u64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) };
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

/// Root constant words of a call (at most D3D12's 64 per parameter): `f` gets them from a stack
/// buffer. More is refused loudly and the call dropped (`listrec::beyond_d3d12`), never cut short.
#[inline]
fn with_u32s_n(b: &[u8], n: u32, f: impl FnOnce(&[u32])) {
    let k = (n as usize).min(b.len() / 4);
    if k > crate::listrec::ROOT_SLOTS {
        crate::listrec::beyond_d3d12("root constants past D3D12's 64 words", || format!("{k} words in one call (dropped)"));
        return;
    }
    let mut buf = [0u32; crate::listrec::ROOT_SLOTS];
    for (w, c) in buf.iter_mut().zip(b.chunks_exact(4).take(k)) {
        *w = u32::from_le_bytes(c.try_into().unwrap());
    }
    f(&buf[..k]);
}

/// The texture provider: description from the CREATE event, contents detiled from title memory now.
fn provide(meta: &Mutex<HashMap<u64, ResMeta>>, k: &TexKey) -> Option<(TextureInfo, Option<Vec<u8>>)> {
    let (desc, address) = match k {
        TexKey::Object(id) => {
            let m = *umem::lockwait::lock(meta).unwrap().get(id)?;
            (m.desc, m.address)
        }
        TexKey::Placed { address, desc } => {
            let mut b = [0u8; 56];
            for (i, w) in desc.iter().enumerate() {
                b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            (ResourceDesc::parse(&b)?, Some(*address))
        }
    };
    let info = match (k, address) {
        // Placed textures come and go by the thousand with a few descriptions: the layout is built
        // once per description (1.3 ms each in tex-r13) and moved to the new address.
        (TexKey::Placed { desc: words, .. }, Some(at)) if at != 0 => {
            static INFOS: Mutex<Option<HashMap<[u32; 14], TextureInfo>>> = Mutex::new(None);
            let mut m = umem::lockwait::lock(&INFOS).unwrap_or_else(|e| e.into_inner());
            let m = m.get_or_insert_with(HashMap::new);
            let mut info = match m.get(words) {
                Some(i) => i.clone(),
                None => {
                    let i = TextureInfo::build(*k, desc, address, None, 0)?;
                    if m.len() >= 4096 {
                        m.clear();
                    }
                    m.insert(*words, i.clone());
                    i
                }
            };
            info.key = *k;
            info.address = address;
            if let texture::Source::TitleMemory { tiled_bytes, .. } = info.source {
                info.source = texture::Source::TitleMemory { address: at, tiled_bytes };
            }
            info
        }
        _ => TextureInfo::build(*k, desc, address, None, 0)?,
    };
    let contents = match info.source {
        texture::Source::TitleMemory { address, tiled_bytes } if tiled_bytes < (1 << 30) => {
            // umem memory: the GPU fills it (never a CPU read of VRAM or write-combined GTT, and
            // from GTT the GPU's detile is also far cheaper than the CPU's).
            if UMEM.get().is_some_and(|m| !m.kinds_in(address as usize, tiled_bytes).is_empty()) {
                return Some((info, None));
            }
            let mut tiled = vec![0u8; tiled_bytes as usize];
            if !read_self(address, &mut tiled) {
                return Some((info, None));
            }
            // (No "unchanged" shortcut keyed by the object: ids come back for new objects, whose
            // first upload must not be skipped. The refresh compares hashes itself.)
            info.detile_counted(&tiled)
        }
        _ => None,
    };
    Some((info, contents))
}


/// Makes `id` known to `be` at `seq` if not yet present; separated from `Live::obj` so
/// `slot_reads_inner` can split field borrows while `resolved` borrows `Live::table`.
fn ensure_obj(
    objects: &ObjectTable,
    known: &mut crate::fx::FxSet<u64>,
    created: &mut crate::fx::FxSet<(u64, u64)>,
    stats: &mut LiveStats,
    be: &mut VulkanBackend,
    id: u64,
    seq: u64,
) -> Option<()> {
    if id == 0 {
        return None;
    }
    // Made in the backend and not gone since: the common case, one Fx lookup.
    if known.contains(&id) {
        return Some(());
    }
    let o = objects.get(id, seq)?;
    let made_at = o.created;
    if !created.contains(&(id, o.created)) {
        let o = o.clone();
        created.insert((id, o.created));
        if let Kind::Resource(r) = &o.kind
            && r.desc.is_some_and(|d| !d.is_buffer())
        {
            stats.textures_uploaded += 1;
        }
        be.create_object(&o);
    }
    if o_latest_alive(objects, id, made_at) {
        known.insert(id);
    }
    Some(())
}

/// Whether the latest object of `id` is the one made at `created` and not gone.
fn o_latest_alive(objects: &ObjectTable, id: u64, created: u64) -> bool {
    objects.latest(id).is_some_and(|o| o.gone.is_none() && o.created == created)
}

fn label_writes_of<'a>(calls: impl Iterator<Item = &'a Rec>) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = vec![];
    for c in calls {
        if !matches!(Entry::from_u16(c.entry), Some(Entry::Write32 | Entry::Write64)) {
            continue;
        }
        let Ok(rec) = decode::decode_call(c.entry, c.this, &c.args) else { continue };
        let w = match rec.call {
            Call::Write32 { address, value, .. } => (address, u64::from(value)),
            Call::Write64 { address, value, b: 0, .. } => (address, value),
            _ => continue,
        };
        out.retain(|x| x.0 != w.0);
        out.push(w);
    }
    out
}
