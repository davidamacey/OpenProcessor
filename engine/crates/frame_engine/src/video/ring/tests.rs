//! The ring's rules against simulated streams (plan 06b section 9.2, tests 3 and 4): each stream
//! is a thread that runs its queued work in order, an event is a flag set when its stream reaches
//! it, and the writer's wait for a fence is a barrier queued on the writer's stream: the CUDA
//! model the ring relies on (in-order streams, cross-stream order only through events).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use proptest::prelude::*;

use super::*;

// -- simulated streams ---------------------------------------------------------------------------

type Work = Box<dyn FnOnce() + Send>;

/// A stream: a thread running its queued work in order.
struct SimStream {
    tx: Mutex<Option<mpsc::Sender<Work>>>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl SimStream {
    fn new() -> Arc<Self> {
        let (tx, rx) = mpsc::channel::<Work>();
        let worker = std::thread::spawn(move || {
            for work in rx {
                work();
            }
        });
        Arc::new(Self {
            tx: Mutex::new(Some(tx)),
            worker: Mutex::new(Some(worker)),
        })
    }

    fn enqueue(&self, work: impl FnOnce() + Send + 'static) {
        if let Some(tx) = self.tx.lock().expect("stream").as_ref() {
            tx.send(Box::new(work)).expect("the stream runs");
        }
    }

    /// An event recorded after everything queued so far.
    fn record(&self) -> SimEvent {
        let done = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&done);
        self.enqueue(move || flag.store(true, Ordering::SeqCst));
        SimEvent(done)
    }

    /// The host waits for everything queued so far.
    fn synchronize(&self) {
        let (tx, rx) = mpsc::channel();
        self.enqueue(move || {
            let _ = tx.send(());
        });
        rx.recv().expect("the stream ran");
    }
}

impl Drop for SimStream {
    fn drop(&mut self) {
        drop(self.tx.lock().expect("stream").take());
        let worker = self.worker.lock().expect("stream").take();
        if let Some(w) = worker {
            w.join().expect("the stream's thread");
        }
    }
}

#[derive(Clone)]
struct SimEvent(Arc<AtomicBool>);

impl Fence for SimEvent {
    fn is_complete(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }

    fn wait_host(&self) -> Result<(), RingError> {
        self.wait();
        Ok(())
    }
}

impl SimEvent {
    fn wait(&self) {
        while !self.is_complete() {
            std::thread::yield_now();
        }
    }
}

/// A shown frame: words the convert writes and the reader checks.
struct SimBuf(Vec<AtomicU64>);

const WORDS: usize = 64;

/// Slots on the host, written on a simulated prep stream.
struct SimSlots {
    prep: Arc<SimStream>,
    drop_fences: bool,
}

impl SlotMemory for SimSlots {
    type Buf = Arc<SimBuf>;
    type Fence = SimEvent;
    type Charge = ();

    fn alloc(&self, _size: FrameSize) -> Result<Self::Buf, RingError> {
        Ok(Arc::new(SimBuf(
            (0..WORDS).map(|_| AtomicU64::new(0)).collect(),
        )))
    }

    fn slot_bytes(&self, size: FrameSize) -> usize {
        rgb_bytes(size)
    }

    fn limit(&self) -> usize {
        usize::MAX
    }

    fn charge(&self, _bytes: usize) -> Result<(), RingError> {
        Ok(())
    }

    fn order_writer_after(&self, fences: &[SimEvent]) -> Result<(), RingError> {
        if self.drop_fences {
            return Ok(());
        }
        let fences = fences.to_vec();
        self.prep
            .enqueue(move || fences.iter().for_each(SimEvent::wait));
        Ok(())
    }
}

const SIZE: FrameSize = FrameSize {
    width: 8,
    height: 8,
};

fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// How the simulated tracker hands its use of a slot back.
#[derive(Clone, Copy)]
enum Reader {
    /// It records an event after its read and releases with it.
    Fenced,
    /// It waits for its stream before it releases (`HostComplete`).
    HostWaits,
    /// It releases `HostComplete` before its read ended: the contract broken.
    HostReturnsEarly,
}

/// Frames through a ring of three slots; the tracker reads each slot on its own stream with a
/// random delay and checks the frame's words at the start and the end of its read. The count of
/// reads that saw the slot change.
fn torn_reads(frames: u64, drop_fences: bool, reader: Reader) -> u64 {
    let prep = SimStream::new();
    let memory = Arc::new(SimSlots {
        prep: Arc::clone(&prep),
        drop_fences,
    });
    let progress = Arc::new(Progress::default());
    let (ring, releaser) = Ring::new(memory, 3, SIZE, Arc::clone(&progress)).expect("ring");
    let torn = Arc::new(AtomicU64::new(0));
    let (tx, rx) = mpsc::sync_channel::<(u64, Lease<SimSlots>)>(2);
    std::thread::scope(|s| {
        let torn = Arc::clone(&torn);
        let progress = Arc::clone(&progress);
        s.spawn(move || {
            let trk = SimStream::new();
            let mut seed = 0x9E37_79B9_7F4A_7C15u64;
            for (k, mut lease) in rx {
                let buf = Arc::clone(lease.buf());
                let delay = xorshift(&mut seed) % 200;
                let torn = Arc::clone(&torn);
                trk.enqueue(move || {
                    let start = buf.0.iter().all(|w| w.load(Ordering::SeqCst) == k);
                    std::thread::sleep(Duration::from_micros(delay));
                    let end = buf.0.iter().all(|w| w.load(Ordering::SeqCst) == k);
                    if !(start && end) {
                        torn.fetch_add(1, Ordering::SeqCst);
                    }
                });
                match reader {
                    Reader::Fenced => lease.add_reader(Release::After(trk.record())),
                    Reader::HostWaits => {
                        trk.synchronize();
                        lease.add_reader(Release::HostComplete(HostContract::StillEncodeReturned));
                    }
                    Reader::HostReturnsEarly => {
                        lease.add_reader(Release::HostComplete(HostContract::StillEncodeReturned));
                    }
                }
                lease.release();
                progress.bump();
            }
            trk.synchronize();
            drop(releaser);
        });
        let halt = Halt::new(Box::new(|| None));
        for k in 1..=frames {
            let mut writing = ring
                .take(SIZE, Duration::from_secs(10), &halt)
                .expect("a slot");
            let buf = Arc::clone(writing.buf_mut());
            prep.enqueue(move || buf.0.iter().for_each(|w| w.store(k, Ordering::SeqCst)));
            // the convert's completion, as the sink waits for it before the decoder unmaps
            prep.synchronize();
            tx.send((k, writing.shown())).expect("the tracker runs");
        }
        drop(tx);
    });
    torn.load(Ordering::SeqCst)
}

#[test]
fn a_convert_never_changes_a_slot_while_the_tracker_reads_it() {
    assert_eq!(torn_reads(10_000, false, Reader::Fenced), 0);
    assert_eq!(torn_reads(2_000, false, Reader::HostWaits), 0);
}

/// The red proofs of the race test: it must see a torn read when the ring's guarantee is broken.
#[test]
fn the_race_test_sees_a_ring_that_drops_its_fences_or_a_reader_that_returns_early() {
    assert!(
        torn_reads(2_000, true, Reader::Fenced) > 0,
        "dropping the fences must tear a read"
    );
    assert!(
        torn_reads(2_000, false, Reader::HostReturnsEarly) > 0,
        "a HostComplete release before the read ended must tear a read"
    );
}

// -- the model test ------------------------------------------------------------------------------

/// The order of the calls that matter to a free, written by the mock, its buffers and its fences.
type Calls = Arc<Mutex<Vec<&'static str>>>;

/// A fence the test completes by hand; with `host`, its host wait is logged and may fail.
#[derive(Clone)]
struct HandFence {
    id: u64,
    done: Arc<AtomicBool>,
    host: Option<(Calls, bool)>,
}

impl Fence for HandFence {
    fn is_complete(&self) -> bool {
        self.done.load(Ordering::SeqCst)
    }

    fn wait_host(&self) -> Result<(), RingError> {
        let Some((calls, fails)) = &self.host else {
            return Ok(());
        };
        calls.lock().expect("calls").push("wait");
        if *fails {
            return Err(RingError::Device("the wait failed".into()));
        }
        Ok(())
    }
}

/// A buffer the mock counts while it lives.
struct MockBuf {
    id: u64,
    live: Arc<AtomicUsize>,
    calls: Calls,
}

impl Drop for MockBuf {
    fn drop(&mut self) {
        self.calls.lock().expect("calls").push("free");
        self.live.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Records every call, refuses allocations past a byte cap, and fails the test when called with
/// the ring's lock held.
struct Mock {
    next: AtomicU64,
    live: Arc<AtomicUsize>,
    cap: AtomicUsize,
    held: AtomicUsize,
    ordered: Mutex<BTreeSet<u64>>,
    ring: Mutex<Weak<Shared<Self>>>,
    under_lock: AtomicBool,
    /// Refuse to order the writer after any fence.
    refuse_order: AtomicBool,
    calls: Calls,
}

impl Mock {
    fn new(cap: usize) -> Arc<Self> {
        Arc::new(Self {
            next: AtomicU64::new(1),
            live: Arc::new(AtomicUsize::new(0)),
            cap: AtomicUsize::new(cap),
            held: AtomicUsize::new(0),
            ordered: Mutex::new(BTreeSet::new()),
            ring: Mutex::new(Weak::new()),
            under_lock: AtomicBool::new(false),
            refuse_order: AtomicBool::new(false),
            calls: Calls::default(),
        })
    }

    fn check_unlocked(&self) {
        if let Some(shared) = self.ring.lock().expect("mock").upgrade()
            && shared.state.try_lock().is_err()
        {
            self.under_lock.store(true, Ordering::SeqCst);
        }
    }
}

impl SlotMemory for Mock {
    type Buf = MockBuf;
    type Fence = HandFence;
    type Charge = ();

    fn alloc(&self, size: FrameSize) -> Result<MockBuf, RingError> {
        self.check_unlocked();
        let bytes = rgb_bytes(size);
        let held = self.live.load(Ordering::SeqCst) * bytes;
        if held + bytes > self.cap.load(Ordering::SeqCst) {
            return Err(RingError::Busy("the mock's cap".into()));
        }
        self.live.fetch_add(1, Ordering::SeqCst);
        self.held
            .fetch_max(self.live.load(Ordering::SeqCst), Ordering::SeqCst);
        Ok(MockBuf {
            id: self.next.fetch_add(1, Ordering::SeqCst),
            live: Arc::clone(&self.live),
            calls: Arc::clone(&self.calls),
        })
    }

    fn slot_bytes(&self, size: FrameSize) -> usize {
        rgb_bytes(size)
    }

    fn limit(&self) -> usize {
        usize::MAX
    }

    fn charge(&self, _bytes: usize) -> Result<(), RingError> {
        Ok(())
    }

    fn order_writer_after(&self, fences: &[HandFence]) -> Result<(), RingError> {
        self.check_unlocked();
        if self.refuse_order.load(Ordering::SeqCst) {
            self.calls.lock().expect("calls").push("order refused");
            return Err(RingError::Device("the card refused the wait".into()));
        }
        self.ordered
            .lock()
            .expect("mock")
            .extend(fences.iter().map(|f| f.id));
        Ok(())
    }
}

#[derive(Debug, Clone)]
enum Op {
    Take { big: bool },
    Shown { pick: usize },
    DropWriting { pick: usize },
    Reader { pick: usize, fenced: bool },
    Release { pick: usize },
    DropLease { pick: usize },
    Complete { pick: usize },
    Target(usize),
    Close,
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        4 => any::<bool>().prop_map(|big| Op::Take { big }),
        3 => any::<usize>().prop_map(|pick| Op::Shown { pick }),
        1 => any::<usize>().prop_map(|pick| Op::DropWriting { pick }),
        3 => (any::<usize>(), any::<bool>()).prop_map(|(pick, fenced)| Op::Reader { pick, fenced }),
        3 => any::<usize>().prop_map(|pick| Op::Release { pick }),
        1 => any::<usize>().prop_map(|pick| Op::DropLease { pick }),
        2 => any::<usize>().prop_map(|pick| Op::Complete { pick }),
        1 => (1usize..6).prop_map(Op::Target),
        1 => Just(Op::Close),
    ]
}

fn pick<T>(items: &mut Vec<T>, i: usize) -> Option<T> {
    (!items.is_empty()).then(|| items.remove(i % items.len()))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn the_ring_keeps_its_rules_under_any_sequence(ops in prop::collection::vec(op(), 1..120)) {
        let small = FrameSize { width: 4, height: 4 };
        let big = FrameSize { width: 8, height: 4 };
        let mock = Mock::new(rgb_bytes(big) * 12);
        let (ring, releaser) =
            Ring::new(Arc::clone(&mock), 3, small, Arc::new(Progress::default())).expect("ring");
        *mock.ring.lock().expect("mock") = Arc::downgrade(&ring.shared);
        let halt = Halt::new(Box::new(|| None));
        let mut writing: Vec<Writing<Mock>> = Vec::new();
        let mut leases: Vec<Lease<Mock>> = Vec::new();
        let mut fences: Vec<HandFence> = Vec::new();
        // the After fences of each buffer's last release, which must be ordered before its reuse
        let mut owed: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        let mut gone: BTreeSet<u64> = BTreeSet::new();
        let mut all_fences: BTreeSet<u64> = BTreeSet::new();
        let mut next_fence = 1;
        let mut closed = false;
        let mut size = small;
        for op in ops {
            let mut took = false;
            match op {
                Op::Take { big: b } => {
                    let want = if b { big } else { small };
                    match ring.take(want, Duration::ZERO, &halt) {
                        Ok(mut w) => {
                            prop_assert!(!closed, "a closed ring gives no slot");
                            size = want;
                            let id = w.buf_mut().id;
                            prop_assert!(!gone.contains(&id), "a retired buffer came back");
                            let ordered = mock.ordered.lock().expect("mock").clone();
                            for f in owed.remove(&id).unwrap_or_default() {
                                prop_assert!(ordered.contains(&f), "rule 1: fence {f} not ordered");
                            }
                            writing.push(w);
                            took = true;
                        }
                        Err(RingError::Closed) => prop_assert!(closed),
                        Err(RingError::Stalled(_) | RingError::Busy(_)) => {}
                        Err(e) => prop_assert!(false, "{e}"),
                    }
                }
                Op::Shown { pick: i } => {
                    if let Some(w) = pick(&mut writing, i) {
                        leases.push(w.shown());
                    }
                }
                Op::DropWriting { pick: i } => drop(pick(&mut writing, i)),
                Op::Reader { pick: i, fenced } => {
                    if !leases.is_empty() {
                        let n = leases.len();
                        let lease = &mut leases[i % n];
                        if fenced {
                            let f = HandFence { id: next_fence, done: Arc::new(AtomicBool::new(false)), host: None };
                            next_fence += 1;
                            all_fences.insert(f.id);
                            fences.push(f.clone());
                            lease.add_reader(Release::After(f));
                        } else {
                            lease.add_reader(Release::HostComplete(HostContract::StillEncodeReturned));
                        }
                    }
                }
                Op::Release { pick: i } => {
                    if let Some(lease) = pick(&mut leases, i) {
                        let id = lease.buf().id;
                        owed.insert(id, lease.fences.iter().map(|f| f.id).collect());
                        lease.release();
                    }
                }
                Op::DropLease { pick: i } => {
                    if let Some(lease) = pick(&mut leases, i) {
                        gone.insert(lease.buf().id);
                        drop(lease);
                    }
                }
                Op::Complete { pick: i } => {
                    if let Some(f) = pick(&mut fences, i) {
                        f.done.store(true, Ordering::SeqCst);
                    }
                }
                Op::Target(n) => ring.set_target(n),
                Op::Close => {
                    ring.close();
                    closed = true;
                }
            }
            let stats = ring.stats();
            let s = ring.shared.lock();
            let current = s.slots.iter().filter(|x| x.size() == Some(size)).count();
            let free = s
                .slots
                .iter()
                .filter(|x| matches!(x, Slot::Free { size: f, .. } if *f == size))
                .count();
            // above the target (it was lowered while slots were held) no slot is free: each
            // retires as it comes back, and a take never grows there
            prop_assert!(
                current <= s.target.max(1) || free == 0,
                "{current} slots of the current size, {free} free, target {}",
                s.target
            );
            if took {
                prop_assert!(current <= s.target.max(1), "a take grew past the target {}", s.target);
            }
            drop(s);
            prop_assert_eq!(stats.slots, stats.free + stats.held);
            prop_assert!(!mock.under_lock.load(Ordering::SeqCst), "the memory was called under the ring's lock");
        }
        drop(writing);
        drop(leases);
        drop(releaser);
        drop(ring);
        prop_assert_eq!(mock.live.load(Ordering::SeqCst), 0, "every buffer is gone after teardown");
        let ordered = mock.ordered.lock().expect("mock").clone();
        prop_assert!(all_fences.is_subset(&ordered), "every fence was ordered before its free");
    }
}

#[test]
fn a_size_change_keeps_the_old_slots_until_they_come_back_and_counts_the_peak() {
    let small = FrameSize {
        width: 4,
        height: 4,
    };
    let big = FrameSize {
        width: 8,
        height: 4,
    };
    let mock = Mock::new(1 << 20);
    let (ring, _releaser) =
        Ring::new(Arc::clone(&mock), 3, small, Arc::new(Progress::default())).expect("ring");
    let halt = Halt::new(Box::new(|| None));
    let held = ring
        .take(small, Duration::ZERO, &halt)
        .expect("a slot")
        .shown();
    let new = ring
        .take(big, Duration::ZERO, &halt)
        .expect("a new-size slot");
    let stats = ring.stats();
    assert_eq!((stats.slots, stats.held, stats.free), (2, 2, 0));
    // the free old-size slots retired at once; the held one coexists with the new one
    assert_eq!(stats.bytes, rgb_bytes(small) + rgb_bytes(big));
    assert_eq!(stats.bytes_peak, (3 * rgb_bytes(small)).max(stats.bytes));
    held.release();
    drop(new);
    assert_eq!(
        ring.stats().slots,
        1,
        "the old-size slot retired when it came back"
    );
    assert_eq!(mock.live.load(Ordering::SeqCst), 1);
}

#[test]
fn growth_the_pool_refuses_keeps_the_size_and_is_counted() {
    let size = FrameSize {
        width: 4,
        height: 4,
    };
    let mock = Mock::new(3 * rgb_bytes(size));
    let (ring, _releaser) =
        Ring::new(Arc::clone(&mock), 3, size, Arc::new(Progress::default())).expect("ring");
    ring.set_target(5);
    let halt = Halt::new(Box::new(|| None));
    let held: Vec<_> = (0..3)
        .map(|_| ring.take(size, Duration::ZERO, &halt).expect("a slot"))
        .collect();
    assert!(matches!(
        ring.take(size, Duration::ZERO, &halt),
        Err(RingError::Stalled(_))
    ));
    assert_eq!(ring.stats().growth_refused, 1);
    assert_eq!(ring.stats().slots, 3);
    drop(held);
}

#[test]
fn close_wakes_a_waiting_take_and_a_halt_stops_it() {
    let size = FrameSize {
        width: 4,
        height: 4,
    };
    let mock = Mock::new(1 << 20);
    let (ring, releaser) =
        Ring::new(Arc::clone(&mock), 1, size, Arc::new(Progress::default())).expect("ring");
    let halt = Halt::new(Box::new(|| None));
    let held = ring.take(size, Duration::ZERO, &halt).expect("a slot");
    std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_millis(30));
            releaser.close();
        });
        let started = std::time::Instant::now();
        assert!(matches!(
            ring.take(size, Duration::from_secs(10), &halt),
            Err(RingError::Closed)
        ));
        assert!(started.elapsed() < Duration::from_secs(1));
    });
    drop(held);
    let (ring, _releaser) = Ring::new(mock, 1, size, Arc::new(Progress::default())).expect("ring");
    let flag = Arc::new(AtomicBool::new(false));
    let set = Arc::clone(&flag);
    let halt = Halt::new(Box::new(move || {
        set.load(Ordering::SeqCst)
            .then_some(crate::video::stage::StopCause::Cancelled)
    }));
    let held = ring.take(size, Duration::ZERO, &halt).expect("a slot");
    flag.store(true, Ordering::SeqCst);
    assert!(matches!(
        ring.take(size, Duration::from_secs(10), &halt),
        Err(RingError::Halted)
    ));
    drop(held);
}

/// Plan 06b test 5: a ring of one slot, a reader that stalls and then resumes, and one writer
/// that shows 20 frames in a row (one decode call's backlog): all 20 in order, never a second slot.
#[test]
fn a_ring_of_one_slot_waits_for_a_stalled_reader_and_shows_every_frame_in_order() {
    let mock = Mock::new(1 << 20);
    let progress = Arc::new(Progress::default());
    let (ring, releaser) =
        Ring::new(Arc::clone(&mock), 1, SIZE, Arc::clone(&progress)).expect("ring");
    let (tx, rx) = mpsc::sync_channel::<(u64, Lease<Mock>)>(1);
    let order = std::thread::scope(|s| {
        let reader = s.spawn(move || {
            let mut order = Vec::new();
            for (k, lease) in rx {
                if k == 5 {
                    std::thread::sleep(Duration::from_millis(100));
                }
                order.push(k);
                lease.release();
                progress.bump();
            }
            drop(releaser);
            order
        });
        let halt = Halt::new(Box::new(|| None));
        for k in 0..20 {
            let writing = ring
                .take(SIZE, Duration::from_secs(10), &halt)
                .expect("a slot");
            assert!(ring.stats().slots <= 1, "frame {k}: a second slot");
            tx.send((k, writing.shown())).expect("the reader runs");
        }
        drop(tx);
        reader.join().expect("reader")
    });
    assert_eq!(order, (0..20).collect::<Vec<_>>());
    assert_eq!(mock.held.load(Ordering::SeqCst), 1, "one buffer ever");
}

// -- a free the card could not order ---------------------------------------------------------------

/// A ring of one slot of `SIZE` whose slot came back with one fence, whose host wait `host_wait_fails`
/// makes fail: free, to be taken again or retired.
fn ring_with_a_fenced_free_slot(
    mock: &Arc<Mock>,
    host_wait_fails: bool,
) -> (Ring<Mock>, Releaser<Mock>) {
    let (ring, releaser) =
        Ring::new(Arc::clone(mock), 1, SIZE, Arc::new(Progress::default())).expect("ring");
    let halt = Halt::new(Box::new(|| None));
    let mut lease = ring
        .take(SIZE, Duration::ZERO, &halt)
        .expect("a slot")
        .shown();
    lease.add_reader(Release::After(HandFence {
        id: 1,
        done: Arc::new(AtomicBool::new(false)),
        host: Some((Arc::clone(&mock.calls), host_wait_fails)),
    }));
    lease.release();
    (ring, releaser)
}

fn calls_of(mock: &Mock) -> Vec<&'static str> {
    mock.calls.lock().expect("calls").clone()
}

#[test]
fn a_slot_whose_readers_the_card_cannot_order_is_freed_only_after_the_host_waited_for_them() {
    let mock = Mock::new(rgb_bytes(SIZE) * 4);
    let (ring, _releaser) = ring_with_a_fenced_free_slot(&mock, false);
    mock.refuse_order.store(true, Ordering::SeqCst);
    let halt = Halt::new(Box::new(|| None));
    assert!(matches!(
        ring.take(SIZE, Duration::ZERO, &halt),
        Err(RingError::Device(_))
    ));
    assert_eq!(
        calls_of(&mock),
        ["order refused", "order refused", "wait", "free"]
    );
}

#[test]
fn a_slot_whose_readers_cannot_be_ordered_or_waited_for_is_leaked_not_freed() {
    let mock = Mock::new(rgb_bytes(SIZE) * 4);
    let (ring, releaser) = ring_with_a_fenced_free_slot(&mock, true);
    mock.refuse_order.store(true, Ordering::SeqCst);
    let halt = Halt::new(Box::new(|| None));
    assert!(ring.take(SIZE, Duration::ZERO, &halt).is_err());
    drop((ring, releaser));
    assert_eq!(
        calls_of(&mock),
        ["order refused", "order refused", "wait"],
        "no free"
    );
    assert_eq!(mock.live.load(Ordering::SeqCst), 1, "the buffer is kept");
}

#[test]
fn a_retired_slot_the_card_cannot_order_is_freed_only_after_the_host_waited_for_it() {
    let mock = Mock::new(rgb_bytes(SIZE) * 8);
    let (ring, _releaser) = ring_with_a_fenced_free_slot(&mock, false);
    mock.refuse_order.store(true, Ordering::SeqCst);
    let halt = Halt::new(Box::new(|| None));
    let bigger = FrameSize {
        width: 16,
        height: 8,
    };
    ring.take(bigger, Duration::ZERO, &halt)
        .expect("a slot of the new size; the old one retires");
    assert_eq!(calls_of(&mock), ["order refused", "wait", "free"]);
}

#[test]
fn a_teardown_the_card_cannot_order_frees_after_the_host_waited_and_leaks_when_it_cannot() {
    for (host_wait_fails, want, live) in [
        (false, vec!["order refused", "wait", "free"], 0),
        (true, vec!["order refused", "wait"], 1),
    ] {
        let mock = Mock::new(rgb_bytes(SIZE) * 4);
        let (ring, releaser) = ring_with_a_fenced_free_slot(&mock, host_wait_fails);
        mock.refuse_order.store(true, Ordering::SeqCst);
        drop((ring, releaser));
        assert_eq!(calls_of(&mock), want, "host wait fails: {host_wait_fails}");
        assert_eq!(mock.live.load(Ordering::SeqCst), live);
    }
}
