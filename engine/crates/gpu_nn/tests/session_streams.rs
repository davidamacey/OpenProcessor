//! The device session of plan 06, lane B2, on a real card: a model that overflows FP16 for one
//! image of a batch reruns that image alone in FP32 and leaves the others their FP16 bytes; only
//! the session's own precision is captured at load, and nothing after; a hand-off still pending on
//! one session's stream does not delay a batch of another.
//!
//! Pending wave run on the card the wave books: needs `--features kernels` with the `convmma` area
//! built, a card of compute capability 8.0 or newer and `CUDAKIT_REQUIRE_GPU=1`; without the switch
//! every test returns at once.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test session_streams`

use std::ffi::c_void;
use std::sync::mpsc::channel;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use cudakit::cudarc::driver::{DevicePtr, result};
use gpu_nn::kernels::{NnRuntime, Options, open_runtime};
use gpu_nn::net::cuda::{
    Consumed, DeviceSource, Model, PrecisionSessions, ReadyEvent, Started, session_arena_bytes,
};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::heads::Softmax;
use gpu_nn::net::tune::{Tiles, TuneTable};
use gpu_nn::net::{
    BufferDesc, BufferId, Conv, ConvKind, FirstConv, Pool, Program, ProgramInput, Step, View,
    WeightDesc, WeightId,
};
use gpu_nn::shape::Activation;
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};

const MAX_BATCH: usize = 5;
const IMAGE: usize = 3 * 8 * 8;

/// One primary context serves every test of the process, and the hand-off test holds a stream back
/// with a blocking host function: the tests of this file run one at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

struct Card {
    _turn: std::sync::MutexGuard<'static, ()>,
    /// The runtime whose context the weight store shares, like the engine's.
    runtime: Arc<NnRuntime>,
    store: WeightStore<CudaDevice>,
}

fn card() -> Option<Card> {
    if std::env::var_os("CUDAKIT_REQUIRE_GPU").is_none_or(|v| v != "1") {
        eprintln!("skipping: set CUDAKIT_REQUIRE_GPU=1 to run GPU tests");
        return None;
    }
    let turn = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let runtime = Arc::new(open_runtime(0, Options::default()).expect("the kernel runtime"));
    let dev = Arc::new(
        CudaDevice::open_on(&selected, runtime.gpu().context().clone()).expect("the device"),
    );
    let (_, total) = gpu_runtime::VramProbe::mem_info(dev.as_ref()).expect("memory");
    let gov = Arc::new(
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: total / 2,
                headroom_bytes: 0,
                reserved_external_bytes: 0,
            },
            dev.clone(),
        )
        .expect("a governor"),
    );
    let staging = Arc::new(PinnedPool::new(dev.clone(), 1 << 20, 2).expect("staging"));
    let store = WeightStore::new(dev, gov, staging, Arc::new(NoSink), Duration::from_secs(5));
    Some(Card {
        _turn: turn,
        runtime,
        store,
    })
}

fn view(buf: u32, c: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off: 0,
        c,
        row_off: 0,
    }
}

fn conv(src: View, dst: View, w: u32, hw: (usize, usize)) -> Step {
    Step::Conv(Conv {
        kind: ConvKind::Dense,
        src,
        dst,
        residual: None,
        weight: WeightId(w),
        bias: WeightId(w + 1),
        wc: src.c.next_multiple_of(8),
        k: 1,
        stride: 1,
        pad: 0,
        act: Activation::Silu,
        in_hw: hw,
    })
}

/// First layer 3 -> 8, dense 8 -> 16, 5x5 pool, dense 16 -> 8, then an FP32 island: a softmax. Every
/// image is 8 x 8 pixels; the answer is 64 rows of 8 values.
fn chain() -> Program {
    chain_at((8, 8))
}

/// [`chain`] for images of `hw` pixels: the same weights at any shape, the rows of one image
/// `h * w`.
fn chain_at(hw: (usize, usize)) -> Program {
    let rows = hw.0 * hw.1;
    let buf = |c| BufferDesc { rows, c };
    Program {
        buffers: vec![buf(8), buf(16), buf(16), buf(8), buf(8)],
        weights: [64, 8, 128, 16, 128, 8]
            .map(|len| WeightDesc { len })
            .to_vec(),
        steps: vec![
            Step::First(FirstConv {
                dst: view(0, 8),
                weight: WeightId(0),
                bias: WeightId(1),
                wc: 8,
                k: 1,
                stride: 1,
                pad: 0,
                act: Activation::Silu,
                centred: false,
                in_hw: hw,
            }),
            conv(view(0, 8), view(1, 16), 2, hw),
            Step::MaxPool5(Pool {
                src: view(1, 16),
                dst: view(2, 16),
                in_hw: hw,
            }),
            conv(view(2, 16), view(3, 8), 4, hw),
            Step::Softmax(Softmax {
                src: view(3, 8),
                dst: view(4, 8),
                rows,
            }),
        ],
        input: ProgramInput::Planes { hw },
        output: BufferId(4),
    }
}

/// The weights: every weight `scale`, every bias a small ramp, so a flat image of value `v` gives
/// activations that grow with `v` and with `scale`.
fn weights(program: &Program, scale: f32) -> Vec<Vec<f32>> {
    program
        .weights
        .iter()
        .enumerate()
        .map(|(i, w)| {
            if i % 2 == 0 {
                vec![scale; w.len]
            } else {
                (0..w.len).map(|j| 0.01 * j as f32).collect()
            }
        })
        .collect()
}

/// Opens a session on a runtime of its own, as the engine does for every model.
fn open(card: &Card, name: &str, fp16: bool, scale: f32) -> PrecisionSessions {
    let runtime = Arc::new(open_runtime(0, Options::default()).expect("a runtime per session"));
    open_on(card, &runtime, name, fp16, scale)
}

fn open_on(
    card: &Card,
    runtime: &Arc<NnRuntime>,
    name: &str,
    fp16: bool,
    scale: f32,
) -> PrecisionSessions {
    let program = chain();
    let host = weights(&program, scale);
    let labels: Vec<String> = (0..program.weights.len())
        .map(|i| format!("{name}_{i}"))
        .collect();
    PrecisionSessions::load(
        runtime,
        (&card.store, &ModelId::new(name)),
        Model {
            program: &program,
            labels: labels.iter().map(String::as_str).collect(),
            weights: host,
        },
        (MAX_BATCH, fp16, &Tiles(&TuneTable::new())),
    )
    .expect("a session")
}

fn flat(value: u8) -> Vec<u8> {
    vec![value; IMAGE]
}

fn bits(rows: &[f32]) -> Vec<u32> {
    rows.iter().map(|v| v.to_bits()).collect()
}

/// The scale at which a flat image of 255 overflows FP16 and one of 2 does not.
const SCALE: f32 = 6.0;

/// An independent FP32 answer: a session whose graphs are FP32 (captured, not the eager rerun).
fn fp32_rows(oracle: &mut PrecisionSessions, image: &[u8]) -> Vec<f32> {
    oracle
        .run_at(Precision::Fp32, 1, image)
        .expect("the FP32 oracle")
        .rows
}

#[test]
fn only_the_overflowing_image_is_rerun_in_fp32_and_the_others_keep_their_fp16_bytes() {
    let Some(card) = card() else { return };
    let mut fp16 = open(&card, "overflow", true, SCALE);
    let mut oracle = open(&card, "overflow_oracle", false, SCALE);
    let (dark, other, bright) = (flat(2), flat(9), flat(255));

    // The premise: alone, the dark images fit FP16 and the bright one does not.
    let dark_alone = fp16.run_at(Precision::Fp16, 1, &dark).expect("dark alone");
    let other_alone = fp16
        .run_at(Precision::Fp16, 1, &other)
        .expect("other alone");
    let bright_alone = fp16
        .run_at(Precision::Fp16, 1, &bright)
        .expect("bright alone");
    assert_eq!(dark_alone.reran, 0, "the dark image fits FP16");
    assert_eq!(other_alone.reran, 0, "the other dark image fits FP16");
    assert_eq!(bright_alone.reran, 1, "the bright image overflows FP16");
    let bright_fp32 = fp32_rows(&mut oracle, &bright);
    assert_eq!(
        bits(&bright_alone.rows),
        bits(&bright_fp32),
        "the rerun image is what an FP32 session answers"
    );
    assert_ne!(
        bits(&dark_alone.rows),
        bits(&fp32_rows(&mut oracle, &dark)),
        "FP16 and FP32 bytes differ, so the bytes below tell the precisions apart"
    );

    // Together: the bright image in the middle of a batch of three.
    let batch = [dark.clone(), bright.clone(), other.clone()].concat();
    let together = fp16.run_at(Precision::Fp16, 3, &batch).expect("a batch");
    assert!(together.fell_back);
    assert_eq!(together.reran, 1);
    let per = together.rows.len() / 3;
    assert_eq!(bits(&together.rows[..per]), bits(&dark_alone.rows));
    assert_eq!(bits(&together.rows[per..2 * per]), bits(&bright_fp32));
    assert_eq!(bits(&together.rows[2 * per..]), bits(&other_alone.rows));
}

#[test]
fn flagged_images_beyond_one_rerun_chunk_are_all_fp32_and_the_rest_keep_fp16() {
    let Some(card) = card() else { return };
    let mut fp16 = open(&card, "overflow_chunks", true, SCALE);
    let mut oracle = open(&card, "overflow_chunks_oracle", false, SCALE);
    let chunk = fp16.load_report().shape.rerun_max;
    assert!(
        (1..MAX_BATCH - 1).contains(&chunk),
        "the toy chain must force several chunks, got {chunk} of {MAX_BATCH}"
    );
    let (dark, bright) = (flat(2), flat(255));
    let dark_alone = fp16.run_at(Precision::Fp16, 1, &dark).expect("dark");
    let bright_fp32 = fp32_rows(&mut oracle, &bright);
    // One more flagged image than a chunk holds, so the second chunk is short, in mixed order:
    // flagged, dark, flagged, ..., the last flagged.
    let flagged = chunk + 1;
    let mut layout = vec![false; MAX_BATCH];
    layout[0] = true;
    for slot in layout.iter_mut().rev().take(flagged - 1) {
        *slot = true;
    }
    assert_eq!(layout.iter().filter(|f| **f).count(), flagged);
    let batch: Vec<u8> = layout
        .iter()
        .flat_map(|f| if *f { bright.clone() } else { dark.clone() })
        .collect();
    let got = fp16
        .run_at(Precision::Fp16, MAX_BATCH, &batch)
        .expect("a full batch");
    assert_eq!(got.reran, flagged);
    assert!(got.fell_back);
    for (i, (image, flagged)) in got
        .rows
        .chunks(dark_alone.rows.len())
        .zip(&layout)
        .enumerate()
    {
        let want = if *flagged {
            &bright_fp32
        } else {
            &dark_alone.rows
        };
        assert_eq!(bits(image), bits(want), "image {i} (flagged: {flagged})");
    }
    // Every image overflowing: the whole batch is FP32, in as many chunks as it takes.
    let all = fp16
        .run_at(Precision::Fp16, MAX_BATCH, &bright.repeat(MAX_BATCH))
        .expect("all overflow");
    assert_eq!((all.reran, all.precision), (MAX_BATCH, Precision::Fp32));
    for (i, image) in all.rows.chunks(bright_fp32.len()).enumerate() {
        assert_eq!(bits(image), bits(&bright_fp32), "image {i}");
    }
}

#[test]
fn an_fp16_session_captures_its_own_precision_only_and_nothing_after_load() {
    let Some(card) = card() else { return };
    let captured_before_load = gpu_nn::net::cuda::graphs_captured();
    let mut fp16 = open(&card, "captures16", true, SCALE);
    let captured_at_load = gpu_nn::net::cuda::graphs_captured();
    assert_eq!(
        captured_at_load - captured_before_load,
        MAX_BATCH as u64,
        "the load captured one graph per batch size, none for FP32"
    );
    let before = fp16.load_report();
    // One graph per formable size, none for FP32; a pass only for the sizes of a new kernel set
    // (the chain has no linear layer): the tile bucket of size 1 and the one of sizes 2 to 8.
    assert_eq!(before.counts.graphs, MAX_BATCH);
    assert!((1..=2).contains(&before.counts.eager_passes));
    assert_eq!(before.shape.captured, MAX_BATCH);
    assert_eq!(before.shape.precision, Precision::Fp16);
    assert_eq!(
        before.shape.arena_bytes as usize,
        fp16.arena_bytes(),
        "the arena is the one the plan names"
    );
    assert_eq!(
        before.shape.arena_bytes,
        session_arena_bytes(&chain(), true, MAX_BATCH).expect("a plan")
    );
    // Traffic at every size, an overflow rerun and an FP32 request change nothing.
    for batch in 1..=MAX_BATCH {
        fp16.run_at(Precision::Fp16, batch, &flat(2).repeat(batch))
            .expect("a run");
    }
    fp16.run_at(Precision::Fp16, 2, &[flat(255), flat(2)].concat())
        .expect("an overflowing batch");
    fp16.run_at(Precision::Fp32, 3, &flat(9).repeat(3))
        .expect("an FP32 request");
    assert_eq!(fp16.load_report(), before);
    assert_eq!(
        gpu_nn::net::cuda::graphs_captured(),
        captured_at_load,
        "no graph was captured while the session served"
    );

    let fp32 = open(&card, "captures32", false, SCALE);
    let report = fp32.load_report();
    assert_eq!(report.counts.graphs, MAX_BATCH);
    assert_eq!(
        report.counts.eager_passes, 1,
        "every size launches the same kernels"
    );
    assert_eq!(report.shape.precision, Precision::Fp32);
    assert_eq!(report.shape.rerun_max, 0);
}

#[test]
fn the_fp16_arena_is_planned_for_fp16_not_for_the_larger_of_both() {
    let fp16 = session_arena_bytes(&chain(), true, MAX_BATCH).expect("fp16 plan");
    let fp32 = session_arena_bytes(&chain(), false, MAX_BATCH).expect("fp32 plan");
    assert!(
        fp16 < fp32,
        "the FP16 arena ({fp16}) is smaller than the FP32 one ({fp32})"
    );
}

/// Opens when released or after its timeout, whichever comes first.
struct Gate(Mutex<bool>, Condvar, Duration);

unsafe extern "C" fn wait_for_gate(arg: *mut c_void) {
    // SAFETY: `arg` is the `Arc<Gate>` raw pointer the test made for exactly this call.
    let gate = unsafe { Arc::from_raw(arg.cast::<Gate>()) };
    let mut open = gate.0.lock().expect("gate");
    while !*open {
        let (next, timeout) = gate.1.wait_timeout(open, gate.2).expect("gate");
        open = next;
        if timeout.timed_out() {
            break;
        }
    }
}

#[test]
#[expect(
    unsafe_code,
    reason = "a host function that holds a stream back, and the writer's CUevent given as a ReadyEvent"
)]
fn a_pending_hand_off_on_one_session_does_not_delay_the_batch_of_another() {
    let Some(card) = card() else { return };
    let mut waiting = open(&card, "waits", true, SCALE);
    let mut free = open(&card, "free", true, SCALE);
    assert_ne!(
        waiting.stream().cu_stream() as usize,
        free.stream().cu_stream() as usize,
        "two sessions, two streams"
    );
    let image = flat(2);
    let want = free
        .run_at(Precision::Fp16, 1, &image)
        .expect("a first run");
    let image_for_free = image.clone();

    // The writer's stream uploads the input, is held back by a host function, then records the
    // event the first session's stream will wait for.
    let writer = card
        .runtime
        .gpu()
        .context()
        .new_stream()
        .expect("a writer stream");
    let on_card = writer.clone_htod(&image).expect("an upload");
    let gate = hold_back(&writer, Duration::from_secs(60));
    let event = writer.record_event(None).expect("the writer's event");
    let (addr, _held) = on_card.device_ptr(&writer);
    // SAFETY: `event` lives to the end of the test, past the first session's run.
    let ready = unsafe { ReadyEvent::from_raw(event.cu_event() as usize) };

    let (done, finished) = channel();
    let part = DeviceSource::new(addr, image.len()).after(ready);
    let held = std::thread::spawn(move || {
        let out = waiting.run_from_device_at(Precision::Fp16, 1, &[part]);
        done.send(()).expect("report");
        out
    });

    // The other session answers while the first still waits for the hand-off: on a thread, so a
    // stalled stream fails the test instead of hanging it.
    std::thread::sleep(Duration::from_millis(300));
    let (free_done, answered) = channel();
    let free_run = std::thread::spawn(move || {
        let out = free.run_at(Precision::Fp16, 1, &image_for_free);
        free_done.send(()).expect("report");
        // The session leaves with its result and is dropped after the release; the unload while a
        // hand-off is pending is `loading_and_unloading_a_session_...`.
        (out, free)
    });
    answered
        .recv_timeout(Duration::from_secs(20))
        .expect("the other session answers while the first one's hand-off is pending");
    let (got, free) = free_run.join().expect("the thread");
    assert_eq!(bits(&got.expect("the free run").rows), bits(&want.rows));
    assert!(
        finished.try_recv().is_err(),
        "the first session cannot have finished before its hand-off"
    );

    release(&gate);
    finished
        .recv_timeout(Duration::from_secs(30))
        .expect("the first session finishes once the hand-off is released");
    let held = held.join().expect("the thread").expect("the held run");
    assert_eq!(bits(&held.rows), bits(&want.rows));
    drop(free);
}

/// Holds `writer` back with a host function until the returned gate opens.
#[expect(unsafe_code, reason = "a host function that holds a stream back")]
fn hold_back(writer: &cudakit::cudarc::driver::CudaStream, timeout: Duration) -> Arc<Gate> {
    let gate = Arc::new(Gate(Mutex::new(false), Condvar::new(), timeout));
    // SAFETY: the host function takes back the `Arc` raw pointer made here, once.
    unsafe {
        result::stream::launch_host_function(
            writer.cu_stream(),
            wait_for_gate,
            Arc::into_raw(gate.clone()).cast_mut().cast(),
        )
    }
    .expect("hold the writer back");
    gate
}

fn release(gate: &Gate) {
    *gate.0.lock().expect("gate") = true;
    gate.1.notify_all();
}

/// `cuMemFreeHost` waits for the work of every stream of the context (measured: with a stream held
/// back, freeing a pinned block took exactly the hold, while allocating one took 2 ms and freeing
/// device memory microseconds), and so does dropping a kernel runtime (its modules and stream). The
/// pinned blocks of the sessions are pooled, so unloading a session never frees one; the engine
/// keeps its runtimes for the next session (`CudaSessions::session_runtime`). Loading still waits
/// (the driver synchronises for module loads and allocations), which a pending hand-off ends within
/// a batch.
#[test]
fn unloading_a_session_does_not_wait_for_a_stream_held_back() {
    let Some(card) = card() else { return };
    let runtime = Arc::new(open_runtime(0, Options::default()).expect("a runtime"));
    let transient = open_on(&card, &runtime, "transient", true, SCALE);
    let writer = card
        .runtime
        .gpu()
        .context()
        .new_stream()
        .expect("a writer stream");
    let gate = hold_back(&writer, Duration::from_secs(30));
    let started = std::time::Instant::now();
    drop(transient);
    let took = started.elapsed();
    release(&gate);
    writer.synchronize().expect("released");
    drop(runtime);
    assert!(
        took < Duration::from_secs(5),
        "unloading a session took {took:?} behind a stream held back for 30 s"
    );
}

/// A model that fails after it queued its read of the producer's slot must not return while that
/// read is still in flight on its stream: the producer reuses the slot once the call has returned.
/// The first part waits for a gated event, so its copy is queued but cannot have run; the second
/// part names a null event to wait for, which the driver refuses, so the call fails after the first
/// copy was queued.
#[test]
#[expect(
    unsafe_code,
    reason = "a host function that holds a stream back, and the writer's CUevent given as a ReadyEvent"
)]
fn a_failed_call_waits_for_the_read_it_queued_before_it_returns() {
    let Some(card) = card() else { return };
    let mut session = open(&card, "fails", true, SCALE);
    let image = flat(2);
    let writer = card
        .runtime
        .gpu()
        .context()
        .new_stream()
        .expect("a writer stream");
    let on_card = writer.clone_htod(&image).expect("an upload");
    let gate = hold_back(&writer, Duration::from_secs(60));
    let event = writer.record_event(None).expect("the writer's event");
    let (addr, _held) = on_card.device_ptr(&writer);
    // SAFETY: `event` lives to the end of the test, past the call.
    let ready = unsafe { ReadyEvent::from_raw(event.cu_event() as usize) };
    let consumed = Consumed::new();
    let half = image.len() / 2;
    let parts = [
        DeviceSource::new(addr, half)
            .after(ready)
            .reporting(consumed.clone()),
        // SAFETY: a null handle is only given to the driver, which refuses it.
        DeviceSource::new(addr + half as u64, half).after(unsafe { ReadyEvent::from_raw(0) }),
    ];
    let (done, returned) = channel();
    let call = std::thread::spawn(move || {
        let out = session.run_from_device_at(Precision::Fp16, 1, &parts);
        done.send(()).expect("report");
        (out.is_err(), session)
    });
    std::thread::sleep(Duration::from_millis(500));
    assert!(
        returned.try_recv().is_err(),
        "the call returned while its queued read still waited for the producer's event"
    );
    release(&gate);
    returned
        .recv_timeout(Duration::from_secs(30))
        .expect("the call ends once the producer's event completes");
    let (failed, session) = call.join().expect("the thread");
    assert!(failed, "the second part waits for a null event");
    let read = consumed.completion().expect("the read was queued");
    assert!(
        read.is_complete(),
        "the read is complete when the error returns"
    );
    drop(session);
}

/// The shapes of a model served at fixed rectangles: square, wide and tall (height, width).
const SHAPES: [(usize, usize); 3] = [(8, 8), (8, 16), (16, 8)];

/// Opens the session of `chain_at(hw)` on `runtime`, in `arena` when given. The weights are the
/// same at every shape, under the same labels and owner.
fn open_shape(
    card: &Card,
    runtime: &Arc<NnRuntime>,
    (name, hw, fp16): (&str, (usize, usize), bool),
    arena: Option<&gpu_nn::net::cuda::DeviceArena>,
) -> PrecisionSessions {
    let program = chain_at(hw);
    let labels: Vec<String> = (0..program.weights.len())
        .map(|i| format!("{name}_{i}"))
        .collect();
    PrecisionSessions::load_in(
        runtime,
        (&card.store, &ModelId::new(name)),
        Model {
            program: &program,
            labels: labels.iter().map(String::as_str).collect(),
            weights: weights(&program, SCALE),
        },
        (MAX_BATCH, fp16, &Tiles(&TuneTable::new())),
        arena,
    )
    .expect("a shape's session")
}

/// An image of `hw` whose bytes differ by `seed` and stay far from FP16 overflow.
fn picture(hw: (usize, usize), seed: usize) -> Vec<u8> {
    (0..3 * hw.0 * hw.1)
        .map(|i| u8::try_from((i * 7 + seed * 13) % 40).expect("a byte"))
        .collect()
}

#[test]
fn a_shape_set_shares_one_arena_captures_only_at_load_and_holds_its_weights_once() {
    let Some(card) = card() else { return };
    let runtime = Arc::new(open_runtime(0, Options::default()).expect("a runtime"));
    let programs: Vec<Program> = SHAPES.iter().map(|&hw| chain_at(hw)).collect();
    let refs: Vec<&Program> = programs.iter().collect();
    let own: Vec<u64> = refs
        .iter()
        .map(|p| session_arena_bytes(p, true, MAX_BATCH).expect("a plan"))
        .collect();
    let largest = *own.iter().max().expect("a shape");
    assert!(
        own.iter().any(|b| *b < largest),
        "the shapes need different arenas: {own:?}"
    );

    let resident_before = card.store.resident_bytes();
    let captured_before = gpu_nn::net::cuda::graphs_captured();
    let arena = PrecisionSessions::shared_arena(&runtime, &refs, (MAX_BATCH, true)).expect("arena");
    assert_eq!(
        arena.bytes() as u64,
        largest,
        "one arena for the largest plan"
    );
    assert_eq!(
        gpu_nn::net::cuda::shared_arena_bytes(&refs, true, MAX_BATCH).expect("bytes"),
        largest
    );
    let mut sessions: Vec<PrecisionSessions> = Vec::new();
    let mut resident_after_first = 0;
    for &hw in &SHAPES {
        sessions.push(open_shape(&card, &runtime, ("set", hw, true), Some(&arena)));
        if sessions.len() == 1 {
            resident_after_first = card.store.resident_bytes();
        }
    }
    assert!(
        resident_after_first > resident_before,
        "the weights were uploaded"
    );
    assert_eq!(
        card.store.resident_bytes(),
        resident_after_first,
        "the second and third shape added no weight bytes"
    );
    for s in &sessions {
        assert_eq!(
            s.arena_bytes() as u64,
            largest,
            "every shape lives in the one arena"
        );
        assert_eq!(s.load_report().shape.arena_bytes, largest);
    }
    let captured_at_load = gpu_nn::net::cuda::graphs_captured();
    assert_eq!(
        captured_at_load - captured_before,
        (SHAPES.len() * MAX_BATCH) as u64,
        "one graph per shape and batch size, captured at load"
    );
    let reports: Vec<_> = sessions
        .iter()
        .map(PrecisionSessions::load_report)
        .collect();

    serve_every_shape_twice(&mut sessions);
    assert_eq!(gpu_nn::net::cuda::graphs_captured(), captured_at_load);
    let after: Vec<_> = sessions
        .iter()
        .map(PrecisionSessions::load_report)
        .collect();
    assert_eq!(after, reports);
}

/// Traffic at every shape and size, interleaved, with an overflowing image and an FP32 request:
/// nothing is captured and nothing about a session's load changes.
fn serve_every_shape_twice(sessions: &mut [PrecisionSessions]) {
    for round in 0..2 {
        for (hw, s) in SHAPES.iter().zip(sessions.iter_mut()) {
            for batch in 1..=MAX_BATCH {
                let images: Vec<u8> = (0..batch).flat_map(|i| picture(*hw, i + round)).collect();
                s.run_at(Precision::Fp16, batch, &images).expect("a run");
            }
            let bright = vec![255; 3 * hw.0 * hw.1];
            let two = [bright, picture(*hw, 1)].concat();
            s.run_at(Precision::Fp16, 2, &two)
                .expect("an overflowing batch");
            s.run_at(Precision::Fp32, 3, &picture(*hw, 2).repeat(3))
                .expect("an FP32 request");
        }
    }
}

#[test]
fn a_shape_larger_than_the_arena_it_is_given_is_refused() {
    let Some(card) = card() else { return };
    let runtime = Arc::new(open_runtime(0, Options::default()).expect("a runtime"));
    let small = chain_at(SHAPES[0]);
    let arena = PrecisionSessions::shared_arena(&runtime, &[&small], (MAX_BATCH, true))
        .expect("an arena for the small shape");
    let program = chain_at((16, 16));
    let labels: Vec<String> = (0..program.weights.len())
        .map(|i| format!("big_{i}"))
        .collect();
    let refused = PrecisionSessions::load_in(
        &runtime,
        (&card.store, &ModelId::new("big")),
        Model {
            program: &program,
            labels: labels.iter().map(String::as_str).collect(),
            weights: weights(&program, SCALE),
        },
        (MAX_BATCH, true, &Tiles(&TuneTable::new())),
        Some(&arena),
    );
    assert!(refused.is_err(), "a plan larger than the shared arena");
}

#[test]
fn batch_one_equals_batch_n_at_every_shape_and_one_shape_never_changes_another() {
    let Some(card) = card() else { return };
    for fp16 in [true, false] {
        let name = if fp16 { "bi16" } else { "bi32" };
        let runtime = Arc::new(open_runtime(0, Options::default()).expect("a runtime"));
        let programs: Vec<Program> = SHAPES.iter().map(|&hw| chain_at(hw)).collect();
        let refs: Vec<&Program> = programs.iter().collect();
        let arena =
            PrecisionSessions::shared_arena(&runtime, &refs, (MAX_BATCH, fp16)).expect("arena");
        let mut set: Vec<PrecisionSessions> = SHAPES
            .iter()
            .map(|&hw| open_shape(&card, &runtime, (name, hw, fp16), Some(&arena)))
            .collect();
        // The references: each shape alone, in an arena of its own, on a runtime of its own.
        let mut alone: Vec<PrecisionSessions> = SHAPES
            .iter()
            .map(|&hw| {
                let own = Arc::new(open_runtime(0, Options::default()).expect("a runtime"));
                open_shape(&card, &own, (&format!("{name}_alone"), hw, fp16), None)
            })
            .collect();
        let precision = if fp16 {
            Precision::Fp16
        } else {
            Precision::Fp32
        };
        // Shapes in turn, in a different order from the loads, so each runs on an arena the others
        // have written.
        for round in 0..2 {
            for k in [2, 0, 1] {
                let hw = SHAPES[k];
                let images: Vec<Vec<u8>> = (0..MAX_BATCH).map(|i| picture(hw, i + round)).collect();
                let together = set[k]
                    .run_at(precision, MAX_BATCH, &images.concat())
                    .expect("a full batch");
                assert_eq!(together.reran, 0, "no image overflowed");
                let per = together.rows.len() / MAX_BATCH;
                for (i, image) in images.iter().enumerate() {
                    let one = set[k].run_at(precision, 1, image).expect("one image");
                    assert_eq!(
                        bits(&one.rows),
                        bits(&together.rows[i * per..(i + 1) * per]),
                        "{hw:?} image {i}: batch 1 against batch {MAX_BATCH} (fp16: {fp16})"
                    );
                    let reference = alone[k].run_at(precision, 1, image).expect("the reference");
                    assert_eq!(
                        bits(&one.rows),
                        bits(&reference.rows),
                        "{hw:?} image {i}: the shape set against the shape alone (fp16: {fp16})"
                    );
                }
            }
        }
    }
}

/// Batches launched two at a time (plan 16 V4): a batch whose middle image overflows FP16 is
/// finished after the next batch, made of other images, has replaced the session's input; its
/// overflowing image is rerun in FP32 from its own slot and spliced between its batch-mates' FP16
/// rows, the same bytes as the one-at-a-time run, at every batch size.
#[test]
fn a_launched_batch_reruns_its_overflowing_image_from_its_own_slot_behind_the_next_batch() {
    let Some(card) = card() else { return };
    let mut fp16 = open(&card, "launch_overflow", true, SCALE);
    let stream = card.runtime.stream();
    for batch in [1, 3, MAX_BATCH] {
        // round r: image i is bright (overflows) when i + r is odd, else a dark value of its own
        let bytes = |round: usize| -> Vec<u8> {
            (0..batch)
                .flat_map(|i| {
                    let dark = u8::try_from(2 + (round * batch + i) % 7).expect("a byte");
                    flat(if (i + round) % 2 == 1 { 255 } else { dark })
                })
                .collect()
        };
        let slots: Vec<_> = (0..4)
            .map(|round| stream.clone_htod(&bytes(round)).expect("an upload"))
            .collect();
        stream.synchronize().expect("uploaded");
        let part = |slot: &cudakit::cudarc::driver::CudaSlice<u8>| {
            let (addr, _guard) = slot.device_ptr(stream);
            DeviceSource::new(addr, slot.len())
        };
        let want: Vec<_> = slots
            .iter()
            .map(|s| {
                fp16.run_from_device_at(Precision::Fp16, batch, &[part(s)])
                    .expect("one at a time")
            })
            .collect();
        let launch = |fp16: &mut PrecisionSessions, slot| match fp16
            .launch_from_device_at(Precision::Fp16, batch, &[part(slot)])
            .expect("launched")
        {
            Started::Queued(pending) => pending,
            Started::Done(_) => panic!("queued"),
        };
        let mut got = Vec::new();
        let mut before = launch(&mut fp16, &slots[0]);
        for slot in &slots[1..] {
            let next = launch(&mut fp16, slot);
            assert_eq!(fp16.in_flight(), 2);
            got.push(fp16.finish(before).expect("finished"));
            before = next;
        }
        got.push(fp16.finish(before).expect("finished"));
        let reran: usize = got.iter().map(|o| o.reran).sum();
        assert!(reran > 0, "batch {batch}: bright images were rerun");
        for (round, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                (bits(&g.rows), g.reran, g.precision),
                (bits(&w.rows), w.reran, w.precision),
                "batch {batch} round {round}"
            );
        }
        eprintln!("batch {batch}: 4 launched batches identical, images rerun {reran}");
    }
}
