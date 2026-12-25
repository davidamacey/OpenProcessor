//! The trunk session on a real device: a stand-in engine writes two maps (device to device, so the
//! copy can be captured) into the outputs it was bound to. The session captures the engine, the
//! guard and the tail as one graph per batch and replays it, and the tail's answer equals the host
//! runner's on the same maps. Map `a` is copied from the session's uploaded input and map `b` from
//! a fixed source, so an answer that follows the input across replays proves the engine ran inside
//! every replay (a graph that dropped it would repeat the first answer). A NaN or an infinity in
//! either map flags that image alone.
//!
//! Pending wave run (the best-class read included): needs `--features kernels`, the `conv`, `yolo` and `norm` areas built (the
//! `norm` area with `norm_finite_flag_f32`) and `CUDAKIT_REQUIRE_GPU=1`; without the switch the
//! tests return at once.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- trunk`

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use cudakit::cudarc::driver::{CudaSlice, CudaStream, DevicePtr, result, sys};
use gpu_nn::kernels::NnRuntime;
use gpu_nn::net::cuda::{
    Bindings, ContextKey, DeviceSource, ImageRows, ReadMode, RowsReadSpec, ShapeProfile, ShapeSpec,
    SharedSizes, Trunk, TrunkBuffers, TrunkError, TrunkLoad, TrunkOutput, TrunkSession,
    TrunkSessionError, TrunkWeights,
};
use gpu_nn::net::heads::Softmax;
use gpu_nn::net::host::{self, Feed};
use gpu_nn::net::session::arena;
use gpu_nn::net::{BufferDesc, BufferId, Maps, Program, ProgramInput, Step, View};
use gpu_runtime::{Direction, NoSink, TransferSink};

use crate::device::open;

pub const ROWS: usize = 16;
pub const C: usize = 8;
pub const MAX_BATCH: usize = 3;
pub const PER_IMAGE: usize = ROWS * C;
/// The engine's input per image: map `a`'s values as little-endian `f32`.
const INPUT_BYTES: usize = PER_IMAGE * 4;

/// Two maps (buffers 0 and 1): the answer is the softmax of map 0 (buffer 2); map 1 is softmaxed
/// into a buffer nothing reads, so the guard is the only place it shows.
fn tail() -> Program {
    let view = |buf: u32| View {
        buf: BufferId(buf),
        c_off: 0,
        c: C,
        row_off: 0,
    };
    let softmax = |src: u32, dst: u32| {
        Step::Softmax(Softmax {
            src: view(src),
            dst: view(dst),
            rows: ROWS,
        })
    };
    Program {
        buffers: vec![BufferDesc { rows: ROWS, c: C }; 4],
        weights: Vec::new(),
        steps: vec![softmax(0, 2), softmax(1, 3)],
        input: ProgramInput::Maps(Maps::new(&[BufferId(0), BufferId(1)]).expect("two maps")),
        output: BufferId(2),
    }
}

/// Values of map `a` for `MAX_BATCH` images, different for every `round`.
pub fn map_a(round: usize) -> Vec<f32> {
    (0..MAX_BATCH * PER_IMAGE)
        .map(|i| ((i * 31 + round * 53 + 7) % 29) as f32 * 0.25 - 3.0)
        .collect()
}

/// Values of map `b`; `poison` puts a value into the middle of one image.
pub fn map_b(poison: Option<(usize, f32)>) -> Vec<f32> {
    let mut b: Vec<f32> = (0..MAX_BATCH * PER_IMAGE)
        .map(|i| ((i * 17 + 3) % 23) as f32 * 0.5 - 4.0)
        .collect();
    if let Some((image, value)) = poison {
        b[image * PER_IMAGE + 5] = value;
    }
    b
}

pub fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// An engine that copies the uploaded input into map `a` and a prepared source into map `b`, on
/// the stream it is given.
struct Copier {
    counts: Counts,
    stream: Arc<CudaStream>,
    shapes: Vec<ShapeProfile>,
    b: CudaSlice<f32>,
    bound: HashMap<(usize, usize), Bindings>,
}

impl Trunk for Copier {
    fn shapes(&self) -> &[ShapeProfile] {
        &self.shapes
    }

    fn scratch_bytes(&self) -> u64 {
        4096
    }

    fn bind(&mut self, key: ContextKey, at: &Bindings, _stream: u64) -> Result<(), TrunkError> {
        // What TensorRT 11.5 checks of a context's scratch (`setDeviceMemoryV2`: "memory must be
        // aligned on 512 byte boundary"), here on the addresses the session's real arena gives:
        // a fresh allocation is always aligned, an offset cut from the arena only if the layout
        // places it so.
        if !at.scratch.is_multiple_of(512) {
            return Err(TrunkError::Bind {
                key,
                reason: format!("scratch at {:#x} is not 512-byte aligned", at.scratch),
            });
        }
        self.bound.insert((key.shape, key.batch), at.clone());
        Ok(())
    }

    fn enqueue(&mut self, key: ContextKey, stream: u64) -> Result<(), TrunkError> {
        let fail = |e: cudakit::cudarc::driver::DriverError| TrunkError::Enqueue {
            key,
            reason: e.to_string(),
        };
        self.counts.enqueues.fetch_add(1, Ordering::Relaxed);
        let mut fault = self.counts.fault.lock().expect("lock").take();
        let at = &self.bound[&(key.shape, key.batch)];
        let (b, _guard) = self.b.device_ptr(&self.stream);
        let bytes = key.batch * PER_IMAGE * 4;
        for (dst, src) in [(at.outputs[0], at.input), (at.outputs[1], b)] {
            // SAFETY: `dst` is a bound output of `bytes` bytes inside the session's arena, `src` the
            // session's input buffer or the prepared source, both at least `bytes` long and alive
            // for the copy; the stream is the session's own.
            unsafe { result::memcpy_dtod_async(dst, src, bytes, stream as usize as sys::CUstream) }
                .map_err(fail)?;
            // halfway: one map is copied, the other is not
            if let Some(fault) = fault.take() {
                fault.happen(key, stream)?;
            }
        }
        Ok(())
    }
}

/// What goes wrong halfway through an enqueue of the stand-in engine.
#[derive(Debug, Clone, Copy)]
pub enum Fault {
    /// It returns an error.
    Refuses,
    /// It waits for its own stream, which a capture forbids, and carries on.
    Synchronizes,
    /// It panics.
    Panics,
}

impl Fault {
    fn happen(self, key: ContextKey, stream: u64) -> Result<(), TrunkError> {
        match self {
            Self::Refuses => Err(TrunkError::Enqueue {
                key,
                reason: "refused halfway".to_owned(),
            }),
            Self::Synchronizes => {
                // SAFETY: the stream is the session's own, alive for the call.
                let _refused =
                    unsafe { result::stream::synchronize(stream as usize as sys::CUstream) };
                Ok(())
            }
            Self::Panics => panic!("the stand-in engine panicked"),
        }
    }
}

/// What a session asked of its engine and of its pinned blocks, and what goes wrong in the engine's
/// next enqueue. Clones share both.
#[derive(Clone, Default)]
pub struct Counts {
    /// Every enqueue, the one inside a capture included.
    pub enqueues: Arc<AtomicUsize>,
    /// The bytes of every copy back through a pinned block, in order.
    pub copies: Arc<Mutex<Vec<u64>>>,
    /// Every host wait for the card a call reported.
    pub waits: Arc<AtomicUsize>,
    /// Taken by the next enqueue.
    pub fault: Arc<Mutex<Option<Fault>>>,
}

impl Counts {
    pub fn enqueues(&self) -> usize {
        self.enqueues.load(Ordering::Relaxed)
    }

    pub fn waits(&self) -> usize {
        self.waits.load(Ordering::Relaxed)
    }
}

impl TransferSink for Counts {
    fn pinned_copy(&self, _direction: Direction, bytes: u64) {
        self.copies.lock().expect("lock").push(bytes);
    }

    fn stream_wait(&self) {
        self.waits.fetch_add(1, Ordering::Relaxed);
    }
}

fn session(
    poison: Option<(usize, f32)>,
    guard: bool,
) -> Result<Option<TrunkSession>, cudakit::Error> {
    let runtime = open()?;
    Ok(Some(
        session_in(&runtime, poison, guard, None).expect("the session loads"),
    ))
}

/// A session on `runtime`, in `shared` when given, reading through the pinned block.
fn session_in(
    runtime: &Arc<NnRuntime>,
    poison: Option<(usize, f32)>,
    guard: bool,
    shared: Option<&TrunkBuffers>,
) -> Result<TrunkSession, TrunkSessionError> {
    session_with(runtime, poison, (guard, ReadMode::Pinned), shared)
}

/// [`session_of`] at every batch.
fn session_with(
    runtime: &Arc<NnRuntime>,
    poison: Option<(usize, f32)>,
    how: (bool, ReadMode),
    shared: Option<&TrunkBuffers>,
) -> Result<TrunkSession, TrunkSessionError> {
    session_of(runtime, poison, how, (shared, None))
}

/// A session on `runtime`, in `shared` when given, with the guard and the read mode of `how`, of
/// every batch or of `only_batch` alone.
fn session_of(
    runtime: &Arc<NnRuntime>,
    poison: Option<(usize, f32)>,
    how: (bool, ReadMode),
    which: (Option<&TrunkBuffers>, Option<usize>),
) -> Result<TrunkSession, TrunkSessionError> {
    session_counted(runtime, poison, how, which, &Counts::default())
}

/// [`session_of`], its enqueues and pinned copies counted in `counts`.
pub fn session_counted(
    runtime: &Arc<NnRuntime>,
    poison: Option<(usize, f32)>,
    (guard, read): (bool, ReadMode),
    (shared, only_batch): (Option<&TrunkBuffers>, Option<usize>),
    counts: &Counts,
) -> Result<TrunkSession, TrunkSessionError> {
    let stream = Arc::clone(runtime.stream());
    let b = stream.clone_htod(&map_b(poison)).expect("a source");
    let outputs = [("a", 0), ("b", 1)]
        .map(|(name, map)| TrunkOutput {
            name: name.to_owned(),
            map: BufferId(map),
            bytes_per_image: (PER_IMAGE * 4) as u64,
        })
        .to_vec();
    let engine = Copier {
        counts: counts.clone(),
        stream,
        shapes: vec![ShapeProfile {
            min_batch: 1,
            max_batch: MAX_BATCH,
            input_bytes_per_image: INPUT_BYTES,
            outputs,
        }],
        b,
        bound: HashMap::new(),
    };
    let tail = tail();
    TrunkSession::load_in(
        runtime,
        Box::new(engine),
        TrunkLoad {
            shapes: vec![ShapeSpec {
                tail: &tail,
                input_bytes: INPUT_BYTES,
            }],
            max_batch: MAX_BATCH,
            only_batch,
            guard,
            weights: TrunkWeights {
                buffers: &[],
                keep: Box::new(()),
            },
            read,
            sink: Arc::new(counts.clone()),
        },
        shared,
    )
}

/// [`session`] able to answer a compact read of `spec`.
fn session_reading(
    poison: Option<(usize, f32)>,
    guard: bool,
    spec: RowsReadSpec,
) -> Result<Option<TrunkSession>, cudakit::Error> {
    Ok(session(poison, guard)?.map(|mut session| {
        session.with_rows_read(spec).expect("the compact read");
        session
    }))
}

pub fn host_answer(batch: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    let tail = tail();
    let plan = arena(&tail, batch).expect("a plan");
    let feeds = [
        Feed {
            buffer: BufferId(0),
            data: &a[..batch * PER_IMAGE],
        },
        Feed {
            buffer: BufferId(1),
            data: &b[..batch * PER_IMAGE],
        },
    ];
    host::run_with(&tail, &[], &plan, batch, &[], &feeds).expect("the host run")
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn every_replay_runs_the_engine_again_and_the_answer_follows_the_input()
-> Result<(), cudakit::Error> {
    let Some(mut session) = session(None, false)? else {
        return Ok(());
    };
    let b = map_b(None);
    for batch in 1..=MAX_BATCH {
        let key = ContextKey { shape: 0, batch };
        let mut previous: Option<Vec<f32>> = None;
        // A different input every round: a graph that replayed the first round's engine output
        // would answer the same each time.
        for round in 0..3 {
            let a = map_a(round);
            let read = session
                .run(key, &bytes(&a[..batch * PER_IMAGE]))
                .expect("a replay");
            let want = host_answer(batch, &a, &b);
            assert_eq!(read.rows.len(), want.len());
            for (g, w) in read.rows.iter().zip(&want) {
                assert!((g - w).abs() <= 1e-5 * (1.0 + w.abs()), "{g} against {w}");
            }
            assert!(read.flagged.is_empty());
            assert_ne!(
                previous.as_ref(),
                Some(&read.rows),
                "round {round} repeated the last"
            );
            previous = Some(read.rows);
        }
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_nan_or_an_infinity_in_either_map_flags_its_image_alone() -> Result<(), cudakit::Error> {
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        // Map b is poisoned in image 1; map a is poisoned through the input in image 0 when asked.
        let Some(mut session) = session(Some((1, value)), true)? else {
            return Ok(());
        };
        let run = |batch: usize, a_poison: Option<usize>, session: &mut TrunkSession| {
            let mut a = map_a(0);
            if let Some(image) = a_poison {
                a[image * PER_IMAGE + 9] = value;
            }
            let key = ContextKey { shape: 0, batch };
            session
                .run(key, &bytes(&a[..batch * PER_IMAGE]))
                .expect("a replay")
                .flagged
        };
        assert_eq!(run(1, None, &mut session), Vec::<usize>::new(), "{value}");
        assert_eq!(run(2, None, &mut session), [1], "{value}");
        assert_eq!(run(3, None, &mut session), [1], "{value}");
        assert_eq!(run(3, Some(0), &mut session), [0, 1], "{value}");
        // The flags are zeroed by every replay: a clean batch after a flagged one is clean.
        assert_eq!(run(1, None, &mut session), Vec::<usize>::new(), "{value}");
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_batch_the_session_was_not_built_for_is_refused_and_the_session_still_runs()
-> Result<(), cudakit::Error> {
    let Some(mut session) = session(None, false)? else {
        return Ok(());
    };
    for batch in [0, MAX_BATCH + 1] {
        let key = ContextKey { shape: 0, batch };
        assert!(session.run(key, &[]).is_err(), "batch {batch}");
    }
    let key = ContextKey { shape: 0, batch: 1 };
    let a = map_a(1);
    session
        .run(key, &bytes(&a[..PER_IMAGE]))
        .expect("a session that refused a call runs the next");
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn two_sessions_in_one_set_of_buffers_answer_as_each_alone_and_a_small_set_is_refused()
-> Result<(), cudakit::Error> {
    let runtime = open()?;
    let owned = session_in(&runtime, None, false, None).expect("the session loads");
    let read = MAX_BATCH * PER_IMAGE * 4;
    let sizes = SharedSizes::of(owned.layout(), read);
    drop(owned);
    let shared = TrunkBuffers::new(&runtime, sizes, Arc::new(NoSink)).expect("the buffers");
    let mut one = session_in(&runtime, None, false, Some(&shared)).expect("the first loads");
    let mut two = session_in(&runtime, None, false, Some(&shared)).expect("the second loads");
    let b = map_b(None);
    // Alternating sessions on the one input and arena: each answer is still the host's.
    for round in 0..4 {
        let session = if round % 2 == 0 { &mut one } else { &mut two };
        let batch = round % MAX_BATCH + 1;
        let a = map_a(round);
        let read = session
            .run(
                ContextKey { shape: 0, batch },
                &bytes(&a[..batch * PER_IMAGE]),
            )
            .expect("a replay");
        let want = host_answer(batch, &a, &b);
        for (g, w) in read.rows.iter().zip(&want) {
            assert!((g - w).abs() <= 1e-5 * (1.0 + w.abs()), "{g} against {w}");
        }
    }
    let small = TrunkBuffers::new(
        &runtime,
        SharedSizes { arena: 1, ..sizes },
        Arc::new(NoSink),
    )
    .expect("the buffers");
    let Err(error) = session_in(&runtime, None, false, Some(&small)) else {
        panic!("a session loaded into an arena of 1 byte");
    };
    assert!(error.to_string().contains("shared arena"), "{error}");
    Ok(())
}

/// The rows of the host answer whose first column is at or above `floor`, by index.
fn kept_by_host(answer: &[f32], floor: f32) -> Vec<(u32, Vec<f32>)> {
    answer
        .as_chunks::<C>()
        .0
        .iter()
        .enumerate()
        .filter(|(_, row)| row[0] >= floor)
        .map(|(i, row)| (i as u32, row.to_vec()))
        .collect()
}

fn kept_rows(image: Option<&ImageRows>) -> Vec<(u32, Vec<f32>)> {
    let Some(ImageRows::Kept(kept)) = image else {
        panic!("a kept image, got {image:?}");
    };
    let mut rows: Vec<(u32, Vec<f32>)> = kept
        .ids
        .iter()
        .copied()
        .zip(
            kept.values
                .as_chunks::<C>()
                .0
                .iter()
                .map(|row| row.to_vec()),
        )
        .collect();
    rows.sort_by_key(|(i, _)| *i);
    rows
}

/// The device range of `a`'s images, as the frame engine's slices are: written, and idle.
pub fn on_card(session: &TrunkSession, a: &[f32]) -> (CudaSlice<u8>, Vec<DeviceSource>) {
    let stream = session.stream();
    let bytes = bytes(a);
    let slice = stream.clone_htod(&bytes).expect("an input on the card");
    let addr = {
        let (addr, _guard) = slice.device_ptr(stream);
        addr
    };
    let parts = vec![DeviceSource::new(addr, bytes.len())];
    (slice, parts)
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_compact_read_gathers_the_rows_at_or_above_the_floor_and_a_crowd_is_read_whole()
-> Result<(), cudakit::Error> {
    let floor = 0.125;
    let spec = |cap| RowsReadSpec {
        width: C,
        keys: vec![0],
        floor,
        cap,
    };
    for (cap, whole) in [(ROWS, false), (1, true)] {
        let Some(mut session) = session_reading(None, true, spec(cap))? else {
            return Ok(());
        };
        for batch in 1..=MAX_BATCH {
            let a = map_a(batch);
            let (_input, parts) = on_card(&session, &a[..batch * PER_IMAGE]);
            let read = session
                .run_compact_from_device(ContextKey { shape: 0, batch }, &parts)
                .expect("a compact replay");
            assert!(read.flagged.is_empty());
            let want = host_answer(batch, &a, &map_b(None));
            assert_eq!(read.images.len(), batch);
            for (image, rows) in read.images.iter().zip(want.as_chunks::<PER_IMAGE>().0) {
                let expected = kept_by_host(rows, floor);
                if whole && expected.len() > cap {
                    let Some(ImageRows::Whole(all)) = image.as_ref() else {
                        panic!("{} rows above a cap of {cap} read whole", expected.len());
                    };
                    for (g, w) in all.iter().zip(rows) {
                        assert!((g - w).abs() <= 1e-5 * (1.0 + w.abs()), "{g} against {w}");
                    }
                    continue;
                }
                let got = kept_rows(image.as_ref());
                assert_eq!(got.len(), expected.len(), "batch {batch}");
                for ((gi, gv), (wi, wv)) in got.iter().zip(&expected) {
                    assert_eq!(gi, wi);
                    for (g, w) in gv.iter().zip(wv) {
                        assert!((g - w).abs() <= 1e-5 * (1.0 + w.abs()), "{g} against {w}");
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_compact_read_leaves_a_flagged_image_unanswered_and_names_it() -> Result<(), cudakit::Error> {
    let spec = RowsReadSpec {
        width: C,
        keys: vec![0],
        floor: 0.125,
        cap: ROWS,
    };
    let Some(mut session) = session_reading(Some((1, f32::NAN)), true, spec)? else {
        return Ok(());
    };
    let a = map_a(0);
    let (_input, parts) = on_card(&session, &a);
    let read = session
        .run_compact_from_device(
            ContextKey {
                shape: 0,
                batch: MAX_BATCH,
            },
            &parts,
        )
        .expect("a compact replay");
    assert_eq!(read.flagged, [1]);
    assert!(read.images[1].is_none(), "a flagged image has no rows");
    assert!(read.images[0].is_some() && read.images[2].is_some());
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_compact_read_asked_of_a_session_built_without_one_is_refused() -> Result<(), cudakit::Error> {
    let Some(mut session) = session(None, true)? else {
        return Ok(());
    };
    let a = map_a(0);
    let (_input, parts) = on_card(&session, &a[..PER_IMAGE]);
    let key = ContextKey { shape: 0, batch: 1 };
    assert!(session.run_compact_from_device(key, &parts).is_err());
    // the refusal queued nothing: the next full read runs
    let (_input, parts) = on_card(&session, &a[..PER_IMAGE]);
    session
        .run_from_device(key, &parts)
        .expect("the next call runs");
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_row_width_the_tails_output_is_not_whole_rows_of_is_refused_at_load()
-> Result<(), cudakit::Error> {
    // 128 floats per image: a width of 7 does not divide it
    let Some(mut session) = session(None, true)? else {
        return Ok(());
    };
    let spec = RowsReadSpec {
        width: 7,
        keys: vec![0],
        floor: 0.0,
        cap: 4,
    };
    assert!(session.with_rows_read(spec).is_err());
    assert!(!session.has_rows_read());
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_best_read_answers_each_rows_first_maximum_and_never_copies_the_rows()
-> Result<(), cudakit::Error> {
    let Some(mut session) = session(None, false)? else {
        return Ok(());
    };
    for batch in 1..=MAX_BATCH {
        let a = map_a(batch);
        let (_input, parts) = on_card(&session, &a[..batch * PER_IMAGE]);
        let read = session
            .run_best_from_device(ContextKey { shape: 0, batch }, &parts, C)
            .expect("a best-class replay");
        assert!(
            read.flagged.is_empty(),
            "an unguarded session flags nothing"
        );
        let (index, value) = (read.index, read.value);
        let want = host_answer(batch, &a, &map_b(None));
        assert_eq!(index.len(), batch * ROWS);
        assert_eq!(value.len(), batch * ROWS);
        for (r, row) in want.chunks(C).enumerate() {
            let (mut best, mut at) = (f32::NEG_INFINITY, u32::MAX);
            for (i, v) in row.iter().enumerate() {
                if *v > best {
                    (best, at) = (*v, i as u32);
                }
            }
            assert_eq!(index[r], at, "row {r} of batch {batch}");
            assert!(
                (value[r] - best).abs() <= 1e-5 * (1.0 + best.abs()),
                "row {r}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_best_read_of_a_guarded_session_names_the_flagged_image_and_answers_the_others()
-> Result<(), cudakit::Error> {
    // map `b` of image 1 holds a NaN: the guard flags that image alone, whose rows are no answer
    let Some(mut session) = session(Some((1, f32::NAN)), true)? else {
        return Ok(());
    };
    let a = map_a(0);
    let key = ContextKey {
        shape: 0,
        batch: MAX_BATCH,
    };
    let (_input, parts) = on_card(&session, &a);
    let read = session
        .run_best_from_device(key, &parts, C)
        .expect("a guarded best-class replay");
    assert_eq!(read.flagged, [1]);
    assert_eq!(read.index.len(), MAX_BATCH * ROWS);
    let want = host_answer(MAX_BATCH, &a, &map_b(None));
    for image in [0, 2] {
        for r in 0..ROWS {
            let row = &want[(image * ROWS + r) * C..][..C];
            let (mut best, mut at) = (f32::NEG_INFINITY, u32::MAX);
            for (i, v) in row.iter().enumerate() {
                if *v > best {
                    (best, at) = (*v, i as u32);
                }
            }
            assert_eq!(read.index[image * ROWS + r], at, "image {image} row {r}");
        }
    }
    // the flags are set again by the next replay: a clean batch reads none
    let (_input, parts) = on_card(&session, &a[..PER_IMAGE]);
    let clean = session
        .run_best_from_device(ContextKey { shape: 0, batch: 1 }, &parts, C)
        .expect("the next replay");
    assert!(clean.flagged.is_empty(), "image 0 is finite");
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_pageable_session_answers_the_same_rows_from_a_block_that_holds_none_and_takes_no_guard()
-> Result<(), cudakit::Error> {
    let runtime = open()?;
    let owned = session_in(&runtime, None, false, None).expect("the session loads");
    // the shared block holds no rows: a pinned session is refused there, a pageable one loads
    let sizes = SharedSizes::of(owned.layout(), 0);
    drop(owned);
    let shared = TrunkBuffers::new(&runtime, sizes, Arc::new(NoSink)).expect("the buffers");
    let Err(error) = session_in(&runtime, None, false, Some(&shared)) else {
        panic!("a pinned session loaded into a block of nothing");
    };
    assert!(error.to_string().contains("shared"), "{error}");
    let mut pageable = session_with(&runtime, None, (false, ReadMode::Pageable), Some(&shared))
        .expect("a pageable session loads");
    let b = map_b(None);
    for batch in 1..=MAX_BATCH {
        let a = map_a(batch);
        let read = pageable
            .run(
                ContextKey { shape: 0, batch },
                &bytes(&a[..batch * PER_IMAGE]),
            )
            .expect("a replay");
        let want = host_answer(batch, &a, &b);
        assert_eq!(read.rows.len(), want.len());
        for (g, w) in read.rows.iter().zip(&want) {
            assert!((g - w).abs() <= 1e-5 * (1.0 + w.abs()), "{g} against {w}");
        }
        assert!(read.flagged.is_empty());
    }
    let Err(error) = session_with(&runtime, None, (true, ReadMode::Pageable), None) else {
        panic!("a guarded session loaded with a pageable read");
    };
    assert!(error.to_string().contains("no guard"), "{error}");
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_session_of_one_batch_binds_that_batch_alone_and_refuses_the_others()
-> Result<(), cudakit::Error> {
    let runtime = open()?;
    let mut session = session_of(&runtime, None, (false, ReadMode::Pinned), (None, Some(2)))
        .expect("the session loads");
    let (a, b) = (map_a(1), map_b(None));
    let read = session
        .run(
            ContextKey { shape: 0, batch: 2 },
            &bytes(&a[..2 * PER_IMAGE]),
        )
        .expect("the batch it holds");
    let want = host_answer(2, &a, &b);
    for (g, w) in read.rows.iter().zip(&want) {
        assert!((g - w).abs() <= 1e-5 * (1.0 + w.abs()), "{g} against {w}");
    }
    for batch in [1, 3] {
        let error = session
            .run(
                ContextKey { shape: 0, batch },
                &bytes(&a[..batch * PER_IMAGE]),
            )
            .expect_err("a batch it does not hold");
        assert!(
            error.to_string().contains("built for 2 to 2"),
            "{batch}: {error}"
        );
    }
    let Err(error) = session_of(&runtime, None, (false, ReadMode::Pinned), (None, Some(4))) else {
        panic!("a batch past the layout's loaded");
    };
    assert!(error.to_string().contains("batches 1 to 3"), "{error}");
    Ok(())
}
