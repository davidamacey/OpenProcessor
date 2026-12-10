//! The trunk session on a real device: a stand-in engine copies known maps (device to device, so
//! the copy can be captured) into the outputs it was bound to, the session captures `[engine] +
//! [guard] + [tail]` as one graph per batch and replays it, and the tail's answer equals the host
//! runner's on the same maps. A NaN in one image's map flags that image alone.
//!
//! Pending wave run: needs `--features kernels`, the `conv`, `yolo` and `norm` areas built (the
//! `norm` area with `norm_finite_flag_f32`) and `CUDAKIT_REQUIRE_GPU=1`; without the switch the
//! tests return at once.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- trunk`

use std::collections::HashMap;
use std::sync::Arc;

use cudakit::cudarc::driver::{CudaSlice, CudaStream, DevicePtr, result, sys};
use gpu_nn::net::cuda::{
    Bindings, ContextKey, ShapeProfile, ShapeSpec, Trunk, TrunkError, TrunkLoad, TrunkOutput,
    TrunkSession, TrunkWeights,
};
use gpu_nn::net::heads::Softmax;
use gpu_nn::net::host::{self, Feed};
use gpu_nn::net::session::arena;
use gpu_nn::net::{BufferDesc, BufferId, Maps, Program, ProgramInput, Step, View};
use gpu_runtime::NoSink;

use crate::device::open;

const ROWS: usize = 16;
const C: usize = 8;
const MAX_BATCH: usize = 3;
const PER_IMAGE: usize = ROWS * C;

/// Two maps (buffers 0 and 1) read by two softmaxes into buffer 2.
fn tail() -> Program {
    let view = |buf: u32| View {
        buf: BufferId(buf),
        c_off: 0,
        c: C,
        row_off: 0,
    };
    let softmax = |src: u32| {
        Step::Softmax(Softmax {
            src: view(src),
            dst: view(2),
            rows: ROWS,
        })
    };
    Program {
        buffers: vec![BufferDesc { rows: ROWS, c: C }; 3],
        weights: Vec::new(),
        steps: vec![softmax(0), softmax(1)],
        input: ProgramInput::Maps(Maps::new(&[BufferId(0), BufferId(1)]).expect("two maps")),
        output: BufferId(2),
    }
}

/// Values of every map for `MAX_BATCH` images; image `nan_in` of map 1 holds a NaN when given.
fn maps(nan_in: Option<usize>) -> [Vec<f32>; 2] {
    let make = |seed: usize| -> Vec<f32> {
        (0..MAX_BATCH * PER_IMAGE)
            .map(|i| ((i * 31 + seed * 17) % 29) as f32 * 0.25 - 3.0)
            .collect()
    };
    let (a, mut b) = (make(1), make(2));
    if let Some(image) = nan_in {
        b[image * PER_IMAGE + 5] = f32::NAN;
    }
    [a, b]
}

/// An engine that copies prepared maps into its bound outputs, on the stream it is given.
struct Copier {
    stream: Arc<CudaStream>,
    shapes: Vec<ShapeProfile>,
    sources: Vec<CudaSlice<f32>>,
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
        self.bound.insert((key.shape, key.batch), at.clone());
        Ok(())
    }

    fn enqueue(&mut self, key: ContextKey, stream: u64) -> Result<(), TrunkError> {
        let fail = |e: cudakit::cudarc::driver::DriverError| TrunkError::Enqueue {
            key,
            reason: e.to_string(),
        };
        let at = &self.bound[&(key.shape, key.batch)];
        for (dst, source) in at.outputs.iter().zip(&self.sources) {
            let (src, _guard) = source.device_ptr(&self.stream);
            // SAFETY: `dst` is a bound output of `key.batch * PER_IMAGE` floats inside the session's
            // arena, `src` a device buffer of `MAX_BATCH * PER_IMAGE` floats that outlives the
            // copy; the stream is the session's own.
            unsafe {
                result::memcpy_dtod_async(
                    *dst,
                    src,
                    key.batch * PER_IMAGE * 4,
                    stream as usize as sys::CUstream,
                )
            }
            .map_err(fail)?;
        }
        Ok(())
    }
}

/// A loaded session and the maps its engine writes.
type Loaded = (TrunkSession, [Vec<f32>; 2]);

fn session(nan_in: Option<usize>, guard: bool) -> Result<Option<Loaded>, cudakit::Error> {
    let Some(runtime) = open()? else {
        return Ok(None);
    };
    let runtime = Arc::new(runtime);
    let data = maps(nan_in);
    let stream = Arc::clone(runtime.stream());
    let sources = data
        .iter()
        .map(|m| stream.clone_htod(m).expect("a source"))
        .collect();
    let outputs = [("a", 0), ("b", 1)]
        .map(|(name, map)| TrunkOutput {
            name: name.to_owned(),
            map: BufferId(map),
            bytes_per_image: (PER_IMAGE * 4) as u64,
        })
        .to_vec();
    let engine = Copier {
        stream,
        shapes: vec![ShapeProfile {
            min_batch: 1,
            max_batch: MAX_BATCH,
            input_bytes_per_image: 12,
            outputs,
        }],
        sources,
        bound: HashMap::new(),
    };
    let tail = tail();
    let session = TrunkSession::load(
        &runtime,
        Box::new(engine),
        TrunkLoad {
            shapes: vec![ShapeSpec {
                tail: &tail,
                input_bytes: 12,
            }],
            max_batch: MAX_BATCH,
            guard,
            weights: TrunkWeights {
                buffers: &[],
                keep: Box::new(()),
            },
            sink: Arc::new(NoSink),
        },
    )
    .expect("the session loads");
    Ok(Some((session, data)))
}

fn host_answer(batch: usize, data: &[Vec<f32>; 2]) -> Vec<f32> {
    let tail = tail();
    let plan = arena(&tail, batch).expect("a plan");
    let slices: Vec<&[f32]> = data.iter().map(|m| &m[..batch * PER_IMAGE]).collect();
    let feeds = [
        Feed {
            buffer: BufferId(0),
            data: slices[0],
        },
        Feed {
            buffer: BufferId(1),
            data: slices[1],
        },
    ];
    host::run_with(&tail, &[], &plan, batch, &[], &feeds).expect("the host run")
}

#[test]
fn every_batch_replays_the_engine_then_the_tail_and_matches_the_host_runner()
-> Result<(), cudakit::Error> {
    let Some((mut session, data)) = session(None, false)? else {
        return Ok(());
    };
    for batch in 1..=MAX_BATCH {
        let key = ContextKey { shape: 0, batch };
        let input = vec![0u8; session.input_bytes(key).expect("a context")];
        // Twice: a replay reads nothing the first one left behind.
        for _ in 0..2 {
            let read = session.run(key, &input).expect("a replay");
            let want = host_answer(batch, &data);
            assert_eq!(read.rows.len(), want.len());
            for (g, w) in read.rows.iter().zip(&want) {
                assert!((g - w).abs() <= 1e-5 * (1.0 + w.abs()), "{g} against {w}");
            }
            assert!(read.flagged.is_empty());
        }
    }
    Ok(())
}

#[test]
fn a_non_finite_map_value_flags_its_image_alone() -> Result<(), cudakit::Error> {
    let Some((mut session, _)) = session(Some(1), true)? else {
        return Ok(());
    };
    let flagged = |batch: usize, session: &mut TrunkSession| {
        let key = ContextKey { shape: 0, batch };
        let input = vec![0u8; session.input_bytes(key).expect("a context")];
        session.run(key, &input).expect("a replay").flagged
    };
    assert_eq!(flagged(1, &mut session), Vec::<usize>::new());
    assert_eq!(flagged(2, &mut session), [1]);
    assert_eq!(flagged(3, &mut session), [1]);
    // The flags are zeroed by every replay: a clean batch after a flagged one is clean.
    assert_eq!(flagged(1, &mut session), Vec::<usize>::new());
    Ok(())
}

#[test]
fn a_batch_the_session_was_not_built_for_is_refused() -> Result<(), cudakit::Error> {
    let Some((mut session, _)) = session(None, false)? else {
        return Ok(());
    };
    for batch in [0, MAX_BATCH + 1] {
        let key = ContextKey { shape: 0, batch };
        assert!(session.run(key, &[]).is_err(), "batch {batch}");
    }
    Ok(())
}
