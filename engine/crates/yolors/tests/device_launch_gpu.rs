//! Launched batches on a card (plan 16 V4): batches launched two at a time and finished later answer
//! exactly what the one-at-a-time run answers, to the bit, at batch 1, 3 and 8, FP32 and FP16, and
//! with a planted FP16 overflow that fails each batch at the finish naming every image
//! (`fp16_non_finite`), as the one-at-a-time run does. Two batches are in flight at once: the
//! session counts two, and the first batch's copies out are seen still pending on the card when the
//! second is queued behind them.
//!
//! The overflow is planted by scaling the weights of the first two convolutions until the largest
//! of each is 32,000 (still an FP16 value): every image then overflows FP16. (A batch in which only
//! some images overflow is `gpu_nn`'s `session_streams` test.)
//!
//! Pending wave run: needs `--features kernels`, `CUDAKIT_REQUIRE_GPU=1`, `OP_REAL_MODEL_DIR` (a
//! converted YOLO26s or YOLO11s) and `OP_REAL_INPUT` (`n * 3 * h * w` planar `uint8` bytes at the
//! manifest's input size); the tests are `#[ignore]`d and a missing one fails them ("not run: missing input ...").
//! `CUDAKIT_REQUIRE_GPU=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 cargo test -p yolors --features kernels --test device_launch_gpu -- --ignored --nocapture`

mod common;
mod device_support;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use cudakit::cudarc::driver::{CudaSlice, DevicePtr};
use device_support::{Card, card, rows};
use gpu_nn::net::cuda::{
    Consumed, DeviceSource, Model, Outcome, PendingRun, PrecisionError, PrecisionSessions, Started,
};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::{Tiles, TuneTable};
use gpu_runtime::ModelId;
use yolors::arch::{Spec, lower};
use yolors::exec::{DeviceSession, ModelFiles};
use yolors::manifest::Manifest;
use yolors::weights;

const BATCHES: [usize; 3] = [1, 3, 8];
const MAX_BATCH: usize = 8;
/// Batches per row: enough for every launch to find one batch in flight before it.
const ROUNDS: usize = 4;
/// The stem's largest weight is scaled to this: still an FP16 value (the session refuses a weight
/// FP16 cannot hold), large enough that real pixels overflow FP16 activations.
const PLANTED_MAX: f32 = 32_000.0;

struct Real {
    dir: PathBuf,
    manifest: Manifest,
    spec: Spec,
    hw: (usize, usize),
    source: Vec<u8>,
}

fn real() -> Real {
    let (dir, input) = (
        gpu_parity::inputs::required(
            "OP_REAL_MODEL_DIR",
            "a converted model folder (model.json and model.safetensors)",
        ),
        gpu_parity::inputs::required(
            "OP_REAL_INPUT",
            "a file of planar uint8 inputs for the model",
        ),
    );
    let dir = PathBuf::from(dir);
    let manifest = Manifest::read(&dir).expect("model.json");
    let spec = Spec::from_manifest(&manifest).expect("the architecture");
    let hw = manifest.input_hw().expect("an input size");
    let source = std::fs::read(input).expect("the input file");
    assert!(
        !source.is_empty() && source.len().is_multiple_of(3 * hw.0 * hw.1),
        "whole images of {hw:?}"
    );
    Real {
        dir,
        manifest,
        spec,
        hw,
        source,
    }
}

/// The session of the real model at `precision`, its stem boosted when `planted`.
fn open(card: &Card, real: &Real, precision: Precision, planted: bool) -> PrecisionSessions {
    let lowered = lower(&real.spec, real.hw).expect("lowers");
    let mut host = weights::load(&real.dir, &real.manifest, &lowered.weights).expect("the weights");
    if planted {
        // the first two convolutions (the tensors of 256 values or more; biases are shorter)
        let convs: Vec<usize> = (0..host.len())
            .filter(|&i| host[i].len() >= 256)
            .take(2)
            .collect();
        for i in convs {
            let largest = host[i].iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let boost = PLANTED_MAX / largest;
            eprintln!("planted: {} x{boost}", lowered.weights[i].name);
            for v in &mut host[i] {
                *v *= boost;
            }
        }
    }
    let name = format!("launch_{precision:?}_{planted}");
    PrecisionSessions::load(
        &card.runtime,
        (&card.store, &ModelId::new(&name)),
        Model {
            program: &lowered.program,
            labels: lowered.weights.iter().map(|w| w.name.as_str()).collect(),
            weights: host,
        },
        (
            MAX_BATCH,
            precision == Precision::Fp16,
            &Tiles(&TuneTable::new()),
        ),
    )
    .expect("a session")
}

/// Batch `round` of `batch` images cycled from the real images at an offset of `round`; with
/// `black`, every other image (by position plus round) is black instead, for more inputs that
/// differ between consecutive batches.
fn batch_bytes(real: &Real, (round, batch): (usize, usize), black: bool) -> Vec<u8> {
    let image = 3 * real.hw.0 * real.hw.1;
    let count = real.source.len() / image;
    (0..batch)
        .flat_map(|i| {
            let k = (round * 5 + i) % count;
            if black && (round + i).is_multiple_of(2) {
                vec![0u8; image]
            } else {
                real.source[k * image..(k + 1) * image].to_vec()
            }
        })
        .collect()
}

/// One call's slot on the card: the bytes, written and finished before any model reads them.
struct Slot {
    bytes: CudaSlice<u8>,
    consumed: Arc<Consumed>,
}

impl Slot {
    fn new(card: &Card, host: &[u8]) -> Self {
        let stream = card.runtime.stream();
        let bytes = stream.clone_htod(host).expect("an upload");
        stream.synchronize().expect("the upload is done");
        Self {
            bytes,
            consumed: Consumed::new(),
        }
    }

    fn part(&self, card: &Card) -> DeviceSource {
        let (addr, _guard) = self.bytes.device_ptr(card.runtime.stream());
        DeviceSource::new(addr, self.bytes.len()).reporting(Arc::clone(&self.consumed))
    }
}

/// A batch's answer to the bit, or the images it names as not finite.
type Answer = Result<(Vec<u32>, Precision), Vec<usize>>;

fn bits(run: Result<Outcome, PrecisionError>) -> Answer {
    match run {
        Ok(o) => Ok((o.rows.iter().map(|v| v.to_bits()).collect(), o.precision)),
        Err(PrecisionError::NonFinite { images }) => Err(images),
        Err(other) => panic!("{other}"),
    }
}

/// The images an answer names as not finite.
fn failed(answer: &Answer) -> usize {
    answer.as_ref().err().map_or(0, Vec::len)
}

fn queued(started: Started<Outcome>) -> PendingRun {
    match started {
        Started::Queued(pending) => pending,
        Started::Done(_) => panic!("a batch at the session's precision is queued"),
    }
}

/// What a row of launches saw: batches still pending on the card when the next was queued.
#[derive(Default)]
struct Seen {
    overlapped: usize,
    failed: usize,
}

/// Runs `ROUNDS` batches of `batch` one at a time, then launched two at a time, and asserts the
/// same outcome to the bit for each.
fn compare(
    card: &Card,
    real: &Real,
    session: &mut PrecisionSessions,
    (precision, batch, planted): (Precision, usize, bool),
    seen: &mut Seen,
) {
    let slots: Vec<Slot> = (0..ROUNDS)
        .map(|round| Slot::new(card, &batch_bytes(real, (round, batch), planted)))
        .collect();
    let want: Vec<Answer> = slots
        .iter()
        .map(|slot| bits(session.run_from_device_at(precision, batch, &[slot.part(card)])))
        .collect();
    let fresh: Vec<Slot> = (0..ROUNDS)
        .map(|round| Slot::new(card, &batch_bytes(real, (round, batch), planted)))
        .collect();
    let mut flying = std::collections::VecDeque::new();
    let mut got = Vec::new();
    for slot in &fresh {
        let pending = queued(
            session
                .launch_from_device_at(precision, batch, &[slot.part(card)])
                .expect("launched"),
        );
        assert!(
            slot.consumed.completion().is_none(),
            "a launched batch keeps its slot until it lands"
        );
        if let Some(before) = flying.back() {
            let before: &PendingRun = before;
            seen.overlapped += usize::from(!before.is_complete());
            assert_eq!(session.in_flight(), 2, "two batches in flight");
        }
        flying.push_back(pending);
        if flying.len() == 2 {
            got.push(bits(session.finish(flying.pop_front().expect("one"))));
        }
    }
    while let Some(pending) = flying.pop_front() {
        got.push(bits(session.finish(pending)));
    }
    assert_eq!(session.in_flight(), 0);
    for (round, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(
            g, w,
            "{precision:?} batch {batch} planted {planted} round {round}"
        );
        seen.failed += failed(g);
    }
    for slot in &fresh {
        let read = slot
            .consumed
            .completion()
            .expect("a landed batch reports its read");
        assert!(read.is_complete(), "the read is over once the batch landed");
    }
    eprintln!(
        "{precision:?} batch {batch} planted {planted}: {ROUNDS} batches identical, images failed {}",
        got.iter().map(failed).sum::<usize>()
    );
}

#[test]
#[ignore = "needs a card, OP_REAL_MODEL_DIR and OP_REAL_INPUT"]
fn launched_batches_answer_the_one_at_a_time_run_to_the_bit_with_two_in_flight() {
    let real = real();
    let card = card();
    let mut seen = Seen::default();
    for precision in [Precision::Fp32, Precision::Fp16] {
        let mut session = open(&card, &real, precision, false);
        for batch in BATCHES {
            compare(
                &card,
                &real,
                &mut session,
                (precision, batch, false),
                &mut seen,
            );
        }
    }
    assert_eq!(
        seen.failed, 0,
        "real pixels do not overflow the unboosted model"
    );
    let mut planted = open(&card, &real, Precision::Fp16, true);
    let mut reruns = Seen::default();
    for batch in BATCHES {
        compare(
            &card,
            &real,
            &mut planted,
            (Precision::Fp16, batch, true),
            &mut reruns,
        );
    }
    assert!(
        reruns.failed > 0,
        "the planted overflow failed its images with fp16_non_finite"
    );
    seen.overlapped += reruns.overlapped;
    eprintln!(
        "batches still pending on the card when the next was queued: {}",
        seen.overlapped
    );
    assert!(
        seen.overlapped > 0,
        "at least one batch was still running on the card when the next was queued"
    );
}

#[test]
#[ignore = "needs a card, OP_REAL_MODEL_DIR and OP_REAL_INPUT"]
fn the_device_session_launches_and_finishes_with_the_answers_of_its_one_step_run() {
    let real = real();
    let card = card();
    let mut session = DeviceSession::with_precision(
        &card.runtime,
        (&card.store, &ModelId::new("launch_device_session")),
        ModelFiles {
            folder: Path::new(&real.dir),
            manifest: &real.manifest,
            spec: &real.spec,
        },
        (real.hw, MAX_BATCH),
        (Precision::Fp16, &TuneTable::new()),
    )
    .expect("a device session");
    let (one, two) = (
        Slot::new(&card, &batch_bytes(&real, (0, 3), false)),
        Slot::new(&card, &batch_bytes(&real, (1, 3), false)),
    );
    let want: Vec<_> = [&one, &two]
        .iter()
        .map(|s| {
            rows(
                &session
                    .run_from_device_at(Precision::Fp16, 3, &[s.part(&card)])
                    .expect("one step")
                    .answers,
            )
        })
        .collect();
    let launch = |session: &mut DeviceSession, slot: &Slot| match session
        .launch_from_device_at(Precision::Fp16, 3, &[slot.part(&card)])
        .expect("launched")
    {
        Started::Queued(pending) => pending,
        Started::Done(_) => panic!("queued"),
    };
    let as_bits = |r: &Vec<Vec<f32>>| -> Vec<Vec<u32>> {
        r.iter()
            .map(|i| i.iter().map(|v| v.to_bits()).collect())
            .collect()
    };
    let first = launch(&mut session, &one);
    let second = launch(&mut session, &two);
    assert_eq!(session.in_flight(), 2);
    let got = [
        rows(&session.finish(first).expect("first").answers),
        rows(&session.finish(second).expect("second").answers),
    ];
    assert_eq!(as_bits(&got[0]), as_bits(&want[0]));
    assert_eq!(as_bits(&got[1]), as_bits(&want[1]));
    // a batch run to its answers while another is in flight (the runtime does that for a batch of
    // several groups) reads through the session's other block and leaves the launched one intact
    let first = launch(&mut session, &one);
    let between = rows(
        &session
            .run_from_device_at(Precision::Fp16, 3, &[two.part(&card)])
            .expect("one step beside a launched batch")
            .answers,
    );
    assert_eq!(session.in_flight(), 1);
    let first = rows(&session.finish(first).expect("first").answers);
    assert_eq!(as_bits(&between), as_bits(&want[1]));
    assert_eq!(as_bits(&first), as_bits(&want[0]));
}
