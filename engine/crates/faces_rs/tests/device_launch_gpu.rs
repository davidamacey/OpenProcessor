//! Launched SCRFD batches on a card (plan 16 V4): the compact read the video path asks for, and the
//! full read, launched two at a time and finished later, answer exactly what the one-at-a-time run
//! answers, at batch 1, 3 and 8, FP32 and FP16, with a planted FP16 overflow that fails each batch
//! at the finish naming every image (`fp16_non_finite`), and with a cap so low that images are read
//! whole (the finish replays the batch on its own input, which the next batch has replaced by
//! then). Two batches are in flight at once: the session counts two.
//!
//! The overflow is planted by scaling the weights of the first two convolutions until the largest
//! of each is 32,000 (still an FP16 value): every image then overflows FP16. A compact read is a
//! set of cells in the warps' order, so the kept cells are compared sorted by cell index, each with
//! its values to the bit. (A batch in which only some images overflow is `gpu_nn`'s
//! `session_streams` test.)
//!
//! Pending wave run: needs `--features kernels`, `CUDAKIT_REQUIRE_GPU=1`, `OP_REAL_MODEL_DIR` (a
//! converted SCRFD 10G) and `OP_REAL_INPUT` (`n * 3 * 640 * 640` planar `uint8` bytes); the tests are
//! `#[ignore]`d and a missing one fails them ("not run: missing input ...").
//! `CUDAKIT_REQUIRE_GPU=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 cargo test -p faces_rs --features kernels --test device_launch_gpu -- --ignored --nocapture`

mod common;

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;

use common::{Card, card};
use cudakit::cudarc::driver::{CudaSlice, DevicePtr};
use faces_rs::exec::CompactRows;
use faces_rs::manifest::Manifest;
use faces_rs::recipe::{Recipe, build};
use faces_rs::scrfd::{self, ScrfdSpec};
use faces_rs::weights;
use gpu_nn::net::cuda::{
    CompactOutcome, Consumed, DeviceSource, ImageRows, Model, Outcome, PendingRun, PrecisionError,
    PrecisionSessions, Started,
};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::{Tiles, TuneTable};
use gpu_runtime::ModelId;

const HW: (usize, usize) = (640, 640);
const BATCHES: [usize; 3] = [1, 3, 8];
const MAX_BATCH: usize = 8;
const ROUNDS: usize = 4;
/// The stem's largest weight is scaled to this: still an FP16 value (the session refuses a weight
/// FP16 cannot hold), large enough that real pixels overflow FP16 activations.
const PLANTED_MAX: f32 = 32_000.0;
/// Floats of a cell: two anchors of a score, four box and ten point values.
const CELL: usize = 30;

struct Real {
    dir: PathBuf,
    manifest: Manifest,
    spec: ScrfdSpec,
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
    let spec = ScrfdSpec::from_manifest(&manifest).expect("the architecture");
    let source = std::fs::read(input).expect("the input file");
    assert!(
        !source.is_empty() && source.len().is_multiple_of(3 * HW.0 * HW.1),
        "whole images of {HW:?}"
    );
    Real {
        dir,
        manifest,
        spec,
        source,
    }
}

/// The session of the real detector at `precision` with the compact read `(floor, cap)`, its stem
/// boosted when `planted`.
fn open(
    card: &Card,
    real: &Real,
    (precision, planted): (Precision, bool),
    (floor, cap): (f32, usize),
) -> PrecisionSessions {
    let lowered = scrfd::lower(&real.spec, HW).expect("lowers");
    let ckpt = weights::read(&real.dir, &real.manifest, &real.spec.tensors()).expect("weights");
    let mut host = build(&lowered.weights, &ckpt).expect("the weights");
    let labels: Vec<String> = lowered
        .weights
        .iter()
        .map(|w| match &w.recipe {
            Recipe::Plain(name) => name.clone(),
            other => format!("{other:?}"),
        })
        .collect();
    if planted {
        // the first two convolutions (the tensors of 256 values or more; biases are shorter)
        let convs: Vec<usize> = (0..host.len())
            .filter(|&i| host[i].len() >= 256)
            .take(2)
            .collect();
        for i in convs {
            let largest = host[i].iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let boost = PLANTED_MAX / largest;
            eprintln!("planted: {} x{boost}", labels[i]);
            for v in &mut host[i] {
                *v *= boost;
            }
        }
    }
    let name = format!("scrfd_launch_{precision:?}_{planted}_{cap}");
    let mut session = PrecisionSessions::load(
        &card.runtime,
        (&card.store, &ModelId::new(&name)),
        Model {
            program: &lowered.program,
            labels: labels.iter().map(String::as_str).collect(),
            weights: host,
        },
        (
            MAX_BATCH,
            precision == Precision::Fp16,
            &Tiles(&TuneTable::new()),
        ),
    )
    .expect("a session");
    session
        .with_rows_read(
            CompactRows {
                anchors: real.spec.head.anchors,
                floor,
                cap,
            }
            .spec(),
        )
        .expect("a compact read");
    session
}

fn batch_bytes(real: &Real, (round, batch): (usize, usize), black: bool) -> Vec<u8> {
    let image = 3 * HW.0 * HW.1;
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

/// An image's answer, comparable to the bit: kept cells sorted by index, or every value.
#[derive(Debug, PartialEq)]
enum Bits {
    Kept(Vec<(u32, Vec<u32>)>),
    Whole(Vec<u32>),
}

fn image_bits(image: &ImageRows) -> Bits {
    match image {
        ImageRows::Kept(kept) => {
            let mut cells: Vec<(u32, Vec<u32>)> = kept
                .ids
                .iter()
                .zip(kept.values.chunks(CELL))
                .map(|(id, v)| (*id, v.iter().map(|x| x.to_bits()).collect()))
                .collect();
            cells.sort();
            Bits::Kept(cells)
        }
        ImageRows::Whole(rows) => Bits::Whole(rows.iter().map(|x| x.to_bits()).collect()),
    }
}

/// The comparable form of an answer, compact or full; `failed` names the images of a batch that
/// failed with `fp16_non_finite` (then no image has rows).
#[derive(Debug, PartialEq)]
struct Answer {
    images: Vec<Bits>,
    precision: Option<Precision>,
    failed: Vec<usize>,
}

impl From<CompactOutcome> for Answer {
    fn from(o: CompactOutcome) -> Self {
        Self {
            images: o.images.iter().map(image_bits).collect(),
            precision: Some(o.precision),
            failed: Vec::new(),
        }
    }
}

impl From<Outcome> for Answer {
    fn from(o: Outcome) -> Self {
        Self {
            images: vec![Bits::Whole(o.rows.iter().map(|x| x.to_bits()).collect())],
            precision: Some(o.precision),
            failed: Vec::new(),
        }
    }
}

/// The answer of a run, or the images it named as not finite.
fn answer<T: Into<Answer>>(run: Result<T, PrecisionError>) -> Answer {
    match run {
        Ok(o) => o.into(),
        Err(PrecisionError::NonFinite { images }) => Answer {
            images: Vec::new(),
            precision: None,
            failed: images,
        },
        Err(other) => panic!("{other}"),
    }
}

/// The two ways a session is read: one step, or launched and finished.
#[derive(Clone, Copy, Debug)]
enum Read {
    Compact,
    Full,
}

fn one_step(
    session: &mut PrecisionSessions,
    (read, precision, batch): (Read, Precision, usize),
    part: DeviceSource,
) -> Answer {
    match read {
        Read::Compact => answer(session.run_compact_from_device_at(precision, batch, &[part])),
        Read::Full => answer(session.run_from_device_at(precision, batch, &[part])),
    }
}

fn launch(
    session: &mut PrecisionSessions,
    (read, precision, batch): (Read, Precision, usize),
    part: DeviceSource,
) -> PendingRun {
    let pending = match read {
        Read::Compact => match session
            .launch_compact_from_device_at(precision, batch, &[part])
            .expect("launched")
        {
            Started::Queued(pending) => Some(pending),
            Started::Done(_) => None,
        },
        Read::Full => match session
            .launch_from_device_at(precision, batch, &[part])
            .expect("launched")
        {
            Started::Queued(pending) => Some(pending),
            Started::Done(_) => None,
        },
    };
    pending.expect("a batch at the session's precision is queued")
}

fn finish(session: &mut PrecisionSessions, read: Read, pending: PendingRun) -> Answer {
    match read {
        Read::Compact => answer(session.finish_compact(pending)),
        Read::Full => answer(session.finish(pending)),
    }
}

/// What the rows came to.
#[derive(Default)]
struct Seen {
    failed: usize,
    whole: usize,
}

fn compare(
    card: &Card,
    real: &Real,
    session: &mut PrecisionSessions,
    (read, precision, batch, planted): (Read, Precision, usize, bool),
) -> Seen {
    let fill = || -> Vec<Slot> {
        (0..ROUNDS)
            .map(|round| Slot::new(card, &batch_bytes(real, (round, batch), planted)))
            .collect()
    };
    let (slots, fresh) = (fill(), fill());
    let how = (read, precision, batch);
    let want: Vec<Answer> = slots
        .iter()
        .map(|s| one_step(session, how, s.part(card)))
        .collect();
    let mut flying = VecDeque::new();
    let mut got = Vec::new();
    for slot in &fresh {
        flying.push_back(launch(session, how, slot.part(card)));
        assert!(slot.consumed.completion().is_none(), "the slot is held");
        if flying.len() == 2 {
            assert_eq!(session.in_flight(), 2, "two batches in flight");
            got.push(finish(session, read, flying.pop_front().expect("one")));
        }
    }
    while let Some(pending) = flying.pop_front() {
        got.push(finish(session, read, pending));
    }
    assert_eq!(session.in_flight(), 0);
    let mut seen = Seen::default();
    for (round, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(
            g, w,
            "{read:?} {precision:?} batch {batch} planted {planted} round {round}"
        );
        seen.failed += g.failed.len();
        seen.whole += g
            .images
            .iter()
            .filter(|b| matches!(b, Bits::Whole(_)))
            .count();
    }
    for slot in &fresh {
        let read = slot.consumed.completion().expect("reported at landing");
        assert!(read.is_complete());
    }
    eprintln!(
        "{read:?} {precision:?} batch {batch} planted {planted}: {ROUNDS} batches identical, \
         images failed {}, whole {}",
        seen.failed, seen.whole
    );
    seen
}

/// A score floor for faces, and the cap the engine uses (`COMPACT_CELL_CAP`).
const FLOOR: f32 = 0.2;
const CAP: usize = 256;

#[test]
#[ignore = "needs a card, OP_REAL_MODEL_DIR and OP_REAL_INPUT"]
fn launched_compact_and_full_reads_answer_the_one_at_a_time_run_to_the_bit() {
    let real = real();
    let card = card();
    for precision in [Precision::Fp32, Precision::Fp16] {
        let mut session = open(&card, &real, (precision, false), (FLOOR, CAP));
        for batch in BATCHES {
            for read in [Read::Compact, Read::Full] {
                let seen = compare(&card, &real, &mut session, (read, precision, batch, false));
                assert_eq!(
                    seen.failed, 0,
                    "real pixels do not overflow the unboosted model"
                );
            }
        }
    }
    let mut planted = open(&card, &real, (Precision::Fp16, true), (FLOOR, CAP));
    let mut failed = 0;
    for batch in BATCHES {
        for read in [Read::Compact, Read::Full] {
            failed += compare(
                &card,
                &real,
                &mut planted,
                (read, Precision::Fp16, batch, true),
            )
            .failed;
        }
    }
    assert!(
        failed > 0,
        "the planted overflow failed its images with fp16_non_finite"
    );
}

#[test]
#[ignore = "needs a card, OP_REAL_MODEL_DIR and OP_REAL_INPUT"]
fn a_launched_compact_read_above_its_cap_reads_the_image_whole_from_its_own_pass() {
    let real = real();
    let card = card();
    let mut whole = 0;
    for precision in [Precision::Fp32, Precision::Fp16] {
        // a floor this low and a cap of 2 put most images above the cap
        let mut session = open(&card, &real, (precision, false), (0.02, 2));
        for batch in BATCHES {
            whole += compare(
                &card,
                &real,
                &mut session,
                (Read::Compact, precision, batch, false),
            )
            .whole;
        }
    }
    assert!(whole > 0, "images above the cap were read whole");
}
