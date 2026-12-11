//! The one-output networks' TensorRT side without a card: the tails built from a record, the lease,
//! the refusals of a record that is not the family's, and the run's choice of shape.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gpu_nn::net::cuda::{BestRead, DeviceSource, TrunkRead};

use super::*;
use crate::models::trt::detect::{OpenRerun, Rerun, RerunCounts};
use crate::models::trt::engine_json::{
    BuildRecord, CardRecord, InputRecord, OutputRecord, ProfileRecord, TrtRecord,
};
use crate::models::trt::ocr::rec_forward;
use crate::models::wired::{Forward, test_support::job_of};

const MAX_BATCH: usize = 4;
const BY: &str = "enc";
const SCRATCH: i64 = 4096;

/// The record a build of a one-output network would write: `role` rows of `c` channels, `rows`
/// rows at each of `hw`.
fn record(role: &str, hw: &[(usize, usize)], rows: &[usize], c: i64) -> EngineRecord {
    let name = format!("{role}_rows");
    let profiles = hw
        .iter()
        .zip(rows)
        .map(|(&(h, w), &r)| ProfileRecord {
            shape: (h as i64, w as i64),
            min: 1,
            opt: 2,
            max: MAX_BATCH as i64,
            device_memory_bytes: SCRATCH,
            outputs: vec![(name.clone(), vec![MAX_BATCH as i64, r as i64, c])],
        })
        .collect();
    let sha = "0".repeat(64);
    EngineRecord {
        model: "net".to_owned(),
        version: 1,
        family: "pe".to_owned(),
        source_sha256: sha.clone(),
        model_json_sha256: sha.clone(),
        safetensors_sha256: sha.clone(),
        trt: TrtRecord {
            version: "11.5.0.63".to_owned(),
            lib_version: 110_500,
            cuda: "cu13".to_owned(),
        },
        card: CardRecord {
            compute_capability: "8.6".to_owned(),
            name: "NVIDIA RTX A6000".to_owned(),
        },
        build: BuildRecord {
            precision: "fp32".to_owned(),
            tf32: true,
            recipe: 2,
        },
        inputs: vec![InputRecord {
            name: "images".to_owned(),
            dtype: "uint8".to_owned(),
            shape: vec![-1, 3, -1, -1],
        }],
        outputs: vec![OutputRecord {
            name,
            dtype: "float32".to_owned(),
            shape: vec![-1, -1, c],
            role: role.to_owned(),
            levels: vec![1],
        }],
        profiles,
        plan_sha256: sha,
        plan_bytes: 1,
        weights_bytes: 0,
        built_at: "2026-12-10T12:00:00Z".to_owned(),
        key: "0".repeat(16),
    }
}

#[test]
fn an_embedding_gets_an_l2_norm_tail_and_the_others_get_none() {
    let hw = [(224, 224)];
    let embedding = RowsTails::of(&record("embedding", &hw, &[1], 1024), &hw, Rows::Embedding)
        .expect("an embedding");
    assert_eq!(embedding.sizes, [(1, 1024)]);
    assert_eq!(embedding.channels(), 1024);
    let [tail] = &embedding.tails[..] else {
        panic!("one tail");
    };
    assert!(matches!(tail.steps[..], [Step::L2Norm(_)]));
    assert_eq!(
        tail.output,
        BufferId(1),
        "the normalised copy is the answer"
    );
    assert_eq!(embedding.roles, [vec![("embedding", BufferId(0))]]);

    let map = [(64, 96)];
    let plain = RowsTails::of(&record("map", &map, &[64 * 96], 1), &map, Rows::Map).expect("a map");
    assert!(plain.tails[0].steps.is_empty(), "no tail on the card");
    assert_eq!(
        plain.tails[0].output,
        BufferId(0),
        "the engine's rows are the answer"
    );
    assert_eq!(plain.sizes, [(64 * 96, 1)]);
}

#[test]
fn the_rows_of_each_shape_come_from_its_profile() {
    let hw = [(48, 72), (48, 160)];
    let tails = RowsTails::of(
        &record("probabilities", &hw, &[9, 20], 10),
        &hw,
        Rows::Probabilities,
    )
    .expect("two widths");
    assert_eq!(tails.sizes, [(9, 10), (20, 10)]);
    assert_eq!(tails.tails[1].buffers[0].rows, 20);
}

#[test]
fn a_record_that_is_not_this_networks_is_refused_naming_both() {
    let hw = [(224, 224)];
    let good = record("embedding", &hw, &[1], 8);
    let why = RowsTails::of(&good, &hw, Rows::Map).expect_err("another role");
    assert!(
        why.contains("\"embedding\"") && why.contains("\"map\""),
        "{why}"
    );

    let mut two = good.clone();
    two.outputs.push(two.outputs[0].clone());
    let why = RowsTails::of(&two, &hw, Rows::Embedding).expect_err("two outputs");
    assert!(why.contains("2 outputs"), "{why}");

    let why = RowsTails::of(&good, &[(336, 336)], Rows::Embedding).expect_err("no profile");
    assert!(why.contains("no profile at 336x336"), "{why}");

    let mut bad = good.clone();
    bad.profiles[0].outputs[0].1 = vec![MAX_BATCH as i64, 1];
    let why = RowsTails::of(&bad, &hw, Rows::Embedding).expect_err("not rows");
    assert!(why.contains("not [batch, rows, C]"), "{why}");

    let mut empty = good;
    empty.profiles[0].outputs[0].1[2] = 0;
    assert!(RowsTails::of(&empty, &hw, Rows::Embedding).is_err());
}

#[test]
fn shapes_whose_rows_differ_in_width_are_refused() {
    let hw = [(48, 72), (48, 160)];
    let mut r = record("probabilities", &hw, &[9, 20], 10);
    r.profiles[1].outputs[0].1[2] = 12;
    let why = RowsTails::of(&r, &hw, Rows::Probabilities).expect_err("two widths");
    assert!(why.contains("12 channels") && why.contains("10"), "{why}");
}

#[test]
fn the_lease_is_planned_from_the_record_alone() {
    let hw = [(224, 224)];
    let r = record("embedding", &hw, &[1], 1024);
    let tails = RowsTails::of(&r, &hw, Rows::Embedding).expect("tails");
    let lease = rows_lease(&r, &tails, MAX_BATCH, false).expect("a lease");
    // the input of the largest batch, the scratch, and both embedding buffers of every image
    let input = (MAX_BATCH * 3 * 224 * 224) as u64;
    assert!(lease > input + SCRATCH as u64, "{lease}");
    let two_buffers = 2 * (MAX_BATCH * 1024 * 4) as u64;
    assert!(lease >= input + SCRATCH as u64 + two_buffers, "{lease}");

    // a plain network has one buffer, so the same rows lease less
    let plain_record = record("slots", &hw, &[1], 1024);
    let plain = RowsTails::of(&plain_record, &hw, Rows::Slots).expect("plain");
    let smaller = rows_lease(&plain_record, &plain, MAX_BATCH, false).expect("a lease");
    assert!(smaller < lease, "{smaller} < {lease}");

    let mut short = r;
    short.profiles[0].max = 2;
    short.profiles[0].outputs[0].1[0] = 2;
    let why = rows_lease(&short, &tails, MAX_BATCH, false).expect_err("a profile ending at 2");
    assert!(why.contains("ends at a batch of 2"), "{why}");
}

/// A trunk run that answers `batch` rows of one value, and says which shape it ran.
struct Echo {
    seen: Vec<(usize, usize)>,
    flagged: Vec<usize>,
}

impl TrunkRun for Echo {
    fn run(
        &mut self,
        shape: usize,
        batch: usize,
        _parts: &[DeviceSource],
    ) -> Result<TrunkRead, Fault> {
        self.seen.push((shape, batch));
        Ok(TrunkRead {
            rows: vec![shape as f32; batch * 2],
            flagged: self.flagged.clone(),
        })
    }
}

#[test]
fn a_run_picks_the_session_of_the_inputs_shape_and_refuses_another() {
    let hw = [(48, 72), (48, 160)];
    let tails = RowsTails::of(
        &record("probabilities", &hw, &[9, 20], 10),
        &hw,
        Rows::Probabilities,
    )
    .expect("tails");
    let mut rows = TrtRows::new(
        Box::new(Echo {
            seen: Vec::new(),
            flagged: Vec::new(),
        }),
        plain(),
        &tails,
    );
    assert_eq!(rows.rows(&[3, 48, 160], 2, &[]).expect("rows"), [1.0; 4]);
    assert_eq!(rows.rows(&[3, 48, 72], 1, &[]).expect("rows"), [0.0; 2]);
    let why = rows
        .rows(&[3, 48, 100], 1, &[])
        .expect_err("an unbuilt width");
    assert!(format!("{why:?}").contains("(48, 100)"), "{why:?}");
    let why = rows.rows(&[1, 48, 72], 1, &[]).expect_err("not planes");
    assert!(format!("{why:?}").contains("[1, 48, 72]"), "{why:?}");
}

#[test]
fn an_engine_that_flags_an_image_is_never_answered_from() {
    let hw = [(224, 224)];
    let tails =
        RowsTails::of(&record("embedding", &hw, &[1], 8), &hw, Rows::Embedding).expect("tails");
    let mut rows = TrtRows::new(
        Box::new(Echo {
            seen: Vec::new(),
            flagged: vec![1],
        }),
        plain(),
        &tails,
    );
    let why = rows.rows(&[3, 224, 224], 2, &[]).expect_err("flagged");
    assert!(format!("{why:?}").contains("no FP16 guard"), "{why:?}");
}

/// A trunk session whose rows are `classes` probabilities per step with the best class last; it
/// counts the full reads and records the best-class reads `(shape, batch, columns)`.
struct Classifier {
    classes: usize,
    steps: usize,
    full_reads: Arc<AtomicUsize>,
    best_reads: Arc<Mutex<Vec<(usize, usize, usize)>>>,
}

impl TrunkRun for Classifier {
    fn run(
        &mut self,
        _shape: usize,
        batch: usize,
        _parts: &[DeviceSource],
    ) -> Result<TrunkRead, Fault> {
        self.full_reads.fetch_add(1, Ordering::SeqCst);
        Ok(TrunkRead {
            rows: vec![0.0; batch * self.steps * self.classes],
            flagged: Vec::new(),
        })
    }

    fn run_best(
        &mut self,
        shape: usize,
        batch: usize,
        _parts: &[DeviceSource],
        columns: usize,
    ) -> Result<BestRead, Fault> {
        self.best_reads
            .lock()
            .expect("lock")
            .push((shape, batch, columns));
        let rows = batch * self.steps;
        Ok(BestRead {
            index: vec![self.classes as u32 - 1; rows],
            value: vec![0.9; rows],
            flagged: Vec::new(),
        })
    }
}

#[test]
fn the_recogniser_reads_its_best_classes_from_the_session_and_never_the_probabilities() {
    let (steps, classes) = (5usize, 4usize);
    let hw = [(48, 160)];
    let tails = RowsTails::of(
        &record("probabilities", &hw, &[steps], classes as i64),
        &hw,
        Rows::Probabilities,
    )
    .expect("tails");
    let (full_reads, best_reads) = (Arc::default(), Arc::default());
    let session = Classifier {
        classes,
        steps,
        full_reads: Arc::clone(&full_reads),
        best_reads: Arc::clone(&best_reads),
    };
    let mut engine = rec_forward(TrtRows::new(Box::new(session), plain(), &tails), classes);
    let job = job_of(1, &[3, 3, 48, 160], 0);
    let out = engine.forward(&[&job]).expect("answers");

    assert_eq!(
        full_reads.load(Ordering::SeqCst),
        0,
        "the probabilities were read back"
    );
    // one batch of three images at the only shape, asked at the class width
    assert_eq!(
        best_reads.lock().expect("lock").as_slice(),
        [(0, 3, classes)]
    );
    let indices = &out[0][0];
    assert_eq!(indices.name, "indices");
    assert_eq!(indices.shape, [3, steps as i64]);
    let read: Vec<i32> = indices
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .collect();
    assert!(read.iter().all(|&i| i == classes as i32 - 1), "{read:?}");
    assert_eq!(out[0][1].name, "scores");
}

#[test]
fn a_session_with_no_best_class_read_fails_the_recogniser_never_falls_back_to_the_rows() {
    let hw = [(48, 160)];
    let tails = RowsTails::of(
        &record("probabilities", &hw, &[5], 4),
        &hw,
        Rows::Probabilities,
    )
    .expect("tails");
    // `Echo` answers rows and has no best-class read
    let echo = Echo {
        seen: Vec::new(),
        flagged: Vec::new(),
    };
    let mut engine = rec_forward(TrtRows::new(Box::new(echo), plain(), &tails), 4);
    let job = job_of(1, &[1, 3, 48, 160], 0);
    let why = engine.forward(&[&job]).expect_err("refused");
    assert!(format!("{why:?}").contains("no best-class read"), "{why:?}");
}

fn counts(metrics: &crate::models::ModelMetrics) -> RerunCounts {
    let by = crate::models::metrics::ByModel {
        model: BY.to_owned(),
    };
    RerunCounts {
        batches: metrics.fp16_fallbacks.get_or_create(&by).clone(),
        images: metrics.fp16_reruns.get_or_create(&by).clone(),
    }
}

/// The rerun path of an FP32 engine: none.
fn plain() -> Reruns {
    Reruns::new(None, counts(&crate::models::ModelMetrics::default()))
}

/// What the FP32 engine's session was asked: `(shape, batch, columns)` (`0` columns for a full read)
/// and the ranges of the parts.
type Asked = Arc<Mutex<Vec<(usize, usize, usize, Vec<(u64, usize)>)>>>;

/// The FP32 engine: answers `rows` for a full read and `best` for a best-class read, never flagged,
/// and records what it was asked.
struct Fp32 {
    rows: Vec<f32>,
    best: (Vec<u32>, Vec<f32>),
    asked: Asked,
}

impl TrunkRun for Fp32 {
    fn run(
        &mut self,
        shape: usize,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<TrunkRead, Fault> {
        self.asked.lock().expect("lock").push((
            shape,
            batch,
            0,
            parts.iter().map(|p| (p.addr, p.bytes)).collect(),
        ));
        Ok(TrunkRead {
            rows: self.rows.clone(),
            flagged: Vec::new(),
        })
    }

    fn run_best(
        &mut self,
        shape: usize,
        batch: usize,
        parts: &[DeviceSource],
        columns: usize,
    ) -> Result<BestRead, Fault> {
        self.asked.lock().expect("lock").push((
            shape,
            batch,
            columns,
            parts.iter().map(|p| (p.addr, p.bytes)).collect(),
        ));
        Ok(BestRead {
            index: self.best.0.clone(),
            value: self.best.1.clone(),
            flagged: Vec::new(),
        })
    }
}

/// A rerun path whose FP32 session answers as `fp32`; the number of times it was opened is counted.
fn reruns_over(fp32: Fp32, metrics: &crate::models::ModelMetrics) -> (Reruns, Arc<AtomicUsize>) {
    let opened = Arc::new(AtomicUsize::new(0));
    let (o, fp32) = (Arc::clone(&opened), Mutex::new(Some(fp32)));
    let open: OpenRerun = Box::new(move || {
        o.fetch_add(1, Ordering::SeqCst);
        let session = fp32.lock().expect("lock").take().expect("opened once");
        Ok(Box::new(session) as Box<dyn TrunkRun>)
    });
    (Reruns::new(Some(Rerun::new(open)), counts(metrics)), opened)
}

fn reruns_counted(metrics: &crate::models::ModelMetrics) -> (u64, u64) {
    let c = counts(metrics);
    (c.batches.get(), c.images.get())
}

#[test]
fn a_flagged_embedding_is_rerun_alone_on_the_fp32_engine_opened_once_and_counted() {
    let hw = [(224, 224)];
    let tails =
        RowsTails::of(&record("embedding", &hw, &[1], 2), &hw, Rows::Embedding).expect("tails");
    let asked = Asked::default();
    let metrics = crate::models::ModelMetrics::default();
    let fp32 = Fp32 {
        rows: vec![0.6, 0.8],
        best: (Vec::new(), Vec::new()),
        asked: Arc::clone(&asked),
    };
    let (reruns, opened) = reruns_over(fp32, &metrics);
    // image 1 of 3 came back as infinities; the primary answers its rows as NaN
    struct Primary;
    impl TrunkRun for Primary {
        fn run(
            &mut self,
            _shape: usize,
            _batch: usize,
            _parts: &[DeviceSource],
        ) -> Result<TrunkRead, Fault> {
            Ok(TrunkRead {
                rows: vec![1.0, 0.0, f32::NAN, f32::NAN, 0.0, 1.0],
                flagged: vec![1],
            })
        }
    }
    let mut rows = TrtRows::new(Box::new(Primary), reruns, &tails);
    let bytes = 3 * 224 * 224;
    let parts = [
        DeviceSource::new(0x1000_0000, 2 * bytes),
        DeviceSource::new(0x2000_0000, bytes),
    ];
    let out = rows.rows(&[3, 224, 224], 3, &parts).expect("settled");
    assert_eq!(
        out,
        [1.0, 0.0, 0.6, 0.8, 0.0, 1.0],
        "image 1 is the FP32 answer"
    );
    assert_eq!(
        *asked.lock().expect("lock"),
        [(0, 1, 0, vec![(0x1000_0000 + bytes as u64, bytes)])],
        "image 1 alone, from its own range of the first part"
    );
    assert_eq!(opened.load(Ordering::SeqCst), 1);
    assert_eq!(reruns_counted(&metrics), (1, 1));
}

#[test]
fn a_flagged_recogniser_image_takes_the_fp32_engines_best_classes_and_is_counted() {
    let (steps, classes) = (3usize, 4usize);
    let hw = [(48, 160)];
    let tails = RowsTails::of(
        &record("probabilities", &hw, &[steps], classes as i64),
        &hw,
        Rows::Probabilities,
    )
    .expect("tails");
    let asked = Asked::default();
    let metrics = crate::models::ModelMetrics::default();
    let fp32 = Fp32 {
        rows: Vec::new(),
        best: (vec![2, 2, 1], vec![0.9, 0.8, 0.7]),
        asked: Arc::clone(&asked),
    };
    let (reruns, opened) = reruns_over(fp32, &metrics);
    struct Primary(usize);
    impl TrunkRun for Primary {
        fn run(
            &mut self,
            _shape: usize,
            _batch: usize,
            _parts: &[DeviceSource],
        ) -> Result<TrunkRead, Fault> {
            Err(Fault::Failed("a best-class read only".to_owned()))
        }

        fn run_best(
            &mut self,
            _shape: usize,
            batch: usize,
            _parts: &[DeviceSource],
            _columns: usize,
        ) -> Result<BestRead, Fault> {
            let rows = batch * self.0;
            Ok(BestRead {
                index: vec![u32::MAX; rows],
                value: vec![f32::NEG_INFINITY; rows],
                flagged: vec![0, 1],
            })
        }
    }
    let mut run = TrtRows::new(Box::new(Primary(steps)), reruns, &tails);
    let bytes = 3 * 48 * 160;
    let parts = [DeviceSource::new(0x1000_0000, 2 * bytes)];
    let (index, value) = run
        .best_rows(&[3, 48, 160], 2, &parts)
        .expect("settled")
        .expect("a best read");
    assert_eq!(index, [2, 2, 1, 2, 2, 1]);
    assert_eq!(value, [0.9, 0.8, 0.7, 0.9, 0.8, 0.7]);
    // both images rerun alone at a batch of one, at the class width, each from its own range
    assert_eq!(
        *asked.lock().expect("lock"),
        [
            (0, 1, classes, vec![(0x1000_0000, bytes)]),
            (0, 1, classes, vec![(0x1000_0000 + bytes as u64, bytes)]),
        ]
    );
    assert_eq!(opened.load(Ordering::SeqCst), 1);
    assert_eq!(
        reruns_counted(&metrics),
        (1, 2),
        "one batch, two images rerun"
    );
}

#[test]
fn a_recogniser_with_no_fp32_engine_never_answers_a_flagged_best_read() {
    let hw = [(48, 160)];
    let tails = RowsTails::of(
        &record("probabilities", &hw, &[2], 4),
        &hw,
        Rows::Probabilities,
    )
    .expect("tails");
    struct Flagged;
    impl TrunkRun for Flagged {
        fn run(
            &mut self,
            _shape: usize,
            _batch: usize,
            _parts: &[DeviceSource],
        ) -> Result<TrunkRead, Fault> {
            Err(Fault::Failed("a best-class read only".to_owned()))
        }

        fn run_best(
            &mut self,
            _shape: usize,
            _batch: usize,
            _parts: &[DeviceSource],
            _columns: usize,
        ) -> Result<BestRead, Fault> {
            Ok(BestRead {
                index: vec![0, 0],
                value: vec![0.5, 0.5],
                flagged: vec![0],
            })
        }
    }
    let mut run = TrtRows::new(Box::new(Flagged), plain(), &tails);
    let why = run
        .best_rows(
            &[3, 48, 160],
            1,
            &[DeviceSource::new(0x1000_0000, 3 * 48 * 160)],
        )
        .expect_err("refused");
    assert!(format!("{why:?}").contains("no FP16 guard"), "{why:?}");
}

#[test]
fn the_guard_adds_its_flags_to_the_lease() {
    let hw = [(224, 224)];
    let r = record("embedding", &hw, &[1], 1024);
    let tails = RowsTails::of(&r, &hw, Rows::Embedding).expect("tails");
    let plain = rows_lease(&r, &tails, MAX_BATCH, false).expect("a lease");
    let guarded = rows_lease(&r, &tails, MAX_BATCH, true).expect("a lease");
    assert_eq!(guarded, plain + 4 * MAX_BATCH as u64, "one word per image");
}
