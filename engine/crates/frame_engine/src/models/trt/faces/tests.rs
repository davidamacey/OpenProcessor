//! The face networks' TensorRT side without a card: the empty tails over the `rust` programs' own
//! output buffers, the checks of an engine's record, the lease from a record, and the FP32 rerun of
//! a flagged image on the full read and on the compact read.

use std::path::Path;
use std::sync::{Arc, Mutex};

use gpu_nn::net::cuda::{ImageRows, KeptRows, TrunkRead};
use serde_json::{Value, json};

use super::*;
use crate::models::trt::detect::{OpenRerun, Rerun, RerunCounts};
use crate::models::trt::engine_json::read_engine_json;

const MAX_BATCH: usize = 4;
const HW: (usize, usize) = (64, 64);
const WIDE: (usize, usize) = (64, 96);
const FLOOR: f32 = 0.3;

fn manifest(name: &str) -> Manifest {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../faces_rs/tests/fixtures")
        .join(name);
    Manifest::read(&dir).expect("the fixture's model.json")
}

/// The tiny detector, offering the compact read's floor as a converted SCRFD does.
fn scrfd() -> Manifest {
    let mut m = manifest("tiny_scrfd");
    m.decode_score_floor = Some(FLOOR);
    m
}

fn scrfd_tails() -> FaceTails {
    FaceTails::of(&scrfd(), &[HW, WIDE]).expect("the detector's tails")
}

fn arcface_tails() -> FaceTails {
    FaceTails::of(&manifest("tiny_arcface"), &[(32, 32)]).expect("the recogniser's tails")
}

/// The record a build of `tails`' network would write: one output, `levels` over `role`.
fn record(tails: &FaceTails, role: &str, levels: &[i64], width: i64) -> EngineRecord {
    let sha = "0".repeat(64);
    let rows = |i: usize| tails.tails[i].buffers[0].rows as i64;
    let profiles: Vec<Value> = tails
        .hw
        .iter()
        .enumerate()
        .map(|(i, (h, w))| {
            json!({"shape": [h, w], "min": 1, "opt": 2, "max": MAX_BATCH,
                   "device_memory_bytes": 4096,
                   "outputs": [{"name": role, "shape": [MAX_BATCH, rows(i), width]}]})
        })
        .collect();
    let text = json!({
        "schema_version": 1, "model": "face", "version": 1, "family": "faces",
        "source_sha256": sha, "onnx_sha256": sha, "model_json_sha256": sha,
        "safetensors_sha256": sha,
        "trt": {"version": "11.5.0.63", "lib_version": 110_500, "cuda": "cu13"},
        "card": {"compute_capability": "8.6", "name": "NVIDIA RTX A6000"},
        "build": {"precision": "fp32", "tf32": true, "autocast": null, "optimization_level": 3,
                  "recipe": 2, "calibration_sha256": null, "tool": sha},
        "io": {"inputs": [{"name": "images", "dtype": "uint8", "layout": "nchw",
                           "shape": [-1, 3, -1, -1]}],
               "outputs": [{"name": role, "dtype": "float32", "layout": "nrc", "role": role,
                            "shape": [-1, -1, width], "levels": levels,
                            "sources": ["score_8"]}]},
        "cut": [],
        "profiles": profiles,
        "plan_sha256": sha, "plan_bytes": 4, "weights_bytes": 0,
        "built_at": "2026-12-10T12:00:00Z",
    })
    .to_string();
    read_engine_json(&text).expect("a valid engine.json")
}

fn scrfd_record(tails: &FaceTails) -> EngineRecord {
    record(tails, CELLS, &[8, 16, 32], 30)
}

#[test]
fn the_detectors_tail_is_the_programs_own_output_buffer_and_nothing_runs_after_the_engine() {
    let tails = scrfd_tails();
    assert!(tails.is_detector());
    for (i, hw) in tails.hw.iter().enumerate() {
        let tail = &tails.tails[i];
        assert!(tail.steps.is_empty(), "the engine writes the answer");
        let cells: usize = faces_rs::scrfd::cells_per_level(*hw).iter().sum();
        assert_eq!(
            (tail.buffers[0].rows, tail.buffers[0].c),
            (cells, 30),
            "{hw:?}: the cells of the three levels, anchors * 15 values each"
        );
        assert_eq!(tails.roles[i], [(CELLS, gpu_nn::net::BufferId(0))]);
        tail.validate().expect("a tail that validates");
    }
    let (floor, spec) = tails.compact().expect("a floor was offered");
    assert_eq!(*floor, FLOOR);
    assert_eq!(
        (spec.width, spec.keys.clone(), spec.cap),
        (30, vec![0, 1], 256)
    );
    // no floor in the manifest: no compact read
    let plain = FaceTails::of(&manifest("tiny_scrfd"), &[HW]).expect("tails");
    assert!(plain.compact().is_none());
}

#[test]
fn the_recogniser_is_one_row_of_the_raw_embedding_at_one_shape() {
    let tails = arcface_tails();
    assert!(!tails.is_detector());
    assert_eq!(
        (tails.tails[0].buffers[0].rows, tails.tails[0].buffers[0].c),
        (1, 12)
    );
    assert_eq!(tails.roles[0], [(EMBEDDING, gpu_nn::net::BufferId(0))]);
    assert!(tails.compact().is_none());
    let why =
        FaceTails::of(&manifest("tiny_arcface"), &[(32, 32), (32, 64)]).expect_err("two shapes");
    assert!(why.contains("one shape"), "{why}");
    assert!(FaceTails::of(&manifest("tiny_arcface"), &[]).is_err());
}

#[test]
fn a_record_is_held_to_the_networks_role_and_levels_and_names_both() {
    let tails = scrfd_tails();
    tails
        .check_record(&scrfd_record(&tails))
        .expect("the right record");
    let reversed = record(&tails, CELLS, &[32, 16, 8], 30);
    let why = tails.check_record(&reversed).expect_err("levels");
    assert!(
        why.contains("[32, 16, 8]") && why.contains("[8, 16, 32]"),
        "{why}"
    );
    let wrong_role = record(&tails, "box", &[8, 16, 32], 30);
    let why = tails.check_record(&wrong_role).expect_err("role");
    assert!(
        why.contains("\"box\"") && why.contains("\"cells\""),
        "{why}"
    );

    let recogniser = arcface_tails();
    recogniser
        .check_record(&record(&recogniser, EMBEDDING, &[32], 12))
        .expect("the right record");
    let why = recogniser
        .check_record(&record(&recogniser, EMBEDDING, &[112], 12))
        .expect_err("another input side");
    assert!(why.contains("[112]") && why.contains("[32]"), "{why}");
    // an engine of one network is not the other's
    let why = recogniser
        .check_record(&scrfd_record(&tails))
        .expect_err("a detector's record");
    assert!(why.contains("cells"), "{why}");
}

#[test]
fn the_lease_is_planned_from_the_record_and_a_record_of_another_width_is_refused() {
    let tails = scrfd_tails();
    let record = scrfd_record(&tails);
    let without = face_lease(&record, &tails, MAX_BATCH, false).expect("a lease");
    let with = face_lease(&record, &tails, MAX_BATCH, true).expect("a lease");
    assert_eq!(with - without, 4 * MAX_BATCH as u64, "one flag per image");
    assert!(without > 4096, "the scratch is inside the arena");
    let narrow = record_of_width(&tails, 12);
    let why = face_lease(&narrow, &tails, MAX_BATCH, true).expect_err("a recogniser's width");
    assert!(why.contains("output 0"), "{why}");
}

fn record_of_width(tails: &FaceTails, width: i64) -> EngineRecord {
    record(tails, CELLS, &[8, 16, 32], width)
}

/// Each run a session was asked for: kind, shape, batch, and the parts' addresses and sizes.
type Asked = Arc<Mutex<Vec<(&'static str, usize, usize, Vec<(u64, usize)>)>>>;

/// A session that answers fixed rows and a fixed compact read, flagging some images, and records
/// what it was asked.
struct Canned {
    rows: Vec<f32>,
    flagged: Vec<usize>,
    compact: Vec<Option<ImageRows>>,
    asked: Asked,
}

impl TrunkRun for Canned {
    fn run(
        &mut self,
        shape: usize,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<TrunkRead, Fault> {
        self.asked.lock().expect("lock").push((
            "full",
            shape,
            batch,
            parts.iter().map(|p| (p.addr, p.bytes)).collect(),
        ));
        Ok(TrunkRead {
            rows: self.rows.clone(),
            flagged: self.flagged.clone(),
        })
    }

    fn run_compact(
        &mut self,
        shape: usize,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<gpu_nn::net::cuda::CompactRead, Fault> {
        self.asked.lock().expect("lock").push((
            "compact",
            shape,
            batch,
            parts.iter().map(|p| (p.addr, p.bytes)).collect(),
        ));
        Ok(gpu_nn::net::cuda::CompactRead {
            images: self.compact.clone(),
            flagged: self.flagged.clone(),
        })
    }
}

struct Rig {
    faces: TrtFaces,
    asked: Asked,
    reran: Asked,
    opened: Arc<Mutex<usize>>,
    metrics: crate::models::ModelMetrics,
}

const BY: &str = "face";

fn counts(metrics: &crate::models::ModelMetrics) -> RerunCounts {
    let by = crate::models::metrics::ByModel {
        model: BY.to_owned(),
    };
    RerunCounts {
        batches: metrics.fp16_fallbacks.get_or_create(&by).clone(),
        images: metrics.fp16_reruns.get_or_create(&by).clone(),
    }
}

fn reruns_of(metrics: &crate::models::ModelMetrics) -> u64 {
    let by = crate::models::metrics::ByModel {
        model: BY.to_owned(),
    };
    metrics.fp16_reruns.get_or_create(&by).get()
}

/// A detector over `primary`, whose FP32 engine answers `fp32` for the one image it is asked.
fn rig(tails: FaceTails, primary: Canned, fp32: Vec<f32>) -> Rig {
    let reran = Arc::<Mutex<Vec<_>>>::default();
    let opened = Arc::new(Mutex::new(0));
    let (r, o) = (Arc::clone(&reran), Arc::clone(&opened));
    let open: OpenRerun = Box::new(move || {
        *o.lock().expect("lock") += 1;
        Ok(Box::new(Canned {
            rows: fp32.clone(),
            flagged: Vec::new(),
            compact: Vec::new(),
            asked: Arc::clone(&r),
        }) as Box<dyn TrunkRun>)
    });
    let metrics = crate::models::ModelMetrics::default();
    let reruns = Reruns::new(Some(Rerun::new(open)), counts(&metrics));
    let asked = Arc::clone(&primary.asked);
    Rig {
        faces: TrtFaces::new(Box::new(primary), reruns, tails),
        asked,
        reran,
        opened,
        metrics,
    }
}

fn per_image(tails: &FaceTails) -> usize {
    tails.values_per_image(0)
}

#[test]
fn a_flagged_image_alone_is_rerun_on_the_fp32_engine_opened_once_and_counted() {
    let tails = scrfd_tails();
    let each = per_image(&tails);
    let image = |v: f32| vec![v; each];
    let primary = Canned {
        rows: [image(1.0), image(2.0), image(f32::NAN)].concat(),
        flagged: vec![2],
        compact: Vec::new(),
        asked: Arc::default(),
    };
    let mut rig = rig(tails, primary, image(9.0));
    let bytes = 3 * HW.0 * HW.1;
    // two calls: one of two images, one of one image
    let parts = [
        DeviceSource::new(0x1000_0000, 2 * bytes),
        DeviceSource::new(0x2000_0000, bytes),
    ];
    for _ in 0..2 {
        let rows = rig
            .faces
            .rows(&[3, 64, 64], 3, &parts)
            .expect("the settled rows");
        assert_eq!(rows.len(), 3 * each);
        assert_eq!(
            [rows[0], rows[each], rows[2 * each]],
            [1.0, 2.0, 9.0],
            "the flagged image's rows are the rerun's"
        );
    }
    assert_eq!(
        *rig.opened.lock().expect("lock"),
        1,
        "the engine opens once"
    );
    let reran = rig.reran.lock().expect("lock").clone();
    assert_eq!(reran.len(), 2);
    assert!(
        reran
            .iter()
            .all(|r| *r == ("full", 0, 1, vec![(0x2000_0000, bytes)])),
        "only image 2, alone, from its own range: {reran:?}"
    );
    assert_eq!(reruns_of(&rig.metrics), 2);
    assert_eq!(rig.asked.lock().expect("lock").len(), 2);
}

#[test]
fn a_flagged_image_of_a_compact_read_comes_back_as_the_whole_rerun_and_the_others_as_read() {
    let tails = scrfd_tails();
    let each = per_image(&tails);
    let kept = ImageRows::Kept(KeptRows {
        ids: vec![3, 17],
        values: vec![0.5; 2 * 30],
    });
    let primary = Canned {
        rows: Vec::new(),
        flagged: vec![1],
        compact: vec![
            Some(kept.clone()),
            None,
            Some(ImageRows::Whole(vec![0.25; each])),
        ],
        asked: Arc::default(),
    };
    let mut rig = rig(tails, primary, vec![9.0; each]);
    let bytes = 3 * HW.0 * HW.1;
    let parts = [DeviceSource::new(0x1000_0000, 3 * bytes)];
    let (floor, images) = rig
        .faces
        .compact_rows(&[3, 64, 64], 3, &parts)
        .expect("a compact read")
        .expect("this detector has one");
    assert_eq!(floor, FLOOR);
    assert_eq!(images.len(), 3);
    assert_eq!(images[0], kept);
    assert_eq!(images[1], ImageRows::Whole(vec![9.0; each]));
    assert_eq!(images[2], ImageRows::Whole(vec![0.25; each]));
    let reran = rig.reran.lock().expect("lock").clone();
    assert_eq!(
        reran,
        [("full", 0, 1, vec![(0x1000_0000 + bytes as u64, bytes)])],
        "image 1 alone, from its own range"
    );
    assert_eq!(reruns_of(&rig.metrics), 1);
    let asked = rig.asked.lock().expect("lock").clone();
    assert_eq!(asked.len(), 1);
    assert_eq!(asked[0].0, "compact");
}

#[test]
fn a_session_without_a_floor_answers_no_compact_read_and_runs_nothing() {
    for tails in [
        FaceTails::of(&manifest("tiny_scrfd"), &[HW]).expect("no floor offered"),
        arcface_tails(),
    ] {
        let trailing = [3, tails.hw[0].0 as i64, tails.hw[0].1 as i64];
        let each = per_image(&tails);
        let primary = Canned {
            rows: vec![0.5; each],
            flagged: Vec::new(),
            compact: Vec::new(),
            asked: Arc::default(),
        };
        let mut rig = rig(tails, primary, Vec::new());
        let parts = [DeviceSource::new(
            0x1000_0000,
            3 * trailing[1] as usize * trailing[2] as usize,
        )];
        assert!(
            rig.faces
                .compact_rows(&trailing, 1, &parts)
                .expect("answers")
                .is_none()
        );
        assert!(rig.asked.lock().expect("lock").is_empty(), "nothing ran");
        // the full read still works, and a clean batch opens no FP32 engine
        assert_eq!(
            rig.faces.rows(&trailing, 1, &parts).expect("rows").len(),
            each
        );
        assert_eq!(*rig.opened.lock().expect("lock"), 0);
    }
}

#[test]
fn a_shape_the_engine_was_not_built_for_is_refused_and_an_unflagged_blank_image_is_an_error() {
    let tails = scrfd_tails();
    let each = per_image(&tails);
    let primary = Canned {
        rows: vec![0.5; each],
        flagged: Vec::new(),
        compact: vec![None],
        asked: Arc::default(),
    };
    let mut rig = rig(tails, primary, Vec::new());
    let parts = [DeviceSource::new(0x1000_0000, 3 * 64 * 64)];
    assert!(matches!(
        rig.faces.rows(&[3, 32, 32], 1, &parts),
        Err(Fault::Failed(m)) if m.contains("no session at the input shape")
    ));
    assert!(matches!(
        rig.faces.compact_rows(&[3, 64, 64], 1, &parts),
        Err(Fault::Failed(m)) if m.contains("no rows and no flag")
    ));
}

#[test]
fn an_fp32_engine_with_no_rerun_path_never_answers_a_flagged_image() {
    let tails = scrfd_tails();
    let each = per_image(&tails);
    let primary = Canned {
        rows: vec![f32::NAN; each],
        flagged: vec![0],
        compact: Vec::new(),
        asked: Arc::default(),
    };
    let metrics = crate::models::ModelMetrics::default();
    let mut faces = TrtFaces::new(
        Box::new(primary),
        Reruns::new(None, counts(&metrics)),
        tails,
    );
    let parts = [DeviceSource::new(0x1000_0000, 3 * 64 * 64)];
    assert!(matches!(
        faces.rows(&[3, 64, 64], 1, &parts),
        Err(Fault::Failed(m)) if m.contains("no FP16 guard")
    ));
    assert_eq!(reruns_of(&metrics), 0);
}
