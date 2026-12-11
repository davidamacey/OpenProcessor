//! The executor of each load on the fake card (plan 09 section 9.1, "`TrtSessions` over the
//! fake"): a missing or stale engine under `tensorrt` refuses the load naming the cause; under
//! `auto` the `rust` executor serves the model with the reason in the gauge; a current engine runs
//! on TensorRT with the lease planned from its record.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

use gpu_nn::net::cuda::DeviceSource;
use gpu_runtime::fake::{FakeDevice, FakeProbe};
use gpu_runtime::{Fault, NoSink, PinnedPool, RuntimeEvents, VramBudget, WeightStore};
use prometheus_client::registry::Registry;
use serde_json::{Value, json};
use yolors::Answer;
use yolors::arch::{Spec, Task, Template};

use super::*;
use crate::models::config::{PrecisionChoice, RowsPrecisions};
use crate::models::executor::PlacedTails;
use crate::models::executor::Reason;
use crate::models::metrics::ModelEvents;
use crate::models::rows::RowsRun;
use crate::models::tests::family::FakeSessions;
use crate::models::trt::TrtHost;
use crate::models::trt::detect::detector_lease;
use crate::models::trt::embed::{Rows, RowsPlacement, TrtRowsPlacement, rows_lease};
use crate::models::trt::engine_dir::sha256_file;
use crate::models::trt::engine_json::read_engine_json;
use crate::models::trt::faces::{FaceTails, face_lease};
use crate::models::trt::trunk::TrunkTails;
use crate::models::wired::test_support::rows_of_run;

const HW: (usize, usize) = (64, 64);
const MAX_BATCH: usize = 4;
const PLAN: &[u8] = b"plan";

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../yolors/tests/fixtures/tiny_detect")
}

fn spec() -> Spec {
    let manifest = yolors::manifest::Manifest::read(&fixture()).expect("the fixture");
    let template = Template::builtin(&manifest.architecture, Task::Detect)
        .expect("a template")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    Spec::from_manifest_with(&manifest, &template).expect("a spec")
}

fn host() -> TrtHost {
    TrtHost {
        version: "11.5.0.63".to_owned(),
        lib_version: 110_500,
        cuda: "cu13".to_owned(),
        compute_capability: "8.6".to_owned(),
        card_name: "NVIDIA RTX A6000".to_owned(),
    }
}

/// A TensorRT side whose library opened (or did not) and whose detector answers nothing.
struct FakeTrtSide {
    host: Result<TrtHost, String>,
    opened: Mutex<Vec<PathBuf>>,
}

struct NoBoxes;

impl DetectRun for NoBoxes {
    fn suppression_defaults(
        &mut self,
        _hw: (usize, usize),
    ) -> Result<Option<gpu_nn::shape::SuppressParams>, Fault> {
        Ok(None)
    }

    fn detect(
        &mut self,
        _hw: (usize, usize),
        batch: usize,
        _parts: &[DeviceSource],
        _suppression: Option<&[gpu_nn::shape::SuppressParams]>,
    ) -> Result<Vec<Answer>, Fault> {
        Ok(vec![
            Answer::Detections(yolors::Detections {
                rows: Vec::new()
            });
            batch
        ])
    }
}

impl TrtSide<FakeDevice> for FakeTrtSide {
    fn host(&self) -> Result<&TrtHost, String> {
        self.host.as_ref().map_err(Clone::clone)
    }

    fn rows(
        &self,
        _ctx: &LoadContext<'_, FakeDevice>,
        _at: &Folder,
        placement: &TrtRowsPlacement,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        self.opened
            .lock()
            .expect("lock")
            .push(placement.engine.dir.clone());
        Ok(Box::new(rows_of_run(4).0))
    }

    fn yolo(
        &self,
        _ctx: &LoadContext<'_, FakeDevice>,
        _at: &Folder,
        placement: &TrtPlacement,
    ) -> Result<Box<dyn DetectRun>, LoadError> {
        self.opened
            .lock()
            .expect("lock")
            .push(placement.engine.dir.clone());
        Ok(Box::new(NoBoxes))
    }

    fn faces(
        &self,
        _ctx: &LoadContext<'_, FakeDevice>,
        _at: &Folder,
        placement: &TrtPlacement,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        self.opened
            .lock()
            .expect("lock")
            .push(placement.engine.dir.clone());
        Ok(Box::new(NoRows))
    }
}

struct NoRows;

impl RowsRun for NoRows {
    fn rows(
        &mut self,
        _trailing: &[i64],
        _batch: usize,
        _parts: &[DeviceSource],
    ) -> Result<Vec<f32>, Fault> {
        Ok(Vec::new())
    }
}

/// A version folder of the tiny detector, with the engine of `card` when one is asked for.
fn model(card: Option<&str>) -> (tempfile::TempDir, Folder) {
    let root = tempfile::tempdir().expect("a repository");
    let dir = root.path().join("1");
    std::fs::create_dir_all(&dir).expect("a version");
    std::fs::copy(fixture().join("model.json"), dir.join("model.json")).expect("the manifest");
    let at = Folder {
        dir,
        max_batch: MAX_BATCH,
    };
    if let Some(card) = card {
        write_engine(&at, card);
    }
    (root, at)
}

/// An `engine.json` a build of the tiny detector would write, at the card `card`.
fn write_engine(at: &Folder, card: &str) {
    let tails = DetectorTails::of(&spec(), &[HW]).expect("tails");
    let size = |role: &str| {
        let (_, id) = tails.roles[0]
            .iter()
            .find(|(r, _)| *r == role)
            .expect("a role");
        let d = tails.tails[0].buffers[id.0 as usize];
        (d.rows as i64, d.c as i64)
    };
    let manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(at.dir.join("model.json")).expect("read"))
            .expect("JSON");
    let (model_json_sha256, _) = sha256_file(&at.dir.join("model.json")).expect("hashed");
    let (plan_sha256, _) = {
        std::fs::write(at.dir.join("plan.tmp"), PLAN).expect("plan");
        sha256_file(&at.dir.join("plan.tmp")).expect("hashed")
    };
    let output = |role: &str| {
        let (_, c) = size(role);
        json!({"name": format!("{role}_rows"), "dtype": "float32", "layout": "nrc",
               "role": role, "shape": [-1, -1, c], "levels": tails.strides,
               "sources": ["/model.23/x"]})
    };
    let sha = "0".repeat(64);
    let outputs: Vec<Value> = ["box", "cls"]
        .iter()
        .map(|r| {
            let (rows, c) = size(r);
            json!({"name": format!("{r}_rows"), "shape": [MAX_BATCH, rows, c]})
        })
        .collect();
    let engine = json!({
        "schema_version": 1, "model": "det", "version": 1, "family": "yolo",
        "source_sha256": manifest["source"]["sha256"], "onnx_sha256": sha,
        "model_json_sha256": model_json_sha256,
        "safetensors_sha256": manifest["file"]["sha256"],
        "trt": {"version": "11.5.0.63", "lib_version": 110_500, "cuda": "cu13"},
        "card": {"compute_capability": "8.6", "name": card},
        "build": {"precision": "fp32", "tf32": true, "autocast": null, "optimization_level": 3,
                  "recipe": 2, "calibration_sha256": null, "tool": sha},
        "io": {"inputs": [{"name": "images", "dtype": "uint8", "layout": "nchw",
                           "shape": [-1, 3, -1, -1]}],
               "outputs": [output("box"), output("cls")]},
        "cut": [],
        "profiles": [{"shape": [HW.0, HW.1], "min": 1, "opt": 2, "max": MAX_BATCH,
                      "device_memory_bytes": 4096,
                      "outputs": outputs}],
        "plan_sha256": plan_sha256, "plan_bytes": PLAN.len(), "weights_bytes": 0,
        "built_at": "2026-12-10T12:00:00Z",
    });
    let text = serde_json::to_string_pretty(&engine).expect("text");
    let key = read_engine_json(&text).expect("a valid engine.json").key;
    let folder = at.dir.join("trt").join(key);
    std::fs::create_dir_all(&folder).expect("a key folder");
    std::fs::write(folder.join("engine.json"), text).expect("engine.json");
    std::fs::rename(at.dir.join("plan.tmp"), folder.join("engine.plan")).expect("engine.plan");
}

struct Fixture {
    governor: Arc<EvictingGovernor>,
    weights: Arc<WeightStore<FakeDevice>>,
    dev: Arc<FakeDevice>,
    metrics: ModelMetrics,
}

fn fixture_card() -> Fixture {
    let bytes = 1 << 32;
    let dev = Arc::new(FakeDevice::new(bytes, bytes));
    let metrics = ModelMetrics::default();
    let governor = Arc::new(
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: bytes,
                headroom_bytes: 0,
                reserved_external_bytes: 0,
            },
            Arc::new(FakeProbe::new(bytes, bytes)),
        )
        .expect("a budget"),
    );
    let staging = Arc::new(PinnedPool::new(Arc::clone(&dev), 64, 2).expect("staging"));
    let weights = Arc::new(WeightStore::new(
        Arc::clone(&dev),
        Arc::clone(&governor),
        staging,
        Arc::new(NoSink),
        Duration::from_secs(1),
    ));
    Fixture {
        governor,
        weights,
        dev,
        metrics,
    }
}

fn sessions(
    f: &Fixture,
    host: Result<TrtHost, String>,
    choices: ExecutorChoices,
) -> (ExecutorSessions<FakeDevice>, Arc<FakeTrtSide>) {
    let trt = Arc::new(FakeTrtSide {
        host,
        opened: Mutex::default(),
    });
    let made = ExecutorSessions::new(
        FakeSessions::new(),
        Arc::clone(&trt) as Arc<dyn TrtSide<FakeDevice>>,
        choices,
        f.metrics.clone(),
    );
    (made, trt)
}

/// Sessions whose image encoders and OCR networks are asked for the precisions `rows`.
fn sessions_at(
    f: &Fixture,
    host: Result<TrtHost, String>,
    choices: ExecutorChoices,
    rows: RowsPrecisions,
) -> (ExecutorSessions<FakeDevice>, Arc<FakeTrtSide>) {
    let (s, trt) = sessions(f, host, choices);
    (s.with_rows_precisions(rows), trt)
}

fn encoder_at(encoder: PrecisionChoice) -> RowsPrecisions {
    RowsPrecisions {
        encoder,
        ..RowsPrecisions::default()
    }
}

fn every(choice: ExecutorChoice) -> ExecutorChoices {
    ExecutorChoices {
        default: choice,
        families: Vec::new(),
    }
}

/// The text exposition of the executor gauge.
fn gauge(metrics: &ModelMetrics) -> String {
    let mut registry = Registry::default();
    metrics.register(&mut registry);
    let mut text = String::new();
    prometheus_client::encoding::text::encode(&mut text, &registry).expect("encodes");
    text.lines()
        .filter(|l| l.starts_with("op_frame_engine_model_executor{"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Places and opens the detector `det` as the families do, then reports it loaded.
fn load(
    f: &Fixture,
    s: &ExecutorSessions<FakeDevice>,
    at: &Folder,
) -> Result<Placement, LoadError> {
    let placement = s.place_yolo("det", at, &spec(), &[HW], &f.governor)?;
    let id = ModelId::new("det");
    let ctx = LoadContext {
        id: &id,
        weights: &f.weights,
        device: &f.dev,
    };
    let manifest = yolors::manifest::Manifest::read(&fixture()).expect("the fixture");
    s.yolo_on(&ctx, at, &manifest, &[HW], &placement)?;
    ModelEvents(f.metrics.clone()).model_loaded(&id, true);
    Ok(placement)
}

#[test]
fn a_detector_set_to_tensorrt_without_a_current_engine_is_refused_naming_the_cause() {
    let f = fixture_card();
    let (s, trt) = sessions(&f, Ok(host()), every(ExecutorChoice::TensorRt));
    let (_none, missing) = model(None);
    let why = load(&f, &s, &missing).expect_err("no engine").to_string();
    assert!(
        why.contains("tensorrt") && why.contains("found none"),
        "{why}"
    );
    let (_other, stale) = model(Some("NVIDIA GeForce RTX 3080 Ti"));
    let why = load(&f, &s, &stale)
        .expect_err("another card's")
        .to_string();
    assert!(
        why.contains("card.name") && why.contains("NVIDIA GeForce RTX 3080 Ti"),
        "{why}"
    );
    let (no_library, _) = sessions(
        &f,
        Err("cannot load TensorRT".to_owned()),
        every(ExecutorChoice::TensorRt),
    );
    let (_current, at) = model(Some("NVIDIA RTX A6000"));
    let why = load(&f, &no_library, &at)
        .expect_err("no library")
        .to_string();
    assert!(why.contains("cannot load TensorRT"), "{why}");
    assert!(
        trt.opened.lock().expect("lock").is_empty(),
        "nothing opened"
    );
    assert_eq!(gauge(&f.metrics), "", "no model is loaded");
}

#[test]
fn under_auto_a_stale_engine_falls_back_to_rust_with_the_reason_in_the_gauge() {
    let f = fixture_card();
    let (s, trt) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let (_other, stale) = model(Some("NVIDIA GeForce RTX 3080 Ti"));
    let placement = load(&f, &s, &stale).expect("loads on rust");
    assert_eq!(placement.resolution.executor, Executor::Rust);
    assert_eq!(placement.resolution.reason, Reason::EngineStale);
    assert!(placement.lease().is_none(), "the rust plan is leased");
    assert!(trt.opened.lock().expect("lock").is_empty());
    assert_eq!(
        gauge(&f.metrics),
        "op_frame_engine_model_executor{model=\"det\",executor=\"rust\",reason=\"engine_stale\"} 1"
    );
    ModelEvents(f.metrics.clone()).model_loaded(&ModelId::new("det"), false);
    assert_eq!(gauge(&f.metrics), "", "an unloaded model has no series");

    let (_none, missing) = model(None);
    let placement = load(&f, &s, &missing).expect("loads on rust");
    assert_eq!(placement.resolution.reason, Reason::EngineMissing);
    let (no_library, _) = sessions(
        &f,
        Err("cannot load TensorRT".to_owned()),
        every(ExecutorChoice::Auto),
    );
    let (_current, at) = model(Some("NVIDIA RTX A6000"));
    let placement = load(&f, &no_library, &at).expect("loads on rust");
    assert_eq!(placement.resolution.reason, Reason::EngineMissing);
    assert_eq!(
        placement.resolution.detail.as_deref(),
        Some("cannot load TensorRT")
    );
}

#[test]
fn a_current_engine_runs_on_tensorrt_with_the_lease_of_its_record() {
    let f = fixture_card();
    let (s, trt) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let (_current, at) = model(Some("NVIDIA RTX A6000"));
    let placement = load(&f, &s, &at).expect("loads on TensorRT");
    assert_eq!(placement.resolution.executor, Executor::TensorRt);
    let p = placement.trt.as_ref().expect("an engine");
    // the fake sessions run FP32: no guard, no rerun engine
    assert!(p.rerun.is_none());
    let tails = DetectorTails::of(&spec(), &[HW]).expect("tails");
    assert_eq!(
        placement.lease(),
        Some(detector_lease(&p.engine.record, &tails, MAX_BATCH, false).expect("a lease"))
    );
    assert!(matches!(p.tails, PlacedTails::Detector(_)));
    assert_eq!(
        *trt.opened.lock().expect("lock"),
        std::slice::from_ref(&p.engine.dir)
    );
    assert_eq!(
        gauge(&f.metrics),
        "op_frame_engine_model_executor{model=\"det\",executor=\"tensorrt\",reason=\"chosen\"} 1"
    );
    // `rust` never looks for an engine
    let (rust, trt) = sessions(&f, Ok(host()), every(ExecutorChoice::Rust));
    let placement = load(&f, &rust, &at).expect("loads on rust");
    assert_eq!(placement.resolution, Resolution::rust_chosen());
    assert!(trt.opened.lock().expect("lock").is_empty());
}

#[test]
fn a_text_tower_runs_on_rust_whatever_the_executor_setting() {
    // a text tower has no TensorRT form (plan 09 section 4.4): no setting sends it there or refuses it
    let id = ModelId::new("clip_text");
    let named = ExecutorChoices {
        default: ExecutorChoice::Auto,
        families: vec![(Family::Clip, ExecutorChoice::TensorRt)],
    };
    let rust_named = ExecutorChoices {
        default: ExecutorChoice::TensorRt,
        families: vec![(Family::Clip, ExecutorChoice::Rust)],
    };
    for (choices, reason) in [
        (every(ExecutorChoice::TensorRt), "text_tower"),
        (every(ExecutorChoice::Auto), "text_tower"),
        (named, "text_tower"),
        (every(ExecutorChoice::Rust), "chosen"),
        (rust_named, "chosen"),
    ] {
        let f = fixture_card();
        let (s, _) = sessions(&f, Ok(host()), choices);
        s.text_tower(&id);
        ModelEvents(f.metrics.clone()).model_loaded(&id, true);
        assert_eq!(
            gauge(&f.metrics),
            format!(
                "op_frame_engine_model_executor{{model=\"clip_text\",executor=\"rust\",reason=\"{reason}\"}} 1"
            )
        );
    }
}

/// The one `nrc` output of a test engine and the model it is named for.
struct Output<'a> {
    /// The model's name and its family's.
    model: (&'a str, &'a str),
    /// The output's name and role.
    name: (&'a str, &'a str),
    /// The rows `shape` declares (`-1`: free).
    declared_rows: i64,
    /// The rows and channels the profile at `hw` resolves it to.
    resolved: (i64, i64),
    levels: &'a [i64],
    source: &'a str,
    hw: (usize, usize),
    /// `fp32` or `fp16`.
    precision: &'a str,
}

/// The `engine.json` of an FP32 engine with the one output `out`, at `card`, in the folder of
/// `at`.
fn write_one_output_engine(at: &Folder, card: &str, out: &Output<'_>) {
    let manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(at.dir.join("model.json")).expect("read"))
            .expect("JSON");
    let (model_json_sha256, _) = sha256_file(&at.dir.join("model.json")).expect("hashed");
    std::fs::write(at.dir.join("plan.tmp"), PLAN).expect("plan");
    let (plan_sha256, _) = sha256_file(&at.dir.join("plan.tmp")).expect("hashed");
    let sha = "0".repeat(64);
    let (name, role) = out.name;
    let (rows, c) = out.resolved;
    let fp16 = out.precision == "fp16";
    let autocast = fp16.then(
        || json!({"data_max": 512, "init_max": 65504, "nodes_to_exclude": [], "reason": "default"}),
    );
    let calibration = fp16.then(|| sha.clone());
    let engine = json!({
        "schema_version": 1, "model": out.model.0, "version": 1, "family": out.model.1,
        "source_sha256": manifest["source"]["sha256"], "onnx_sha256": sha,
        "model_json_sha256": model_json_sha256,
        "safetensors_sha256": manifest["file"]["sha256"],
        "trt": {"version": "11.5.0.63", "lib_version": 110_500, "cuda": "cu13"},
        "card": {"compute_capability": "8.6", "name": card},
        "build": {"precision": out.precision, "tf32": true, "autocast": autocast,
                  "optimization_level": 3, "recipe": 2, "calibration_sha256": calibration,
                  "tool": sha},
        "io": {"inputs": [{"name": "images", "dtype": "uint8", "layout": "nchw",
                           "shape": [-1, 3, -1, -1]}],
               "outputs": [{"name": name, "dtype": "float32", "layout": "nrc", "role": role,
                            "shape": [-1, out.declared_rows, c], "levels": out.levels,
                            "sources": [out.source]}]},
        "cut": [],
        "profiles": [{"shape": [out.hw.0, out.hw.1], "min": 1, "opt": 2, "max": MAX_BATCH,
                      "device_memory_bytes": 4096,
                      "outputs": [{"name": name, "shape": [MAX_BATCH, rows, c]}]}],
        "plan_sha256": plan_sha256, "plan_bytes": PLAN.len(), "weights_bytes": 0,
        "built_at": "2026-12-10T12:00:00Z",
    });
    let text = serde_json::to_string_pretty(&engine).expect("text");
    let key = read_engine_json(&text).expect("a valid engine.json").key;
    let folder = at.dir.join("trt").join(key);
    std::fs::create_dir_all(&folder).expect("a key folder");
    std::fs::write(folder.join("engine.json"), text).expect("engine.json");
    std::fs::rename(at.dir.join("plan.tmp"), folder.join("engine.plan")).expect("engine.plan");
}

/// The `engine.json` of an FP32 one-output engine of `role` (`rows` x `c` at `HW`), at `card`, in
/// the folder of `at`.
fn write_rows_engine(at: &Folder, card: &str, spec: (&str, i64, i64)) {
    write_rows_engine_at(at, card, spec, "fp32");
}

/// The same at `precision`, `fp32` or `fp16`.
fn write_rows_engine_at(
    at: &Folder,
    card: &str,
    (role, rows, c): (&str, i64, i64),
    precision: &str,
) {
    write_one_output_engine(
        at,
        card,
        &Output {
            model: ("det", "pe"),
            name: (&format!("{role}_rows"), role),
            declared_rows: rows,
            resolved: (rows, c),
            levels: &[1],
            source: "embedding",
            hw: HW,
            precision,
        },
    );
}

const FACE_HW: (usize, usize) = (64, 64);

fn face_manifest() -> faces_rs::manifest::Manifest {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../faces_rs/tests/fixtures/tiny_scrfd");
    faces_rs::manifest::Manifest::read(&dir).expect("the fixture")
}

/// A version folder of the tiny detector SCRFD, with its engine at `card` when one is asked for.
fn face_model(card: Option<&str>) -> (tempfile::TempDir, Folder) {
    let root = tempfile::tempdir().expect("a repository");
    let dir = root.path().join("1");
    std::fs::create_dir_all(&dir).expect("a version");
    let from = Path::new(env!("CARGO_MANIFEST_DIR")).join("../faces_rs/tests/fixtures/tiny_scrfd");
    std::fs::copy(from.join("model.json"), dir.join("model.json")).expect("the manifest");
    let at = Folder {
        dir,
        max_batch: MAX_BATCH,
    };
    if let Some(card) = card {
        write_face_engine(&at, card);
    }
    (root, at)
}

/// An `engine.json` a build of the tiny detector would write at the card `card`: one output of
/// `cells`.
fn write_face_engine(at: &Folder, card: &str) {
    let tails = FaceTails::of(&face_manifest(), &[FACE_HW]).expect("tails");
    let desc = tails.programs()[0].buffers[0];
    write_one_output_engine(
        at,
        card,
        &Output {
            model: ("face", "faces"),
            name: ("cells", "cells"),
            declared_rows: -1,
            resolved: (desc.rows as i64, desc.c as i64),
            levels: &[8, 16, 32],
            source: "score_8",
            hw: FACE_HW,
            precision: "fp32",
        },
    );
}

/// Places and opens the embedding model `det` as the families do.
fn load_embedding(
    f: &Fixture,
    s: &ExecutorSessions<FakeDevice>,
    at: &Folder,
) -> Result<RowsPlacement, LoadError> {
    let placement = s.place_rows(Family::Pe, "det", at, (Rows::Embedding, &[HW]), &f.governor)?;
    let id = ModelId::new("det");
    let ctx = LoadContext {
        id: &id,
        weights: &f.weights,
        device: &f.dev,
    };
    if let Some(p) = &placement.trt {
        s.trt_rows(&ctx, at, p)?;
    }
    s.record_rows(&id, &placement);
    ModelEvents(f.metrics.clone()).model_loaded(&id, true);
    Ok(placement)
}

/// Places and opens the face network `face` as the families do, then reports it loaded.
fn load_faces(
    f: &Fixture,
    s: &ExecutorSessions<FakeDevice>,
    at: &Folder,
) -> Result<Placement, LoadError> {
    let manifest = face_manifest();
    let placement = s.place_faces("face", at, &manifest, &[FACE_HW], &f.governor)?;
    let id = ModelId::new("face");
    let ctx = LoadContext {
        id: &id,
        weights: &f.weights,
        device: &f.dev,
    };
    s.faces_on(&ctx, at, &manifest, &[FACE_HW], &placement)?;
    ModelEvents(f.metrics.clone()).model_loaded(&id, true);
    Ok(placement)
}

#[test]
fn an_embedding_set_to_tensorrt_without_a_current_engine_is_refused_and_under_auto_runs_on_rust() {
    let f = fixture_card();
    let (s, trt) = sessions(&f, Ok(host()), every(ExecutorChoice::TensorRt));
    let (_none, missing) = model(None);
    let why = load_embedding(&f, &s, &missing)
        .expect_err("no engine")
        .to_string();
    assert!(why.contains("pe") && why.contains("found none"), "{why}");
    let (_other, stale) = model(None);
    write_rows_engine(&stale, "NVIDIA GeForce RTX 3080 Ti", ("embedding", 1, 8));
    let why = load_embedding(&f, &s, &stale)
        .expect_err("another card's")
        .to_string();
    assert!(why.contains("card.name"), "{why}");
    assert_eq!(gauge(&f.metrics), "");

    let (auto, _) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let placement = load_embedding(&f, &auto, &stale).expect("falls back");
    assert_eq!(placement.resolution.reason, Reason::EngineStale);
    assert!(placement.lease().is_none());
    assert_eq!(
        gauge(&f.metrics),
        "op_frame_engine_model_executor{model=\"det\",executor=\"rust\",reason=\"engine_stale\"} 1"
    );
    assert!(trt.opened.lock().expect("lock").is_empty());
}

#[test]
fn a_current_embedding_engine_runs_on_tensorrt_with_the_lease_of_its_record() {
    let f = fixture_card();
    let (s, trt) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let (_current, at) = model(None);
    write_rows_engine(&at, "NVIDIA RTX A6000", ("embedding", 1, 8));
    let placement = load_embedding(&f, &s, &at).expect("loads on TensorRT");
    assert_eq!(placement.resolution.executor, Executor::TensorRt);
    let p = placement.trt.as_ref().expect("an engine");
    assert_eq!(
        placement.lease(),
        Some(rows_lease(&p.engine.record, &p.tails, MAX_BATCH, false).expect("a lease"))
    );
    assert_eq!(p.tails.channels(), 8);
    assert_eq!(
        *trt.opened.lock().expect("lock"),
        std::slice::from_ref(&p.engine.dir)
    );
    assert_eq!(
        gauge(&f.metrics),
        "op_frame_engine_model_executor{model=\"det\",executor=\"tensorrt\",reason=\"chosen\"} 1"
    );
    // an engine of another role is not an embedding's: the load is refused naming both
    let (_wrong, other) = model(None);
    write_rows_engine(&other, "NVIDIA RTX A6000", ("map", 4, 1));
    let why = load_embedding(&f, &s, &other)
        .expect_err("a map engine")
        .to_string();
    assert!(
        why.contains("\"map\"") && why.contains("\"embedding\""),
        "{why}"
    );
}

#[test]
fn a_face_network_follows_the_same_table_with_its_own_lease_and_tails() {
    let f = fixture_card();
    // a current engine: TensorRT, the lease planned from its record, the face tails placed
    let (s, trt) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let (_current, at) = face_model(Some("NVIDIA RTX A6000"));
    let placement = load_faces(&f, &s, &at).expect("loads on TensorRT");
    assert_eq!(placement.resolution.executor, Executor::TensorRt);
    let p = placement.trt.as_ref().expect("an engine");
    let PlacedTails::Faces(tails) = &p.tails else {
        panic!("the face tails");
    };
    assert_eq!(
        placement.lease(),
        Some(face_lease(&p.engine.record, tails, MAX_BATCH, false).expect("a lease"))
    );
    assert_eq!(
        *trt.opened.lock().expect("lock"),
        std::slice::from_ref(&p.engine.dir)
    );
    assert_eq!(
        gauge(&f.metrics),
        "op_frame_engine_model_executor{model=\"face\",executor=\"tensorrt\",reason=\"chosen\"} 1"
    );
    // another card's engine: refused under `tensorrt` naming the cause, `rust` under `auto`
    let (_other, stale) = face_model(Some("NVIDIA GeForce RTX 3080 Ti"));
    let (strict, _) = sessions(&f, Ok(host()), every(ExecutorChoice::TensorRt));
    let why = load_faces(&f, &strict, &stale)
        .expect_err("stale")
        .to_string();
    assert!(why.contains("card.name") && why.contains("faces"), "{why}");
    ModelEvents(f.metrics.clone()).model_loaded(&ModelId::new("face"), false);
    let placement = load_faces(&f, &s, &stale).expect("falls back");
    assert_eq!(placement.resolution.reason, Reason::EngineStale);
    assert!(placement.lease().is_none());
    // the detectors' setting does not decide the face networks'
    let only_yolo_rust = ExecutorChoices {
        default: ExecutorChoice::Auto,
        families: vec![(Family::Yolo, ExecutorChoice::Rust)],
    };
    let (s, _) = sessions(&f, Ok(host()), only_yolo_rust);
    ModelEvents(f.metrics.clone()).model_loaded(&ModelId::new("face"), false);
    let placement = load_faces(&f, &s, &at).expect("loads");
    assert_eq!(placement.resolution.executor, Executor::TensorRt);
}

/// The embedding model `det` with its FP16 and FP32 engines for the card of the fake host, as the
/// install builds them.
fn embedding_with_both_engines() -> (tempfile::TempDir, Folder) {
    let (root, at) = model(None);
    for precision in ["fp16", "fp32"] {
        write_rows_engine_at(&at, "NVIDIA RTX A6000", ("embedding", 1, 8), precision);
    }
    (root, at)
}

fn precision_of(p: &TrtRowsPlacement) -> &str {
    &p.engine.record.build.precision
}

#[test]
fn under_auto_an_encoder_runs_its_fp16_engine_guarded_with_the_fp32_engine_to_rerun_on() {
    let f = fixture_card();
    let (s, trt) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let (_both, at) = embedding_with_both_engines();
    let placement = load_embedding(&f, &s, &at).expect("loads on TensorRT");
    assert_eq!(placement.resolution.executor, Executor::TensorRt);
    let p = placement.trt.as_ref().expect("an engine");
    assert_eq!(precision_of(p), "fp16", "compute capability 8.6: FP16");
    assert_eq!(
        placement.lease(),
        Some(rows_lease(&p.engine.record, &p.tails, MAX_BATCH, true).expect("a lease")),
        "the guard's flags are in the lease"
    );
    let rerun = p.rerun.as_ref().expect("the FP32 engine to rerun on");
    assert_eq!(rerun.precision, "fp32");
    let fp32 = crate::models::trt::engine_dir::verdict(
        &at.dir.join(crate::models::trt::engine_dir::TRT_DIR),
        rerun,
    )
    .expect("the FP32 engine is current");
    assert_eq!(fp32.record.build.precision, "fp32");
    assert_eq!(
        *trt.opened.lock().expect("lock"),
        std::slice::from_ref(&p.engine.dir)
    );
}

#[test]
fn a_named_fp32_runs_the_fp32_engine_with_no_guard_and_no_rerun() {
    let f = fixture_card();
    let (s, _) = sessions_at(
        &f,
        Ok(host()),
        every(ExecutorChoice::Auto),
        encoder_at(PrecisionChoice::Fp32),
    );
    let (_both, at) = embedding_with_both_engines();
    let placement = load_embedding(&f, &s, &at).expect("loads");
    let p = placement.trt.as_ref().expect("an engine");
    assert_eq!(precision_of(p), "fp32");
    assert!(p.rerun.is_none());
    assert_eq!(
        placement.lease(),
        Some(rows_lease(&p.engine.record, &p.tails, MAX_BATCH, false).expect("a lease"))
    );
}

#[test]
fn under_auto_a_missing_or_stale_fp16_engine_serves_the_fp32_engine_and_under_fp16_it_refuses() {
    let f = fixture_card();
    // the FP32 engine only: the install built no FP16 one
    let (_only, only_fp32) = model(None);
    write_rows_engine(&only_fp32, "NVIDIA RTX A6000", ("embedding", 1, 8));
    let (auto, _) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let placement = load_embedding(&f, &auto, &only_fp32).expect("the FP32 engine serves");
    let p = placement.trt.as_ref().expect("an engine");
    assert_eq!((precision_of(p), p.rerun.is_none()), ("fp32", true));
    assert_eq!(
        gauge(&f.metrics),
        "op_frame_engine_model_executor{model=\"det\",executor=\"tensorrt\",reason=\"chosen\"} 1"
    );
    ModelEvents(f.metrics.clone()).model_loaded(&ModelId::new("det"), false);
    // a stale FP16 engine (another card's) beside a current FP32 one: the same
    let (_stale, mixed) = model(None);
    write_rows_engine_at(
        &mixed,
        "NVIDIA GeForce RTX 3080 Ti",
        ("embedding", 1, 8),
        "fp16",
    );
    write_rows_engine(&mixed, "NVIDIA RTX A6000", ("embedding", 1, 8));
    let placement = load_embedding(&f, &auto, &mixed).expect("the FP32 engine serves");
    assert_eq!(
        precision_of(placement.trt.as_ref().expect("an engine")),
        "fp32"
    );
    ModelEvents(f.metrics.clone()).model_loaded(&ModelId::new("det"), false);

    // a named fp16 never moves to the FP32 engine: under auto the rust executor, which has the
    // FP16 forms, serves it (its sessions apply the card rule); the placement refuses nothing
    let (named, _) = sessions_at(
        &f,
        Ok(host()),
        every(ExecutorChoice::Auto),
        encoder_at(PrecisionChoice::Fp16),
    );
    let placement = load_embedding(&f, &named, &only_fp32).expect("the rust executor serves");
    assert!(placement.trt.is_none(), "not the FP32 engine");
    assert_eq!(placement.resolution.executor, Executor::Rust);
    assert_eq!(placement.resolution.reason, Reason::EngineStale);
    ModelEvents(f.metrics.clone()).model_loaded(&ModelId::new("det"), false);
    let (strict, _) = sessions_at(
        &f,
        Ok(host()),
        every(ExecutorChoice::TensorRt),
        encoder_at(PrecisionChoice::Fp16),
    );
    let why = load_embedding(&f, &strict, &only_fp32)
        .expect_err("no FP16 engine")
        .to_string();
    assert!(why.contains("expected fp16"), "{why}");
    assert_eq!(gauge(&f.metrics), "");
}

#[test]
fn with_no_engine_at_all_every_precision_setting_places_on_rust() {
    let f = fixture_card();
    let (_none, at) = model(None);
    let (auto, _) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let placement = load_embedding(&f, &auto, &at).expect("rust serves");
    assert_eq!(placement.resolution.reason, Reason::EngineMissing);
    ModelEvents(f.metrics.clone()).model_loaded(&ModelId::new("det"), false);
    // the rust executor has the FP16 forms of the encoders: a named fp16 is not refused here,
    // whatever the cause of landing on it (the card rule is the rust sessions' own)
    for choices in [every(ExecutorChoice::Rust), every(ExecutorChoice::Auto)] {
        for choice in [
            PrecisionChoice::Fp16,
            PrecisionChoice::Fp32,
            PrecisionChoice::Auto,
        ] {
            let (named, _) = sessions_at(&f, Ok(host()), choices.clone(), encoder_at(choice));
            let placement = load_embedding(&f, &named, &at)
                .unwrap_or_else(|e| panic!("{choice:?} on rust: {e}"));
            assert!(placement.trt.is_none(), "{choice:?}");
            ModelEvents(f.metrics.clone()).model_loaded(&ModelId::new("det"), false);
        }
    }
    // no TensorRT library: auto falls back
    let (no_library, _) = sessions(
        &f,
        Err("cannot load TensorRT".to_owned()),
        every(ExecutorChoice::Auto),
    );
    assert!(load_embedding(&f, &no_library, &at).is_ok());
}

#[test]
fn the_encoder_setting_does_not_choose_the_ocr_or_plate_precision() {
    let f = fixture_card();
    let (s, _) = sessions_at(
        &f,
        Ok(host()),
        every(ExecutorChoice::Auto),
        encoder_at(PrecisionChoice::Fp32),
    );
    let (_both, at) = model(None);
    for precision in ["fp16", "fp32"] {
        write_rows_engine_at(&at, "NVIDIA RTX A6000", ("slots", 1, 8), precision);
    }
    let placement = s
        .place_rows(Family::Plate, "det", &at, (Rows::Slots, &[HW]), &f.governor)
        .expect("places");
    let p = placement.trt.as_ref().expect("an engine");
    assert_eq!(precision_of(p), "fp16", "the OCR setting is still auto");
    assert!(p.rerun.is_some());
    let (ocr, _) = sessions_at(
        &f,
        Ok(host()),
        every(ExecutorChoice::Auto),
        RowsPrecisions {
            ocr: PrecisionChoice::Fp32,
            ..RowsPrecisions::default()
        },
    );
    let placement = ocr
        .place_rows(Family::Plate, "det", &at, (Rows::Slots, &[HW]), &f.governor)
        .expect("places");
    assert_eq!(
        precision_of(placement.trt.as_ref().expect("an engine")),
        "fp32"
    );
}

#[test]
fn the_recogniser_stays_fp32_under_auto_as_on_the_rust_executor_and_the_detector_does_not() {
    let f = fixture_card();
    let (auto, _) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let place = |s: &ExecutorSessions<FakeDevice>, role: &str, kind: Rows| {
        let (_both, at) = model(None);
        for precision in ["fp16", "fp32"] {
            write_rows_engine_at(&at, "NVIDIA RTX A6000", (role, 1, 8), precision);
        }
        let placement = s
            .place_rows(Family::Ocr, "det", &at, (kind, &[HW]), &f.governor)
            .expect("places");
        let p = placement.trt.as_ref().expect("an engine");
        (precision_of(p).to_owned(), p.rerun.is_some())
    };
    assert_eq!(
        place(&auto, "probabilities", Rows::Probabilities),
        ("fp32".to_owned(), false),
        "its FP16 form misses the 99 % bar: auto serves the FP32 engine, with no rerun"
    );
    assert_eq!(
        place(&auto, "map", Rows::Map),
        ("fp16".to_owned(), true),
        "the detector's FP16 engine with the FP32 one to rerun on"
    );
    let (named, _) = sessions_at(
        &f,
        Ok(host()),
        every(ExecutorChoice::Auto),
        RowsPrecisions {
            ocr: PrecisionChoice::Fp16,
            ..RowsPrecisions::default()
        },
    );
    assert_eq!(
        place(&named, "probabilities", Rows::Probabilities),
        ("fp16".to_owned(), true),
        "a named fp16 runs the recogniser FP16 anyway"
    );
}

#[test]
fn a_hosts_compute_capability_is_read_from_its_text() {
    let on = |text: &str| {
        capability_of(&TrtHost {
            compute_capability: text.to_owned(),
            ..host()
        })
    };
    assert_eq!(on("8.6"), (8, 6));
    assert_eq!(on("12.0"), (12, 0));
    assert_eq!(
        on("unknown"),
        (0, 0),
        "a card that cannot be read never gets FP16 under auto"
    );
}
