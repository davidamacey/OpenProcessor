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
use crate::models::executor::{PlacedTails, Reason};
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

mod accuracy;
mod classify;
mod no_tensorrt_form;
mod oriented;
mod pose;
mod rows_precision;
const HW: (usize, usize) = (64, 64);

/// The tails of a placement on a fixed engine.
fn fixed_tails(p: &TrtRowsPlacement) -> &RowsTails {
    p.tails.fixed().expect("a fixed engine's tails")
}

/// A one-output network of `kind` served at the one fixed shape `HW`.
fn serving(kind: Rows) -> Serving {
    Serving {
        kind,
        profiles: vec![ShapeRange::fixed(HW)],
        warm: vec![HW],
    }
}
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
    write_tail_engine(at, card, &tails, &["box", "cls"]);
}

/// The `engine.json` of the model of `at` served by `tails`, with one output for each of `roles`.
fn write_tail_engine(at: &Folder, card: &str, tails: &DetectorTails, roles: &[&str]) {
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
        // a classifier's one row is the one level; a head's maps have the tail's strides
        let levels = if role == "logits" {
            vec![1]
        } else {
            tails.strides.clone()
        };
        json!({"name": format!("{role}_rows"), "dtype": "float32", "layout": "nrc",
               "role": role, "shape": [-1, -1, c], "levels": levels,
               "sources": ["/model.23/x"]})
    };
    let sha = "0".repeat(64);
    let outputs: Vec<Value> = roles
        .iter()
        .map(|r| {
            let (rows, c) = size(r);
            json!({"name": format!("{r}_rows"), "shape": [MAX_BATCH, rows, c]})
        })
        .collect();
    let engine = json!({
        "schema_version": 2, "model": "det", "version": 1, "family": "yolo",
        "source_sha256": manifest["source"]["sha256"], "onnx_sha256": sha,
        "model_json_sha256": model_json_sha256,
        "safetensors_sha256": manifest["file"]["sha256"],
        "trt": {"version": "11.5.0.63", "lib_version": 110_500, "cuda": "cu13"},
        "card": {"compute_capability": "8.6", "name": card},
        "build": {"precision": "fp32", "tf32": true, "autocast": null, "optimization_level": 3,
                  "recipe": crate::models::trt::engine_dir::RECIPE_VERSION, "calibration_sha256": null, "tool": sha},
        "io": {"inputs": [{"name": "images", "dtype": "uint8", "layout": "nchw",
                           "shape": [-1, 3, -1, -1]}],
               "outputs": roles.iter().map(|r| output(r)).collect::<Vec<_>>()},
        "cut": [],
        "profiles": [{"shape_min": [HW.0, HW.1], "shape_opt": [HW.0, HW.1],
                      "shape_max": [HW.0, HW.1], "min": 1, "opt": 2, "max": MAX_BATCH,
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

/// The folder of the `yolors` fixture model `name`.
fn task_fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../yolors/tests/fixtures")
        .join(name)
}

/// The spec of the fixture model `name` at the task its manifest names.
fn task_spec(name: &str) -> Spec {
    let manifest = yolors::manifest::Manifest::read(&task_fixture(name)).expect("the fixture");
    let task = Task::parse(manifest.task.as_deref().unwrap_or("")).expect("a task");
    let template = Template::builtin(&manifest.architecture, task)
        .expect("a template")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    Spec::from_manifest_with(&manifest, &template).expect("a spec")
}

/// A version folder of the fixture model `name`, with no engine.
fn task_version(name: &str) -> (tempfile::TempDir, Folder) {
    let root = tempfile::tempdir().expect("a repository");
    let dir = root.path().join("1");
    std::fs::create_dir_all(&dir).expect("a version");
    std::fs::copy(
        task_fixture(name).join("model.json"),
        dir.join("model.json"),
    )
    .expect("the manifest");
    let at = Folder {
        dir,
        max_batch: MAX_BATCH,
    };
    (root, at)
}

/// A version folder of the fixture model `name` with a current engine that fills `roles`.
fn task_engine(name: &str, roles: &[&str]) -> (tempfile::TempDir, Folder) {
    let tails = DetectorTails::of(&task_spec(name), &[HW]).expect("tails");
    let (root, at) = task_version(name);
    write_tail_engine(&at, "NVIDIA RTX A6000", &tails, roles);
    (root, at)
}

/// A current engine that fills `roles` runs the fixture model `name` on TensorRT with the lease of
/// its record.
fn a_current_engine_runs_on_tensorrt(name: &str, roles: &[&str]) {
    let spec = task_spec(name);
    let tails = DetectorTails::of(&spec, &[HW]).expect("tails");
    let f = fixture_card();
    let (s, trt) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let (_current, at) = task_engine(name, roles);
    let placement = s
        .place_yolo("det", &at, &spec, &[HW], &f.governor)
        .expect("placed");
    assert_eq!(placement.resolution.executor, Executor::TensorRt, "{name}");
    assert_eq!(placement.resolution.reason, Reason::Chosen, "{name}");
    let p = placement.trt.as_ref().expect("an engine");
    assert_eq!(
        placement.lease(),
        Some(detector_lease(&p.engine.record, &tails, MAX_BATCH, false).expect("a lease")),
        "{name}"
    );
    let id = ModelId::new("det");
    let ctx = LoadContext {
        id: &id,
        weights: &f.weights,
        device: &f.dev,
    };
    let manifest = yolors::manifest::Manifest::read(&task_fixture(name)).expect("the fixture");
    s.yolo_on(&ctx, &at, &manifest, &[HW], &placement)
        .expect("opens on TensorRT");
    assert_eq!(
        *trt.opened.lock().expect("lock"),
        std::slice::from_ref(&p.engine.dir),
        "{name}"
    );
}

/// An engine of the fixture model `name` that fills `roles` but for `missing` is refused by that
/// name.
fn an_engine_without_a_map_is_refused(name: &str, roles: &[&str], missing: &str) {
    let short: Vec<&str> = roles.iter().copied().filter(|r| *r != missing).collect();
    let (_short, at) = task_engine(name, &short);
    let f = fixture_card();
    let (s, _) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let why = s
        .place_yolo("det", &at, &task_spec(name), &[HW], &f.governor)
        .expect_err("a map is missing")
        .to_string();
    assert!(why.contains(&format!("\"{missing}\"")), "{name}: {why}");
}

/// With no engine the fixture model `name` is refused under `tensorrt`, and under `auto` it is
/// placed on `rust` for the reason `engine_missing`.
fn with_no_engine_it_is_missing(name: &str) {
    let spec = task_spec(name);
    let (_root, at) = task_version(name);
    let f = fixture_card();
    let (s, _) = sessions(&f, Ok(host()), every(ExecutorChoice::TensorRt));
    let why = s
        .place_yolo("det", &at, &spec, &[HW], &f.governor)
        .expect_err("no engine")
        .to_string();
    assert!(why.contains("found none"), "{name}: {why}");

    let (s, _) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let placement = s
        .place_yolo("det", &at, &spec, &[HW], &f.governor)
        .expect("placed on rust");
    assert_eq!(placement.resolution.executor, Executor::Rust, "{name}");
    assert_eq!(
        placement.resolution.reason.name(),
        "engine_missing",
        "{name}"
    );
    assert!(placement.trt.is_none() && placement.lease().is_none());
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
    // the fake sessions run FP32: no guard
    assert!(!p.guard);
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

/// The one `nrc` output of a test engine and the model it is named for.
struct Output<'a> {
    /// The model's name and its family's.
    model: (&'a str, &'a str),
    /// The output's name and role.
    name: (&'a str, &'a str),
    /// The rows `shape` declares (`-1`: free).
    declared_rows: i64,
    /// The rows and channels the profile resolves it to at its largest shape.
    resolved: (i64, i64),
    levels: &'a [i64],
    source: &'a str,
    /// The profile's shapes.
    shapes: ShapeRange,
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
    let pair = |(h, w): (usize, usize)| json!([h, w]);
    let engine = json!({
        "schema_version": 2, "model": out.model.0, "version": 1, "family": out.model.1,
        "source_sha256": manifest["source"]["sha256"], "onnx_sha256": sha,
        "model_json_sha256": model_json_sha256,
        "safetensors_sha256": manifest["file"]["sha256"],
        "trt": {"version": "11.5.0.63", "lib_version": 110_500, "cuda": "cu13"},
        "card": {"compute_capability": "8.6", "name": card},
        "build": {"precision": out.precision, "tf32": true, "autocast": autocast,
                  "optimization_level": 3, "recipe": crate::models::trt::engine_dir::RECIPE_VERSION, "calibration_sha256": calibration,
                  "tool": sha},
        "io": {"inputs": [{"name": "images", "dtype": "uint8", "layout": "nchw",
                           "shape": [-1, 3, -1, -1]}],
               "outputs": [{"name": name, "dtype": "float32", "layout": "nrc", "role": role,
                            "shape": [-1, out.declared_rows, c], "levels": out.levels,
                            "sources": [out.source]}]},
        "cut": [],
        "profiles": [{"shape_min": pair(out.shapes.min), "shape_opt": pair(out.shapes.opt),
                      "shape_max": pair(out.shapes.max), "min": 1, "opt": 2, "max": MAX_BATCH,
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
            shapes: ShapeRange::fixed(HW),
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
            shapes: ShapeRange::fixed(FACE_HW),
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
    let placement = s.place_rows(
        Family::Pe,
        "det",
        at,
        &serving(Rows::Embedding),
        &f.governor,
    )?;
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
        Some(rows_lease(&p.engine.record, fixed_tails(p), MAX_BATCH, false).expect("a lease"))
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
