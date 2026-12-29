//! The detector's TensorRT side without a card: the roles found in the tails of the fixture models,
//! the lease from a record, the binding of a fake engine by role, and the `fp16_non_finite` refusal
//! of the call holding a flagged image (no FP32 rerun: one precision per loaded model).

use std::path::Path;
use std::sync::{Arc, Mutex};

use gpu_nn::net::cuda::{ContextKey, Trunk, TrunkLayout, bind_contexts};
use gpu_nn::shape::Suppress;
use gpu_runtime::fake::FakeProbe;
use gpu_runtime::{EvictingGovernor, GpuError, LoadError, ModelId};
use gpu_trt::fake::{FakeEvent, FakePlan, FakeProfile, FakeTensor, FakeTrt};
use gpu_trt::{
    Allocator, DataType, DeviceBlock, DeviceMemory, Engine, IoMode, ProfileShape, Runtime,
    TensorFormat,
};
use yolors::arch::{Spec, Task, Template};
use yolors::manifest::Manifest;

use super::*;
use crate::models::trt::engine_json::{
    BuildRecord, CardRecord, InputRecord, OutputRecord, ProfileRecord, ShapeRange, TrtRecord,
};
use crate::models::trt::trunk::{TrtTrunk, load_error};
use crate::models::wired::test_support::{governor, governor_over};

mod classify;
mod oriented;
mod pose;

const HW: (usize, usize) = (64, 64);
const MAX_BATCH: usize = 4;
const SCRATCH: [u64; 2] = [4096, 2048];

/// A fixture model of `yolors` (`tiny_detect` is YOLO26, `tiny_detect11` YOLO11 with its DFL).
fn model(name: &str) -> Spec {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../yolors/tests/fixtures")
        .join(name);
    let manifest = Manifest::read(&dir).expect("the fixture's model.json");
    let template = Template::builtin(&manifest.architecture, Task::Detect)
        .expect("a template")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    Spec::from_manifest_with(&manifest, &template).expect("the fixture's spec")
}

/// A tiny fixture of `yolors` at the task its manifest names.
fn task_model(name: &str) -> Spec {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../yolors/tests/fixtures")
        .join(name);
    let manifest = Manifest::read(&dir).expect("the fixture's model.json");
    let task = Task::parse(manifest.task.as_deref().unwrap_or("")).expect("a task");
    let template = Template::builtin(&manifest.architecture, task)
        .expect("a template")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    Spec::from_manifest_with(&manifest, &template).expect("the fixture's spec")
}

/// The tail program of `spec` at `HW`.
fn lowered_tail(spec: &Spec) -> Program {
    let full = lower(spec, HW).expect("lowers").program;
    lower_tail(&full).expect("cuts").program
}

fn shapes() -> [(usize, usize); 2] {
    [HW, (HW.0, HW.1 + 32)]
}

/// Rows and channels of the map `role` fills at shape `index`.
fn map_size(tails: &DetectorTails, index: usize, role: &str) -> (i64, i64) {
    let (_, id) = tails.roles[index]
        .iter()
        .find(|(r, _)| *r == role)
        .expect("the role");
    let desc = tails.tails[index].buffers[id.0 as usize];
    (desc.rows as i64, desc.c as i64)
}

/// The record a build of `tails`' model would write: outputs in `order` of roles.
fn record_for<const N: usize>(tails: &DetectorTails, order: [&str; N]) -> EngineRecord {
    let output = |role: &str| {
        let (_, c) = map_size(tails, 0, role);
        OutputRecord {
            name: format!("{role}_rows"),
            dtype: "float32".to_owned(),
            shape: vec![-1, -1, c],
            role: role.to_owned(),
            // a classifier's one row is the one level; a head's maps have the tail's strides
            levels: if role == "logits" {
                vec![1]
            } else {
                tails.strides.clone()
            },
        }
    };
    let profiles = tails
        .hw
        .iter()
        .enumerate()
        .map(|(i, &(h, w))| ProfileRecord {
            shapes: ShapeRange::fixed((h, w)),
            min: 1,
            opt: 2,
            max: MAX_BATCH as i64,
            device_memory_bytes: SCRATCH[i] as i64,
            outputs: order
                .iter()
                .map(|role| {
                    let (rows, c) = map_size(tails, i, role);
                    (format!("{role}_rows"), vec![MAX_BATCH as i64, rows, c])
                })
                .collect(),
        })
        .collect();
    let sha = "0".repeat(64);
    EngineRecord {
        model: "det".to_owned(),
        version: 1,
        family: "yolo".to_owned(),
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
            precision: "fp16".to_owned(),
            tf32: true,
            recipe: crate::models::trt::engine_dir::RECIPE_VERSION,
        },
        inputs: vec![InputRecord {
            name: "images".to_owned(),
            dtype: "uint8".to_owned(),
            shape: vec![-1, 3, -1, -1],
        }],
        outputs: order.iter().map(|r| output(r)).collect(),
        profiles,
        plan_sha256: sha,
        plan_bytes: 1,
        weights_bytes: 0,
        built_at: "2026-12-10T12:00:00Z".to_owned(),
        key: "0".repeat(16),
    }
}

#[test]
fn the_roles_are_the_maps_the_heads_first_steps_read_for_yolo26_and_yolo11() {
    for name in ["tiny_detect", "tiny_detect11"] {
        let tails = DetectorTails::of(&model(name), &shapes()).expect(name);
        assert_eq!(tails.tails.len(), 2, "{name}");
        for (tail, roles) in tails.tails.iter().zip(&tails.roles) {
            assert!(tail.weights.is_empty(), "{name}: the tail reads no weight");
            let ProgramInput::Maps(maps) = tail.input else {
                panic!("{name}: fed maps");
            };
            let fed: Vec<BufferId> = maps.ids().collect();
            let named: Vec<&str> = roles.iter().map(|(r, _)| *r).collect();
            assert_eq!(named, ["box", "cls"], "{name}");
            assert_ne!(roles[0].1, roles[1].1, "{name}: two maps");
            assert!(roles.iter().all(|(_, id)| fed.contains(id)), "{name}");
        }
        assert_eq!(tails.strides.len(), 3, "{name}: three levels");
        // the class map holds one channel per class
        assert_eq!(map_size(&tails, 0, "cls").1, 3, "{name}");
    }
    // YOLO11's box map carries the DFL bins, YOLO26's the four distances
    let v11 = DetectorTails::of(&model("tiny_detect11"), &[HW]).expect("yolo11");
    let v26 = DetectorTails::of(&model("tiny_detect"), &[HW]).expect("yolo26");
    assert!(map_size(&v11, 0, "box").1 > 4);
    assert_eq!(map_size(&v26, 0, "box").1, 4);
}

#[test]
fn the_lease_is_planned_from_the_record_and_a_record_of_another_model_is_refused() {
    let tails = DetectorTails::of(&model("tiny_detect"), &shapes()).expect("tails");
    let record = record_for(&tails, ["box", "cls"]);
    let without = detector_lease(&record, &tails, MAX_BATCH, false).expect("a lease");
    let with = detector_lease(&record, &tails, MAX_BATCH, true).expect("a lease");
    assert_eq!(with - without, 4 * MAX_BATCH as u64, "one flag per image");
    assert!(without > SCRATCH[0], "the scratch is inside the arena");

    let mut classes = record.clone();
    for p in &mut classes.profiles {
        p.outputs[1].1[2] = 80;
    }
    let why = detector_lease(&classes, &tails, MAX_BATCH, true).expect_err("80 classes");
    assert!(why.contains("output 1"), "{why}");

    let mut levels = record.clone();
    levels.outputs[0].levels = vec![16, 8, 32];
    let why = detector_lease(&levels, &tails, MAX_BATCH, true).expect_err("levels");
    assert!(
        why.contains("box_rows") && why.contains("[16, 8, 32]"),
        "{why}"
    );

    let mut short = record;
    short.profiles[1].max = 2;
    for output in &mut short.profiles[1].outputs {
        output.1[0] = 2;
    }
    let why = detector_lease(&short, &tails, MAX_BATCH, true).expect_err("short profile");
    assert!(why.contains("ends at a batch of 2"), "{why}");
}

struct Memory(Mutex<u64>);

impl DeviceMemory for Memory {
    fn allocate(&self, bytes: u64) -> Result<DeviceBlock, GpuError> {
        let mut next = self.0.lock().expect("lock");
        let at = *next;
        *next += bytes.div_ceil(1 << 21).max(1) << 21;
        Ok(DeviceBlock::new(at, ()))
    }
}

fn fake_engine(record: &EngineRecord, scratch: [u64; 2]) -> (FakeTrt, Engine) {
    fake_engine_on(record, scratch, governor(1 << 34))
}

/// [`fake_engine`] whose memory is leased from `governor`, as the model `det`.
fn fake_engine_on(
    record: &EngineRecord,
    scratch: [u64; 2],
    governor: Arc<EvictingGovernor>,
) -> (FakeTrt, Engine) {
    let fake = FakeTrt::new();
    let tensor = |name: &str, mode, dtype, shape: &[i64]| FakeTensor {
        name: name.to_owned(),
        mode,
        dtype,
        shape: shape.to_vec(),
        format: TensorFormat::Linear,
    };
    let mut tensors = vec![tensor(
        "images",
        IoMode::Input,
        DataType::Uint8,
        &[-1, 3, -1, -1],
    )];
    tensors.extend(
        record
            .outputs
            .iter()
            .map(|o| tensor(&o.name, IoMode::Output, DataType::Float, &o.shape)),
    );
    let profiles = record
        .profiles
        .iter()
        .zip(scratch)
        .map(|(p, device_memory)| {
            let dims = |b: i64, (h, w): (usize, usize)| vec![b, 3, h as i64, w as i64];
            FakeProfile {
                inputs: vec![ProfileShape {
                    name: "images".to_owned(),
                    min: dims(p.min, p.shapes.min),
                    opt: dims(p.opt, p.shapes.opt),
                    max: dims(p.max, p.shapes.max),
                }],
                device_memory,
            }
        })
        .collect();
    fake.add_plan(
        b"plan",
        FakePlan {
            tensors,
            profiles,
            weights: vec![1 << 20],
            weight_alignment: 512,
        },
    );
    let memory = Arc::new(Memory(Mutex::new(1 << 30)));
    let allocator = Allocator::new(governor, ModelId::new("det"), memory);
    let runtime = Runtime::new(&fake, allocator).expect("a runtime");
    let engine = Engine::deserialize(&runtime, b"plan").expect("deserializes");
    (fake, engine)
}

#[test]
fn an_engine_that_is_not_its_record_is_refused_before_anything_is_bound() {
    let tails = DetectorTails::of(&model("tiny_detect"), &shapes()).expect("tails");
    let record = record_for(&tails, ["box", "cls"]);
    let (_, engine) = fake_engine(&record, [SCRATCH[0], SCRATCH[1] + 256]);
    let why = TrtTrunk::new(engine, &record, &tails.hw, &tails.roles).expect_err("scratch");
    assert!(why.to_string().contains("profile 1 needs 2304"), "{why}");

    let mut renamed = record.clone();
    renamed.outputs[1].name = "scores".to_owned();
    let (_, engine) = fake_engine(&record, SCRATCH);
    let why = TrtTrunk::new(engine, &renamed, &tails.hw, &tails.roles).expect_err("names");
    assert!(why.to_string().contains("engine.json says"), "{why}");
}

#[test]
fn a_context_the_governor_refuses_fails_the_binding_as_its_refusal() {
    let tails = DetectorTails::of(&model("tiny_detect"), &shapes()).expect("tails");
    let record = record_for(&tails, ["box", "cls"]);
    let (fake, engine) = fake_engine(&record, SCRATCH);
    // more than the card of `fake_engine` holds: the allocator refuses every context's memory
    fake.context_memory(1 << 40);
    let mut trunk = TrtTrunk::new(engine, &record, &tails.hw, &tails.roles).expect("a trunk");
    let layout = TrunkLayout::plan(&tails.specs(), &trunk, MAX_BATCH).expect("a layout");
    let why =
        bind_contexts(&layout, &mut trunk, (0x4000_0000, 0x8000_0000), 0x77).expect_err("no room");
    let failed = load_error(why.into());
    assert!(matches!(failed, LoadError::Vram(_)), "{failed:?}");
}

/// The contexts are bound at the arena's addresses, so by then the arena is on the card: its lease
/// no longer counts against the free memory that already shows it.
#[test]
fn a_context_is_not_refused_for_an_arena_that_is_already_on_the_card() {
    const CARD: u64 = 16 << 20;
    const ARENA: u64 = 12 << 20;
    let tails = DetectorTails::of(&model("tiny_detect"), &shapes()).expect("tails");
    let record = record_for(&tails, ["box", "cls"]);
    let probe = Arc::new(FakeProbe::new(CARD, CARD));
    let ledger = governor_over(Arc::clone(&probe), CARD);
    let (fake, engine) = fake_engine_on(&record, SCRATCH, Arc::clone(&ledger));
    fake.context_memory(2048);
    let _arena = ledger
        .lease_workspace(&ModelId::new("det"), ARENA)
        .expect("the arena fits");
    // allocated: the card shows it, after the engine's 1 MiB of weights
    probe.set_free(CARD - (1 << 20) - ARENA);
    let mut trunk = TrtTrunk::new(engine, &record, &tails.hw, &tails.roles).expect("a trunk");
    let layout = TrunkLayout::plan(&tails.specs(), &trunk, MAX_BATCH).expect("a layout");
    bind_contexts(&layout, &mut trunk, (0x4000_0000, 0x8000_0000), 0x77).expect("the contexts fit");
}

/// The outputs are bound at the offsets of the maps their roles name, whatever their order in the
/// engine, two outputs of one size included.
#[test]
fn every_context_binds_its_profile_shape_scratch_and_each_output_by_its_role() {
    let tails = DetectorTails::of(&model("tiny_detect"), &shapes()).expect("tails");
    for order in [["box", "cls"], ["cls", "box"]] {
        let record = record_for(&tails, order);
        let (fake, engine) = fake_engine(&record, SCRATCH);
        let mut trunk = TrtTrunk::new(engine, &record, &tails.hw, &tails.roles).expect("a trunk");
        let layout = TrunkLayout::plan(&tails.specs(), &trunk, MAX_BATCH).expect("a layout");
        let (arena, input, stream) = (0x4000_0000, 0x8000_0000, 0x77);
        bind_contexts(&layout, &mut trunk, (arena, input), stream).expect("binds");
        let key = ContextKey { shape: 1, batch: 3 };
        trunk.enqueue(key, stream).expect("enqueues");
        let context = layout.context(key).expect("a context");
        let Some(FakeEvent::Enqueued {
            profile,
            addresses,
            shapes,
            scratch,
            ..
        }) = fake
            .events()
            .into_iter()
            .rev()
            .find(|e| matches!(e, FakeEvent::Enqueued { .. }))
        else {
            panic!("an enqueue");
        };
        assert_eq!(profile, 1);
        assert_eq!(shapes, [("images".to_owned(), vec![3, 3, 64, 96])]);
        assert_eq!(scratch, Some((arena + context.scratch, SCRATCH[0] as i64)));
        let address = |name: &str| {
            addresses
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, a)| *a)
                .expect("bound")
        };
        assert_eq!(address("images"), input);
        // the role's map, not the output's position, decides the offset
        let offset_of = |role: &str| {
            let (_, map) = tails.roles[1]
                .iter()
                .find(|(r, _)| *r == role)
                .expect("role");
            context.plan.offsets[map.0 as usize]
        };
        assert_eq!(address("box_rows"), arena + offset_of("box"), "{order:?}");
        assert_eq!(address("cls_rows"), arena + offset_of("cls"), "{order:?}");
        assert_eq!(trunk.scratch_bytes(), SCRATCH[0]);
    }
}

/// Each run a session was asked for: shape, batch, and the parts' addresses and sizes.
type Asked = Arc<Mutex<Vec<(usize, usize, Vec<(u64, usize)>)>>>;

/// A session that answers fixed rows (the whole batch's), flagging some images, and records what
/// it was asked and the suppression it was given.
#[derive(Default)]
struct Canned {
    rows: Vec<f32>,
    flagged: Vec<usize>,
    asked: Asked,
    /// The model's own settings; `None` is a tail with no suppression to set.
    defaults: Option<SuppressParams>,
    /// Each call of `set_suppression`.
    given: Arc<Mutex<Vec<Vec<SuppressParams>>>>,
}

impl TrunkRun for Canned {
    fn run(
        &mut self,
        shape: usize,
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<TrunkRead, Fault> {
        self.asked.lock().expect("lock").push((
            shape,
            batch,
            parts.iter().map(|p| (p.addr, p.bytes)).collect(),
        ));
        Ok(TrunkRead {
            rows: self.rows.clone(),
            flagged: self.flagged.clone(),
        })
    }

    fn set_suppression(&mut self, rows: Vec<SuppressParams>) -> Result<(), Fault> {
        if self.defaults.is_none() {
            return Err(Fault::Failed("no suppression to set".to_owned()));
        }
        self.given.lock().expect("lock").push(rows);
        Ok(())
    }

    fn suppression_defaults(&self) -> Option<SuppressParams> {
        self.defaults
    }
}

/// One image's rows: one detection of `score` (the rows of a one-to-one head are all real).
fn image_rows(tails: &DetectorTails, score: f32) -> Vec<f32> {
    let width = tails.tails[0].buffers[tails.tails[0].output.0 as usize].c;
    let rows = tails.tails[0].buffers[tails.tails[0].output.0 as usize].rows;
    let mut out = vec![0.0; rows * width];
    out[..6].copy_from_slice(&[1.0, 2.0, 3.0, 4.0, score, 0.0]);
    out
}

/// A detector over `primary`, counting its non-finite images in `metrics` as model `det`.
fn detector_in(primary: Canned, metrics: &crate::models::ModelMetrics) -> TrtDetect {
    let counted = crate::models::non_finite::NonFinite::of(metrics, &ModelId::new("det"));
    TrtDetect::new(Box::new(primary), counted, tails_of())
}

fn non_finite_of(metrics: &crate::models::ModelMetrics) -> u64 {
    let by = crate::models::metrics::ByModel {
        model: "det".to_owned(),
    };
    metrics.fp16_non_finite.get_or_create(&by).get()
}

#[test]
fn a_flagged_image_fails_its_call_with_fp16_non_finite_and_is_counted_once() {
    let tails = tails_of();
    let clean = image_rows(&tails, 0.5);
    let mut poisoned = clean.clone();
    poisoned[4] = f32::NAN;
    let asked = Arc::<Mutex<Vec<_>>>::default();
    let primary = Canned {
        rows: [clean.clone(), clean, poisoned].concat(),
        flagged: vec![2],
        asked: Arc::clone(&asked),
        ..Canned::default()
    };
    let metrics = crate::models::ModelMetrics::default();
    let mut detect = detector_in(primary, &metrics);
    let per_image = 3 * HW.0 * HW.1;
    // two calls: one of two images, one of one image; image 2 is the second call's
    let parts = [
        DeviceSource::new(0x1000_0000, 2 * per_image),
        DeviceSource::new(0x2000_0000, per_image),
    ];
    let refused = detect.detect(HW, 3, &parts, None);
    assert!(
        matches!(&refused, Err(Fault::Refused { job: 1, message }) if message.starts_with("fp16_non_finite: det:")),
        "{refused:?}"
    );
    assert_eq!(non_finite_of(&metrics), 1);
    assert_eq!(
        asked.lock().expect("lock").len(),
        1,
        "one run, nothing run again"
    );
}

fn tails_of() -> DetectorTails {
    DetectorTails::of(&model("tiny_detect"), &[HW]).expect("tails")
}

#[test]
fn a_clean_batch_counts_nothing_and_an_unknown_shape_is_refused() {
    let tails = tails_of();
    let clean = image_rows(&tails, 0.5);
    let primary = Canned {
        rows: clean,
        flagged: Vec::new(),
        asked: Arc::default(),
        ..Canned::default()
    };
    let metrics = crate::models::ModelMetrics::default();
    let mut detect = detector_in(primary, &metrics);
    let parts = [DeviceSource::new(0x1000_0000, 3 * HW.0 * HW.1)];
    assert_eq!(
        detect.detect(HW, 1, &parts, None).expect("answers").len(),
        1
    );
    assert!(matches!(
        detect.detect((32, 32), 1, &parts, None),
        Err(Fault::Failed(m)) if m.contains("no session at the input shape")
    ));
    assert_eq!(non_finite_of(&metrics), 0);
}

fn settings(iou: f32, max_det: u32) -> SuppressParams {
    SuppressParams {
        rule: Suppress {
            conf: 0.25,
            iou,
            agnostic: false,
        },
        max_det,
    }
}

/// A detector over `primary`.
fn detector(primary: Canned) -> TrtDetect {
    detector_in(primary, &crate::models::ModelMetrics::default())
}

#[test]
fn the_per_call_settings_reach_the_tails_suppression() {
    let tails = tails_of();
    let clean = image_rows(&tails, 0.5);
    let given = Arc::default();
    let own = settings(0.7, 300);
    let primary = Canned {
        rows: [clean.clone(), clean].concat(),
        defaults: Some(own),
        given: Arc::clone(&given),
        ..Canned::default()
    };
    let mut detect = detector(primary);
    assert_eq!(
        detect.suppression_defaults(HW).expect("defaults"),
        Some(own),
        "the tail's own settings are what a call's are laid over"
    );
    let asked = [settings(0.5, 10), settings(0.9, 20)];
    let parts = [DeviceSource::new(0x1000_0000, 2 * 3 * HW.0 * HW.1)];
    detect
        .detect(HW, 2, &parts, Some(&asked))
        .expect("a call with settings is served");
    assert_eq!(*given.lock().expect("lock"), [asked.to_vec()]);
}

#[test]
fn a_tail_with_no_suppression_has_no_defaults_and_refuses_rows() {
    let tails = tails_of();
    let primary = Canned {
        rows: image_rows(&tails, 0.5),
        ..Canned::default()
    };
    let mut detect = detector(primary);
    assert_eq!(detect.suppression_defaults(HW).expect("defaults"), None);
    let parts = [DeviceSource::new(0x1000_0000, 3 * HW.0 * HW.1)];
    assert!(
        detect
            .detect(HW, 1, &parts, Some(&[settings(0.5, 10)]))
            .is_err()
    );
}
