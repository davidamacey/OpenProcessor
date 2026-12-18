//! A range engine's sessions without a card: the plan from a record, the refusals by name, the
//! slots over a fake maker (made on first use, reused, the least recently used lazy shape dropped
//! and never a warm one) and the per-shape trunk over the fake TensorRT (one context per
//! `(shape, batch)`, each held to the rows the engine resolves).

use std::sync::{Arc, Mutex};

use gpu_nn::net::cuda::{BestRead, TrunkRead, bind_contexts};
use gpu_runtime::fake::FakeProbe;
use gpu_runtime::{EvictingGovernor, GpuError, ModelId, VramBudget};
use gpu_trt::fake::{FakeEvent, FakePlan, FakeProfile, FakeRows, FakeTensor, FakeTrt};
use gpu_trt::{
    Allocator, DataType, DeviceBlock, DeviceMemory, IoMode, ProfileShape, Runtime, TensorFormat,
};

use super::*;
use crate::models::trt::engine_json::{
    BuildRecord, CardRecord, InputRecord, OutputRecord, ProfileRecord, TrtRecord,
};
use crate::models::trt::ocr;

const SCRATCH: i64 = 8192;
const CLASSES: usize = 10;

/// The record a build of an OCR network writes: one range profile, the output resolved at the
/// range's largest shape and batch.
fn record(detector: bool, max_batch: usize) -> EngineRecord {
    let range = ocr::range(detector);
    let (role, rows, c) = if detector {
        ("map", range.max.0 * range.max.1, 1)
    } else {
        ("probabilities", range.max.1 / 8, CLASSES)
    };
    let name = format!("{role}_rows");
    let sha = "0".repeat(64);
    EngineRecord {
        model: "ocr".to_owned(),
        version: 1,
        family: "ocr".to_owned(),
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
            recipe: 3,
        },
        inputs: vec![InputRecord {
            name: "images".to_owned(),
            dtype: "uint8".to_owned(),
            shape: vec![-1, 3, -1, -1],
        }],
        outputs: vec![OutputRecord {
            name: name.clone(),
            dtype: "float32".to_owned(),
            shape: vec![-1, -1, c as i64],
            role: role.to_owned(),
            levels: vec![1],
        }],
        profiles: vec![ProfileRecord {
            shapes: range,
            min: 1,
            opt: max_batch as i64,
            max: max_batch as i64,
            device_memory_bytes: SCRATCH,
            outputs: vec![(name, vec![max_batch as i64, rows as i64, c as i64])],
        }],
        plan_sha256: sha,
        plan_bytes: 4,
        weights_bytes: 0,
        built_at: "2026-12-18T00:00:00Z".to_owned(),
        key: "0".repeat(16),
    }
}

fn serving(detector: bool, warm: &[(usize, usize)]) -> Serving {
    Serving {
        kind: if detector {
            Rows::Map
        } else {
            Rows::Probabilities
        },
        profiles: vec![ocr::range(detector)],
        warm: warm.to_vec(),
    }
}

fn det_plan(warm: &[(usize, usize)]) -> Arc<RangePlan> {
    Arc::new(RangePlan::of(&record(true, 1), &serving(true, warm), 1).expect("a plan"))
}

fn rec_plan() -> Arc<RangePlan> {
    Arc::new(RangePlan::of(&record(false, 16), &serving(false, &[(48, 320)]), 16).expect("a plan"))
}

#[test]
fn the_plan_is_the_records_range_at_its_ceiling_and_the_lease_comes_from_the_record_alone() {
    let det = det_plan(&[(736, 992)]);
    assert_eq!(det.range.to_string(), "32x32..1920x1920 (opt 736x992)");
    assert_eq!(
        (det.channels, det.max_rows, det.max_batch),
        (1, 1920 * 1920, 1)
    );
    assert_eq!((det.profile, det.scratch), (0, SCRATCH as u64));
    // the shared buffers hold the largest shape: its map, its planes and, pinned, its read
    let sizes = det.ceiling(false).expect("sizes");
    let map = 1920 * 1920 * 4;
    assert!(sizes.arena >= (map + SCRATCH as usize) as u64, "{sizes:?}");
    assert_eq!((sizes.input, sizes.read), (3 * 1920 * 1920, map));
    // one arena whatever the number of shapes held, and a few bytes per session
    let lease = det.lease(false).expect("a lease");
    let held = (1 + ppocr_rs::buckets::MAX_LAZY_DET) as u64;
    assert_eq!(lease, sizes.arena + sizes.input as u64 + held);
    // an FP32 recogniser reads by a pageable copy: no pinned block of its probabilities
    let rec = rec_plan();
    assert_eq!(
        (rec.channels, rec.max_rows, rec.max_batch),
        (CLASSES, 256, 16)
    );
    assert_eq!(rec.read_mode(false), ReadMode::Pageable);
    assert_eq!(rec.ceiling(false).expect("sizes").read, 0);
    // with the guard (a named fp16) the rows and the flags come through the pinned block
    assert_eq!(rec.read_mode(true), ReadMode::Pinned);
    assert_eq!(
        rec.ceiling(true).expect("sizes").read,
        256 * CLASSES * 4 * 16 + 4 * 16
    );
    assert_eq!(det.read_mode(false), ReadMode::Pinned);
}

#[test]
fn a_record_or_a_request_that_is_not_one_range_is_refused_naming_both() {
    let refused = |record: &EngineRecord, serving: &Serving, max_batch| {
        RangePlan::of(record, serving, max_batch).expect_err("refused")
    };
    // a fixed request has no range session
    let fixed = Serving {
        profiles: vec![ShapeRange::fixed((736, 992))],
        ..serving(true, &[])
    };
    let why = refused(&record(true, 1), &fixed, 1);
    assert!(why.contains("one range profile"), "{why}");
    // the recogniser's range asked of the detector's engine
    let why = refused(&record(true, 1), &serving(false, &[]), 1);
    assert!(
        why.contains("no profile of the range 48x16..48x2048"),
        "{why}"
    );
    // another largest batch
    let why = refused(&record(true, 1), &serving(true, &[]), 4);
    assert!(why.contains("batches 1 to 1, the model 1 to 4"), "{why}");
    // another role
    let mut other = record(true, 1);
    other.outputs[0].role = "embedding".to_owned();
    let why = refused(&other, &serving(true, &[]), 1);
    assert!(why.contains("\"embedding\""), "{why}");
    // an output not resolved at the ceiling
    let mut unresolved = record(true, 1);
    unresolved.profiles[0].outputs.clear();
    let why = refused(&unresolved, &serving(true, &[]), 1);
    assert!(why.contains("at the range's largest shape"), "{why}");
    // a warm shape the range does not serve
    let why = refused(&record(true, 1), &serving(true, &[(736, 1000)]), 1);
    assert!(why.contains("736x1000"), "{why}");
}

/// What a fake maker's sessions saw: the shapes made, in order, and the runs `(hw, batch)`.
#[derive(Default)]
struct Seen {
    made: Vec<(usize, usize)>,
    runs: Vec<((usize, usize), usize)>,
    best: Vec<((usize, usize), usize, usize)>,
}

struct FakeMaker(Arc<Mutex<Seen>>);

struct FakeSession {
    hw: (usize, usize),
    seen: Arc<Mutex<Seen>>,
}

impl TrunkRun for FakeSession {
    fn run(
        &mut self,
        shape: usize,
        batch: usize,
        _parts: &[DeviceSource],
    ) -> Result<TrunkRead, Fault> {
        assert_eq!(shape, 0, "a range session has one shape");
        self.seen.lock().expect("lock").runs.push((self.hw, batch));
        Ok(TrunkRead {
            rows: vec![self.hw.1 as f32; batch],
            flagged: Vec::new(),
        })
    }

    fn run_best(
        &mut self,
        _shape: usize,
        batch: usize,
        _parts: &[DeviceSource],
        columns: usize,
    ) -> Result<BestRead, Fault> {
        self.seen
            .lock()
            .expect("lock")
            .best
            .push((self.hw, batch, columns));
        Ok(BestRead {
            index: vec![1; batch],
            value: vec![0.5; batch],
            flagged: Vec::new(),
        })
    }
}

impl MakeShape for FakeMaker {
    fn make(&mut self, hw: (usize, usize)) -> Result<Box<dyn TrunkRun>, Fault> {
        self.0.lock().expect("lock").made.push(hw);
        Ok(Box::new(FakeSession {
            hw,
            seen: Arc::clone(&self.0),
        }))
    }
}

fn rows_of(plan: &Arc<RangePlan>) -> (RangeRows, Arc<Mutex<Seen>>) {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let non_finite = NonFinite::of(
        &crate::models::ModelMetrics::default(),
        &ModelId::new("ocr"),
    );
    let rows = RangeRows::new(
        Box::new(FakeMaker(Arc::clone(&seen))),
        Arc::clone(plan),
        non_finite,
    )
    .expect("the warm shapes are made");
    (rows, seen)
}

fn text(fault: &Fault) -> String {
    fault.to_string()
}

#[test]
fn a_shape_inside_the_range_is_made_on_first_use_and_reused() {
    let (mut rows, seen) = rows_of(&det_plan(&[(736, 992)]));
    assert_eq!(
        seen.lock().expect("lock").made,
        [(736, 992)],
        "warm at load"
    );
    // a region cut's shape, far from the warm set: made once, then reused
    for _ in 0..3 {
        assert_eq!(rows.rows(&[3, 64, 128], 1, &[]).expect("rows"), [128.0]);
    }
    assert_eq!(rows.rows(&[3, 736, 992], 1, &[]).expect("rows"), [992.0]);
    let seen = seen.lock().expect("lock");
    assert_eq!(seen.made, [(736, 992), (64, 128)]);
    assert_eq!(seen.runs.len(), 4);
}

#[test]
fn a_shape_outside_the_range_or_off_the_step_or_a_batch_too_large_is_refused_by_name() {
    let (mut det, seen) = rows_of(&det_plan(&[]));
    let refused = |rows: &mut RangeRows, trailing: &[i64], batch| {
        text(&rows.rows(trailing, batch, &[]).expect_err("refused"))
    };
    let why = refused(&mut det, &[3, 1952, 64], 1);
    assert!(
        why.contains("1952x64") && why.contains("32x32..1920x1920 (opt 736x992)"),
        "{why}"
    );
    let why = refused(&mut det, &[3, 100, 200], 1);
    assert!(
        why.contains("100x200")
            && why.contains("multiple of 32")
            && why.contains("32x32..1920x1920"),
        "{why}"
    );
    let why = refused(&mut det, &[3, 64, 64], 2);
    assert!(
        why.contains("a batch of 2") && why.contains("batches 1 to 1"),
        "{why}"
    );
    let why = refused(&mut det, &[1, 64, 64], 1);
    assert!(why.contains("[1, 64, 64]"), "{why}");
    // the recogniser: any width of its range, no step; another height or a width past it refused
    let (mut rec, rec_seen) = rows_of(&rec_plan());
    assert!(rec.rows(&[3, 48, 437], 16, &[]).is_ok());
    let why = refused(&mut rec, &[3, 48, 2049], 1);
    assert!(
        why.contains("48x2049") && why.contains("48x16..48x2048"),
        "{why}"
    );
    let why = refused(&mut rec, &[3, 64, 320], 1);
    assert!(why.contains("64x320"), "{why}");
    let why = refused(&mut rec, &[3, 48, 320], 17);
    assert!(why.contains("a batch of 17"), "{why}");
    // nothing was made for a refused call
    assert!(seen.lock().expect("lock").made.is_empty());
    assert_eq!(rec_seen.lock().expect("lock").made, [(48, 320), (48, 437)]);
}

#[test]
fn the_65th_detector_shape_drops_the_least_recently_used_lazy_one_and_never_a_warm_one() {
    let warm = (736, 992);
    let (mut rows, seen) = rows_of(&det_plan(&[warm]));
    // 64 distinct shapes of the range, none the warm one
    let lazy = |i: usize| (32 * (i % 60 + 1), 64 * (i / 60 + 1));
    let dims = |(h, w): (usize, usize)| [3, h as i64, w as i64];
    let cap = ppocr_rs::buckets::MAX_LAZY_DET;
    for i in 0..cap {
        rows.rows(&dims(lazy(i)), 1, &[]).expect("rows");
    }
    assert_eq!(rows.held().len(), 1 + cap);
    // the first lazy shape is used again, so the second is now the least recently used
    rows.rows(&dims(lazy(0)), 1, &[]).expect("rows");
    rows.rows(&[3, 64, 1920], 1, &[])
        .expect("the 65th lazy shape");
    let held = rows.held();
    assert_eq!(held.len(), 1 + cap, "the cap holds");
    let has = |(h, w): (usize, usize)| held.contains(&Shape::Det { h, w });
    assert!(has(warm), "a warm shape is never dropped");
    assert!(has(lazy(0)) && has((64, 1920)));
    assert!(!has(lazy(1)), "the least recently used lazy shape went");
    // the dropped shape is made again when asked for; the warm one never is
    let made = seen.lock().expect("lock").made.len();
    rows.rows(&dims(lazy(1)), 1, &[]).expect("rows");
    rows.rows(&[3, 736, 992], 1, &[]).expect("rows");
    let seen = seen.lock().expect("lock");
    assert_eq!(seen.made.len(), made + 1);
    assert_eq!(seen.made.iter().filter(|hw| **hw == warm).count(), 1);
}

#[test]
fn the_recognisers_best_read_runs_on_the_session_of_its_width_with_the_records_classes() {
    let (mut rows, seen) = rows_of(&rec_plan());
    let best = rows
        .best_rows(&[3, 48, 1024], 16, &[])
        .expect("a best read")
        .expect("this run has one");
    assert_eq!(best.0.len(), 16);
    let seen = seen.lock().expect("lock");
    assert_eq!(seen.best, [((48, 1024), 16, CLASSES)]);
    assert!(seen.runs.is_empty(), "the probabilities are never read");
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

/// The fake engine of `record`, its output's rows resolved by `rule`.
fn fake_engine(record: &EngineRecord, rule: FakeRows) -> (FakeTrt, Engine) {
    let fake = FakeTrt::new();
    let tensor = |name: &str, mode, dtype, shape: &[i64]| FakeTensor {
        name: name.to_owned(),
        mode,
        dtype,
        shape: shape.to_vec(),
        format: TensorFormat::Linear,
    };
    let output = &record.outputs[0];
    let profile = &record.profiles[0];
    let dims = |b: i64, (h, w): (usize, usize)| vec![b, 3, h as i64, w as i64];
    fake.add_plan(
        b"plan",
        FakePlan {
            tensors: vec![
                tensor("images", IoMode::Input, DataType::Uint8, &[-1, 3, -1, -1]),
                tensor(&output.name, IoMode::Output, DataType::Float, &output.shape),
            ],
            profiles: vec![FakeProfile {
                inputs: vec![ProfileShape {
                    name: "images".to_owned(),
                    min: dims(profile.min, profile.shapes.min),
                    opt: dims(profile.opt, profile.shapes.opt),
                    max: dims(profile.max, profile.shapes.max),
                }],
                device_memory: SCRATCH as u64,
            }],
            weights: vec![1 << 20],
            weight_alignment: 512,
        },
    );
    fake.resolve_rows(&output.name, rule);
    let governor = Arc::new(
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: 1 << 34,
                headroom_bytes: 0,
                reserved_external_bytes: 0,
            },
            Arc::new(FakeProbe::new(1 << 34, 1 << 34)),
        )
        .expect("a governor"),
    );
    let memory = Arc::new(Memory(Mutex::new(1 << 30)));
    let allocator = Allocator::new(governor, ModelId::new("ocr"), memory);
    let runtime = Runtime::new(&fake, allocator).expect("a runtime");
    let engine = Engine::deserialize(&runtime, b"plan").expect("deserializes");
    (fake, engine)
}

const STREAM: u64 = 0x77;

#[test]
fn the_range_engine_is_its_record_and_the_probe_reads_the_rows_of_any_shape_in_the_range() {
    let record = record(true, 1);
    let (_, engine) = fake_engine(&record, FakeRows::Area);
    crate::models::trt::trunk::check_engine(&engine, &record).expect("the engine is its record");
    let plan = det_plan(&[]);
    let mut probe = RangeProbe::new(&engine, &plan, STREAM).expect("a probe");
    assert_eq!(probe.rows(&plan, (64, 128)).expect("rows"), 64 * 128);
    assert_eq!(probe.rows(&plan, (1920, 1920)).expect("rows"), 1920 * 1920);
    // TensorRT refuses a shape outside the profile
    let why = probe
        .rows(&plan, (1952, 64))
        .expect_err("outside the profile");
    assert!(why.contains("outside the profile"), "{why}");
    // an engine whose rows are not the record's is refused naming what it resolved to
    let (_, wrong) = fake_engine(&record, FakeRows::WidthOver(1));
    let mut probe = RangeProbe::new(&wrong, &plan, STREAM).expect("a probe");
    assert_eq!(
        probe.rows(&plan, (64, 128)).expect("within the ceiling"),
        128
    );
    let mut narrow = (*plan).clone();
    narrow.channels = 2;
    let why = probe.rows(&narrow, (64, 128)).expect_err("another width");
    assert!(
        why.contains("[1, 128, 1]") && why.contains("[1, rows, 2]"),
        "{why}"
    );
}

#[test]
fn a_shape_binds_one_context_per_batch_on_the_range_profile_at_the_shape_asked() {
    let record = record(false, 16);
    let (fake, engine) = fake_engine(&record, FakeRows::WidthOver(8));
    let plan = rec_plan();
    let hw = (48, 440);
    let mut probe = RangeProbe::new(&engine, &plan, STREAM).expect("a probe");
    let rows = probe.rows(&plan, hw).expect("rows");
    assert_eq!(rows, 55);
    let mut trunk = RangeTrunk::at(engine, &plan, hw, rows);
    assert_eq!(trunk.rows(), 55);
    let tail = tail_of(plan.kind, (rows, plan.channels)).expect("a tail");
    let spec = ShapeSpec {
        tail: &tail,
        input_bytes: CHANNELS * hw.0 * hw.1,
    };
    let layout = TrunkLayout::plan(&[spec], &trunk, plan.max_batch).expect("a layout");
    // the shape fits the buffers sized at the ceiling
    let ceiling = plan.ceiling(false).expect("sizes");
    ceiling
        .check_holds(SharedSizes::of(&layout, 0))
        .expect("the ceiling holds every shape");
    bind_contexts(&layout, &mut trunk, (0x4000_0000, 0x8000_0000), STREAM).expect("binds");
    assert_eq!(
        trunk.contexts.len(),
        16,
        "one context per batch of the shape"
    );
    for batch in [1, 7, 16] {
        let key = ContextKey { shape: 0, batch };
        trunk.enqueue(key, STREAM).expect("enqueues");
        let Some(FakeEvent::Enqueued {
            profile,
            shapes,
            scratch,
            ..
        }) = fake
            .events()
            .into_iter()
            .rev()
            .find(|e| matches!(e, FakeEvent::Enqueued { .. }))
        else {
            panic!("no enqueue");
        };
        assert_eq!(profile, 0);
        assert_eq!(
            shapes,
            [("images".to_owned(), vec![batch as i64, 3, 48, 440])]
        );
        assert_eq!(scratch.map(|(_, bytes)| bytes), Some(SCRATCH));
    }
    let why = trunk
        .enqueue(ContextKey { shape: 1, batch: 1 }, STREAM)
        .expect_err("one shape");
    assert!(why.to_string().contains("no context was bound"), "{why}");
}

#[test]
fn a_context_whose_rows_differ_from_the_probes_and_a_planned_trunk_are_refused_at_binding() {
    let record = record(false, 16);
    let (_, engine) = fake_engine(&record, FakeRows::WidthOver(8));
    let plan = rec_plan();
    let hw = (48, 440);
    // the trunk is told 54 rows; the engine resolves 55 at every batch
    let mut trunk = RangeTrunk::at(engine, &plan, hw, 54);
    let at = Bindings {
        input: 0x8000_0000,
        outputs: vec![0x4000_0000],
        scratch: 0x5000_0000,
    };
    let key = ContextKey { shape: 0, batch: 2 };
    let why = trunk.bind(key, &at, STREAM).expect_err("other rows");
    assert!(why.to_string().contains("55 rows at a batch of 2"), "{why}");
    let mut planned = RangeTrunk::planned(&plan, plan.max_rows);
    let why = planned.bind(key, &at, STREAM).expect_err("no engine");
    assert!(why.to_string().contains("no engine"), "{why}");
}
