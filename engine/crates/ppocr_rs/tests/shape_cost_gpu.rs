//! What a new input shape costs a real OCR session on a card: host lowering, memory plan, the
//! first call (bind and run) against the steady call, and the card memory the sessions take. Not a
//! pass/fail test: it prints the numbers. Needs `OP_REAL_DET_DIR` and `OP_REAL_REC_DIR` (converted
//! PP-OCRv6 `model.json` + `model.safetensors` folders) and `CUDAKIT_REQUIRE_GPU=1`; it is `#[ignore]`d and fails
//! ("not run: missing input ...") without them. `OP_DET_LOAD` (`736x992;992x736`) and `OP_REC_LOAD` (`320,640`) name shapes lowered
//! at load, `OP_REC_BATCH` the recogniser's batch (16). `OP_PRECISION` (`fp32`, `fp16`; default
//! `fp32`) picks the session's path, as the engine's `rows` precision does; `OP_DET_SHAPES`
//! (`736x992;416x640`) the detector shapes timed and `OP_DET_BATCH` the detector's batch (1).
//!
//! `CUDA_VISIBLE_DEVICES` numbers cards fastest first unless `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set:
//!
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDAKIT_REQUIRE_GPU=1 OP_REAL_DET_DIR=.. \
//!  OP_REAL_REC_DIR=.. cargo test -p ppocr_rs --features kernels --release --test shape_cost_gpu -- --ignored --nocapture`

mod common;

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use cudakit::cudarc::driver::DevicePtr;
use gpu_nn::kernels::{NnRuntime, Options, open_runtime};
use gpu_nn::net::cuda::DeviceSource;
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::TuneTable;
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    VramProbe, WeightStore,
};
use ppocr_rs::buckets::Shape;
use ppocr_rs::exec::DeviceSession;
use ppocr_rs::graph::{lower_det, lower_rec};
use ppocr_rs::manifest::Manifest;
use ppocr_rs::tensors::{det_tensors, rec_tensors};
use ppocr_rs::weights;
use ppocr_rs::{DetSpec, RecSpec};

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

struct Card {
    runtime: Arc<NnRuntime>,
    dev: Arc<CudaDevice>,
    store: Arc<WeightStore<CudaDevice>>,
    free_at_start: u64,
}

impl Card {
    /// The kernel runtime and a weight store on card 0, with half of its memory as the budget.
    fn open() -> Self {
        let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
        let runtime = Arc::new(open_runtime(0, Options::default()).expect("the kernel runtime"));
        let dev = Arc::new(
            CudaDevice::open_on(&selected, runtime.gpu().context().clone()).expect("the device"),
        );
        let (free_at_start, total) = VramProbe::mem_info(dev.as_ref()).expect("memory");
        let gov = Arc::new(
            EvictingGovernor::new(
                VramBudget {
                    budget_bytes: total / 2,
                    headroom_bytes: 0,
                    reserved_external_bytes: 0,
                },
                dev.clone(),
            )
            .expect("a governor"),
        );
        let staging = Arc::new(PinnedPool::new(dev.clone(), 1 << 20, 2).expect("staging"));
        let store = Arc::new(WeightStore::new(
            dev.clone(),
            gov,
            staging,
            Arc::new(NoSink),
            Duration::from_secs(120),
        ));
        Self {
            runtime,
            dev,
            store,
            free_at_start,
        }
    }

    fn used(&self, label: &str) {
        let (free, _) = VramProbe::mem_info(self.dev.as_ref()).expect("memory");
        eprintln!(
            "{label}: {} MiB used since start",
            (self.free_at_start - free) >> 20
        );
    }
}

fn precision() -> Precision {
    match gpu_parity::inputs::optional("OP_PRECISION").as_deref() {
        None | Some("fp32") => Precision::Fp32,
        Some("fp16") => Precision::Fp16,
        Some(other) => panic!("OP_PRECISION {other:?}: fp32 or fp16"),
    }
}

/// `HxW;HxW` as `(h, w)` pairs.
fn hw_list(text: &str) -> Vec<(usize, usize)> {
    text.split(';')
        .filter(|x| !x.is_empty())
        .map(|x| {
            let (h, w) = x.split_once('x').expect("hxw");
            (h.parse().expect("h"), w.parse().expect("w"))
        })
        .collect()
}

#[test]
#[ignore = "needs a card, OP_REAL_DET_DIR and OP_REAL_REC_DIR"]
fn what_a_new_shape_costs() {
    let (det_dir, rec_dir) = (
        gpu_parity::inputs::required("OP_REAL_DET_DIR", "a converted PP-OCR detector folder"),
        gpu_parity::inputs::required("OP_REAL_REC_DIR", "a converted PP-OCR recogniser folder"),
    );
    gpu_parity::inputs::require_gpu_switch();
    let card = Card::open();
    detector(&card, Path::new(&det_dir));
    recogniser(&card, Path::new(&rec_dir));
}

fn detector(card: &Card, dir: &Path) {
    let dm = Manifest::read(dir).expect("det model.json");
    let dspec = DetSpec::from_manifest(&dm).expect("det spec");
    let dckpt = weights::read(dir, &dm, &det_tensors(&dspec)).expect("det weights");
    let t = Instant::now();
    let det_shapes = gpu_parity::inputs::optional("OP_DET_LOAD").map_or_default(|s| hw_list(&s));
    let det_batch: usize =
        gpu_parity::inputs::optional("OP_DET_BATCH").map_or(1, |v| v.parse().expect("batch"));
    let mut det = DeviceSession::det_with_precision(
        &card.runtime,
        (&card.store, &ModelId::new("det")),
        (&dspec, &dckpt, &det_shapes),
        det_batch,
        (precision(), &TuneTable::new()),
    )
    .expect("det session");
    eprintln!(
        "det load ({} shapes): {:.0} ms",
        det_shapes.len(),
        ms(t.elapsed())
    );
    card.used("after det load");
    let timed = gpu_parity::inputs::optional("OP_DET_SHAPES").map_or_else(
        || vec![(736, 992), (736, 1088), (992, 736), (736, 1312)],
        |s| hw_list(&s),
    );
    for (h, w) in timed {
        let t = Instant::now();
        let low = lower_det(&dspec, (h, w)).expect("lower");
        let lower_ms = ms(t.elapsed());
        let t = Instant::now();
        let _ = ppocr_rs::plan::arena(&low.program, 1).expect("plan");
        let plan_ms = ms(t.elapsed());
        let input = vec![77u8; det_batch * 3 * h * w];
        let shape = Shape::det(h, w).expect("shape");
        let t = Instant::now();
        det.run(shape, det_batch, &input).expect("first");
        let first = ms(t.elapsed());
        let t = Instant::now();
        for _ in 0..5 {
            det.run(shape, det_batch, &input).expect("steady");
        }
        let steady = ms(t.elapsed()) / 5.0;
        eprintln!(
            "det {h}x{w} b{det_batch}: lower {lower_ms:.0} ms, plan {plan_ms:.0} ms, first call \
             {first:.0} ms, steady {steady:.1} ms (host, input copied in, map read back)"
        );
    }
    card.used("after det shapes");
}

/// The served read's steady time: `input` already on the card, each step's best class taken there
/// (`best_classes_from_device`), only indices and scores copied back.
fn served_ms(
    card: &Card,
    rec: &mut DeviceSession,
    (shape, batch): (Shape, usize),
    input: &[u8],
) -> f64 {
    let stream = card.runtime.gpu().context().default_stream();
    let on_card = stream.clone_htod(input).expect("the input on the card");
    stream.synchronize().expect("the copy");
    let (addr, _guard) = on_card.device_ptr(&stream);
    let part = DeviceSource {
        addr,
        bytes: input.len(),
        ready: None,
        consumed: None,
    };
    rec.best_classes_from_device(shape, batch, std::slice::from_ref(&part))
        .expect("served");
    let t = Instant::now();
    for _ in 0..3 {
        rec.best_classes_from_device(shape, batch, std::slice::from_ref(&part))
            .expect("served");
    }
    ms(t.elapsed()) / 3.0
}

fn recogniser(card: &Card, dir: &Path) {
    let rm = Manifest::read(dir).expect("rec model.json");
    let rspec = RecSpec::from_manifest(&rm).expect("rec spec");
    let rckpt = weights::read(dir, &rm, &rec_tensors(&rspec)).expect("rec weights");
    let rec_batch: usize =
        gpu_parity::inputs::optional("OP_REC_BATCH").map_or(16, |v| v.parse().expect("batch"));
    let rec_load: Vec<usize> = gpu_parity::inputs::optional("OP_REC_LOAD").map_or_default(|s| {
        s.split(',')
            .filter(|x| !x.is_empty())
            .map(|x| x.parse().expect("w"))
            .collect()
    });
    let t = Instant::now();
    let mut rec = DeviceSession::rec_with_precision(
        &card.runtime,
        (&card.store, &ModelId::new("rec")),
        (&rspec, &rckpt, &rec_load),
        rec_batch,
        (precision(), &TuneTable::new()),
    )
    .expect("rec session");
    eprintln!(
        "rec load ({} widths, batch {rec_batch}): {:.0} ms",
        rec_load.len(),
        ms(t.elapsed())
    );
    card.used("after rec load");
    for w in [320usize, 356, 701, 1488, 2048] {
        let t = Instant::now();
        let low = lower_rec(&rspec, w).expect("lower");
        let lower_ms = ms(t.elapsed());
        let t = Instant::now();
        for b in 1..=rec_batch {
            let _ = ppocr_rs::plan::arena(&low.program, b).expect("plan");
        }
        let plan_ms = ms(t.elapsed());
        let shape = Shape::rec(w).expect("shape");
        let input = vec![128u8; rec_batch * 3 * 48 * w];
        let t = Instant::now();
        rec.run(shape, rec_batch, &input).expect("first");
        let first = ms(t.elapsed());
        let t = Instant::now();
        for _ in 0..3 {
            rec.run(shape, rec_batch, &input).expect("steady");
        }
        let steady = ms(t.elapsed()) / 3.0;
        let served = served_ms(card, &mut rec, (shape, rec_batch), &input);
        let t = Instant::now();
        rec.run(shape, 1, &input[..3 * 48 * w]).expect("b1");
        let b1 = ms(t.elapsed());
        eprintln!(
            "rec w{w}: lower {lower_ms:.0} ms, plan x{rec_batch} {plan_ms:.0} ms, first call \
             (b{rec_batch}) {first:.0} ms, steady b{rec_batch} {steady:.1} ms (full read), \
             served b{rec_batch} {served:.1} ms (on-card best classes), b1 {b1:.1} ms"
        );
    }
    card.used("after rec widths");
    thrash(&mut rec);
}

/// 48 widths, more than the session keeps lowered, called in turn twice at batch 1 (every call a
/// new lowering, the cache evicting), against the same calls at one held width.
fn thrash(rec: &mut DeviceSession) {
    let widths: Vec<usize> = (0..48).map(|i| 400 + 8 * i).collect();
    let t = Instant::now();
    for _ in 0..2 {
        for &w in &widths {
            let input = vec![128u8; 3 * 48 * w];
            rec.run(Shape::rec(w).expect("shape"), 1, &input)
                .expect("a call");
        }
    }
    let new_each = ms(t.elapsed()) / 96.0;
    let held = Shape::rec(widths[24]).expect("shape");
    let input = vec![128u8; 3 * 48 * widths[24]];
    let t = Instant::now();
    for _ in 0..96 {
        rec.run(held, 1, &input).expect("a call");
    }
    let held_each = ms(t.elapsed()) / 96.0;
    eprintln!(
        "rec thrash: 96 calls over 48 widths {new_each:.1} ms each (a new lowering every call), \
         96 calls at one width {held_each:.1} ms each"
    );
}
