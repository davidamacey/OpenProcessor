//! The FP16 form of the real PP-OCRv6 networks against their FP32 form on a card: the same inputs
//! (a check set of photos and text lines, `.claude/tmp`'s `make_set.py` of the lane) through an FP32
//! and an FP16 [`DeviceSession`], the detector's maps and the recogniser's best class and
//! probability per step written for `judge.py` to compare (boxes by IoU, text line by line).
//! Not a pass/fail test of its own: it needs `OP_FP16_SET` (the set's folder), `OP_FP16_OUT`,
//! `OP_REAL_DET_DIR`, `OP_REAL_REC_DIR` (converted `model.json` + `model.safetensors` folders)
//! and `CUDAKIT_REQUIRE_GPU=1`; it returns at once without them. Release mode, GPU 1 only:
//!
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDAKIT_REQUIRE_GPU=1 OP_FP16_SET=.. \
//!  OP_FP16_OUT=.. OP_REAL_DET_DIR=.. OP_REAL_REC_DIR=.. cargo test -p ppocr_rs --features kernels \
//!  --release --test fp16_real_gpu -- --nocapture`

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use gpu_nn::kernels::{NnRuntime, Options};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::TuneTable;
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};
use ppocr_rs::buckets::Shape;
use ppocr_rs::decode::{best_classes, unshuffle_map};
use ppocr_rs::exec::DeviceSession;
use ppocr_rs::manifest::Manifest;
use ppocr_rs::tensors::{det_tensors, rec_tensors};
use ppocr_rs::weights;
use ppocr_rs::{DetSpec, RecSpec};
use serde::Deserialize;

const DET_BATCH: usize = 4;
const REC_BATCH: usize = 8;

#[derive(Deserialize)]
struct Set {
    det: Vec<DetFile>,
    rec: Vec<RecFile>,
}

#[derive(Deserialize)]
struct DetFile {
    file: String,
    h: usize,
    w: usize,
    n: usize,
}

#[derive(Deserialize)]
struct RecFile {
    file: String,
    w: usize,
    n: usize,
}

fn card() -> (Arc<NnRuntime>, Arc<WeightStore<CudaDevice>>) {
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let runtime = Arc::new(NnRuntime::open(0, Options::default()).expect("the kernel runtime"));
    let dev = Arc::new(
        CudaDevice::open_on(&selected, runtime.gpu().context().clone()).expect("the device"),
    );
    let (_, total) = gpu_runtime::VramProbe::mem_info(dev.as_ref()).expect("memory");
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
        dev,
        gov,
        staging,
        Arc::new(NoSink),
        Duration::from_secs(120),
    ));
    (runtime, store)
}

fn write_f32(path: &Path, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes).expect("an output file");
}

fn write_best(path: &Path, (classes, probs): (&[u32], &[f32])) {
    let mut bytes: Vec<u8> = classes.iter().flat_map(|v| v.to_le_bytes()).collect();
    bytes.extend(probs.iter().flat_map(|v| v.to_le_bytes()));
    std::fs::write(path, bytes).expect("an output file");
}

fn var(key: &str) -> Option<PathBuf> {
    std::env::var(key).ok().map(PathBuf::from)
}

#[test]
fn the_fp16_networks_answer_the_check_set_beside_the_fp32_ones() {
    let (Some(set), Some(out), Some(det_dir), Some(rec_dir)) = (
        var("OP_FP16_SET"),
        var("OP_FP16_OUT"),
        var("OP_REAL_DET_DIR"),
        var("OP_REAL_REC_DIR"),
    ) else {
        eprintln!("skipping: set OP_FP16_SET, OP_FP16_OUT, OP_REAL_DET_DIR, OP_REAL_REC_DIR");
        return;
    };
    if std::env::var("CUDAKIT_REQUIRE_GPU").is_ok_and(|v| v == "1") {
        std::fs::create_dir_all(&out).expect("the output folder");
    } else {
        eprintln!("skipping: set CUDAKIT_REQUIRE_GPU=1 to run GPU tests");
        return;
    }
    let listing: Set =
        serde_json::from_slice(&std::fs::read(set.join("manifest.json")).expect("manifest.json"))
            .expect("a set manifest");
    let (runtime, store) = card();
    let owner = ModelId::new("fp16_real");
    let tiles = TuneTable::new();

    // The detector.
    let manifest = Manifest::read(&det_dir).expect("model.json");
    let spec = DetSpec::from_manifest(&manifest).expect("the detector's spec");
    let ckpt = weights::read(&det_dir, &manifest, &det_tensors(&spec)).expect("the weights");
    let shapes: Vec<(usize, usize)> = listing.det.iter().map(|d| (d.h, d.w)).collect();
    let mut f32_det = DeviceSession::det(
        &runtime,
        (&store, &owner),
        (&spec, &ckpt, &shapes),
        DET_BATCH,
    )
    .expect("an FP32 detector");
    let mut f16_det = DeviceSession::det_with_precision(
        &runtime,
        (&store, &owner),
        (&spec, &ckpt, &shapes),
        DET_BATCH,
        (Precision::Fp16, &tiles),
    )
    .expect("an FP16 detector");
    let (mut images, mut reran, mut falls) = (0usize, 0usize, 0usize);
    for d in &listing.det {
        let shape = Shape::det(d.h, d.w).expect("a bucket");
        let bytes = std::fs::read(set.join(&d.file)).expect("a det file");
        let per = 3 * d.h * d.w;
        assert_eq!(bytes.len(), d.n * per);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for chunk in bytes.chunks(DET_BATCH * per) {
            let n = chunk.len() / per;
            let want = f32_det.run(shape, n, chunk).expect("an FP32 batch");
            let got = f16_det
                .run_at(shape, Precision::Fp16, n, chunk)
                .expect("an FP16 batch");
            images += n;
            reran += got.reran;
            falls += usize::from(got.fell_back);
            let cells = d.h / 4 * (d.w / 4) * 16;
            for (w, g) in want.chunks(cells).zip(got.rows.chunks(cells)) {
                a.extend(unshuffle_map(w, (d.h, d.w)));
                b.extend(unshuffle_map(g, (d.h, d.w)));
            }
        }
        let stem = format!("det_{}x{}", d.h, d.w);
        write_f32(&out.join(format!("{stem}.fp32.f32")), &a);
        write_f32(&out.join(format!("{stem}.fp16.f32")), &b);
    }
    eprintln!("detector: {images} images, {falls} batches fell back, {reran} images rerun in FP32");
    drop((f32_det, f16_det));

    // The recogniser.
    let manifest = Manifest::read(&rec_dir).expect("model.json");
    let spec = RecSpec::from_manifest(&manifest).expect("the recogniser's spec");
    let ckpt = weights::read(&rec_dir, &manifest, &rec_tensors(&spec)).expect("the weights");
    let widths: Vec<usize> = listing.rec.iter().map(|r| r.w).collect();
    let mut f32_rec = DeviceSession::rec(
        &runtime,
        (&store, &owner),
        (&spec, &ckpt, &widths),
        REC_BATCH,
    )
    .expect("an FP32 recogniser");
    let mut f16_rec = DeviceSession::rec_with_precision(
        &runtime,
        (&store, &owner),
        (&spec, &ckpt, &widths),
        REC_BATCH,
        (Precision::Fp16, &tiles),
    )
    .expect("an FP16 recogniser");
    let (mut lines, mut reran, mut falls) = (0usize, 0usize, 0usize);
    let columns = (spec.classes, spec.padded_classes());
    for r in &listing.rec {
        let shape = Shape::rec(r.w).expect("a bucket");
        let bytes = std::fs::read(set.join(&r.file)).expect("a rec file");
        let per = 3 * 48 * r.w;
        assert_eq!(bytes.len(), r.n * per);
        let (mut a, mut b) = ((Vec::new(), Vec::new()), (Vec::new(), Vec::new()));
        for chunk in bytes.chunks(REC_BATCH * per) {
            let n = chunk.len() / per;
            let want = f32_rec.run(shape, n, chunk).expect("an FP32 batch");
            let got = f16_rec
                .run_at(shape, Precision::Fp16, n, chunk)
                .expect("an FP16 batch");
            lines += n;
            reran += got.reran;
            falls += usize::from(got.fell_back);
            let (c, p) = best_classes(&want, columns);
            a.0.extend(c);
            a.1.extend(p);
            let (c, p) = best_classes(&got.rows, columns);
            b.0.extend(c);
            b.1.extend(p);
        }
        write_best(&out.join(format!("rec_{}.fp32.best", r.w)), (&a.0, &a.1));
        write_best(&out.join(format!("rec_{}.fp16.best", r.w)), (&b.0, &b.1));
    }
    eprintln!("recogniser: {lines} lines, {falls} batches fell back, {reran} lines rerun in FP32");
}
