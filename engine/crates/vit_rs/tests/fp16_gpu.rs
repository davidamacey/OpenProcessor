//! The FP16 sessions of the PE image encoder, the MobileCLIP image tower and the plate reader on a
//! real card against the FP32 session of the same weights.
//!
//! Needs `CUDAKIT_REQUIRE_GPU=1` and a build with the kernel areas (`--features kernels`); without
//! the switch every test returns at once, except the real-weights ones and the timing table: they are
//! `#[ignore]`d and a missing input fails them ("not run: missing input ..."). Bars: every image's embedding at FP16 has cosine at least
//! [`COSINE_BAR`] with its FP32 embedding; the plate reader reads the same slots at both precisions on at least 99% of its crops; an
//! image alone and the same image in a batch have the same bits at FP16; no image of the photo sets
//! overflows (a run that is not finite fails with `fp16_non_finite`, and the test with it).
//!
//! Real weights are named by environment: `OP_FP16_PE_DIR`, `OP_FP16_MCI_DIR`, `OP_FP16_CCT_DIR` (a
//! converted folder each) with `OP_FP16_INPUTS` (a folder of `photos<side>.u8` files, 16 planar
//! `uint8` photos each, and `crops.u8`, plate crops of 64x128) for the real-weights tests; the
//! tiny committed fixtures need nothing. `OP_FP16_TIMING=1` also prints the timing table
//! (`timing_table`).

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::fixture;
use gpu_nn::kernels::linear::Math;
use gpu_nn::kernels::{NnRuntime, Options};
use gpu_nn::net::fp16::Precision;
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};
use vit_rs::arch::PeSpec;
use vit_rs::cct::CctSpec;
use vit_rs::clip::DeviceSession as ClipSession;
use vit_rs::exec::{DeviceSession, ModelFiles};
use vit_rs::manifest::Manifest;
use vit_rs::mobileclip::MciSpec;

/// The bar of every image: the FP16 embedding's cosine with the FP32 one.
const COSINE_BAR: f64 = 0.999;

struct Card {
    runtime: Arc<NnRuntime>,
    store: WeightStore<CudaDevice>,
}

fn card() -> Card {
    gpu_parity::inputs::require_gpu_switch();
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
    let store = WeightStore::new(
        dev,
        gov,
        staging,
        Arc::new(NoSink),
        Duration::from_secs(120),
    );
    Card { runtime, store }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (norm(a) * norm(b))
}

/// The cosine of each of `n` rows of `a` with its row of `b`.
fn cosines(a: &[f32], b: &[f32], n: usize) -> Vec<f64> {
    let d = a.len() / n;
    (0..n)
        .map(|i| cosine(&a[i * d..(i + 1) * d], &b[i * d..(i + 1) * d]))
        .collect()
}

fn photos(side: usize) -> (Vec<u8>, usize) {
    let dir = gpu_parity::inputs::required(
        "OP_FP16_INPUTS",
        "the folder of photos<side>.u8 and crops.u8 inputs",
    );
    let bytes = std::fs::read(format!("{dir}/photos{side}.u8"))
        .unwrap_or_else(|_| panic!("not run: missing input {dir}/photos{side}.u8"));
    let n = bytes.len() / (3 * side * side);
    (bytes, n)
}

fn report(what: &str, cos: &[f64]) {
    let min = cos.iter().copied().fold(f64::INFINITY, f64::min);
    let mean = cos.iter().sum::<f64>() / cos.len() as f64;
    eprintln!(
        "{what}: {} images, cosine min {min:.6} mean {mean:.6}",
        cos.len()
    );
    for (i, c) in cos.iter().enumerate() {
        eprintln!("  {what} image {i}: {c:.6}");
    }
    assert!(
        min >= COSINE_BAR,
        "{what}: min cosine {min} below {COSINE_BAR}"
    );
}

fn pe_sessions(
    card: &Card,
    dir: &std::path::Path,
    batch: usize,
) -> (DeviceSession, DeviceSession, PeSpec) {
    let manifest = Manifest::read(dir).expect("model.json");
    let spec = PeSpec::from_manifest(&manifest).expect("the architecture");
    let model = ModelFiles {
        folder: dir,
        manifest: &manifest,
        spec: &spec,
    };
    let full = DeviceSession::with_precision(
        &card.runtime,
        (&card.store, &ModelId::new("pe32")),
        model,
        batch,
        (Precision::Fp32, Math::Fp32),
    )
    .expect("the FP32 session");
    let half = DeviceSession::with_precision(
        &card.runtime,
        (&card.store, &ModelId::new("pe16")),
        model,
        batch,
        (Precision::Fp16, Math::Fp32),
    )
    .expect("the FP16 session");
    (full, half, spec)
}

/// Every image of `bytes` at every bucket: FP16 against FP32, and an image alone against its batch.
fn pe_agree(card: &Card, dir: &std::path::Path, input: impl Fn(usize) -> (Vec<u8>, usize)) {
    let (mut full, mut half, spec) = pe_sessions(card, dir, 8);
    // The photo files are square; a rectangular bucket has its own inputs (`rect_buckets.rs`).
    for &hw in spec.buckets.iter().filter(|(h, w)| h == w) {
        let side = hw.0;
        let (bytes, n) = input(side);
        let pixels = 3 * side * side;
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for chunk in bytes.chunks(8 * pixels) {
            let k = chunk.len() / pixels;
            a.extend(full.run(hw, k, chunk).expect("FP32 batch"));
            let out = half
                .run_at(hw, k, chunk)
                .expect("FP16 batch: no photo may overflow FP16");
            b.extend(out.rows);
        }
        report(&format!("pe {side}"), &cosines(&a, &b, n));
        let mut alone = Vec::new();
        for image in bytes.chunks(pixels) {
            alone.extend(half.run(hw, 1, image).expect("one image"));
        }
        assert!(
            alone == b,
            "pe {side}: an image alone differs from its batch"
        );
    }
}

#[test]
#[ignore = "needs a card, OP_FP16_PE_DIR and OP_FP16_INPUTS"]
fn the_real_pe_encoder_at_fp16_agrees_with_fp32_on_photos() {
    let (card, dir) = (
        card(),
        gpu_parity::inputs::required("OP_FP16_PE_DIR", "a converted PE folder"),
    );
    pe_agree(&card, std::path::Path::new(&dir), photos);
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_tiny_pe_model_at_fp16_agrees_with_fp32() {
    let card = card();
    let dir = fixture("tiny_pe");
    let input = |side: usize| {
        let n = 4;
        let bytes: Vec<u8> = (0..n * 3 * side * side)
            .map(|i| (((i * 2_654_435_761usize) >> 7) % 251) as u8)
            .collect();
        (bytes, n)
    };
    pe_agree(&card, &dir, input);
}

fn mci_pair(card: &Card, dir: &std::path::Path) -> (ClipSession, ClipSession) {
    let manifest = Manifest::read(dir).expect("model.json");
    let spec = MciSpec::from_manifest(&manifest).expect("the architecture");
    let model = ModelFiles {
        folder: dir,
        manifest: &manifest,
        spec: &spec,
    };
    let make = |name: &str, precision| {
        ClipSession::image_with_precision(
            &card.runtime,
            (&card.store, &ModelId::new(name)),
            model,
            (8, precision),
        )
        .expect("a session")
    };
    (
        make("mci32", Precision::Fp32),
        make("mci16", Precision::Fp16),
    )
}

fn mci_agree(card: &Card, dir: &std::path::Path, (side, bytes, n): (usize, &[u8], usize)) {
    let (mut full, mut half) = mci_pair(card, dir);
    let pixels = 3 * side * side;
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for chunk in bytes.chunks(8 * pixels) {
        let k = chunk.len() / pixels;
        a.extend(full.run_image(k, chunk).expect("FP32 batch"));
        let out = half
            .run_image_at(k, chunk)
            .expect("FP16 batch: no photo may overflow FP16");
        b.extend(out.rows);
    }
    report("mobileclip", &cosines(&a, &b, n));
    let mut alone = Vec::new();
    for image in bytes.chunks(pixels) {
        alone.extend(half.run_image(1, image).expect("one image"));
    }
    assert!(
        alone == b,
        "mobileclip: an image alone differs from its batch"
    );
}

#[test]
#[ignore = "needs a card, OP_FP16_MCI_DIR and OP_FP16_INPUTS"]
fn the_real_mobileclip_tower_at_fp16_agrees_with_fp32_on_photos() {
    let (card, dir) = (
        card(),
        gpu_parity::inputs::required(
            "OP_FP16_MCI_DIR",
            "a converted MobileCLIP image tower folder",
        ),
    );
    let (bytes, n) = photos(256);
    mci_agree(&card, std::path::Path::new(&dir), (256, &bytes, n));
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_tiny_mobileclip_tower_at_fp16_agrees_with_fp32() {
    let card = card();
    let dir = fixture("tiny_mci");
    let manifest = Manifest::read(&dir).expect("model.json");
    let side = MciSpec::from_manifest(&manifest).expect("spec").size();
    let n = 4;
    let bytes: Vec<u8> = (0..n * 3 * side * side)
        .map(|i| (((i * 2_654_435_761usize) >> 9) % 251) as u8)
        .collect();
    mci_agree(&card, &dir, (side, &bytes, n));
}

fn cct_pair(
    card: &Card,
    dir: &std::path::Path,
) -> (
    vit_rs::cct::exec::DeviceSession,
    vit_rs::cct::exec::DeviceSession,
    CctSpec,
) {
    let manifest = Manifest::read(dir).expect("model.json");
    let spec = CctSpec::from_manifest(&manifest).expect("the architecture");
    let model = vit_rs::cct::exec::ModelFiles {
        folder: dir,
        manifest: &manifest,
        spec: &spec,
    };
    let make = |name: &str, precision| {
        vit_rs::cct::exec::DeviceSession::with_precision(
            &card.runtime,
            (&card.store, &ModelId::new(name)),
            model,
            (8, precision),
        )
        .expect("a session")
    };
    (
        make("cct32", Precision::Fp32),
        make("cct16", Precision::Fp16),
        spec,
    )
}

/// The least share of crops that read the same slots at FP16 and FP32. A reader's slot is an arg-max
/// over 37 logits: a crop whose two best characters are one FP16 step apart can flip, which is the
/// noise of the precision and not a fault of a step, so the bar is a share of the crops, and a crop that flips is named.
const SLOTS_IDENTICAL: f64 = 0.99;

fn cct_agree(card: &Card, dir: &std::path::Path, bytes: &[u8]) {
    let (mut full, mut half, spec) = cct_pair(card, dir);
    let pixels = 3 * spec.input_height * spec.input_width;
    let n = bytes.len() / pixels;
    let (mut same, mut seen) = (0, 0);
    for chunk in bytes.chunks(8 * pixels) {
        let k = chunk.len() / pixels;
        let a = full.read(k, chunk).expect("FP32 reads");
        let out = half
            .run_at(k, chunk)
            .expect("FP16 batch: no crop may overflow FP16");
        for (i, row) in out.rows.chunks(out.rows.len() / k).enumerate() {
            let b = vit_rs::cct::decode::read(row, spec.classes).expect("decodes");
            if a[i].indices == b.indices {
                same += 1;
            } else {
                eprintln!(
                    "crop {}: FP32 {:?} FP16 {:?}",
                    seen + i,
                    a[i].indices,
                    b.indices
                );
            }
        }
        seen += k;
    }
    let share = f64::from(same) / n as f64;
    eprintln!("plates: {same} of {n} read the same slots at FP16 and FP32 ({share:.4})");
    assert!(share >= SLOTS_IDENTICAL, "{share} below {SLOTS_IDENTICAL}");
}

#[test]
#[ignore = "needs a card, OP_FP16_CCT_DIR and OP_FP16_INPUTS"]
fn the_real_plate_reader_at_fp16_reads_the_same_text_as_fp32() {
    let (card, dir, inputs) = (
        card(),
        gpu_parity::inputs::required("OP_FP16_CCT_DIR", "a converted plate reader folder"),
        gpu_parity::inputs::required(
            "OP_FP16_INPUTS",
            "the folder of photos<side>.u8 and crops.u8 inputs",
        ),
    );
    let bytes = std::fs::read(format!("{inputs}/crops.u8"))
        .unwrap_or_else(|_| panic!("not run: missing input {inputs}/crops.u8"));
    cct_agree(&card, std::path::Path::new(&dir), &bytes);
}

/// The tiny reader's convolutions read 4 channels: the tensor cores read whole rows of 8, so its FP16
/// session is refused by name (the real reader's channels are 48 to 112).
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_tiny_plate_reader_has_no_tensor_core_form_and_is_refused_by_name() {
    use gpu_nn::net::cuda::PrecisionError;
    use gpu_nn::net::fp16::Fp16Error;
    let card = card();
    let dir = fixture("tiny_cct");
    let manifest = Manifest::read(&dir).expect("model.json");
    let spec = CctSpec::from_manifest(&manifest).expect("spec");
    let model = vit_rs::cct::exec::ModelFiles {
        folder: &dir,
        manifest: &manifest,
        spec: &spec,
    };
    let refused = vit_rs::cct::exec::DeviceSession::with_precision(
        &card.runtime,
        (&card.store, &ModelId::new("cct_tiny16")),
        model,
        (2, Precision::Fp16),
    )
    .expect_err("no FP16 form");
    assert!(
        matches!(
            refused,
            vit_rs::exec::DeviceError::Session(PrecisionError::Fp16(Fp16Error::ConvInput { .. }))
        ),
        "{refused:?}"
    );
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

/// Milliseconds per image of `run` over `iters` runs bracketed by two events on the runtime's stream
/// (the upload, the launches or the replay and the read back), the median.
fn time_ms(card: &Card, batch: usize, iters: usize, mut run: impl FnMut()) -> f32 {
    let context = card.runtime.gpu().context();
    let flags = Some(cudakit::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
    let stream = card.runtime.stream();
    let samples = (0..iters)
        .map(|_| {
            let (start, end) = (
                context.new_event(flags).expect("event"),
                context.new_event(flags).expect("event"),
            );
            start.record(stream).expect("record");
            run();
            end.record(stream).expect("record");
            start.elapsed_ms(&end).expect("elapsed") / batch as f32
        })
        .collect();
    median(samples)
}

/// ms per image at batch 1, 8 and 32, FP32 against TF32 against FP16, PE bucket 336 and MobileCLIP;
/// printed, not asserted. Needs `OP_FP16_TIMING=1`.
#[test]
#[ignore = "needs a card, OP_FP16_TIMING=1 and OP_FP16_PE_DIR or OP_FP16_MCI_DIR"]
fn timing_table() {
    let card = card();
    let _ = gpu_parity::inputs::required("OP_FP16_TIMING", "1 to print the timing table");
    assert!(
        gpu_parity::inputs::optional("OP_FP16_PE_DIR")
            .or_else(|| gpu_parity::inputs::optional("OP_FP16_MCI_DIR"))
            .is_some(),
        "not run: missing input OP_FP16_PE_DIR or OP_FP16_MCI_DIR"
    );
    let iters: usize = gpu_parity::inputs::optional("OP_FP16_ITERS")
        .and_then(|v| v.parse().ok())
        .unwrap_or(31);
    if let Some(dir) = gpu_parity::inputs::optional("OP_FP16_PE_DIR") {
        let dir = std::path::PathBuf::from(dir);
        let manifest = Manifest::read(&dir).expect("model.json");
        let spec = PeSpec::from_manifest(&manifest).expect("spec");
        let model = ModelFiles {
            folder: &dir,
            manifest: &manifest,
            spec: &spec,
        };
        for (name, precision, math) in [
            ("fp32", Precision::Fp32, Math::Fp32),
            ("tf32", Precision::Fp32, Math::Tf32),
            ("fp16", Precision::Fp16, Math::Fp32),
        ] {
            let mut s = DeviceSession::with_precision(
                &card.runtime,
                (&card.store, &ModelId::new(&format!("pe_t_{name}"))),
                model,
                32,
                (precision, math),
            )
            .expect("a session");
            for side in [336usize, 224] {
                for batch in [1usize, 8, 32] {
                    let input = vec![100u8; batch * 3 * side * side];
                    s.run((side, side), batch, &input).expect("warm up");
                    let ms = time_ms(&card, batch, iters, || {
                        s.run((side, side), batch, &input).expect("a run");
                    });
                    eprintln!("TIMING pe side {side} {name} batch {batch}: {ms:.3} ms/image");
                }
            }
        }
    }
    if let Some(dir) = gpu_parity::inputs::optional("OP_FP16_MCI_DIR") {
        let dir = std::path::PathBuf::from(dir);
        let manifest = Manifest::read(&dir).expect("model.json");
        let spec = MciSpec::from_manifest(&manifest).expect("spec");
        let model = ModelFiles {
            folder: &dir,
            manifest: &manifest,
            spec: &spec,
        };
        for (name, precision) in [("fp32", Precision::Fp32), ("fp16", Precision::Fp16)] {
            let mut s = ClipSession::image_with_precision(
                &card.runtime,
                (&card.store, &ModelId::new(&format!("mci_t_{name}"))),
                model,
                (32, precision),
            )
            .expect("a session");
            let side = spec.size();
            for batch in [1usize, 8, 32] {
                let input = vec![100u8; batch * 3 * side * side];
                s.run_image(batch, &input).expect("warm up");
                let ms = time_ms(&card, batch, iters, || {
                    s.run_image(batch, &input).expect("a run");
                });
                eprintln!("TIMING mobileclip {name} batch {batch}: {ms:.3} ms/image");
            }
        }
    }
}
