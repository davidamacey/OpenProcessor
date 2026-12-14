//! A converted real PP-OCRv6 detector or recogniser (`model.json` + `model.safetensors`) on a card,
//! over a file of planar `uint8` inputs; the outputs are written for `scripts/native_parity/real_compare.py`
//! to judge against ONNX Runtime. Not a pass/fail test of its own: it needs `OP_REAL_MODEL_DIR`,
//! `OP_REAL_KIND` (`det` or `rec`), `OP_REAL_INPUT` (`n * 3 * h * w` bytes), `OP_REAL_HW` (`h,w` of one
//! input) and `OP_REAL_OUT`, with `CUDAKIT_REQUIRE_GPU=1`; it is `#[ignore]`d and fails ("not run: missing input ...") without them.
//!
//! `OP_REAL_MODEL_DIR=... OP_REAL_KIND=det OP_REAL_INPUT=... OP_REAL_HW=640,640 OP_REAL_OUT=/tmp/det \
//!  CUDAKIT_REQUIRE_GPU=1 cargo test -p ppocr_rs --features kernels --test real_model_gpu -- --ignored --nocapture`
//!
//! Files written: `<out>.f32` (every input in batches of 8; a detector's map as `[n][h][w]`, a
//! recogniser's rows cut to the real classes, `[n][steps][classes]`) and `<out>.b1.f32` (every input alone, for batch invariance).
//! A recogniser also checks its served read (`best_classes_from_device`, the arg-max on the card)
//! against the first maximum of its full rows.

mod common;

use std::sync::Arc;
use std::time::Duration;

use cudakit::cudarc::driver::DevicePtr;
use gpu_nn::kernels::{NnRuntime, Options, open_runtime};
use gpu_nn::net::cuda::DeviceSource;
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};
use ppocr_rs::buckets::Shape;
use ppocr_rs::decode::{best_classes, unshuffle_map};
use ppocr_rs::exec::{DeviceSession, HostSession};
use ppocr_rs::graph::lower_det;
use ppocr_rs::manifest::Manifest;
use ppocr_rs::tensors::{det_tensors, rec_tensors};
use ppocr_rs::weights;
use ppocr_rs::{DetSpec, RecSpec};

const BATCH: usize = 8;

fn write(path: &str, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes).expect("an output file");
    eprintln!("wrote {path} ({} values)", values.len());
}

/// The kernel runtime and a weight store on card 0, with half of its memory as the budget.
fn card() -> (Arc<NnRuntime>, Arc<WeightStore<CudaDevice>>) {
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let runtime = Arc::new(open_runtime(0, Options::default()).expect("the kernel runtime"));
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

/// The served read of a recogniser: each step's best class taken on the card from input already on
/// the card, against the first maximum of the full rows of the same batch.
fn check_served_read(
    runtime: &NnRuntime,
    session: &mut DeviceSession,
    (shape, pixels, (real, padded)): (Shape, usize, (usize, usize)),
    bytes: &[u8],
) {
    let stream = runtime.gpu().context().default_stream();
    let mut same = true;
    for chunk in bytes.chunks(BATCH * pixels) {
        let n = chunk.len() / pixels;
        let rows = session.run(shape, n, chunk).expect("a batch");
        let want = best_classes(&rows, (real, padded));
        let on_card = stream.clone_htod(chunk).expect("the input on the card");
        stream.synchronize().expect("the copy");
        let (addr, _guard) = on_card.device_ptr(&stream);
        let part = DeviceSource {
            addr,
            bytes: chunk.len(),
            ready: None,
            consumed: None,
        };
        let got = session
            .best_classes_from_device(shape, n, &[part])
            .expect("the on-card best classes");
        same &= got == want;
    }
    eprintln!("on-card best classes identical to the host's: {same}");
    assert!(same, "the on-card arg-max differs from the host's");
}

#[test]
#[ignore = "writer: judged by scripts/native_parity/real_compare.py (tier native-parity-real)"]
fn a_real_ocr_model_on_the_card_writes_its_outputs() {
    let (dir, kind, input, hw, out) = (
        gpu_parity::inputs::required(
            "OP_REAL_MODEL_DIR",
            "a converted model folder (model.json and model.safetensors)",
        ),
        gpu_parity::inputs::required(
            "OP_REAL_KIND",
            "the kind of the model (scrfd, arcface, facemesh, blendshape, det, rec, image or text)",
        ),
        gpu_parity::inputs::required(
            "OP_REAL_INPUT",
            "a file of planar uint8 inputs for the model",
        ),
        gpu_parity::inputs::required("OP_REAL_HW", "the input size, HxW"),
        gpu_parity::inputs::required("OP_REAL_OUT", "the prefix of the output files to write"),
    );
    gpu_parity::inputs::require_gpu_switch();
    let (h, w) = hw.split_once(',').expect("h,w");
    let (h, w): (usize, usize) = (h.parse().expect("h"), w.parse().expect("w"));
    let dir = std::path::PathBuf::from(dir);
    let manifest = Manifest::read(&dir).expect("model.json");
    let bytes = std::fs::read(input).expect("the input file");
    let pixels = 3 * h * w;
    assert_eq!(bytes.len() % pixels, 0, "whole images");

    let (runtime, store) = card();
    let owner = ModelId::new("real_ocr");

    let (mut session, shape, classes) = if kind == "det" {
        let spec = DetSpec::from_manifest(&manifest).expect("the detector's spec");
        let ckpt = weights::read(&dir, &manifest, &det_tensors(&spec)).expect("the weights");
        // `OP_REAL_HOST_ROWS=0,5`: those images also through the host emulation of the same
        // kernels (the FP32 order of the device), `<out>.host.f32`, to tell a kernel's rounding
        // from a device defect.
        if let Some(rows) = gpu_parity::inputs::optional("OP_REAL_HOST_ROWS") {
            let host = HostSession::new(lower_det(&spec, (h, w)).expect("a bucket"), &ckpt)
                .expect("a host session");
            let mut mapped = Vec::new();
            for row in rows.split(',') {
                let at: usize = row.parse().expect("an image index");
                let cells = host
                    .run(1, &bytes[at * pixels..(at + 1) * pixels])
                    .expect("a run");
                mapped.extend(unshuffle_map(&cells, (h, w)));
            }
            write(&format!("{out}.host.f32"), &mapped);
        }
        let session =
            DeviceSession::det(&runtime, (&store, &owner), (&spec, &ckpt, &[(h, w)]), BATCH)
                .expect("a device session");
        (session, Shape::det(h, w).expect("a bucket"), None)
    } else {
        assert_eq!(h, 48, "the recogniser is 48 rows high");
        let spec = RecSpec::from_manifest(&manifest).expect("the recogniser's spec");
        let ckpt = weights::read(&dir, &manifest, &rec_tensors(&spec)).expect("the weights");
        let session = DeviceSession::rec(&runtime, (&store, &owner), (&spec, &ckpt, &[w]), BATCH)
            .expect("a device session");
        (
            session,
            Shape::rec(w).expect("a bucket"),
            Some((spec.classes, spec.padded_classes())),
        )
    };
    let cut = |values: Vec<f32>| -> Vec<f32> {
        match classes {
            Some((real, padded)) => values
                .chunks(padded)
                .flat_map(|row| row[..real].to_vec())
                .collect(),
            // the detector's cell map `[h / 4][w / 4][16]` per image, made the `[h][w]` map
            None => values
                .chunks(h / 4 * (w / 4) * 16)
                .flat_map(|cells| unshuffle_map(cells, (h, w)))
                .collect(),
        }
    };
    let mut together = Vec::new();
    for chunk in bytes.chunks(BATCH * pixels) {
        together.extend(cut(session
            .run(shape, chunk.len() / pixels, chunk)
            .expect("a batch")));
    }
    if let Some(columns) = classes {
        check_served_read(&runtime, &mut session, (shape, pixels, columns), &bytes);
    }
    let mut alone = Vec::new();
    for image in bytes.chunks(pixels) {
        alone.extend(cut(session.run(shape, 1, image).expect("one image")));
    }
    write(&format!("{out}.f32"), &together);
    write(&format!("{out}.b1.f32"), &alone);
    eprintln!(
        "batch of {BATCH} and alone identical: {}",
        together == alone
    );
}
