//! Milliseconds per image at batch 1, 8 and 32 of the PE image encoder (FP32 against TF32 against FP16, buckets
//! 336 and 224) and the MobileCLIP image tower (FP32 against FP16) on a real card, each run bracketed by two CUDA
//! events on the runtime's stream (the upload, the launches or the replay and the read back), the median. A
//! plain `main` (`harness = false`,
//! <https://doc.rust-lang.org/cargo/reference/cargo-targets.html#the-harness-field>): it prints times and
//! asserts nothing; the cosine of the same sessions is judged by `tests/fp16_gpu.rs`.
//!
//! Needs `CUDAKIT_REQUIRE_GPU=1` and a converted folder in `OP_FP16_PE_DIR` or `OP_FP16_MCI_DIR` (or both); it
//! fails without them. `OP_FP16_ITERS` (default 31) sets the runs per row.
//!
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDAKIT_REQUIRE_GPU=1 OP_FP16_PE_DIR=.. \
//!  cargo bench -p vit_rs --features kernels --bench fp16_speed`

use std::sync::Arc;

#[path = "../../ppocr_rs/benches/support/card.rs"]
mod support;

use gpu_nn::kernels::NnRuntime;
use gpu_nn::kernels::linear::Math;
use gpu_nn::net::fp16::Precision;
use gpu_runtime::{CudaDevice, ModelId, WeightStore};
use vit_rs::arch::PeSpec;
use vit_rs::clip::DeviceSession as ClipSession;
use vit_rs::exec::{DeviceSession, ModelFiles};
use vit_rs::manifest::Manifest;
use vit_rs::mobileclip::MciSpec;

struct Card {
    runtime: Arc<NnRuntime>,
    store: WeightStore<CudaDevice>,
}

fn card() -> Card {
    let (runtime, store) = support::card();
    Card { runtime, store }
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

fn main() {
    let card = card();
    assert!(
        gpu_parity::inputs::optional("OP_FP16_PE_DIR")
            .or_else(|| gpu_parity::inputs::optional("OP_FP16_MCI_DIR"))
            .is_some(),
        "missing input OP_FP16_PE_DIR or OP_FP16_MCI_DIR"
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
