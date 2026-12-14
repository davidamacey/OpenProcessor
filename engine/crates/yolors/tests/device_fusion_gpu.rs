//! Sibling-convolution fusion on a card (plan 12, F5): a model's rows from the fused program are the
//! rows of the unfused one to the bit, at batch 1, 8 and 32, in FP32 and (where the model has an FP16
//! form) FP16. The unfused program is the same model lowered with `Fusion::Off`.
//!
//! Pending wave run: needs `--features kernels` and `CUDAKIT_REQUIRE_GPU=1`; without the switch it
//! returns at once. `OP_REAL_MODEL_DIR` and `OP_REAL_INPUT` (`n * 3 * h * w` planar `uint8` bytes, `OP_REAL_HW`
//! as `HxW` when not the manifest's) add a converted real model to the tiny fixtures: that test is
//! `#[ignore]`d and a missing input fails it ("not run: missing input ...").
//! `CUDAKIT_REQUIRE_GPU=1 CUDA_VISIBLE_DEVICES=1 cargo test -p yolors --features kernels --test device_fusion_gpu`

mod common;
mod device_support;

use std::path::Path;

use common::{task_dir, task_model, tiny_w8, tiny_w8_dir};
use device_support::{Card, card, rows};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::TuneTable;
use gpu_runtime::ModelId;
use yolors::arch::{Fusion, Spec};
use yolors::exec::{DeviceSession, ModelFiles};
use yolors::manifest::Manifest;

const BATCHES: [usize; 3] = [1, 8, 32];

/// `batch` images made by cycling `source`, which holds whole images of `image` bytes.
fn images(source: &[u8], image: usize, batch: usize) -> Vec<u8> {
    source
        .chunks(image)
        .cycle()
        .take(batch)
        .flatten()
        .copied()
        .collect()
}

fn noise(len: usize) -> Vec<u8> {
    let mut x = 0x9e37_79b9_u32;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 24) as u8
        })
        .collect()
}

fn bits(rows: &[Vec<f32>]) -> Vec<Vec<u32>> {
    rows.iter()
        .map(|r| r.iter().map(|v| v.to_bits()).collect())
        .collect()
}

/// Runs `folder`'s model fused and unfused over `source` at every batch and precision and asserts
/// the rows equal bit for bit.
fn compare(
    card: &Card,
    name: &str,
    folder: &Path,
    (manifest, spec): (&Manifest, &Spec),
    source: &[u8],
) {
    let hw = manifest.input_hw().expect("an input size");
    let hw = gpu_parity::inputs::optional("OP_REAL_HW")
        .filter(|_| name == "real")
        .map_or(hw, |v| {
            let (h, w) = v.split_once('x').expect("OP_REAL_HW is HxW");
            (h.parse().expect("a height"), w.parse().expect("a width"))
        });
    let image = 3 * hw.0 * hw.1;
    let files = ModelFiles {
        folder,
        manifest,
        spec,
    };
    for precision in [Precision::Fp32, Precision::Fp16] {
        let open = |fusion: Fusion, tag: &str| {
            DeviceSession::with_fusion(
                &card.runtime,
                (
                    &card.store,
                    &ModelId::new(&format!("{name}_{precision:?}_{tag}")),
                ),
                files,
                (hw, *BATCHES.last().expect("a batch")),
                ((precision, &TuneTable::new()), fusion),
            )
        };
        let (mut fused, mut unfused) =
            match (open(Fusion::Siblings, "fused"), open(Fusion::Off, "off")) {
                (Ok(a), Ok(b)) => (a, b),
                (Err(e), _) | (_, Err(e)) if precision == Precision::Fp16 => {
                    eprintln!("{name}: no FP16 form ({e}), FP16 row skipped");
                    continue;
                }
                (Err(e), _) | (_, Err(e)) => panic!("{name}: {e}"),
            };
        for batch in BATCHES {
            let input = images(source, image, batch);
            let got = rows(&fused.run(batch, &input).expect("fused run"));
            let want = rows(&unfused.run(batch, &input).expect("unfused run"));
            assert_eq!(
                bits(&got),
                bits(&want),
                "{name} {precision:?} batch {batch}"
            );
            eprintln!(
                "{name} {precision:?} batch {batch}: {} images identical",
                got.len()
            );
        }
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_fused_rows_are_the_unfused_rows_on_the_tiny_models() {
    let card = card();
    let image = 3 * 64 * 64;
    for name in ["tiny_detect8", "tiny_detect5u", "tiny_detect11"] {
        let model = task_model(name);
        let hw = model.0.input_hw().expect("an input size");
        let source = noise(4 * 3 * hw.0 * hw.1);
        compare(&card, name, &task_dir(name), (&model.0, &model.1), &source);
    }
    let (manifest, spec) = tiny_w8();
    compare(
        &card,
        "tiny_w8",
        &tiny_w8_dir(),
        (&manifest, &spec),
        &noise(4 * image),
    );
}

#[test]
#[ignore = "needs a card, OP_REAL_MODEL_DIR and OP_REAL_INPUT"]
fn the_fused_rows_are_the_unfused_rows_on_a_real_model() {
    let (dir, input) = (
        gpu_parity::inputs::required(
            "OP_REAL_MODEL_DIR",
            "a converted model folder (model.json and model.safetensors)",
        ),
        gpu_parity::inputs::required(
            "OP_REAL_INPUT",
            "a file of planar uint8 inputs for the model",
        ),
    );
    let card = card();
    let dir = std::path::PathBuf::from(dir);
    let manifest = Manifest::read(&dir).expect("model.json");
    let spec = Spec::from_manifest(&manifest).expect("the architecture");
    let source = std::fs::read(input).expect("the input file");
    compare(&card, "real", &dir, (&manifest, &spec), &source);
}
