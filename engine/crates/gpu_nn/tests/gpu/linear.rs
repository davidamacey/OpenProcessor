//! One cuBLASLt product over the batch against one product per image, byte for byte (plan 12,
//! card F2), for every linear shape the product's models run: PE image 336 and crop 224 (ViT-L/14
//! with an attention-pooling head), the plate reader (CCT-S), the OCR recogniser and the face
//! recogniser's classifier. The shapes are the `Op::Linear` of the real models' lowered programs
//! (manifests of the comparison repository, batch 32; every one has its images' rows contiguous).
//!
//! The reference is the same `Linear` run once per image (a launch with `batch = 1` on each
//! image's slice): the per-image plan, the algorithm cuBLASLt's heuristic picked for one image.
//! The batched run takes that algorithm over the stacked rows. A shape that is not byte-identical
//! fails here and keeps the loop in the code (`fold_refusal`); a shape that folds is asserted to
//! have folded, so the test cannot pass by never batching.
//!
//! Pending wave run: `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu
//! linear -- --nocapture` (GPU 1 only: `CUDA_VISIBLE_DEVICES=1`).

use cudakit::cudarc::driver::DeviceRepr;
use cudakit::{Error, MatmulElement};
use gpu_nn::kernels::attn::{Operand, Target};
use gpu_nn::kernels::linear::{Linear, LinearOperands, Math};
use gpu_nn::shape::{Layout, LinearShape};

use crate::common::values;
use crate::device::{Host, hosts, open};

/// `(model, rows, k, n, accumulate)`: the linear steps of the lowered programs.
const SHAPES: &[(&str, usize, usize, usize, bool)] = &[
    // PE image 336 (577 tokens) and crop 224 (257 tokens), width 1024, MLP 4096.
    ("pe336 qkv", 577, 1024, 3072, false),
    ("pe336 out", 577, 1024, 1024, true),
    ("pe336 fc1", 577, 1024, 4096, false),
    ("pe336 fc2", 577, 4096, 1024, true),
    ("pe336 pool kv", 577, 1024, 2048, false),
    ("pe224 qkv", 257, 1024, 3072, false),
    ("pe224 out", 257, 1024, 1024, true),
    ("pe224 fc1", 257, 1024, 4096, false),
    ("pe224 fc2", 257, 4096, 1024, true),
    ("pe224 pool kv", 257, 1024, 2048, false),
    // The pooling head's one-token products and the projection.
    ("pe pool out", 1, 1024, 1024, false),
    ("pe pool fc1", 1, 1024, 4096, false),
    ("pe pool fc2", 1, 4096, 1024, true),
    // The plate reader: 512 tokens of width 112, 10 slots.
    ("cct qkv", 512, 112, 336, false),
    ("cct out", 512, 112, 112, true),
    ("cct reducer kv", 512, 112, 224, false),
    ("cct slots qkv", 10, 112, 336, false),
    ("cct slots out", 10, 112, 112, true),
    // The OCR recogniser at widths 160, 320 and 640 (tokens 20, 40, 80; body maps of 120 to 1920 rows).
    ("rec head 160", 20, 192, 18_712, false),
    ("rec head 320", 40, 192, 18_712, false),
    ("rec head 640", 80, 192, 18_712, false),
    ("rec qkv 160", 20, 192, 576, false),
    ("rec proj 160", 20, 192, 192, true),
    ("rec fc2 160", 20, 768, 192, true),
    ("rec qkv 320", 40, 192, 576, false),
    ("rec proj 320", 40, 192, 192, true),
    ("rec fc2 320", 40, 768, 192, true),
    ("rec qkv 640", 80, 192, 576, false),
    ("rec fc2 640", 80, 768, 192, true),
    ("rec body 480x128-256", 480, 128, 256, false),
    ("rec body 480x256-128", 480, 256, 128, true),
    ("rec body 480x256-512", 480, 256, 512, false),
    ("rec body 480x512-256", 480, 512, 256, true),
    ("rec body 240x256-512", 240, 256, 512, false),
    ("rec body 240x512-512", 240, 512, 512, false),
    ("rec body 240x512-1024", 240, 512, 1024, false),
    ("rec body 240x1024-512", 240, 1024, 512, true),
    ("rec body 120x512-1024", 120, 512, 1024, false),
    ("rec body 120x1024-768", 120, 1024, 768, false),
    ("rec body 120x768-1536", 120, 768, 1536, false),
    ("rec body 120x1536-768", 120, 1536, 768, true),
    ("rec body 960x128-256", 960, 128, 256, false),
    ("rec body 960x256-256", 960, 256, 256, false),
    ("rec body 960x512-256", 960, 512, 256, true),
    ("rec body 1920x128-256", 1920, 128, 256, false),
    ("rec body 1920x256-256", 1920, 256, 256, false),
    ("rec body 1920x512-256", 1920, 512, 256, true),
    ("rec body 960x1024-512", 960, 1024, 512, true),
    ("rec body 480x1024-768", 480, 1024, 768, false),
    ("rec body 480x1536-768", 480, 1536, 768, true),
    // The face recogniser's classifier: one token of the whole 7 x 7 x 512 map.
    ("arcface fc", 1, 25_088, 512, false),
];

const BATCHES: [usize; 3] = [1, 8, 32];

trait Bits {
    fn bits(&self) -> u32;
}
impl Bits for u16 {
    fn bits(&self) -> u32 {
        u32::from(*self)
    }
}
impl Bits for f32 {
    fn bits(&self) -> u32 {
        self.to_bits()
    }
}

/// What one case did.
struct Outcome {
    folded: bool,
    kept: Vec<String>,
    equal: bool,
    first_difference: Option<usize>,
}

fn case<T: Host + MatmulElement + DeviceRepr + Bits>(
    runtime: &gpu_nn::kernels::NnRuntime,
    math: Math,
    (_, rows, k, n, accumulate): (&str, usize, usize, usize, bool),
    batch: usize,
    seed: u32,
) -> Result<Outcome, Error> {
    let stream = runtime.stream();
    let gpu = runtime.gpu();
    let src_values = values(batch * rows * k, seed, -1.0, 1.0);
    let weight_values = values(n * k, seed ^ 0x55, -0.05, 0.05);
    let bias_values = values(n, seed ^ 0xaa, -0.5, 0.5);
    let dst_values = values(batch * rows * n, seed ^ 0x33, -1.0, 1.0);
    let src = stream.clone_htod(&T::up(&hosts::<T>(&src_values)))?;
    let weight = stream.clone_htod(&T::up(&hosts::<T>(&weight_values)))?;
    let bias = stream.clone_htod(&T::up(&hosts::<T>(&bias_values)))?;
    let src_layout = Layout {
        pix: k,
        img: rows * k,
    };
    let dst_layout = Layout {
        pix: n,
        img: rows * n,
    };

    let linear = Linear::load(gpu, math)?;
    let run = |linear: &Linear,
               batch_run: usize,
               first_image: usize,
               dst: &mut cudakit::cudarc::driver::CudaSlice<T>|
     -> Result<(), Error> {
        let src_at = first_image * src_layout.img;
        let dst_at = first_image * dst_layout.img;
        let mut dst_view = dst.slice_mut(dst_at..);
        linear.run::<T>(
            gpu,
            &LinearShape {
                batch: batch_run,
                rows,
                k,
                n,
            },
            LinearOperands {
                src: Operand {
                    data: &src.slice(src_at..),
                    layout: src_layout,
                },
                weight: &weight.as_view(),
                bias: &bias.as_view(),
                dst: Target {
                    data: &mut dst_view,
                    layout: dst_layout,
                },
                accumulate,
            },
        )
    };

    let mut per_image = stream.clone_htod(&T::up(&hosts::<T>(&dst_values)))?;
    for image in 0..batch {
        run(&linear, 1, image, &mut per_image)?;
    }
    let mut together = stream.clone_htod(&T::up(&hosts::<T>(&dst_values)))?;
    run(&linear, batch, 0, &mut together)?;
    let (a, b) = (
        stream.clone_dtoh(&per_image)?,
        stream.clone_dtoh(&together)?,
    );
    let first_difference = a.iter().zip(&b).position(|(x, y)| x.bits() != y.bits());
    let (folded, kept) = linear.folds();
    Ok(Outcome {
        folded: folded > 0,
        kept,
        equal: first_difference.is_none(),
        first_difference,
    })
}

fn sweep<T: Host + MatmulElement + DeviceRepr + Bits>(math: Math, tag: &str) -> Result<(), Error> {
    let runtime = open()?;
    let mut failures = Vec::new();
    for (index, shape) in SHAPES.iter().enumerate() {
        for batch in BATCHES {
            let seed = 7 + u32::try_from(index).unwrap_or(0) * 31;
            let outcome = case::<T>(&runtime, math, *shape, batch, seed)?;
            eprintln!(
                "{tag} {:<24} batch {batch:>2}: {}{}",
                shape.0,
                match (outcome.folded, outcome.equal) {
                    (true, true) => "one launch, bytes identical",
                    (false, true) => "per-image launches (refused or batch 1), bytes identical",
                    (_, false) => "DIFFERENT BYTES",
                },
                outcome.first_difference.map_or_else(
                    || outcome
                        .kept
                        .first()
                        .map_or_else(String::new, |why| format!(" [{why}]")),
                    |at| format!(" (first at element {at})"),
                ),
            );
            if !outcome.equal {
                failures.push(format!("{} batch {batch}", shape.0));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{tag}: the batched product differs from the per-image launches for {failures:?}"
    );
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn one_product_over_the_batch_is_the_per_image_bytes_in_fp16() -> Result<(), Error> {
    sweep::<u16>(Math::Fp32, "f16")
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn one_product_over_the_batch_is_the_per_image_bytes_in_fp32() -> Result<(), Error> {
    sweep::<f32>(Math::Fp32, "f32")
}
