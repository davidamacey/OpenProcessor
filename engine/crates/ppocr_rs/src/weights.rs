//! Weights: the safetensors file of a model, mapped, checked against its manifest, and the recipes
//! that re-lay its tensors for the program.
//!
//! Loading is fail-closed (plan section 6.6): the tensors of the file, the manifest and the
//! architecture must be the same set; each tensor must be `F32` with the manifest's shape and
//! SHA-256 (`gpu_runtime::WeightFile` maps the file, `Sha256Digest` hashes the bytes). The file
//! keeps `PyTorch`'s layouts; a [`Recipe`] names the one tensor and the re-layout the program's
//! step reads: a convolution's taps moved to the kernels' layouts, a 2 x 2 end-padded kernel as a
//! 3 x 3 centred one, a transposed convolution's phase as a 1 x 1 convolution, constants made from
//! the spec.

use std::path::Path;

use gpu_runtime::checkpoint::{self, build_weights, layout};

pub use gpu_runtime::checkpoint::f32_le;

use crate::SpecError;
use crate::manifest::Manifest;
use crate::tensors::TensorPlan;

/// Why a text model's weights were refused: the manifest disagrees with the tensors, the file does
/// not map, or a tensor is not `F32`, of another shape or digest.
pub type LoadError = checkpoint::LoadError<SpecError>;

/// The tensors of a model by name, in `PyTorch`'s layouts, verified.
pub type Checkpoint = checkpoint::Checkpoint<SpecError>;

/// The checkpoint of a text model: `folder/<manifest file>`, held to the manifest tensor by tensor.
///
/// # Errors
///
/// [`LoadError`] as `gpu_runtime::checkpoint::read_plan` gives it.
pub fn read(
    folder: &Path,
    manifest: &Manifest,
    plan: &[TensorPlan],
) -> Result<Checkpoint, LoadError> {
    checkpoint::read_plan(&folder.join(&manifest.file.name), &manifest.tensors, plan)
}

/// How a weight of the program is made.
#[derive(Debug, Clone, PartialEq)]
pub enum Recipe {
    /// A checkpoint tensor as it is.
    Plain(String),
    /// `[oc][ic][kh][kw]` as `[oc][ky][kx][wc]`, the dense convolution kernel's layout: the
    /// channel stride `wc` is the input's channels, and the channels past `ic` (an FP16 input
    /// padded to a whole 16-byte row) hold zeros.
    DenseTaps {
        /// The tensor.
        name: String,
        /// Output channels.
        oc: usize,
        /// Input channels the tensor has.
        ic: usize,
        /// Input channels the kernel reads, at least `ic`.
        wc: usize,
        /// Kernel height and width.
        k: (usize, usize),
    },
    /// A 2 x 2 kernel applied with padding at the end as a 3 x 3 kernel with padding on both
    /// sides: taps `(ky + 1, kx + 1)` carry the kernel, row and column 0 are zero.
    EndPadded2To3 {
        /// The tensor `[oc][ic][2][2]`.
        name: String,
        /// Output channels.
        oc: usize,
        /// Input channels.
        ic: usize,
    },
    /// `[c][1][kh][kw]` as `[ky * k + kx][c]` of a square `k`, the depthwise kernel's layout,
    /// the kernel centred and the other taps zero.
    DepthwiseTaps {
        /// The tensor.
        name: String,
        /// Channels.
        c: usize,
        /// The tensor's kernel height and width.
        kernel: (usize, usize),
        /// The square the program's step reads.
        k: usize,
    },
    /// The four 1 x 1 convolutions of a 2 x 2 stride-2 transposed convolution `[ic][oc][2][2]`,
    /// as `[(dy * 2 + dx) * oc + o][ic]`: output pixel `(2y + dy, 2x + dx)` is phase `(dy, dx)`.
    TransposedPhases {
        /// The tensor.
        name: String,
        /// Input channels.
        ic: usize,
        /// Output channels.
        oc: usize,
    },
    /// A bias repeated `times` times (one copy per phase of a transposed convolution).
    Repeated {
        /// The tensor.
        name: String,
        /// Copies.
        times: usize,
    },
    /// The first `rows` rows of a `[_][width]` matrix and then zeros up to `padded` rows; a bias
    /// of the same recipe pads with `fill`.
    PaddedRows {
        /// The tensor.
        name: String,
        /// Rows the tensor has.
        rows: usize,
        /// Row width (1 for a bias).
        width: usize,
        /// Rows after padding.
        padded: usize,
        /// The padding value.
        fill: f32,
    },
    /// The input normalisation as a 1 x 1 first layer from `uint8` planes: `[o][0][0][c]`
    /// is `1 / std` on the diagonal and zero elsewhere (the layer divides by 255 itself); the
    /// outputs past the third (an FP16 map padded to a whole 16-byte row) are zero.
    NormWeight {
        /// Per-plane standard deviation.
        std: [f32; 3],
        /// Output channels, at least 3.
        oc: usize,
    },
    /// The input normalisation's bias, `-mean / std`, zero past the third output.
    NormBias {
        /// Per-plane mean.
        mean: [f32; 3],
        /// Per-plane standard deviation.
        std: [f32; 3],
        /// Output channels, at least 3.
        oc: usize,
    },
    /// Zeros.
    Zeros,
    /// Ones.
    Ones,
}

/// The values of `recipe`, checking the tensor holds the elements its shape says.
fn make(recipe: &Recipe, len: usize, ckpt: &Checkpoint) -> Result<Vec<f32>, LoadError> {
    Ok(match recipe {
        Recipe::Plain(name) => ckpt.get(name)?.to_vec(),
        Recipe::DenseTaps {
            name,
            oc,
            ic,
            wc,
            k,
        } => {
            let taps = k.0 * k.1;
            layout::dense_taps(ckpt.exact(name, oc * ic * taps)?, (*oc, *ic, taps), *wc)
        }
        Recipe::EndPadded2To3 { name, oc, ic } => {
            let w = ckpt.exact(name, oc * ic * 4)?;
            let mut out = vec![0.0; oc * 9 * ic];
            for o in 0..*oc {
                for c in 0..*ic {
                    for (ky, kx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        out[(o * 9 + (ky + 1) * 3 + kx + 1) * ic + c] =
                            w[(o * ic + c) * 4 + ky * 2 + kx];
                    }
                }
            }
            out
        }
        Recipe::DepthwiseTaps { name, c, kernel, k } => {
            let w = ckpt.exact(name, c * kernel.0 * kernel.1)?;
            let (oy, ox) = ((k - kernel.0) / 2, (k - kernel.1) / 2);
            let mut out = vec![0.0; k * k * c];
            for ch in 0..*c {
                for ky in 0..kernel.0 {
                    for kx in 0..kernel.1 {
                        out[((oy + ky) * k + ox + kx) * c + ch] =
                            w[(ch * kernel.0 + ky) * kernel.1 + kx];
                    }
                }
            }
            out
        }
        Recipe::TransposedPhases { name, ic, oc } => {
            layout::transposed_phases(ckpt.exact(name, ic * oc * 4)?, (*ic, *oc), *ic)
        }
        Recipe::Repeated { name, times } => {
            let b = ckpt.get(name)?;
            (0..*times).flat_map(|_| b.iter().copied()).collect()
        }
        Recipe::PaddedRows {
            name,
            rows,
            width,
            padded,
            fill,
        } => {
            let mut out = ckpt.exact(name, rows * width)?.to_vec();
            out.resize(padded * width, *fill);
            out
        }
        Recipe::NormWeight { std, oc } => (0..*oc)
            .flat_map(|o| (0..3).map(move |c| if o == c { 1.0 / std[o] } else { 0.0 }))
            .collect(),
        Recipe::NormBias { mean, std, oc } => (0..*oc)
            .map(|o| if o < 3 { -mean[o] / std[o] } else { 0.0 })
            .collect(),
        Recipe::Zeros => vec![0.0; len],
        Recipe::Ones => vec![1.0; len],
    })
}

/// One weight of the program: its recipe and its element count.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightPlan {
    /// How it is made.
    pub source: Recipe,
    /// Elements, which the program declares for validation.
    pub len: usize,
}

/// The weights of a program (a lowering's `weights`, in order).
///
/// # Errors
///
/// [`LoadError::Tensor`] for a tensor the program needs that the checkpoint lacks, a tensor of
/// another size than the recipe reads, or a built weight whose length is not the one the program
/// declared.
pub fn build(plan: &[WeightPlan], ckpt: &Checkpoint) -> Result<Vec<Vec<f32>>, LoadError> {
    build_weights(
        plan,
        |w| (&w.source, w.len),
        |recipe, len| make(recipe, len, ckpt),
    )
}
