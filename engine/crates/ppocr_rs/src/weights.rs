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

use std::collections::BTreeMap;
use std::path::Path;

use gpu_runtime::{Dtype, Sha256Digest, WeightError, WeightFile};

use crate::SpecError;
use crate::manifest::Manifest;
use crate::tensors::{TensorPlan, check_manifest};

/// Why a model's weights were refused.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LoadError {
    /// The manifest or architecture disagrees with the tensors.
    #[error(transparent)]
    Spec(#[from] SpecError),
    /// The file could not be mapped or a tensor is missing.
    #[error(transparent)]
    File(#[from] WeightError),
    /// A tensor is not `F32`, has another shape than declared, another digest, or is missing.
    #[error("tensor `{name}`: {reason}")]
    Tensor {
        /// The tensor name.
        name: String,
        /// What is wrong.
        reason: String,
    },
}

fn refuse(name: &str, reason: String) -> LoadError {
    LoadError::Tensor {
        name: name.to_owned(),
        reason,
    }
}

/// Little-endian `f32` values of a safetensors tensor's bytes.
#[must_use]
pub fn f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// The tensors of a model by name, in `PyTorch`'s layouts, verified.
#[derive(Debug, Clone, Default)]
pub struct Checkpoint(BTreeMap<String, Vec<f32>>);

impl Checkpoint {
    /// A checkpoint of `tensors`, unverified (tests that build one in memory).
    #[must_use]
    pub fn from_tensors(tensors: BTreeMap<String, Vec<f32>>) -> Self {
        Self(tensors)
    }

    /// The values of the tensor `name`.
    ///
    /// # Errors
    ///
    /// [`LoadError::Tensor`] when the checkpoint has none of that name.
    pub fn get(&self, name: &str) -> Result<&[f32], LoadError> {
        match self.0.get(name) {
            Some(values) => Ok(values),
            None => Err(refuse(name, "not in the checkpoint".to_owned())),
        }
    }
}

/// Reads `folder/<manifest file>` and verifies every tensor of `plan` against the manifest.
///
/// # Errors
///
/// [`LoadError`] for a tensor that is absent, not `F32`, of another shape or digest, or a file that
/// holds a tensor the manifest does not list.
pub fn read(
    folder: &Path,
    manifest: &Manifest,
    plan: &[TensorPlan],
) -> Result<Checkpoint, LoadError> {
    check_manifest(manifest, plan)?;
    let file = WeightFile::open(&folder.join(&manifest.file.name))?;
    let tensors = file.tensors()?;
    let unlisted = tensors
        .names()
        .into_iter()
        .find(|name| !manifest.tensors.contains_key(*name));
    if let Some(name) = unlisted {
        return Err(refuse(
            name,
            "the file holds it but the manifest does not list it".to_owned(),
        ));
    }
    let load = |want: &TensorPlan| -> Result<Vec<f32>, LoadError> {
        let view = tensors
            .tensor(&want.name)
            .map_err(|_| WeightError::Missing(want.name.clone()))?;
        let problem = if view.dtype() != Dtype::F32 {
            Some(format!("dtype {:?}, not F32", view.dtype()))
        } else if view.shape() != want.shape {
            Some(format!(
                "shape {:?}, expected {:?}",
                view.shape(),
                want.shape
            ))
        } else {
            let declared: Sha256Digest = manifest.tensors[&want.name].sha256.parse()?;
            let held = Sha256Digest::of(view.data());
            (held != declared)
                .then(|| format!("manifest declares sha256 {declared}, the file holds {held}"))
        };
        match problem {
            Some(reason) => Err(refuse(&want.name, reason)),
            None => Ok(f32_le(view.data())),
        }
    };
    let mut out = BTreeMap::new();
    for want in plan {
        out.insert(want.name.clone(), load(want)?);
    }
    Ok(Checkpoint(out))
}

/// How a weight of the program is made.
#[derive(Debug, Clone, PartialEq)]
pub enum Recipe {
    /// A checkpoint tensor as it is.
    Plain(String),
    /// `[oc][ic][kh][kw]` as `[oc][ky][kx][ic]`, the dense convolution kernel's layout.
    DenseTaps {
        /// The tensor.
        name: String,
        /// Output channels.
        oc: usize,
        /// Input channels.
        ic: usize,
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
    /// is `1 / std` on the diagonal and zero elsewhere (the layer divides by 255 itself).
    NormWeight([f32; 3]),
    /// The input normalisation's bias, `-mean / std`.
    NormBias {
        /// Per-plane mean.
        mean: [f32; 3],
        /// Per-plane standard deviation.
        std: [f32; 3],
    },
    /// Zeros.
    Zeros,
    /// Ones.
    Ones,
}

fn tensor<'a>(ckpt: &'a Checkpoint, name: &str, want: usize) -> Result<&'a [f32], LoadError> {
    let values = ckpt.get(name)?;
    if values.len() == want {
        Ok(values)
    } else {
        Err(refuse(
            name,
            format!("{} values, the recipe reads {want}", values.len()),
        ))
    }
}

/// The values of `recipe`, checking the tensor holds the elements its shape says.
fn make(recipe: &Recipe, len: usize, ckpt: &Checkpoint) -> Result<Vec<f32>, LoadError> {
    Ok(match recipe {
        Recipe::Plain(name) => ckpt.get(name)?.to_vec(),
        Recipe::DenseTaps { name, oc, ic, k } => {
            let taps = k.0 * k.1;
            let w = tensor(ckpt, name, oc * ic * taps)?;
            // `[oc][ic][tap]` read as `[oc][tap][ic]`.
            (0..oc * taps * ic)
                .map(|i| {
                    let (o, rest) = (i / (taps * ic), i % (taps * ic));
                    let (tap, c) = (rest / ic, rest % ic);
                    w[(o * ic + c) * taps + tap]
                })
                .collect()
        }
        Recipe::EndPadded2To3 { name, oc, ic } => {
            let w = tensor(ckpt, name, oc * ic * 4)?;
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
            let w = tensor(ckpt, name, c * kernel.0 * kernel.1)?;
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
            let w = tensor(ckpt, name, ic * oc * 4)?;
            let mut out = vec![0.0; 4 * oc * ic];
            for c in 0..*ic {
                for o in 0..*oc {
                    for phase in 0..4 {
                        out[(phase * oc + o) * ic + c] = w[(c * oc + o) * 4 + phase];
                    }
                }
            }
            out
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
            let mut out = tensor(ckpt, name, rows * width)?.to_vec();
            out.resize(padded * width, *fill);
            out
        }
        Recipe::NormWeight(std) => (0..3)
            .flat_map(|o| (0..3).map(move |c| if o == c { 1.0 / std[o] } else { 0.0 }))
            .collect(),
        Recipe::NormBias { mean, std } => (0..3).map(|o| -mean[o] / std[o]).collect(),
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
    let mut out = Vec::with_capacity(plan.len());
    for weight in plan {
        let values = make(&weight.source, weight.len, ckpt)?;
        if values.len() != weight.len {
            let what = format!("{:?}", weight.source);
            let have = values.len();
            return Err(refuse(
                &what,
                format!("{have} values, the program declares {}", weight.len),
            ));
        }
        out.push(values);
    }
    Ok(out)
}
