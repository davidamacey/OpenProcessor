//! The weights of a lowered CLIP-family program, made from the checkpoint's tensors.
//!
//! The checkpoint stays as the converter wrote it (`PyTorch` layouts, the folded tower); a recipe
//! names the one tensor and the re-layout the program's step reads: the identity, a convolution's
//! taps moved to the kernels' layouts, a matrix transposed, the leading rows of a table, or zeros.

use gpu_nn::net::vit::{LayerNorm, Linear};
use gpu_nn::net::{BufferId, Program, ProgramInput, Step, View, WeightId};

use crate::arch::builder::{Builder, WeightPlan};
use crate::weights::{Checkpoint, LoadError};

/// How a weight of the program is made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Recipe {
    /// A checkpoint tensor as it is.
    Plain(String),
    /// `[oc][ic][k][k]` as `[oc][ky][kx][ic]`, the dense convolution kernel's layout.
    DenseTaps {
        /// The tensor.
        name: String,
        /// Output channels.
        oc: usize,
        /// Input channels.
        ic: usize,
        /// Kernel side.
        k: usize,
    },
    /// `[oc][1][k][k]` as `[ky * k + kx][oc]`, the depthwise kernel's layout.
    DepthwiseTaps {
        /// The tensor.
        name: String,
        /// Output channels.
        oc: usize,
        /// Kernel side.
        k: usize,
    },
    /// `[rows][cols]` as `[cols][rows]`: a projection stored input-major, as the linear step reads
    /// `[outputs][inputs]`.
    Transposed {
        /// The tensor.
        name: String,
        /// Rows of the stored matrix.
        rows: usize,
        /// Columns of the stored matrix.
        cols: usize,
    },
    /// The first `rows` rows of a `[_][width]` table.
    Head {
        /// The tensor.
        name: String,
        /// Rows kept.
        rows: usize,
        /// Row width.
        width: usize,
    },
    /// Zeros: the bias of a projection that has none.
    Zeros,
}

/// A lowered tower: the launches and the recipe of each weight, in [`gpu_nn::net::WeightId`] order.
#[derive(Debug, Clone, PartialEq)]
pub struct Lowered {
    /// The launches.
    pub program: Program,
    /// The weights the program reads.
    pub weights: Vec<WeightPlan<Recipe>>,
}

/// The conveniences of the CLIP-family lowerings over the shared builder.
impl Builder<Recipe> {
    /// A checkpoint tensor as it is.
    pub(crate) fn plain(&mut self, name: &str, len: usize) -> WeightId {
        self.weight(Recipe::Plain(name.to_owned()), len)
    }

    /// The gain and bias of the layer norm `prefix`.
    pub(crate) fn norm_params(&mut self, prefix: &str, width: usize) -> (WeightId, WeightId) {
        (
            self.plain(&format!("{prefix}.weight"), width),
            self.plain(&format!("{prefix}.bias"), width),
        )
    }

    /// `dst = src * W^T + b` with the tensors `{name}.weight` and `{name}.bias`.
    pub(crate) fn linear(
        &mut self,
        name: &str,
        (src, dst, residual): (View, View, Option<View>),
        rows: usize,
    ) {
        let weight = self.plain(&format!("{name}.weight"), dst.c * src.c);
        let bias = self.plain(&format!("{name}.bias"), dst.c);
        self.push(Step::Linear(Linear {
            src,
            dst,
            residual,
            weight,
            bias,
            rows,
        }));
    }

    /// A layer norm with the tensors of `prefix`.
    pub(crate) fn layer_norm(
        &mut self,
        prefix: &str,
        (src, dst): (View, View),
        rows: usize,
        eps: f32,
    ) {
        let (weight, bias) = self.norm_params(prefix, src.c);
        self.push(Step::LayerNorm(LayerNorm {
            src,
            dst,
            weight,
            bias,
            rows,
            eps,
        }));
    }

    /// The program fed `input` that answers `output`, and its weights.
    pub(crate) fn lowered(self, input: ProgramInput, output: BufferId) -> Lowered {
        let (program, weights) = self.finish(input, output);
        Lowered { program, weights }
    }
}

fn refuse(name: &str, reason: String) -> LoadError {
    LoadError::Tensor {
        name: name.to_owned(),
        reason,
    }
}

/// The values of `recipe`, checking the tensor holds the elements its shape says.
fn make(recipe: &Recipe, len: usize, ckpt: &Checkpoint) -> Result<Vec<f32>, LoadError> {
    let tensor = |name: &str, want: usize| -> Result<&[f32], LoadError> {
        let values = ckpt.get(name)?;
        if values.len() == want {
            Ok(values)
        } else {
            Err(refuse(
                name,
                format!("{} values, the recipe reads {want}", values.len()),
            ))
        }
    };
    Ok(match recipe {
        Recipe::Plain(name) => ckpt.get(name)?.to_vec(),
        Recipe::DenseTaps { name, oc, ic, k } => {
            let w = tensor(name, oc * ic * k * k)?;
            let mut out = vec![0.0; w.len()];
            for o in 0..*oc {
                for c in 0..*ic {
                    for tap in 0..k * k {
                        out[(o * k * k + tap) * ic + c] = w[(o * ic + c) * k * k + tap];
                    }
                }
            }
            out
        }
        Recipe::DepthwiseTaps { name, oc, k } => {
            let w = tensor(name, oc * k * k)?;
            let mut out = vec![0.0; w.len()];
            for o in 0..*oc {
                for tap in 0..k * k {
                    out[tap * oc + o] = w[o * k * k + tap];
                }
            }
            out
        }
        Recipe::Transposed { name, rows, cols } => {
            let w = tensor(name, rows * cols)?;
            (0..*cols)
                .flat_map(|c| (0..*rows).map(move |r| (r, c)))
                .map(|(r, c)| w[r * cols + c])
                .collect()
        }
        Recipe::Head { name, rows, width } => {
            let all = ckpt.get(name)?;
            if all.len() < rows * width || !all.len().is_multiple_of(*width) {
                return Err(refuse(
                    name,
                    format!("{} values for {rows} rows of {width}", all.len()),
                ));
            }
            all[..rows * width].to_vec()
        }
        Recipe::Zeros => vec![0.0; len],
    })
}

/// The weights of a program (a lowering's `weights`, in order).
///
/// # Errors
///
/// [`LoadError::Tensor`] for a tensor the program needs that the checkpoint lacks, a tensor of
/// another size than the recipe reads, or a built weight whose length is not the one the program
/// declared.
pub fn build(plan: &[WeightPlan<Recipe>], ckpt: &Checkpoint) -> Result<Vec<Vec<f32>>, LoadError> {
    plan.iter()
        .map(|weight| {
            let values = make(&weight.source, weight.len, ckpt)?;
            if values.len() == weight.len {
                Ok(values)
            } else {
                Err(refuse(
                    &format!("{:?}", weight.source),
                    format!(
                        "{} values, the program declares {}",
                        values.len(),
                        weight.len
                    ),
                ))
            }
        })
        .collect()
}
