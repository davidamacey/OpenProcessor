//! The weights of a lowered CLIP-family program, made from the checkpoint's tensors.
//!
//! The checkpoint stays as the converter wrote it (`PyTorch` layouts, the folded tower); a recipe
//! names the one tensor and the re-layout the program's step reads: the identity, a convolution's
//! taps moved to the kernels' layouts, a matrix transposed, the leading rows of a table, or zeros.

use gpu_nn::net::Program;

use crate::builder::Builder;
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

impl From<String> for Recipe {
    fn from(name: String) -> Self {
        Self::Plain(name)
    }
}

/// One weight of the program: its recipe and its element count (which the program declares).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightPlan {
    /// How it is made.
    pub source: Recipe,
    /// Elements.
    pub len: usize,
}

/// A lowered tower: the launches and the recipe of each weight, in [`gpu_nn::net::WeightId`] order.
#[derive(Debug, Clone, PartialEq)]
pub struct Lowered {
    /// The launches.
    pub program: Program,
    /// The weights the program reads.
    pub weights: Vec<WeightPlan>,
}

impl Lowered {
    /// The program of a finished builder and its output buffer.
    pub(crate) fn of(
        b: Builder<Recipe>,
        input: gpu_nn::net::ProgramInput,
        output: gpu_nn::net::BufferId,
    ) -> Self {
        Self {
            program: Program {
                buffers: b.buffers,
                weights: b.descs,
                steps: b.steps,
                input,
                output,
            },
            weights: b
                .weights
                .into_iter()
                .map(|(source, len)| WeightPlan { source, len })
                .collect(),
        }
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
pub fn build(plan: &[WeightPlan], ckpt: &Checkpoint) -> Result<Vec<Vec<f32>>, LoadError> {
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
