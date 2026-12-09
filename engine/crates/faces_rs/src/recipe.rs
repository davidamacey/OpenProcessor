//! How each weight of a lowered program is made from the checkpoint.
//!
//! The checkpoint stays as the converter wrote it (`PyTorch` layouts, the folded network); a recipe
//! names the one tensor and the re-layout the program's step reads.

use crate::builder::WeightPlan;
use crate::weights::{Checkpoint, LoadError};

/// How a weight of the program is made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Recipe {
    /// A checkpoint tensor as it is (a bias, a slope vector, a channel scale).
    Plain(String),
    /// `[oc][ic][k][k]` as `[oc][ky][kx][wc]`, the dense convolution kernel's layout; the input
    /// channels past `ic` are zero.
    DenseTaps {
        /// The tensor.
        name: String,
        /// Output channels.
        oc: usize,
        /// Input channels.
        ic: usize,
        /// Kernel side.
        k: usize,
        /// The weights' input-channel stride, at least `ic`.
        wc: usize,
    },
    /// A 1 x 1 convolution `[oc][ic][1][1]` after a 2 x 2 average pool, as one 2 x 2 convolution at
    /// stride 2: every tap is the weight over four, `[oc][2][2][wc]`.
    PooledTaps {
        /// The tensor.
        name: String,
        /// Output channels.
        oc: usize,
        /// Input channels.
        ic: usize,
        /// The weights' input-channel stride, at least `ic`.
        wc: usize,
    },
    /// The blur weights `[9][c]` of the max-blur step that make it a 2 x 2 max pool at stride 2:
    /// the first tap is one, the rest zero.
    PoolTap {
        /// Channels.
        c: usize,
    },
    /// `[n][c][h][w]` as `[n][h][w][c]`: a classifier over a map, flattened in the layout the map
    /// has in memory.
    MapRows {
        /// The tensor.
        name: String,
        /// Outputs.
        n: usize,
        /// Map channels.
        c: usize,
        /// Map height and width.
        hw: (usize, usize),
    },
}

fn refuse(name: &str, reason: String) -> LoadError {
    LoadError::Tensor {
        name: name.to_owned(),
        reason,
    }
}

/// The tensor `name` of `ckpt`, which must hold `want` values.
fn exact<'a>(ckpt: &'a Checkpoint, name: &str, want: usize) -> Result<&'a [f32], LoadError> {
    let values = ckpt.get(name)?;
    if values.len() != want {
        return Err(refuse(
            name,
            format!("{} values, the recipe reads {want}", values.len()),
        ));
    }
    Ok(values)
}

/// The values of `recipe`.
fn make(recipe: &Recipe, ckpt: &Checkpoint) -> Result<Vec<f32>, LoadError> {
    Ok(match recipe {
        Recipe::Plain(name) => ckpt.get(name)?.to_vec(),
        Recipe::DenseTaps {
            name,
            oc,
            ic,
            k,
            wc,
        } => {
            let w = exact(ckpt, name, oc * ic * k * k)?;
            let mut out = vec![0.0; oc * k * k * wc];
            for o in 0..*oc {
                for c in 0..*ic {
                    for tap in 0..k * k {
                        out[(o * k * k + tap) * wc + c] = w[(o * ic + c) * k * k + tap];
                    }
                }
            }
            out
        }
        Recipe::PooledTaps { name, oc, ic, wc } => {
            let w = exact(ckpt, name, oc * ic)?;
            let mut out = vec![0.0; oc * 4 * wc];
            for o in 0..*oc {
                for tap in 0..4 {
                    for c in 0..*ic {
                        out[(o * 4 + tap) * wc + c] = w[o * ic + c] / 4.0;
                    }
                }
            }
            out
        }
        Recipe::PoolTap { c } => {
            let mut out = vec![0.0; 9 * c];
            out[..*c].fill(1.0);
            out
        }
        Recipe::MapRows { name, n, c, hw } => {
            let pixels = hw.0 * hw.1;
            let w = exact(ckpt, name, n * c * pixels)?;
            let mut out = vec![0.0; w.len()];
            for o in 0..*n {
                for ch in 0..*c {
                    for p in 0..pixels {
                        out[(o * pixels + p) * c + ch] = w[(o * c + ch) * pixels + p];
                    }
                }
            }
            out
        }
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
    let mut weights = Vec::with_capacity(plan.len());
    for entry in plan {
        let values = make(&entry.recipe, ckpt)?;
        if values.len() != entry.len {
            return Err(refuse(
                &format!("{:?}", entry.recipe),
                format!(
                    "{} values, the program declares {}",
                    values.len(),
                    entry.len
                ),
            ));
        }
        weights.push(values);
    }
    Ok(weights)
}
