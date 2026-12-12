//! How each weight of a lowered program is made from the checkpoint.
//!
//! The checkpoint stays as the converter wrote it (`PyTorch` layouts, the folded network); a recipe
//! names the one tensor and the re-layout the program's step reads.

use crate::builder::WeightPlan;
use gpu_runtime::checkpoint::{build_weights, layout};

use crate::weights::{Checkpoint, LoadError};

/// How a weight of the program is made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Recipe {
    /// A checkpoint tensor as it is (a bias, a slope vector, a channel scale).
    Plain(String),
    /// A checkpoint tensor followed by zeros up to `rows` values (a bias or a vector of a layer whose
    /// channels are padded to a multiple of 8).
    Padded {
        /// The tensor.
        name: String,
        /// The values the weight holds.
        rows: usize,
    },
    /// `[oc][ic][k][k]` as `[rows][ky][kx][wc]`, the dense convolution kernel's layout; the input
    /// channels past `ic` and the output rows past `oc` are zero.
    DenseTaps {
        /// The tensor.
        name: String,
        /// Output channels, input channels, kernel side and the weights' input-channel stride (at
        /// least the input channels).
        shape: (usize, usize, usize, usize),
        /// Output rows, at least the output channels.
        rows: usize,
    },
    /// A 1 x 1 convolution `[oc][ic][1][1]` after a 2 x 2 average pool, as one 2 x 2 convolution at
    /// stride 2: every tap is the weight over four, `[oc][2][2][wc]`.
    PooledTaps {
        /// The tensor.
        name: String,
        /// Output channels, input channels and the weights' input-channel stride (at least the
        /// input channels).
        shape: (usize, usize, usize),
        /// Output rows, at least the output channels.
        rows: usize,
    },
    /// The blur weights `[9][c]` of the max-blur step that make it a 2 x 2 max pool at stride 2:
    /// the first tap is one, the rest zero.
    PoolTap {
        /// Channels.
        c: usize,
    },
    /// The values of each recipe one after the other: the weights of sibling convolutions joined along
    /// the output channels (every output row is independent, so each part keeps its own values).
    Join(Vec<Self>),
    /// `[n][c][h][w]` as `[n][h][w][c_mem]`: a classifier over a map, flattened in the layout the map
    /// has in memory (its channels padded with zeros to `c_mem`).
    MapRows {
        /// The tensor.
        name: String,
        /// Outputs.
        n: usize,
        /// Map channels and the channels the map has in memory.
        c: (usize, usize),
        /// Map height and width.
        hw: (usize, usize),
    },
}

/// The values of `recipe`.
fn make(recipe: &Recipe, ckpt: &Checkpoint) -> Result<Vec<f32>, LoadError> {
    Ok(match recipe {
        Recipe::Plain(name) => ckpt.get(name)?.to_vec(),
        Recipe::Padded { name, rows } => {
            let mut out = ckpt.get(name)?.to_vec();
            out.resize(*rows, 0.0);
            out
        }
        Recipe::DenseTaps {
            name,
            shape: (oc, ic, k, wc),
            rows,
        } => {
            let mut out =
                layout::dense_taps(ckpt.exact(name, oc * ic * k * k)?, (*oc, *ic, k * k), *wc);
            out.resize(rows * k * k * wc, 0.0);
            out
        }
        Recipe::PooledTaps {
            name,
            shape: (oc, ic, wc),
            rows,
        } => {
            let w = ckpt.exact(name, oc * ic)?;
            let mut out = vec![0.0; rows * 4 * wc];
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
        Recipe::Join(parts) => {
            let mut out = Vec::new();
            for part in parts {
                out.extend(make(part, ckpt)?);
            }
            out
        }
        Recipe::MapRows {
            name,
            n,
            c: (c, c_mem),
            hw,
        } => {
            let pixels = hw.0 * hw.1;
            let w = ckpt.exact(name, n * c * pixels)?;
            let mut out = vec![0.0; n * pixels * c_mem];
            for o in 0..*n {
                for ch in 0..*c {
                    for p in 0..pixels {
                        out[(o * pixels + p) * c_mem + ch] = w[(o * c + ch) * pixels + p];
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
    build_weights(plan, |w| (&w.recipe, w.len), |recipe, _| make(recipe, ckpt))
}
