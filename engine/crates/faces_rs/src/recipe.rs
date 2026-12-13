//! How each weight of a lowered program is made from the checkpoint.
//!
//! The checkpoint stays as the converter wrote it (`PyTorch` layouts, the folded network); a recipe
//! names the one tensor and the re-layout the program's step reads.

use crate::builder::WeightPlan;
use gpu_runtime::checkpoint::{build_weights, layout};

use crate::weights::{Checkpoint, LoadError};

/// A real factor held as its bits, so a [`Recipe`] stays `Eq` and `Hash`-able.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Factor(u64);

impl Factor {
    /// No scaling.
    pub const ONE: Self = Self(0x3FF0_0000_0000_0000);

    /// The factor `v`.
    #[must_use]
    pub fn new(v: f64) -> Self {
        Self(v.to_bits())
    }

    /// The factor's value.
    #[must_use]
    pub fn get(self) -> f64 {
        f64::from_bits(self.0)
    }
}

/// A TFLite `CONV_2D` filter `[oc][k][k][ic]` (OHWI) of a square kernel, as the dense kernel's
/// `[rows][ky][kx][wc]`: output rows `first..first + count`, input channels past `ic` and rows past
/// `count` zero, every tap times `scale`, and with `turn` the kernel turned 180 degrees (tap `(ky, kx)`
/// reads `(k - 1 - ky, k - 1 - kx)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ohwi {
    /// The tensor.
    pub name: String,
    /// The first output row taken and how many.
    pub rows: (usize, usize),
    /// Kernel side and input channels of the tensor.
    pub k: usize,
    /// Input channels of the tensor.
    pub ic: usize,
    /// The weights' input-channel stride, at least `ic`.
    pub wc: usize,
    /// Output rows the program's weight has, at least `rows.1`.
    pub out_rows: usize,
    /// Whether the kernel is turned.
    pub turn: bool,
    /// The factor on every tap.
    pub scale: Factor,
}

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
    /// A TFLite convolution filter, see [`Ohwi`].
    Ohwi(Ohwi),
    /// A TFLite depthwise filter `[1][k][k][c]` as `[ky * k + kx][c]`, turned 180 degrees with `turn`.
    Depth {
        /// The tensor.
        name: String,
        /// Kernel side.
        k: usize,
        /// Channels.
        c: usize,
        /// Whether the kernel is turned.
        turn: bool,
    },
    /// Values `first..first + len` of a vector tensor followed by zeros up to `rows`.
    Slice {
        /// The tensor.
        name: String,
        /// The first value.
        first: usize,
        /// Values taken.
        len: usize,
        /// Values the weight holds.
        rows: usize,
    },
    /// A 1 x 1 filter `[n][1][1][k]` as the product weight `[rows][cols]`: its `n` rows of `k` values,
    /// zeros after, every value times `scale`.
    Matrix {
        /// The tensor.
        name: String,
        /// Rows and columns of the tensor.
        shape: (usize, usize),
        /// Rows and columns of the weight, at least the tensor's.
        padded: (usize, usize),
        /// The factor on every value.
        scale: Factor,
    },
    /// This many zeros.
    Zeros(usize),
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
        Recipe::Ohwi(o) => ohwi(o, ckpt)?,
        Recipe::Depth { name, k, c, turn } => depth(ckpt.exact(name, k * k * c)?, (*k, *c), *turn),
        Recipe::Slice {
            name,
            first,
            len,
            rows,
        } => slice(name, ckpt.get(name)?, (*first, *len), *rows)?,
        Recipe::Matrix {
            name,
            shape,
            padded,
            scale,
        } => matrix(
            ckpt.exact(name, shape.0 * shape.1)?,
            (*shape, *padded),
            *scale,
        ),
        Recipe::Zeros(n) => vec![0.0; *n],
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

fn depth(w: &[f32], (k, c): (usize, usize), turn: bool) -> Vec<f32> {
    let mut out = vec![0.0; k * k * c];
    for tap in 0..k * k {
        let src = if turn { k * k - 1 - tap } else { tap };
        out[tap * c..(tap + 1) * c].copy_from_slice(&w[src * c..(src + 1) * c]);
    }
    out
}

fn slice(
    name: &str,
    w: &[f32],
    (first, len): (usize, usize),
    rows: usize,
) -> Result<Vec<f32>, LoadError> {
    let mut out = w
        .get(first..first + len)
        .ok_or_else(|| LoadError::tensor(name, format!("no values {first}..{}", first + len)))?
        .to_vec();
    out.resize(rows, 0.0);
    Ok(out)
}

fn matrix(
    w: &[f32],
    ((n, k), (rows, cols)): ((usize, usize), (usize, usize)),
    scale: Factor,
) -> Vec<f32> {
    let mut out = vec![0.0; rows * cols];
    for o in 0..n {
        for i in 0..k {
            out[o * cols + i] = (f64::from(w[o * k + i]) * scale.get()) as f32;
        }
    }
    out
}

fn ohwi(o: &Ohwi, ckpt: &Checkpoint) -> Result<Vec<f32>, LoadError> {
    let (first, count) = o.rows;
    let w = ckpt.get(&o.name)?;
    let total = w.len() / (o.k * o.k * o.ic).max(1);
    if w.len() != total * o.k * o.k * o.ic || first + count > total {
        return Err(LoadError::tensor(
            &o.name,
            format!(
                "{} values for rows {first}..{} of [oc][{k}][{k}][{ic}]",
                w.len(),
                first + count,
                k = o.k,
                ic = o.ic
            ),
        ));
    }
    let mut out = vec![0.0; o.out_rows * o.k * o.k * o.wc];
    for r in 0..count {
        for ky in 0..o.k {
            for kx in 0..o.k {
                let (sy, sx) = if o.turn {
                    (o.k - 1 - ky, o.k - 1 - kx)
                } else {
                    (ky, kx)
                };
                for c in 0..o.ic {
                    let v = w[(((first + r) * o.k + sy) * o.k + sx) * o.ic + c];
                    out[((r * o.k + ky) * o.k + kx) * o.wc + c] =
                        (f64::from(v) * o.scale.get()) as f32;
                }
            }
        }
    }
    Ok(out)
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
