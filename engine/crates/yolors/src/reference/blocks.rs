//! The blocks of `nn/modules/block.py` and `conv.py` as functions of named checkpoint tensors.
//! A block's attributes (`shortcut` and the like) are explicit; its channel counts come from the
//! shapes of its tensors, as the live modules' do.

use super::ops::{Act, add, attention_core, channels, concat, conv2d, maxpool5};
use super::tensor::{Tensor, Weights};

/// How a `C3k2`'s inner blocks are built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum C3k2Mode {
    /// A bottleneck with hidden ratio 0.5.
    Bottleneck,
    /// A `C3k` of two bottlenecks.
    C3k,
    /// A bottleneck then a `PSABlock`.
    Attn,
}

/// A block and its attributes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockKind {
    /// `Conv`/`DWConv`: a convolution (groups from the weight), `SiLU` when `silu`.
    Conv {
        /// The stride.
        stride: usize,
        /// `SiLU` after the convolution.
        silu: bool,
    },
    /// `Bottleneck` with `add` the shortcut.
    Bottleneck {
        /// The input is added to the output.
        add: bool,
    },
    /// `C2` of `n` bottlenecks (hidden ratio 1).
    C2 {
        /// Inner blocks.
        n: usize,
        /// The bottlenecks add their input.
        shortcut: bool,
    },
    /// `C2f` of `n` bottlenecks (hidden ratio 1).
    C2f {
        /// Inner blocks.
        n: usize,
        /// The bottlenecks add their input.
        shortcut: bool,
    },
    /// `C3` of `n` bottlenecks (a 1x1 and a 3x3 convolution, hidden ratio 1).
    C3 {
        /// Inner blocks.
        n: usize,
        /// The bottlenecks add their input.
        shortcut: bool,
    },
    /// `C3k` of `n` bottlenecks (kernel 3, hidden ratio 1).
    C3k {
        /// Inner blocks.
        n: usize,
    },
    /// `C3k2`.
    C3k2 {
        /// Inner blocks.
        n: usize,
        /// The inner block kind.
        mode: C3k2Mode,
    },
    /// `SPPF` with `add` the shortcut.
    Sppf {
        /// The input is added to the output.
        add: bool,
        /// `cv1` has the `SiLU` activation (YOLO11's SPPF; YOLO26's has none).
        silu: bool,
    },
    /// `Attention` with `heads`.
    Attention {
        /// Heads.
        heads: usize,
    },
    /// `PSABlock`.
    PsaBlock {
        /// Heads.
        heads: usize,
    },
    /// `C2PSA` of `n` blocks.
    C2psa {
        /// Blocks.
        n: usize,
    },
}

/// A block, ready to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Block {
    /// The kind and its attributes.
    pub kind: BlockKind,
}

/// A `Conv` module: its folded convolution and activation. Groups follow the weight's shape.
fn conv(w: &Weights, name: &str, x: &Tensor, (stride, silu): (usize, bool)) -> Tensor {
    let weight = w.get(&format!("{name}.conv.weight"));
    let bias = w.get(&format!("{name}.conv.bias"));
    let groups = x.dims().1 / weight.shape[1];
    conv2d(
        x,
        weight,
        bias,
        (stride, groups),
        if silu { Act::Silu } else { Act::None },
    )
}

fn bottleneck(w: &Weights, name: &str, x: &Tensor, add_shortcut: bool) -> Tensor {
    let y = conv(
        w,
        &format!("{name}.cv2"),
        &conv(w, &format!("{name}.cv1"), x, (1, true)),
        (1, true),
    );
    if add_shortcut && y.shape == x.shape {
        add(x, &y)
    } else {
        y
    }
}

fn c3k(w: &Weights, name: &str, x: &Tensor, (n, shortcut): (usize, bool)) -> Tensor {
    let mut a = conv(w, &format!("{name}.cv1"), x, (1, true));
    for i in 0..n {
        a = bottleneck(w, &format!("{name}.m.{i}"), &a, shortcut);
    }
    let b = conv(w, &format!("{name}.cv2"), x, (1, true));
    conv(w, &format!("{name}.cv3"), &concat(&[&a, &b]), (1, true))
}

fn attention(w: &Weights, name: &str, x: &Tensor, heads: usize) -> Tensor {
    let dim = x.dims().1;
    let (head_dim, key_dim) = (dim / heads, dim / heads / 2);
    let qkv = conv(w, &format!("{name}.qkv"), x, (1, false));
    let (ctx, v) = attention_core(&qkv, (heads, key_dim, head_dim));
    let pe = conv(w, &format!("{name}.pe"), &v, (1, false));
    conv(w, &format!("{name}.proj"), &add(&ctx, &pe), (1, false))
}

fn psa_block(w: &Weights, name: &str, x: &Tensor, heads: usize) -> Tensor {
    let x = add(x, &attention(w, &format!("{name}.attn"), x, heads));
    let ffn = conv(
        w,
        &format!("{name}.ffn.1"),
        &conv(w, &format!("{name}.ffn.0"), &x, (1, true)),
        (1, false),
    );
    add(&x, &ffn)
}

/// The inner block `i` of a `C3k2`/`C2f`.
fn inner(
    w: &Weights,
    name: &str,
    x: &Tensor,
    (mode, shortcut): (Option<C3k2Mode>, bool),
) -> Tensor {
    match mode {
        None | Some(C3k2Mode::Bottleneck) => bottleneck(w, name, x, shortcut),
        Some(C3k2Mode::C3k) => c3k(w, name, x, (2, true)),
        Some(C3k2Mode::Attn) => {
            let b = bottleneck(w, &format!("{name}.0"), x, true);
            psa_block(w, &format!("{name}.1"), &b, (x.dims().1 / 64).max(1))
        }
    }
}

fn c2(w: &Weights, name: &str, x: &Tensor, (n, shortcut): (usize, bool)) -> Tensor {
    let y = conv(w, &format!("{name}.cv1"), x, (1, true));
    let c = y.dims().1 / 2;
    let mut a = channels(&y, 0, c);
    for i in 0..n {
        a = bottleneck(w, &format!("{name}.m.{i}"), &a, shortcut);
    }
    let b = channels(&y, c, c);
    conv(w, &format!("{name}.cv2"), &concat(&[&a, &b]), (1, true))
}

fn c2f(
    w: &Weights,
    name: &str,
    x: &Tensor,
    (n, mode, shortcut): (usize, Option<C3k2Mode>, bool),
) -> Tensor {
    let y = conv(w, &format!("{name}.cv1"), x, (1, true));
    let c = y.dims().1 / 2;
    let mut parts = vec![channels(&y, 0, c), channels(&y, c, c)];
    for i in 0..n {
        let next = inner(
            w,
            &format!("{name}.m.{i}"),
            parts.last().unwrap_or(&y),
            (mode, shortcut),
        );
        parts.push(next);
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    conv(w, &format!("{name}.cv2"), &concat(&refs), (1, true))
}

fn sppf(w: &Weights, name: &str, x: &Tensor, (add_shortcut, silu): (bool, bool)) -> Tensor {
    let mut ys = vec![conv(w, &format!("{name}.cv1"), x, (1, silu))];
    for _ in 0..3 {
        let next = maxpool5(&ys[ys.len() - 1]);
        ys.push(next);
    }
    let refs: Vec<&Tensor> = ys.iter().collect();
    let y = conv(w, &format!("{name}.cv2"), &concat(&refs), (1, true));
    if add_shortcut { add(&y, x) } else { y }
}

fn c2psa(w: &Weights, name: &str, x: &Tensor, n: usize) -> Tensor {
    let y = conv(w, &format!("{name}.cv1"), x, (1, true));
    let c = y.dims().1 / 2;
    let a = channels(&y, 0, c);
    let mut b = channels(&y, c, c);
    for i in 0..n {
        b = psa_block(w, &format!("{name}.m.{i}"), &b, (c / 64).max(1));
    }
    conv(w, &format!("{name}.cv2"), &concat(&[&a, &b]), (1, true))
}

impl Block {
    /// Runs the block named `name` (its tensors are `<name>.cv1.conv.weight`, ...) on `x`.
    #[must_use]
    pub fn forward(&self, w: &Weights, name: &str, x: &Tensor) -> Tensor {
        match self.kind {
            BlockKind::Conv { stride, silu } => conv(w, name, x, (stride, silu)),
            BlockKind::Bottleneck { add } => bottleneck(w, name, x, add),
            BlockKind::C2 { n, shortcut } => c2(w, name, x, (n, shortcut)),
            BlockKind::C2f { n, shortcut } => c2f(w, name, x, (n, None, shortcut)),
            BlockKind::C3 { n, shortcut } => c3k(w, name, x, (n, shortcut)),
            BlockKind::C3k { n } => c3k(w, name, x, (n, true)),
            BlockKind::C3k2 { n, mode } => c2f(w, name, x, (n, Some(mode), true)),
            BlockKind::Sppf { add, silu } => sppf(w, name, x, (add, silu)),
            BlockKind::Attention { heads } => attention(w, name, x, heads),
            BlockKind::PsaBlock { heads } => psa_block(w, name, x, heads),
            BlockKind::C2psa { n } => c2psa(w, name, x, n),
        }
    }
}
