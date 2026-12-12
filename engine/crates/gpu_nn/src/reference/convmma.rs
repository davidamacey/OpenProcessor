//! Host side of the `convmma` area (card P2.3, kernels K1 and K7): the FP16 tensor-core
//! convolution, the attention's two forms and the value transpose, as the device kernels of
//! `engine/kernels/op-nn-kernels/src/convmma/` compute them.
//!
//! The oracle of rung 2 is the f64 body of [`super::conv`] and [`super::yolo`] on the same FP16
//! values (an FP16 value is exact in f64). What is emulated here is what the oracle cannot show:
//!
//! - an `mma.m16n8k16` adds 16 products (each exact in FP32: an FP16 times an FP16 has at most 22
//!   significant bits) to its FP32 accumulator; PTX does not state the internal order or width, so
//!   the emulation sums the 16 products exactly and rounds the sum into the accumulator once. The
//!   accumulator walks `K` in slices of 16 in flat `(ky, kx, ci)` order, a slice never crossing the
//!   end of `K` (the device's zero padding adds exact zeros);
//! - the epilogue is `act(acc * alpha + bias) + residual` in FP32 with one rounding to FP16 on the
//!   store; a device that contracts `acc * alpha + bias` into one fused operation may differ by
//!   one FP32 rounding, which the GPU leg measures;
//! - the fused attention's online softmax, with `p` rounded to FP16 before `P V` and the sum `l`
//!   kept in FP32 from the unrounded `p`, as the kernel does.

use half::f16;

use super::conv::Residual;
use super::emulate;
use super::storage::Storage;
use super::yolo::AttnOut;
use crate::shape::{Activation, AttnShape, ConvShape, Layout, MapShape};

/// Keys per tile of the fused attention (`ATTN_KEY_TILE` of the device source).
pub const KEY_TILE: usize = 64;

/// The kernel's launch geometry for one convolution, in the device's units.
#[derive(Debug, Clone, Copy)]
pub struct Geometry {
    /// The convolution.
    pub shape: ConvShape,
    /// The weights' input-channel stride (a multiple of 8, at least `c_in`).
    pub wc: usize,
    /// Elements between two weight rows (`k * k * wc` for a plain convolution).
    pub w_stride: usize,
    /// Input strides of one group `z`: `z * src_z` elements on, plus the layout.
    pub src: Layout,
    /// Elements between the inputs of two groups.
    pub src_z: usize,
    /// Elements between the weight matrices of two groups.
    pub w_z: usize,
    /// Output strides.
    pub dst: Layout,
    /// Elements between the outputs of two groups.
    pub dst_z: usize,
    /// Groups (`gridDim.z`): 1 for a convolution.
    pub groups: usize,
}

/// The operands of [`conv_into`].
#[derive(Debug, Clone, Copy)]
pub struct MmaOperands<'a> {
    /// The input, FP16.
    pub src: &'a [f16],
    /// Weights `[row][k]`, FP16, rows `w_stride` apart.
    pub weight: &'a [f16],
    /// One FP32 bias per output channel.
    pub bias: &'a [f32],
    /// The activation after the bias.
    pub act: Activation,
    /// Scales the accumulator before the bias (1 for a convolution).
    pub alpha: f32,
    /// An optional residual (one group only).
    pub residual: Option<Residual<'a, f16>>,
    /// A per-channel `PReLU` slope applied to the result rounded to FP16 (the fused epilogue of
    /// `ACT_PRELU`); needs `act` [`Activation::None`] and no residual.
    pub slope: Option<&'a [f32]>,
}

/// One `mma.m16n8k16`'s contribution folded into `acc`: the 16 exact products summed, rounded
/// into the FP32 accumulator once.
fn mma(acc: f32, products: impl Iterator<Item = f64>) -> f32 {
    (f64::from(acc) + products.sum::<f64>()) as f32
}

/// The accumulator of one output element: `K = k * k * wc` flat products in slices of 16.
fn accumulate(
    g: &Geometry,
    op: &MmaOperands<'_>,
    z: usize,
    (n, y, x, o): (usize, usize, usize, usize),
) -> f32 {
    let s = &g.shape;
    let k_total = s.k * s.k * g.wc;
    let product = |t: usize| -> f64 {
        let (tap, ci) = (t / g.wc, t % g.wc);
        let (ky, kx) = (tap / s.k, tap % s.k);
        let iy = (y * s.stride + ky).checked_sub(s.pad).filter(|v| *v < s.h);
        let ix = (x * s.stride + kx).checked_sub(s.pad).filter(|v| *v < s.w);
        match (iy, ix) {
            (Some(iy), Some(ix)) if ci < s.c_in => {
                let a = op.src[z * g.src_z + g.src.at(n, iy * s.w + ix, ci)];
                let b = op.weight[z * g.w_z + o * g.w_stride + t];
                f64::from(a.to_f32()) * f64::from(b.to_f32())
            }
            _ => 0.0,
        }
    };
    (0..k_total.div_ceil(16)).fold(0.0f32, |acc, slice| {
        mma(
            acc,
            (slice * 16..(slice * 16 + 16).min(k_total)).map(product),
        )
    })
}

/// The `PReLU` of one FP16 value: a negative value times the FP32 slope rounded once, any other
/// value as it is (what `convmma_prelu_f16` does to the stored convolution result).
fn prelu_of(x: f16, slope: f32) -> f16 {
    if x.to_f32() < 0.0 {
        f16::store(x.to_f32() * slope)
    } else {
        x
    }
}

/// The convolution as the kernel computes it, written through `dst`'s layout: element `(n, pixel,
/// o)` of group `z` is at `z * dst_z + dst.at(n, pixel, o)`.
///
/// # Panics
///
/// On a degenerate shape or operands shorter than the geometry reads (the launcher checks both).
pub fn conv_into(dst: &mut [f16], g: &Geometry, op: &MmaOperands<'_>) {
    let (oh, ow) = g
        .shape
        .out_size()
        .unwrap_or_else(|e| panic!("conv shape: {e}"));
    for z in 0..g.groups {
        for n in 0..g.shape.batch {
            for y in 0..oh {
                for x in 0..ow {
                    for o in 0..g.shape.c_out {
                        let acc = accumulate(g, op, z, (n, y, x, o));
                        let pixel = y * ow + x;
                        let sum = acc * op.alpha + op.bias[o];
                        if let Some(slope) = op.slope {
                            assert!(
                                op.act == Activation::None && op.residual.is_none(),
                                "a PReLU epilogue has no activation or residual"
                            );
                            dst[z * g.dst_z + g.dst.at(n, y * ow + x, o)] =
                                prelu_of(f16::store(sum), slope[o]);
                            continue;
                        }
                        let residual = op
                            .residual
                            .as_ref()
                            .map(|r| r.data[r.layout.at(n, pixel, o)].to_f32());
                        let v = match (residual, op.act) {
                            (Some(r), Activation::ReluAfterResidual) => {
                                super::conv::activate(sum + r, Activation::Relu)
                            }
                            (Some(r), act) => super::conv::activate(sum, act) + r,
                            (None, Activation::ReluAfterResidual) => {
                                super::conv::activate(sum, Activation::Relu)
                            }
                            (None, act) => super::conv::activate(sum, act),
                        };
                        dst[z * g.dst_z + g.dst.at(n, pixel, o)] = f16::store(v);
                    }
                }
            }
        }
    }
}

/// A plain convolution: dense output `[batch][oh][ow][c_out]`, weights `[oc][ky][kx][wc]`.
///
/// # Panics
///
/// As [`conv_into`].
pub fn conv(
    shape: &ConvShape,
    wc: usize,
    src: (&[f16], Layout),
    weight: &[f16],
    bias: &[f32],
    act: Activation,
    residual: Option<Residual<'_, f16>>,
) -> Vec<f16> {
    let (oh, ow) = shape
        .out_size()
        .unwrap_or_else(|e| panic!("conv shape: {e}"));
    let g = Geometry {
        shape: *shape,
        wc,
        w_stride: shape.k * shape.k * wc,
        src: src.1,
        src_z: 0,
        w_z: 0,
        dst: Layout::dense(oh, ow, shape.c_out),
        dst_z: 0,
        groups: 1,
    };
    let mut out = vec![f16::ZERO; shape.batch * oh * ow * shape.c_out];
    conv_into(
        &mut out,
        &g,
        &MmaOperands {
            src: src.0,
            weight,
            bias,
            act,
            alpha: 1.0,
            residual,
            slope: None,
        },
    );
    out
}

/// `vt[image][head][c][token]` from the fused `qkv` map (`convmma_vtrans_f16`).
pub fn vtrans(shape: &AttnShape, qkv: &[f16], layout: Layout) -> Vec<f16> {
    let AttnShape {
        batch,
        tokens,
        heads,
        key_dim: kd,
        head_dim: hd,
        ..
    } = *shape;
    let span = 2 * kd + hd;
    let mut out = Vec::with_capacity(batch * heads * hd * tokens);
    for n in 0..batch {
        for head in 0..heads {
            for c in 0..hd {
                for t in 0..tokens {
                    out.push(qkv[layout.at(n, t, head * span + 2 * kd + c)]);
                }
            }
        }
    }
    out
}

/// Attention arm A: the scores and `P V` as two [`conv_into`] calls over strided views of the
/// `qkv` map (the stride trick: a head's keys are the weight rows, read in place), the row softmax
/// of the `norm` area in between. Dense `[batch][tokens][heads * head_dim]` context and values.
///
/// # Panics
///
/// When `tokens` or `key_dim` is not a multiple of 8 (the device path's alignment rule).
pub fn attn_gemm(shape: &AttnShape, qkv: &[f16], layout: Layout) -> AttnOut<f16> {
    let AttnShape {
        batch,
        tokens: n,
        heads,
        key_dim: kd,
        head_dim: hd,
        scale,
    } = *shape;
    assert!(
        n % 8 == 0 && kd % 8 == 0,
        "the stride trick needs tokens and key_dim in multiples of 8"
    );
    let span = 2 * kd + hd;
    let vt = vtrans(shape, qkv, layout);
    let zero_bias = vec![0.0f32; n.max(hd)];
    let mut ctx = vec![f16::ZERO; batch * n * heads * hd];
    for img in 0..batch {
        // Scores of every head: M = n queries, N = n keys, K = key_dim; Q rows at the head's
        // channels, K rows read in place `layout.pix` apart.
        let scores_shape = ConvShape {
            batch: 1,
            h: n,
            w: 1,
            c_in: kd,
            c_out: n,
            k: 1,
            stride: 1,
            pad: 0,
        };
        let q_at = img * layout.img;
        let g = Geometry {
            shape: scores_shape,
            wc: kd,
            w_stride: layout.pix,
            src: Layout {
                pix: layout.pix,
                img: 0,
            },
            src_z: span,
            w_z: span,
            dst: Layout::dense(n, 1, n),
            dst_z: n * n,
            groups: heads,
        };
        let mut p = vec![f16::ZERO; heads * n * n];
        conv_into(
            &mut p,
            &g,
            &MmaOperands {
                src: &qkv[q_at..],
                weight: &qkv[q_at + kd..],
                bias: &zero_bias,
                act: Activation::None,
                alpha: scale,
                residual: None,
                slope: None,
            },
        );
        let p = emulate::softmax(&p, n);
        // P V: M = n, N = head_dim, K = n; B rows are V^T rows (`vt`), written at the head's
        // channels of the context.
        let ctx_shape = ConvShape {
            batch: 1,
            h: n,
            w: 1,
            c_in: n,
            c_out: hd,
            k: 1,
            stride: 1,
            pad: 0,
        };
        let g = Geometry {
            shape: ctx_shape,
            wc: n,
            w_stride: n,
            src: Layout { pix: n, img: 0 },
            src_z: n * n,
            w_z: hd * n,
            dst: Layout {
                pix: heads * hd,
                img: 0,
            },
            dst_z: hd,
            groups: heads,
        };
        let image = &mut ctx[img * n * heads * hd..(img + 1) * n * heads * hd];
        conv_into(
            image,
            &g,
            &MmaOperands {
                src: &p,
                weight: &vt[img * heads * hd * n..],
                bias: &zero_bias,
                act: Activation::None,
                alpha: 1.0,
                residual: None,
                slope: None,
            },
        );
    }
    AttnOut {
        ctx,
        v: head_major_values(shape, qkv, layout),
    }
}

fn head_major_values(shape: &AttnShape, qkv: &[f16], layout: Layout) -> Vec<f16> {
    let span = 2 * shape.key_dim + shape.head_dim;
    let mut v = Vec::with_capacity(shape.batch * shape.tokens * shape.heads * shape.head_dim);
    for n in 0..shape.batch {
        for t in 0..shape.tokens {
            for head in 0..shape.heads {
                for c in 0..shape.head_dim {
                    v.push(qkv[layout.at(n, t, head * span + 2 * shape.key_dim + c)]);
                }
            }
        }
    }
    v
}

/// Attention arm B (`convmma_attn_f16`): per query the online softmax over tiles of
/// [`KEY_TILE`] keys. Scores come from `mma` over `key_dim` in slices of 16 and are scaled in
/// FP32; `p = exp(score - running max)` is rounded to FP16 for `P V` (slices of 16 keys per
/// `mma`) while the sum `l` takes the unrounded `p`; the output is `o / l` rounded once.
///
/// # Panics
///
/// When `key_dim` is not a multiple of 16 or `head_dim` of 8 (the device kernel is built for 32
/// and 64).
pub fn attn_flash(shape: &AttnShape, qkv: &[f16], layout: Layout) -> AttnOut<f16> {
    let AttnShape {
        batch,
        tokens: n,
        heads,
        key_dim: kd,
        head_dim: hd,
        scale,
    } = *shape;
    assert!(kd % 16 == 0 && hd % 8 == 0, "the fused kernel's head shape");
    let span = 2 * kd + hd;
    let mut ctx = Vec::with_capacity(batch * n * heads * hd);
    for img in 0..batch {
        for query in 0..n {
            for head in 0..heads {
                let at = |t: usize, c: usize| qkv[layout.at(img, t, head * span + c)].to_f32();
                let (mut m, mut l) = (f32::NEG_INFINITY, 0.0f32);
                let mut o = vec![0.0f32; hd];
                for first in (0..n).step_by(KEY_TILE) {
                    let keys = first..(first + KEY_TILE).min(n);
                    let scores: Vec<f32> = keys
                        .map(|j| {
                            let s = (0..kd / 16).fold(0.0f32, |acc, slice| {
                                mma(
                                    acc,
                                    (slice * 16..slice * 16 + 16).map(|d| {
                                        f64::from(at(query, d)) * f64::from(at(j, kd + d))
                                    }),
                                )
                            });
                            s * scale
                        })
                        .collect();
                    let tile_max = scores.iter().fold(f32::NEG_INFINITY, |a, s| a.max(*s));
                    let new_max = m.max(tile_max);
                    let corr = (m - new_max).exp();
                    m = new_max;
                    l *= corr;
                    for value in &mut o {
                        *value *= corr;
                    }
                    let p: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                    l += p.iter().sum::<f32>();
                    // P V in 16-key slices, zero past the last key of the tile.
                    for (e, value) in o.iter_mut().enumerate() {
                        for chunk in (0..p.len()).step_by(16) {
                            let end = (chunk + 16).min(p.len());
                            *value = mma(
                                *value,
                                (chunk..end).map(|i| {
                                    f64::from(f16::from_f32(p[i]).to_f32())
                                        * f64::from(at(first + i, 2 * kd + e))
                                }),
                            );
                        }
                    }
                }
                ctx.extend(o.iter().map(|v| f16::from_f32(v / l)));
            }
        }
    }
    AttnOut {
        ctx,
        v: head_major_values(shape, qkv, layout),
    }
}

/// The first layer of an FP16 network (`convmma_first_u8_f16`): `uint8` planes divided by 255 (with
/// `centred`, `(v - 127.5) / 255`), FP16 weights, FP32 sums in the order of [`super::conv::conv_first_u8`], one FP16 rounding on the store.
#[must_use]
pub fn first_u8(
    shape: &ConvShape,
    src: &[u8],
    (weight, wc): (&[f16], usize),
    bias: &[f32],
    (act, centred): (Activation, bool),
) -> Vec<f16> {
    let weight: Vec<f32> = weight.iter().map(|w| w.to_f32()).collect();
    super::conv::conv_first_u8::<f32>(shape, src, &weight, wc, bias, act, centred)
        .into_iter()
        .map(f16::store)
        .collect()
}

/// The depthwise convolution of an FP16 view (`convmma_dw_f16`): FP32 weights and sums in the order
/// of [`super::conv::dwconv`], the residual added in FP32, one FP16 rounding on the store.
#[must_use]
pub fn dw(
    shape: &ConvShape,
    src: (&[f16], Layout),
    (weight, wc): (&[f32], usize),
    bias: &[f32],
    act: Activation,
    residual: Option<Residual<'_, f16>>,
) -> Vec<f16> {
    let wide: Vec<f32> = src.0.iter().map(|v| v.to_f32()).collect();
    let res_wide: Option<Vec<f32>> = residual
        .as_ref()
        .map(|r| r.data.iter().map(|v| v.to_f32()).collect());
    let operands = super::conv::ConvOperands {
        src: &wide,
        src_layout: src.1,
        weight,
        wc,
        bias,
        act,
        residual: residual
            .as_ref()
            .zip(res_wide.as_deref())
            .map(|(r, data)| Residual {
                data,
                layout: r.layout,
            }),
    };
    super::conv::dwconv::<f32>(shape, &operands)
        .into_iter()
        .map(f16::store)
        .collect()
}

/// Two pointwise depthwise convolutions in a row (`convmma_dwpair_f16`): the first one's result is the
/// FP16 value the second one reads, so this is [`dw`] twice. The weights and biases are `(weight, bias,
/// activation)` per convolution; dense output.
#[must_use]
pub fn dw_pair(
    shape: &MapShape,
    src: (&[f16], Layout),
    first: (&[f32], &[f32], Activation),
    second: (&[f32], &[f32], Activation),
) -> Vec<f16> {
    let MapShape { batch, h, w, c } = *shape;
    let one = ConvShape {
        batch,
        h,
        w,
        c_in: c,
        c_out: c,
        k: 1,
        stride: 1,
        pad: 0,
    };
    let between = dw(&one, src, (first.0, c), first.1, first.2, None);
    dw(
        &one,
        (&between, Layout::dense(h, w, c)),
        (second.0, c),
        second.1,
        second.2,
        None,
    )
}

/// The weights of one 1 x 1 convolution of a squeeze-excite gate (see [`se_gate`]).
#[derive(Debug, Clone, Copy)]
pub struct GateWeights<'a> {
    /// FP16 weights `[rows][wc]`.
    pub weight: &'a [f16],
    /// The input-channel stride.
    pub wc: usize,
    /// One FP32 bias per output channel.
    pub bias: &'a [f32],
}

/// The squeeze-excite gate of a map (`convmma_se_gate_f16`): the global average pool of
/// `ocr16_gpool_f16` (FP32 blocked sums, one FP16 rounding), then the two 1 x 1 convolutions of the
/// tensor-core kernel, `ReLU` after the first and the hard sigmoid after the second, each rounded to FP16.
/// The fused kernel stores exactly these values; dense output `[batch][c]`.
///
/// # Panics
///
/// On a degenerate shape or weights shorter than the convolutions read.
#[must_use]
pub fn se_gate(
    shape: &MapShape,
    src: (&[f16], Layout),
    (squeeze, se): (GateWeights<'_>, usize),
    excite: GateWeights<'_>,
) -> Vec<f16> {
    let wide: Vec<f32> = src.0.iter().map(|v| v.to_f32()).collect();
    let pooled: Vec<f16> = super::yolo::avgpool::<f32>(shape, &wide, src.1)
        .into_iter()
        .map(f16::store)
        .collect();
    let one_by_one = |batch, c_in, c_out| ConvShape {
        batch,
        h: 1,
        w: 1,
        c_in,
        c_out,
        k: 1,
        stride: 1,
        pad: 0,
    };
    let hidden = conv(
        &one_by_one(shape.batch, shape.c, se),
        squeeze.wc,
        (&pooled, Layout::dense(1, 1, shape.c)),
        squeeze.weight,
        squeeze.bias,
        Activation::Relu,
        None,
    );
    conv(
        &one_by_one(shape.batch, se, shape.c),
        excite.wc,
        (&hidden, Layout::dense(1, 1, se)),
        excite.weight,
        excite.bias,
        Activation::HardSigmoid,
        None,
    )
}

/// The 5x5 max pool of an FP16 view (`convmma_maxpool5_f16`): exact, the winning bits copied.
#[must_use]
pub fn maxpool5(shape: &MapShape, src: &[f16], layout: Layout) -> Vec<f16> {
    let wide: Vec<f32> = src.iter().map(|v| v.to_f32()).collect();
    super::yolo::maxpool5::<f32>(shape, &wide, layout)
        .into_iter()
        .map(f16::store)
        .collect()
}

/// The upsample by 2 of an FP16 view (`convmma_upsample2_f16`): exact.
#[must_use]
pub fn upsample2(shape: &MapShape, src: &[f16], layout: Layout) -> Vec<f16> {
    super::yolo::upsample2(shape, src, layout)
}

/// The max-blur pool of an FP16 view (`convmma_maxblur_f16`): the FP32 arithmetic of
/// [`super::conv::max_blur`] over the values, one FP16 rounding on the store.
#[must_use]
pub fn max_blur(shape: &MapShape, src: &[f16], layout: Layout, weight: &[f32]) -> Vec<f16> {
    let wide: Vec<f32> = src.iter().map(|v| v.to_f32()).collect();
    super::conv::max_blur::<f32>(shape, &wide, layout, weight)
        .into_iter()
        .map(f16::store)
        .collect()
}

/// The per-channel `PReLU` of an FP16 view (`convmma_prelu_f16`): a negative value times its
/// channel's FP32 slope rounded once to FP16, any other value unchanged. Dense output.
#[must_use]
pub fn prelu(shape: &MapShape, x: (&[f16], Layout), slope: &[f32]) -> Vec<f16> {
    let wide: Vec<f32> = x.0.iter().map(|v| v.to_f32()).collect();
    super::conv::prelu::<f32>(shape, (&wide, x.1), slope)
        .into_iter()
        .map(f16::store)
        .collect()
}

/// FP16 to FP32 and the overflow flag (`convmma_cast_f16_f32`): the values are exact; the flag is
/// set when any element is not finite.
#[must_use]
pub fn cast_to_f32(src: &[f16]) -> (Vec<f32>, bool) {
    (
        src.iter().map(|v| v.to_f32()).collect(),
        src.iter().any(|v| !v.is_finite()),
    )
}

/// FP32 to FP16 and the overflow flag (`convmma_cast_f32_f16`): rounded to nearest even; the flag is
/// set when any result is not finite (an overflow or a value that already was not).
#[must_use]
pub fn cast_to_f16(src: &[f32]) -> (Vec<f16>, bool) {
    let out: Vec<f16> = src.iter().map(|v| f16::store(*v)).collect();
    let flag = out.iter().any(|v| !v.is_finite());
    (out, flag)
}
