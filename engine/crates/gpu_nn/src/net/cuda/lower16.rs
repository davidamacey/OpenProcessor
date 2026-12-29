//! The FP16 lowering: an [`Fp16Program`] to launches on the arena of a memory plan, with FP16
//! buffers as two-byte elements (card P2.3, the device lowering).
//!
//! It is [`super::lower::launches`] with three differences. A buffer has a format, so a span's bytes
//! are the format's; the FP16 spans are their own pools (`u16_read`, `u16_write`). The steps with
//! an FP16 kernel become the ops of the `convmma` area; the island steps and the attention that runs
//! in FP32 lower exactly as the FP32 runner lowers them. And the casts of the [`Fp16Program`] become
//! ops of their own, in front of the step they precede.
//!
//! The tile of each tensor-core convolution is chosen by the caller ([`TileChoice`]): `gpu_nn`
//! cannot depend on the family crate that tunes it (plan section 4.2).

use super::clip_ops::scale;
use super::face_ops::prelu;
use super::fuse16::{self, Fused};
use super::fused_ops::{gate_op, pair_op};
use super::heads::avg_pool;
use super::lower::{
    AttnOp, ConvOp, LaunchPlan, LowerError, Op, Operand, Places, PoolOp, Pools, Roles, attn,
    conv_op, first, lower_step, max_blur_op, operand, pool_op, refuse, window_op,
};
use super::lower_vit::{gelu, layer_norm, linear, rope, rows, sdpa, transpose};
use crate::kernels::convmma::Tile;
use crate::kernels::vit16;
use crate::net::fp16::{AttnForm, Cast, Format, Fp16Program, attention_form};
use crate::net::host::Arena;
use crate::net::segpose::ConvT2;
use crate::net::tune::{BatchBucket, ConvKey};
use crate::net::vit::Sdpa;
use crate::net::{Attn, Conv, ConvKind, Pool, ProgramInput, Step, View, WeightId};
use crate::shape::{Activation, ConvShape, ConvT2Products, MapShape};

/// Which block tile a tensor-core product runs: the family's tuning, injected.
pub trait TileChoice {
    /// The tile of a dense convolution step lowered for `batch` images.
    fn conv(&self, conv: &Conv, batch: usize) -> Tile;

    /// Whether a squeeze-excite group is launched as one joined gate. `false` is a test arm that
    /// launches its three steps, to time the two forms in one build; the bytes are the same.
    fn joined_gate(&self) -> bool {
        true
    }

    /// The row of a measured table [`Self::conv`] takes its tile from for this step, `None` where
    /// a rule decides it. A session counts the rows its load takes
    /// ([`super::LoadReport::tile_rows`]).
    fn row(&self, _conv: &Conv, _batch: usize) -> Option<(ConvKey, BatchBucket)> {
        None
    }
}

/// A dense convolution on the tensor cores, with the epilogue `act(sum + bias) + residual`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvMmaOp {
    /// The block tile.
    pub tile: Tile,
    /// The geometry.
    pub shape: ConvShape,
    /// The input view (FP16 pool).
    pub src: Operand,
    /// The residual view, of the output's size.
    pub residual: Option<Operand>,
    /// The FP16 weights `[oc][ky][kx][wc]`.
    pub weight: WeightId,
    /// The FP32 bias.
    pub bias: WeightId,
    /// The weights' channel stride.
    pub wc: usize,
    /// The activation.
    pub act: Activation,
    /// The FP32 slopes of a `PReLU` the epilogue applies to the rounded result (the convolution and
    /// the layer after it as one launch); only with no activation and no residual.
    pub slope: Option<WeightId>,
    /// The output view (FP16 pool).
    pub dst: Operand,
}

/// A 2 x 2 transposed convolution at stride 2 on the tensor cores: the two launches of
/// [`ConvT2Products`], each the convolution's entry for the tile with two groups.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvT2MmaOp {
    /// The block tile of both launches.
    pub tile: Tile,
    /// The launches' geometry.
    pub products: ConvT2Products,
    /// The input's slot among the FP16 spans read.
    pub src: usize,
    /// The FP16 weights `[tap][oc][wc]`.
    pub weight: WeightId,
    /// The FP32 bias, shared by the launches and their groups.
    pub bias: WeightId,
    /// The output's slot among the FP16 spans written.
    pub dst: usize,
}

/// A copy between an FP16 and an FP32 view that flags a value the target cannot hold.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CastOp {
    /// The format written.
    pub to: Format,
    /// Images, pixels (as `h`, with `w` 1) and channels.
    pub shape: MapShape,
    /// The view read.
    pub src: Operand,
    /// The view written.
    pub dst: Operand,
}

/// Fails unless `view` starts on a 16-byte address with strides of whole 16-byte rows: what the
/// `cp.async` copies of the tensor-core kernels need.
fn check_rows(at: &Places<'_>, step: usize, view: View) -> Result<(), LowerError> {
    let layout = at.layout(view.buf);
    let start = at.view(view).byte;
    if start.is_multiple_of(16) && layout.pix.is_multiple_of(8) && layout.img.is_multiple_of(8) {
        Ok(())
    } else {
        Err(refuse(
            step,
            "a tensor-core kernel reads 16-byte rows: the view starts off a 16-byte address or its strides are not multiples of 8 elements",
        ))
    }
}

/// Lowers `fp` for `batch` images on `plan`.
///
/// # Errors
///
/// [`LowerError::EmptyBatch`] for batch 0; [`LowerError::Plan`] when a buffer is unaligned or
/// outside the plan's arena; [`LowerError::Unsupported`] for a tensor-core input that is not on
/// 16-byte rows (a view that starts at a channel offset that is not a multiple of 8).
pub fn launches_fp16(
    fp: &Fp16Program,
    plan: &Arena,
    batch: usize,
    tiles: &dyn TileChoice,
) -> Result<LaunchPlan, LowerError> {
    if batch == 0 {
        return Err(LowerError::EmptyBatch);
    }
    let program = &fp.program;
    let at = Places::with_formats(program, Some(&fp.formats), plan, batch)?;
    let mut pools = Pools::default();
    let mut ops = Vec::with_capacity(program.steps.len() + fp.casts.len());
    let mut index = 0;
    while let Some(step) = program.steps.get(index) {
        for cast in fp.casts_at(index) {
            ops.push(Op::Cast(cast_op(&at, &mut pools, cast)));
        }
        if let Some(op) = linear_gelu(&at, &mut pools, fp, index) {
            ops.push(op);
            index += 2;
            continue;
        }
        // Dropped here, before the index moves by the group's steps.
        let fused =
            fuse16::find(fp, index).filter(|group| *group != Fused::SeGate || tiles.joined_gate());
        ops.push(match (fused, step) {
            (Some(Fused::ConvPrelu(slope)), Step::Conv(c)) => {
                conv16(&at, &mut pools, (index, c, Some(slope)), tiles)?
            }
            (Some(Fused::DwPair), _) => Op::DwPair16(
                pair_op(&at, &mut pools, &program.steps[index..index + 2])
                    .ok_or_else(|| refuse(index, "a pointwise pair without its steps"))?,
            ),
            (Some(Fused::SeGate), _) => Op::SeGate16(
                gate_op(&at, &mut pools, &program.steps[index..index + 3])
                    .ok_or_else(|| refuse(index, "a squeeze-excite group without its steps"))?,
            ),
            _ => lower_step16(&at, &mut pools, (fp, index, step), tiles)?,
        });
        index += fused.map_or(1, Fused::steps);
    }
    for cast in fp.casts_at(program.steps.len()) {
        ops.push(Op::Cast(cast_op(&at, &mut pools, cast)));
    }
    Ok(LaunchPlan {
        batch,
        flags: !fp.casts.is_empty(),
        ops,
        pools,
        weight_bytes: program
            .weights
            .iter()
            .zip(&fp.weight_formats)
            .map(|(w, f)| w.len * f.bytes() as usize)
            .collect(),
        weight_formats: fp.weight_formats.clone(),
        input_bytes: program.input.bytes(batch),
        vocab: match program.input {
            ProgramInput::Tokens { vocab, .. } => Some(vocab),
            ProgramInput::Planes { .. } | ProgramInput::Maps(_) | ProgramInput::Values { .. } => {
                None
            }
        },
        output: at.whole(program.output),
        arena_bytes: at.arena_bytes,
    })
}

/// The product at `index` and the GELU after it as one [`Op::LinearGelu16`], when the program
/// asked for the epilogue ([`Fp16Program::gelu_epilogue`]) and the pair is exactly a product
/// whose own output is activated in place with nothing between: an FP16 product with no residual
/// (the epilogue would activate the sum with it), a GELU over the product's whole output view, no
/// cast between them, and a product that lowers (else the unfused path reports why).
fn linear_gelu(at: &Places<'_>, pools: &mut Pools, fp: &Fp16Program, index: usize) -> Option<Op> {
    if !fp.gelu_epilogue || !fp.fp16_steps[index] || fp.casts_at(index + 1).next().is_some() {
        return None;
    }
    let (Step::Linear(l), Step::Gelu(g)) = (
        fp.program.steps.get(index)?,
        fp.program.steps.get(index + 1)?,
    ) else {
        return None;
    };
    if l.residual.is_some() || g.x != l.dst || g.rows != l.rows {
        return None;
    }
    gelu(at, Roles::f16(pools), index + 1, g).ok()?;
    linear(at, Roles::f16(pools), index, l)
        .ok()
        .map(Op::LinearGelu16)
}

fn cast_op(at: &Places<'_>, pools: &mut Pools, cast: &Cast) -> CastOp {
    let shape = MapShape {
        batch: at.batch,
        h: cast.pixels,
        w: 1,
        c: cast.src.c,
    };
    let (src, dst) = match cast.to {
        Format::F32 => (
            operand(at, &mut pools.u16_read, cast.src),
            operand(at, &mut pools.f32_write, cast.dst),
        ),
        Format::F16 => (
            operand(at, &mut pools.f32_read, cast.src),
            operand(at, &mut pools.u16_write, cast.dst),
        ),
    };
    CastOp {
        to: cast.to,
        shape,
        src,
        dst,
    }
}

fn lower_step16(
    at: &Places<'_>,
    pools: &mut Pools,
    (fp, index, step): (&Fp16Program, usize, &Step),
    tiles: &dyn TileChoice,
) -> Result<Op, LowerError> {
    Ok(match step {
        Step::First(f) => Op::First16(first(at, Roles::f16(pools), f)),
        Step::Conv(c) => conv16(at, pools, (index, c, None), tiles)?,
        Step::ConvT2(t) => Op::ConvT2Mma(conv_t2(at, pools, (index, t), tiles)?),
        Step::MaxPool5(p) => Op::Pool16(pool16(at, pools, p, false)),
        Step::Upsample2(p) => Op::Pool16(pool16(at, pools, p, true)),
        Step::MaxBlur(m) => Op::MaxBlur16(max_blur_op(at, Roles::f16(pools), m)),
        Step::Prelu(p) => Op::Prelu16(prelu(at, &mut pools.u16_write, p)),
        Step::Attn(a) if fp.formats[a.qkv.buf.0 as usize] == Format::F16 => {
            attn16(at, pools, (index, a))?
        }
        Step::Window(w) => Op::Window16(window_op(at, Roles::f16(pools), w)),
        Step::ChannelScale(c) => Op::Scale16(scale(at, Roles::f16(pools), c)),
        Step::GlobalPool(p) if fp.fp16_steps[index] => {
            Op::GlobalPool16(avg_pool(at, Roles::f16(pools), p))
        }
        Step::Linear(l) if fp.fp16_steps[index] => {
            Op::Linear16(linear(at, Roles::f16(pools), index, l)?)
        }
        Step::Gelu(g) => Op::Gelu16(gelu(at, Roles::f16(pools), index, g)?),
        Step::LayerNorm(n) => Op::LayerNorm16(layer_norm(at, Roles::f16(pools), index, n)?),
        Step::Rope(r) => Op::Rope16(rope(at, Roles::f16(pools), r)),
        Step::Sdpa(a) => sdpa16(at, pools, a),
        Step::AddRows(r) => Op::Rows16(rows(at, Roles::f16(pools), r, true)),
        Step::SetRows(r) => Op::Rows16(rows(at, Roles::f16(pools), r, false)),
        Step::Transpose(t) => Op::Transpose16(transpose(at, Roles::f16(pools), index, t)?),
        other => lower_step(at, pools, (index, other))?,
    })
}

/// The attention of a head the tensor-core kernels are built for, on views they can read (whole
/// 16-byte rows from 16-byte addresses), else the scalar kernel's op.
fn sdpa16(at: &Places<'_>, pools: &mut Pools, a: &Sdpa) -> Op {
    let op = sdpa(at, Roles::f16(pools), a);
    let strides = [
        op.q.layout.pix,
        op.q.layout.img,
        op.k.layout.pix,
        op.k.layout.img,
        op.out.layout.pix,
        op.out.layout.img,
    ];
    let aligned = [a.q, a.k, a.v]
        .iter()
        .all(|v| at.view(*v).byte.is_multiple_of(16));
    if vit16::takes(&op.shape, strides) && aligned {
        Op::SdpaFlash16(op)
    } else {
        Op::Sdpa16(op)
    }
}

fn pool16(at: &Places<'_>, pools: &mut Pools, p: &Pool, upsample: bool) -> PoolOp {
    pool_op(at, Roles::f16(pools), p, upsample)
}

fn conv16(
    at: &Places<'_>,
    pools: &mut Pools,
    (index, c, slope): (usize, &Conv, Option<WeightId>),
    tiles: &dyn TileChoice,
) -> Result<Op, LowerError> {
    let op: ConvOp = conv_op(at, Roles::f16(pools), c);
    if c.kind == ConvKind::Depthwise {
        return Ok(Op::Dw16(op));
    }
    check_rows(at, index, c.src)?;
    Ok(Op::ConvMma(ConvMmaOp {
        tile: tiles.conv(c, at.batch),
        shape: op.shape,
        src: op.src,
        residual: op.residual,
        weight: op.weight,
        bias: op.bias,
        wc: op.wc,
        act: op.act,
        slope,
        dst: op.dst,
    }))
}

fn conv_t2(
    at: &Places<'_>,
    pools: &mut Pools,
    (index, t): (usize, &ConvT2),
    tiles: &dyn TileChoice,
) -> Result<ConvT2MmaOp, LowerError> {
    check_rows(at, index, t.src)?;
    let map = MapShape {
        batch: at.batch,
        h: t.in_hw.0,
        w: t.in_hw.1,
        c: t.src.c,
    };
    Ok(ConvT2MmaOp {
        tile: tiles.conv(&t.tile_conv(), at.batch),
        products: ConvT2Products::new(map, at.layout(t.src.buf).pix, t.dst.c, t.wc),
        src: pools.u16_read.slot(at.view(t.src)),
        weight: t.weight,
        bias: t.bias,
        dst: pools.u16_write.slot(at.view(t.dst)),
    })
}

fn attn16(
    at: &Places<'_>,
    pools: &mut Pools,
    (index, a): (usize, &Attn),
) -> Result<Op, LowerError> {
    check_rows(at, index, a.qkv)?;
    let op: AttnOp = attn(at, Roles::f16(pools), a);
    match attention_form(&op.shape) {
        AttnForm::Flash => Ok(Op::AttnFlash(op)),
        AttnForm::Island => Err(refuse(
            index,
            "an attention in the FP32 island must name FP32 buffers",
        )),
    }
}
