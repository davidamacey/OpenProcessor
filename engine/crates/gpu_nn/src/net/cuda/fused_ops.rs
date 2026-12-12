//! The ops of the fused launches of the FP16 lowering ([`super::fuse16`]) that no single step of the
//! program names, and their lowering: the squeeze-excite gate and a pair of pointwise depthwise
//! convolutions, each in one launch.

use super::lower::{Operand, Places, Pools, Roles, operand};
use crate::net::{Conv, Step, WeightId};
use crate::shape::{Activation, MapShape};

/// One 1 x 1 convolution of the gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateConvOp {
    /// The FP16 weights `[rows][wc]`.
    pub weight: WeightId,
    /// The weights' input-channel stride.
    pub wc: usize,
    /// The FP32 bias.
    pub bias: WeightId,
}

/// A squeeze-excite gate in one launch (`convmma_se_gate_f16`): the pool and the two convolutions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeGateOp {
    /// The map the gate is made from.
    pub shape: MapShape,
    /// The map (FP16 read pool).
    pub src: Operand,
    /// The gate, one pixel of the map's channels (FP16 write pool).
    pub gate: Operand,
    /// The convolution to the hidden channels.
    pub squeeze: GateConvOp,
    /// The hidden channels.
    pub se: usize,
    /// The convolution back to the map's channels.
    pub excite: GateConvOp,
}

/// One pointwise depthwise convolution of a pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PointwiseOp {
    /// The FP32 weights, one per channel.
    pub weight: WeightId,
    /// The FP32 bias.
    pub bias: WeightId,
    /// The activation.
    pub act: Activation,
}

/// Two pointwise depthwise convolutions in one launch (`convmma_dwpair_f16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DwPairOp {
    /// The map.
    pub shape: MapShape,
    /// The input (FP16 read pool).
    pub src: Operand,
    /// The output (FP16 write pool); the input's own view when the pair runs in place.
    pub dst: Operand,
    /// The first convolution.
    pub first: PointwiseOp,
    /// The second convolution.
    pub second: PointwiseOp,
}

fn gate_conv(c: &Conv) -> GateConvOp {
    GateConvOp {
        weight: c.weight,
        wc: c.wc,
        bias: c.bias,
    }
}

/// The op of the three steps of a [`super::fuse16::Fused::SeGate`] group, or `None` for steps that are
/// not one.
pub(super) fn gate_op(at: &Places<'_>, pools: &mut Pools, steps: &[Step]) -> Option<SeGateOp> {
    let [
        Step::GlobalPool(pool),
        Step::Conv(squeeze),
        Step::Conv(excite),
    ] = steps
    else {
        return None;
    };
    let roles = Roles::f16(pools);
    Some(SeGateOp {
        shape: MapShape {
            batch: at.batch,
            h: pool.in_hw.0,
            w: pool.in_hw.1,
            c: pool.src.c,
        },
        src: operand(at, roles.read, pool.src),
        gate: operand(at, roles.write, excite.dst),
        squeeze: gate_conv(squeeze),
        se: squeeze.dst.c,
        excite: gate_conv(excite),
    })
}

/// The op of the two steps of a [`super::fuse16::Fused::DwPair`] group, or `None` for steps that are
/// not one.
pub(super) fn pair_op(at: &Places<'_>, pools: &mut Pools, steps: &[Step]) -> Option<DwPairOp> {
    let [Step::Conv(first), Step::Conv(second)] = steps else {
        return None;
    };
    let roles = Roles::f16(pools);
    let stage = |c: &Conv| PointwiseOp {
        weight: c.weight,
        bias: c.bias,
        act: c.act,
    };
    Some(DwPairOp {
        shape: MapShape {
            batch: at.batch,
            h: first.in_hw.0,
            w: first.in_hw.1,
            c: first.src.c,
        },
        src: operand(at, roles.read, first.src),
        dst: operand(at, roles.write, second.dst),
        first: stage(first),
        second: stage(second),
    })
}
