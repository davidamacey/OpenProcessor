//! The ops of the face family's own steps and their lowering: a program's [`Prelu`] and
//! [`MapLinear`] steps as the launches the device runner makes (see [`super::lower`] for the spans and
//! operands they share with the other ops).

use super::lower::{
    LinearOp, LowerError, MATMUL_ALIGNMENT, Operand, Places, Pools, Spans, operand, refuse,
};
use crate::net::faces::{MapLinear, Prelu};
use crate::net::{View, WeightId};
use crate::shape::{Layout, LinearShape, MapShape};

/// `PReLU` in place (`conv_prelu_f32`, or `convmma_prelu_f16` on the FP16 pools).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreluOp {
    /// The map.
    pub shape: MapShape,
    /// The map, in place (the write pool of its format).
    pub x: Operand,
    /// The slopes, `shape.c` values.
    pub slope: WeightId,
}

pub(super) fn prelu(at: &Places<'_>, pool: &mut Spans, p: &Prelu) -> PreluOp {
    PreluOp {
        shape: MapShape {
            batch: at.batch,
            h: p.hw.0,
            w: p.hw.1,
            c: p.x.c,
        },
        x: operand(at, pool, p.x),
        slope: p.slope,
    }
}

/// The classifier over a whole map as the one-token product the launcher runs: `k` is the map's
/// values, its row stride is `k` (one row per image) and its image stride the buffer's.
pub(super) fn map_linear(
    at: &Places<'_>,
    pools: &mut Pools,
    step: usize,
    l: &MapLinear,
) -> Result<LinearOp, LowerError> {
    let k = l.hw.0 * l.hw.1 * l.src.c;
    let mut src = operand(at, &mut pools.f32_read, l.src);
    src.layout = Layout {
        pix: k,
        img: src.layout.img,
    };
    let dst = operand(at, &mut pools.f32_write, l.dst);
    let aligned = |view: View, layout: Layout| {
        [
            at.view(view).byte,
            4 * layout.pix as u64,
            4 * layout.img as u64,
        ]
        .iter()
        .all(|n| n % MATMUL_ALIGNMENT == 0)
    };
    if !aligned(l.src, src.layout) || !aligned(l.dst, dst.layout) {
        return Err(refuse(
            step,
            "a product's operand, row stride or image stride is not 16-byte aligned",
        ));
    }
    Ok(LinearOp {
        shape: LinearShape {
            batch: at.batch,
            rows: 1,
            k,
            n: l.dst.c,
        },
        src,
        dst,
        accumulate: false,
        weight: l.weight,
        bias: l.bias,
    })
}
