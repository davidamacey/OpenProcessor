//! The lowering of the vision-transformer steps (linear layers, norms, GELU, rotary embedding,
//! attention and row tables): split from `lower` by concern, with the same rules.

use super::lower::{
    GeluOp, L2NormOp, LayerNormOp, LinearOp, LowerError, MATMUL_ALIGNMENT, Places, Pools, RopeOp,
    RowsOp, SdpaOp, operand, refuse, whole_buffer,
};
use crate::net::View;
use crate::net::vit::{InPlace, L2Norm, LayerNorm, Linear, Rope, Rows, Sdpa};
use crate::shape::{LinearShape, RopeShape, RowsShape, SdpaShape};

pub(super) fn linear(
    at: &Places<'_>,
    pools: &mut Pools,
    step: usize,
    l: &Linear,
) -> Result<LinearOp, LowerError> {
    if l.residual.is_some_and(|r| r != l.dst) {
        return Err(refuse(
            step,
            "a product's residual must be its own output (cuBLASLt reads and writes one c)",
        ));
    }
    let aligned = |v: View| {
        let layout = at.layout(v.buf);
        [
            at.view(v).byte,
            4 * layout.pix as u64,
            4 * layout.img as u64,
        ]
        .iter()
        .all(|n| n % MATMUL_ALIGNMENT == 0)
    };
    if !aligned(l.src) || !aligned(l.dst) {
        return Err(refuse(
            step,
            "a product's operand, row stride or image stride is not 16-byte aligned",
        ));
    }
    Ok(LinearOp {
        shape: LinearShape {
            batch: at.batch,
            rows: l.rows,
            k: l.src.c,
            n: l.dst.c,
        },
        src: operand(at, &mut pools.f32_read, l.src),
        dst: operand(at, &mut pools.f32_write, l.dst),
        accumulate: l.residual.is_some(),
        weight: l.weight,
        bias: l.bias,
    })
}

pub(super) fn layer_norm(
    at: &Places<'_>,
    pools: &mut Pools,
    step: usize,
    n: &LayerNorm,
) -> Result<LayerNormOp, LowerError> {
    whole_buffer(at, step, n.src, n.rows)?;
    whole_buffer(at, step, n.dst, n.rows)?;
    Ok(LayerNormOp {
        src: pools.f32_read.slot(at.view(n.src)),
        dst: pools.f32_write.slot(at.view(n.dst)),
        weight: n.weight,
        bias: n.bias,
        eps: n.eps,
    })
}

pub(super) fn l2_norm(
    at: &Places<'_>,
    pools: &mut Pools,
    step: usize,
    n: &L2Norm,
) -> Result<L2NormOp, LowerError> {
    whole_buffer(at, step, n.src, n.rows)?;
    whole_buffer(at, step, n.dst, n.rows)?;
    Ok(L2NormOp {
        d: n.src.c,
        src: pools.f32_read.slot(at.view(n.src)),
        dst: pools.f32_write.slot(at.view(n.dst)),
        eps: n.eps,
    })
}

pub(super) fn gelu(
    at: &Places<'_>,
    pools: &mut Pools,
    step: usize,
    g: &InPlace,
) -> Result<GeluOp, LowerError> {
    whole_buffer(at, step, g.x, g.rows)?;
    Ok(GeluOp {
        x: pools.f32_write.slot(at.view(g.x)),
    })
}

pub(super) fn rope(at: &Places<'_>, pools: &mut Pools, r: &Rope) -> RopeOp {
    RopeOp {
        shape: RopeShape {
            batch: at.batch,
            tokens: r.rows,
            heads: r.heads,
            head_dim: r.head_dim,
        },
        x: operand(at, &mut pools.f32_write, r.x),
        cos: r.cos,
        sin: r.sin,
    }
}

pub(super) fn sdpa(at: &Places<'_>, pools: &mut Pools, a: &Sdpa) -> SdpaOp {
    SdpaOp {
        shape: SdpaShape {
            batch: at.batch,
            lq: a.lq,
            lk: a.lk,
            heads: a.heads,
            head_dim: a.head_dim,
            scale: a.scale,
            causal: a.causal,
        },
        q: operand(at, &mut pools.f32_read, a.q),
        k: operand(at, &mut pools.f32_read, a.k),
        v: operand(at, &mut pools.f32_read, a.v),
        out: operand(at, &mut pools.f32_write, a.out),
    }
}

pub(super) fn rows(at: &Places<'_>, pools: &mut Pools, r: &Rows, add: bool) -> RowsOp {
    RowsOp {
        add,
        shape: RowsShape {
            batch: at.batch,
            rows: r.rows,
            c: r.x.c,
        },
        x: operand(at, &mut pools.f32_write, r.x),
        table: r.table,
    }
}
