//! The lowering of the vision-transformer steps (linear layers, norms, GELU, rotary embedding,
//! attention and row tables): split from `lower` by concern, with the same rules.

use super::lower::{
    GeluOp, L2NormOp, LayerNormOp, LinearOp, LowerError, MATMUL_ALIGNMENT, Places, Pools, Roles,
    RopeOp, RowsOp, SdpaOp, TransposeOp, operand, refuse, whole_buffer,
};
use crate::net::View;
use crate::net::vit::{InPlace, L2Norm, LayerNorm, Linear, Rope, Rows, Sdpa, Transpose};
use crate::shape::{LinearShape, RopeShape, RowsShape, SdpaShape};

pub(super) fn linear(
    at: &Places<'_>,
    roles: Roles<'_>,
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
        let bytes = at.element_bytes(v.buf);
        [
            at.view(v).byte,
            bytes * layout.pix as u64,
            bytes * layout.img as u64,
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
        src: operand(at, roles.read, l.src),
        dst: operand(at, roles.write, l.dst),
        accumulate: l.residual.is_some(),
        weight: l.weight,
        bias: l.bias,
    })
}

pub(super) fn layer_norm(
    at: &Places<'_>,
    roles: Roles<'_>,
    step: usize,
    n: &LayerNorm,
) -> Result<LayerNormOp, LowerError> {
    whole_buffer(at, step, n.src, n.rows)?;
    whole_buffer(at, step, n.dst, n.rows)?;
    Ok(LayerNormOp {
        src: roles.read.slot(at.view(n.src)),
        dst: roles.write.slot(at.view(n.dst)),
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
    roles: Roles<'_>,
    step: usize,
    g: &InPlace,
) -> Result<GeluOp, LowerError> {
    whole_buffer(at, step, g.x, g.rows)?;
    Ok(GeluOp {
        x: roles.write.slot(at.view(g.x)),
    })
}

pub(super) fn transpose(
    at: &Places<'_>,
    roles: Roles<'_>,
    step: usize,
    t: &Transpose,
) -> Result<TransposeOp, LowerError> {
    whole_buffer(at, step, t.src, t.rows)?;
    whole_buffer(at, step, t.dst, t.src.c)?;
    Ok(TransposeOp {
        src: roles.read.slot(at.view(t.src)),
        dst: roles.write.slot(at.view(t.dst)),
        tokens: t.rows,
        c: t.src.c,
    })
}

pub(super) fn rope(at: &Places<'_>, roles: Roles<'_>, r: &Rope) -> RopeOp {
    RopeOp {
        shape: RopeShape {
            batch: at.batch,
            tokens: r.rows,
            heads: r.heads,
            head_dim: r.head_dim,
        },
        x: operand(at, roles.write, r.x),
        cos: r.cos,
        sin: r.sin,
    }
}

pub(super) fn sdpa(at: &Places<'_>, roles: Roles<'_>, a: &Sdpa) -> SdpaOp {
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
        q: operand(at, &mut *roles.read, a.q),
        k: operand(at, &mut *roles.read, a.k),
        v: operand(at, &mut *roles.read, a.v),
        out: operand(at, roles.write, a.out),
    }
}

pub(super) fn rows(at: &Places<'_>, roles: Roles<'_>, r: &Rows, add: bool) -> RowsOp {
    RowsOp {
        add,
        shape: RowsShape {
            batch: at.batch,
            rows: r.rows,
            c: r.x.c,
        },
        x: operand(at, roles.write, r.x),
        table: r.table,
    }
}
