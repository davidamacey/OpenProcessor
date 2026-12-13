//! The launchers of the vision-transformer steps: the `gelu`, `attn` and `elementwise` areas, loaded by
//! [`super::Runner::with_transformer`] so a detection-only runner needs none of them built (the
//! cuBLASLt linear layer is the runner's own, [`super::Runner::with_linear`], because the
//! classification head needs it without them). Layer norm and L2 normalisation come from the `norm` area, which every
//! runner has.
//!
//! Every function takes the lowered op and the table of device slices ([`Table`]) and checks
//! nothing the launchers do not: shapes and views are checked by the launchers against the shape
//! before they launch, and the lowering proved every span lies in the arena (see `views`).
//!
//! Docs read: cudakit 0.3.0 `matmul` (the product and its epilogue) and `Gpu::prepare`
//! ("Call it while building a plan, never during forward"): cuBLASLt is prepared here, at load.

use cudakit::cudarc::driver::CudaView;

use super::lower::{GeluOp, L2NormOp, LayerNormOp, LinearOp, RopeOp, RowsOp, SdpaOp, TransposeOp};
use super::run::{CudaRunError, Runner, check_areas};
use super::views::Table;
use crate::kernels::NnKernels;
use crate::kernels::NnRuntime;
use crate::kernels::attn::{Attn, Operand, SdpaOperands, Target};
use crate::kernels::elementwise::{Elementwise, FeatureMap};
use crate::kernels::gelu::Gelu;
use crate::kernels::linear::LinearOperands;
use crate::kernels::norm::LayerNormParams;

/// The areas a transformer program needs besides the runner's own.
pub(super) const AREAS: [NnKernels; 3] = [NnKernels::Gelu, NnKernels::Attn, NnKernels::Elementwise];

/// The loaded launchers of the transformer steps.
#[derive(Debug)]
pub(super) struct Transformer {
    pub(super) gelu: Gelu,
    pub(super) attn: Attn,
    pub(super) elementwise: Elementwise,
}

impl Transformer {
    /// Loads the areas on `runtime`'s card.
    pub(super) fn load(runtime: &NnRuntime) -> Result<Self, CudaRunError> {
        check_areas(&AREAS)?;
        Ok(Self {
            gelu: Gelu::load(runtime)?,
            attn: Attn::load(runtime)?,
            elementwise: Elementwise::load(runtime)?,
        })
    }
}

type Weights<'w> = [CudaView<'w, f32>];

pub(super) fn linear(
    runner: &Runner,
    table: &mut Table,
    l: &LinearOp,
    weights: &Weights<'_>,
) -> Result<(), CudaRunError> {
    let src = table.f32_read[l.src.slot].view();
    let mut dst = table.f32_write[l.dst.slot].view_mut();
    runner.linear()?.run(
        runner.runtime().gpu(),
        &l.shape,
        LinearOperands {
            src: Operand {
                data: &src,
                layout: l.src.layout,
            },
            weight: &weights[l.weight.0 as usize],
            bias: &weights[l.bias.0 as usize],
            dst: Target {
                data: &mut dst,
                layout: l.dst.layout,
            },
            accumulate: l.accumulate,
        },
    )?;
    Ok(())
}

pub(super) fn layer_norm(
    runner: &Runner,
    table: &mut Table,
    n: &LayerNormOp,
    weights: &Weights<'_>,
) -> Result<(), CudaRunError> {
    let x = table.f32_read[n.src].view();
    let mut out = table.f32_write[n.dst].view_mut();
    runner.norm().layernorm::<f32>(
        runner.stream(),
        &x,
        LayerNormParams {
            w: &weights[n.weight.0 as usize],
            b: &weights[n.bias.0 as usize],
            eps: n.eps,
        },
        &mut out,
    )?;
    Ok(())
}

pub(super) fn l2_norm(
    runner: &Runner,
    table: &mut Table,
    n: &L2NormOp,
) -> Result<(), CudaRunError> {
    let x = table.f32_read[n.src].view();
    let mut out = table.f32_write[n.dst].view_mut();
    runner
        .norm()
        .l2norm::<f32>(runner.stream(), &x, n.d, n.eps, &mut out)?;
    Ok(())
}

pub(super) fn gelu(runner: &Runner, table: &mut Table, g: GeluOp) -> Result<(), CudaRunError> {
    let mut x = table.f32_write[g.x].view_mut();
    runner
        .transformer()?
        .gelu
        .erf::<f32>(runner.stream(), &mut x)?;
    Ok(())
}

/// The map of one image of a transpose: one row of `tokens` pixels of `c` channels, whose NCHW
/// form is the token buffer with its axes swapped.
pub(super) fn transpose_map(t: &TransposeOp) -> FeatureMap {
    FeatureMap {
        c: t.c,
        h: 1,
        w: t.tokens,
    }
}

pub(super) fn transpose(
    runner: &Runner,
    table: &mut Table,
    t: &TransposeOp,
) -> Result<(), CudaRunError> {
    let src = table.f32_read[t.src].view();
    let mut dst = table.f32_write[t.dst].view_mut();
    runner.transformer()?.elementwise.nhwc_to_nchw::<f32>(
        runner.stream(),
        &src,
        &mut dst,
        transpose_map(t),
    )?;
    Ok(())
}

pub(super) fn rope(
    runner: &Runner,
    table: &mut Table,
    r: &RopeOp,
    weights: &Weights<'_>,
) -> Result<(), CudaRunError> {
    let mut x = table.f32_write[r.x.slot].view_mut();
    runner.transformer()?.attn.rope::<f32>(
        runner.stream(),
        &r.shape,
        Target {
            data: &mut x,
            layout: r.x.layout,
        },
        (&weights[r.cos.0 as usize], &weights[r.sin.0 as usize]),
    )?;
    Ok(())
}

pub(super) fn sdpa(runner: &Runner, table: &mut Table, a: &SdpaOp) -> Result<(), CudaRunError> {
    let (q, k, v) = (
        table.f32_read[a.q.slot].view(),
        table.f32_read[a.k.slot].view(),
        table.f32_read[a.v.slot].view(),
    );
    let mut out = table.f32_write[a.out.slot].view_mut();
    runner.transformer()?.attn.sdpa::<f32>(
        runner.stream(),
        &a.shape,
        SdpaOperands {
            q: Operand {
                data: &q,
                layout: a.q.layout,
            },
            k: Operand {
                data: &k,
                layout: a.k.layout,
            },
            v: Operand {
                data: &v,
                layout: a.v.layout,
            },
            out: Target {
                data: &mut out,
                layout: a.out.layout,
            },
        },
    )?;
    Ok(())
}

pub(super) fn rows(
    runner: &Runner,
    table: &mut Table,
    r: &RowsOp,
    weights: &Weights<'_>,
) -> Result<(), CudaRunError> {
    let mut x = table.f32_write[r.x.slot].view_mut();
    let t = runner.transformer()?;
    let target = Target {
        data: &mut x,
        layout: r.x.layout,
    };
    let rows = &weights[r.table.0 as usize];
    if r.add {
        t.attn
            .add_rows::<f32>(runner.stream(), &r.shape, target, rows)?;
    } else {
        t.attn
            .set_rows::<f32>(runner.stream(), &r.shape, target, rows)?;
    }
    Ok(())
}
