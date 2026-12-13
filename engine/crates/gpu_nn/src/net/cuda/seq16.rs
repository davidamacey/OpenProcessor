//! The launches of the FP16 forms of the steps the sequence and squeeze-excite families add to the
//! tensor-core convolutions ([`Op::Window16`] and its siblings): the pooling window, the global
//! average pool and the gate product of the `ocr16` area, GELU, layer norm, rotary embedding,
//! attention and row tables from the `gelu`, `norm` and `attn` areas at their `_f16` entries, and
//! the linear layer on cuBLASLt with FP16 operands and FP32 accumulation.
//!
//! The `ocr16` area is loaded by [`super::Runner::with_ocr16`], so a runner that serves only the
//! convolutional FP16 programs needs none of it built. Every function takes the lowered op and the
//! table of device slices and checks nothing the launchers do not: shapes and views are checked by
//! the launchers against the shape before they launch.
//!
//! Docs read: cuBLAS 13 `cublasGemmEx`/`cublasLtMatmul` (inputs `CUDA_R_16F` with
//! `CUBLAS_COMPUTE_32F`, the FP32 accumulation cudakit's `Operands::F16` selects) and the NVIDIA
//! mixed-precision training guide (reductions, softmax and normalisation statistics in FP32).

use super::clip_ops::ScaleOp;
use super::heads::AvgPoolOp;
use super::lower::{GeluOp, LayerNormOp, LinearOp, RopeOp, RowsOp, SdpaOp, TransposeOp, WindowOp};
use super::run::{CudaRunError, check_areas};
use super::run16::Pass;
use super::views::Table;
use crate::kernels::attn::{Operand as AttnOperand, SdpaOperands, Target};
use crate::kernels::convmma::Operand;
use crate::kernels::linear::{Linear, LinearOperands};
use crate::kernels::norm::LayerNormParams;
use crate::kernels::ocr16::Ocr16;
use crate::kernels::{NnKernels, NnRuntime};

/// The areas an FP16 program with a window, a global pool or a gate product needs.
pub(super) const AREAS: [NnKernels; 1] = [NnKernels::Ocr16];

/// The loaded launchers of the `ocr16` area.
#[derive(Debug)]
pub(super) struct Ocr16Kernels {
    pub(super) ocr16: Ocr16,
}

impl Ocr16Kernels {
    /// Loads the area on `runtime`'s card.
    pub(super) fn load(runtime: &NnRuntime) -> Result<Self, CudaRunError> {
        check_areas(&AREAS)?;
        Ok(Self {
            ocr16: Ocr16::load(runtime)?,
        })
    }
}

impl Pass<'_> {
    pub(super) fn window(&self, table: &mut Table, w: &WindowOp) -> Result<(), CudaRunError> {
        let src = table.u16_read[w.src.slot].view();
        let mut dst = table.u16_write[w.dst.slot].view_mut();
        self.runner.ocr16()?.ocr16.window(
            self.runner.stream(),
            (&w.shape, w.mode),
            Operand {
                data: &src,
                layout: w.src.layout,
            },
            (&mut dst, w.dst.layout),
        )?;
        Ok(())
    }

    pub(super) fn global_pool(&self, table: &mut Table, p: &AvgPoolOp) -> Result<(), CudaRunError> {
        let src = table.u16_read[p.src.slot].view();
        let mut dst = table.u16_write[p.dst.slot].view_mut();
        self.runner.ocr16()?.ocr16.gpool(
            self.runner.stream(),
            &p.shape,
            Operand {
                data: &src,
                layout: p.src.layout,
            },
            (&mut dst, p.dst.layout),
        )?;
        Ok(())
    }

    pub(super) fn gate(&self, table: &mut Table, s: &ScaleOp) -> Result<(), CudaRunError> {
        let gate = table.u16_read[s.gate.slot].view();
        let mut x = table.u16_write[s.x.slot].view_mut();
        self.runner.ocr16()?.ocr16.scale(
            self.runner.stream(),
            &s.shape,
            (&mut x, s.x.layout),
            (&gate, s.gate.layout),
        )?;
        Ok(())
    }

    pub(super) fn gelu(&self, table: &mut Table, g: GeluOp) -> Result<(), CudaRunError> {
        let mut x = table.u16_write[g.x].view_mut();
        self.runner
            .transformer()?
            .gelu
            .erf::<u16>(self.runner.stream(), &mut x)?;
        Ok(())
    }

    pub(super) fn transpose(&self, table: &mut Table, t: &TransposeOp) -> Result<(), CudaRunError> {
        let src = table.u16_read[t.src].view();
        let mut dst = table.u16_write[t.dst].view_mut();
        self.runner.transformer()?.elementwise.nhwc_to_nchw::<u16>(
            self.runner.stream(),
            &src,
            &mut dst,
            super::transformer::transpose_map(t),
        )?;
        Ok(())
    }

    pub(super) fn layer_norm(
        &self,
        table: &mut Table,
        n: &LayerNormOp,
    ) -> Result<(), CudaRunError> {
        let x = table.u16_read[n.src].view();
        let mut out = table.u16_write[n.dst].view_mut();
        self.runner.norm().layernorm::<u16>(
            self.runner.stream(),
            &x,
            LayerNormParams {
                w: &self.halves[n.weight.0 as usize],
                b: &self.halves[n.bias.0 as usize],
                eps: n.eps,
            },
            &mut out,
        )?;
        Ok(())
    }

    pub(super) fn rope(&self, table: &mut Table, r: &RopeOp) -> Result<(), CudaRunError> {
        let mut x = table.u16_write[r.x.slot].view_mut();
        self.runner.transformer()?.attn.rope::<u16>(
            self.runner.stream(),
            &r.shape,
            Target {
                data: &mut x,
                layout: r.x.layout,
            },
            (&self.wide[r.cos.0 as usize], &self.wide[r.sin.0 as usize]),
        )?;
        Ok(())
    }

    /// The attention of `a` on the scalar kernel, or on the tensor-core one when `flash`.
    pub(super) fn sdpa(
        &self,
        table: &mut Table,
        a: &SdpaOp,
        flash: bool,
    ) -> Result<(), CudaRunError> {
        let (q, k, v) = (
            table.u16_read[a.q.slot].view(),
            table.u16_read[a.k.slot].view(),
            table.u16_read[a.v.slot].view(),
        );
        let mut out = table.u16_write[a.out.slot].view_mut();
        let operands = SdpaOperands {
            q: AttnOperand {
                data: &q,
                layout: a.q.layout,
            },
            k: AttnOperand {
                data: &k,
                layout: a.k.layout,
            },
            v: AttnOperand {
                data: &v,
                layout: a.v.layout,
            },
            out: Target {
                data: &mut out,
                layout: a.out.layout,
            },
        };
        let stream = self.runner.stream();
        if flash {
            self.runner.vit16()?.attention(stream, &a.shape, operands)?;
        } else {
            self.runner
                .transformer()?
                .attn
                .sdpa::<u16>(stream, &a.shape, operands)?;
        }
        Ok(())
    }

    pub(super) fn rows(&self, table: &mut Table, r: &RowsOp) -> Result<(), CudaRunError> {
        let mut x = table.u16_write[r.x.slot].view_mut();
        let t = self.runner.transformer()?;
        let target = Target {
            data: &mut x,
            layout: r.x.layout,
        };
        let rows = &self.halves[r.table.0 as usize];
        if r.add {
            t.attn
                .add_rows::<u16>(self.runner.stream(), &r.shape, target, rows)?;
        } else {
            t.attn
                .set_rows::<u16>(self.runner.stream(), &r.shape, target, rows)?;
        }
        Ok(())
    }

    /// The product of `l`, with the GELU in its epilogue when `gelu`.
    pub(super) fn linear(
        &self,
        table: &mut Table,
        l: &LinearOp,
        gelu: bool,
    ) -> Result<(), CudaRunError> {
        let src = table.u16_read[l.src.slot].view();
        let mut dst = table.u16_write[l.dst.slot].view_mut();
        let linear = self.runner.linear()?;
        let launch = if gelu {
            Linear::run_gelu::<u16>
        } else {
            Linear::run::<u16>
        };
        launch(
            linear,
            self.runner.runtime().gpu(),
            &l.shape,
            LinearOperands {
                src: AttnOperand {
                    data: &src,
                    layout: l.src.layout,
                },
                weight: &self.halves[l.weight.0 as usize],
                bias: &self.halves[l.bias.0 as usize],
                dst: Target {
                    data: &mut dst,
                    layout: l.dst.layout,
                },
                accumulate: l.accumulate,
            },
        )?;
        Ok(())
    }
}
