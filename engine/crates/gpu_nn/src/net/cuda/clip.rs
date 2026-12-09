//! The launchers of the CLIP-family steps: the `clip` area, loaded by [`super::Runner::with_clip`]
//! so a detection-only or vision-transformer runner needs none of it built.
//!
//! Every function takes the lowered op and the table of device slices ([`Table`]); the launchers
//! check each view against the shape before they launch and the lowering proved every span lies in
//! the arena (see `views`). The ids are the program's own input, uploaded as `i32` words.

use cudakit::cudarc::driver::CudaView;

use super::clip_ops::{EotOp, GatherOp, ScaleOp};
use super::run::{CudaRunError, Runner, check_areas};
use super::views::Table;
use crate::kernels::NnKernels;
use crate::kernels::NnRuntime;
use crate::kernels::clip::Clip;
use crate::kernels::conv::Operand;
use crate::kernels::yolo::Target;

/// The areas a CLIP-family program needs besides the runner's own.
pub(super) const AREAS: [NnKernels; 1] = [NnKernels::Clip];

/// The loaded launchers of the CLIP-family steps.
#[derive(Debug)]
pub(super) struct ClipKernels {
    clip: Clip,
}

impl ClipKernels {
    /// Loads the area on `runtime`'s card.
    pub(super) fn load(runtime: &NnRuntime) -> Result<Self, CudaRunError> {
        check_areas(&AREAS)?;
        Ok(Self {
            clip: Clip::load(runtime)?,
        })
    }
}

type Weights<'w> = [CudaView<'w, f32>];

pub(super) fn scale(runner: &Runner, table: &mut Table, s: &ScaleOp) -> Result<(), CudaRunError> {
    let gate = table.f32_read[s.gate.slot].view();
    let mut x = table.f32_write[s.x.slot].view_mut();
    runner.clip()?.clip.scale(
        runner.stream(),
        &s.shape,
        Target {
            data: &mut x,
            layout: s.x.layout,
        },
        Operand {
            data: &gate,
            layout: s.gate.layout,
        },
    )?;
    Ok(())
}

pub(super) fn gather(
    runner: &Runner,
    table: &mut Table,
    g: &GatherOp,
    (ids, weights): (&CudaView<'_, i32>, &Weights<'_>),
) -> Result<(), CudaRunError> {
    let mut dst = table.f32_write[g.dst.slot].view_mut();
    runner.clip()?.clip.gather(
        runner.stream(),
        &g.shape,
        (ids, &weights[g.table.0 as usize]),
        Target {
            data: &mut dst,
            layout: g.dst.layout,
        },
    )?;
    Ok(())
}

pub(super) fn eot(
    runner: &Runner,
    table: &mut Table,
    e: &EotOp,
    ids: &CudaView<'_, i32>,
) -> Result<(), CudaRunError> {
    let src = table.f32_read[e.src.slot].view();
    let mut dst = table.f32_write[e.dst.slot].view_mut();
    runner.clip()?.clip.eot(
        runner.stream(),
        &e.shape,
        (
            ids,
            Operand {
                data: &src,
                layout: e.src.layout,
            },
        ),
        Target {
            data: &mut dst,
            layout: e.dst.layout,
        },
    )?;
    Ok(())
}
