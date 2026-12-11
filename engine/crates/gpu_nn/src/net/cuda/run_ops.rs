//! The launches of the FP32 steps of the convolutional families (the first layer, the convolutions,
//! the pools, the window, the attention and the `PReLU`): one function per op over the lowered op and
//! the table of device slices. Split from [`super::run`], which owns the runner and the dispatch.

use cudakit::cudarc::driver::CudaView;

use super::face_ops::PreluOp;
use super::lower::{AttnOp, ConvOp, FirstOp, MaxBlurOp, PoolOp, WindowOp};
use super::run::{CudaRunError, Runner};
use super::views::Table;
use crate::kernels::conv::{ConvArgs, Operand as ConvOperand};
use crate::kernels::yolo::Target;

pub(super) fn attention(
    runner: &Runner,
    table: &mut Table,
    a: &AttnOp,
) -> Result<(), CudaRunError> {
    let qkv = table.f32_read[a.qkv.slot].view();
    let [ctx, v] = table
        .f32_write
        .get_disjoint_mut([a.ctx.slot, a.v.slot])
        .map_err(|_| CudaRunError::Operands("attention writes one span twice".to_owned()))?;
    let (mut ctx_view, mut v_view) = (ctx.view_mut(), v.view_mut());
    runner.yolo.attn(
        &runner.stream,
        &a.shape,
        ConvOperand {
            data: &qkv,
            layout: a.qkv.layout,
        },
        (
            Target {
                data: &mut ctx_view,
                layout: a.ctx.layout,
            },
            Target {
                data: &mut v_view,
                layout: a.v.layout,
            },
        ),
    )?;
    Ok(())
}

pub(super) fn no_ids() -> CudaRunError {
    CudaRunError::Operands("a token step in a program fed planar pixels".to_owned())
}

pub(super) fn convolve(
    runner: &Runner,
    table: &mut Table,
    c: &ConvOp,
    weights: &[cudakit::cudarc::driver::CudaView<'_, f32>],
) -> Result<(), CudaRunError> {
    let src = table.f32_read[c.src.slot].view();
    let residual = c
        .residual
        .map(|r| (table.f32_read[r.slot].view(), r.layout));
    let args = ConvArgs {
        shape: c.shape,
        src: ConvOperand {
            data: &src,
            layout: c.src.layout,
        },
        weight: &weights[c.weight.0 as usize],
        wc: c.wc,
        bias: &weights[c.bias.0 as usize],
        act: c.act,
        residual: residual.as_ref().map(|(data, layout)| ConvOperand {
            data,
            layout: *layout,
        }),
    };
    let mut dst = table.f32_write[c.dst.slot].view_mut();
    if c.depthwise {
        runner
            .conv
            .conv_dw(&runner.stream, &args, &mut dst, c.dst.layout)?;
    } else {
        runner
            .conv
            .conv(&runner.stream, &args, &mut dst, c.dst.layout)?;
    }
    Ok(())
}

pub(super) fn first_layer(
    runner: &Runner,
    table: &mut Table,
    f: &FirstOp,
    (input, weights): (&CudaView<'_, u8>, &[CudaView<'_, f32>]),
) -> Result<(), CudaRunError> {
    let mut dst = table.f32_write[f.dst.slot].view_mut();
    runner.conv.conv_first_u8(
        &runner.stream,
        &f.shape,
        input,
        (
            &weights[f.weight.0 as usize],
            f.wc,
            &weights[f.bias.0 as usize],
        ),
        (f.act, f.centred),
        (&mut dst, f.dst.layout),
    )?;
    Ok(())
}

pub(super) fn max_blur(
    runner: &Runner,
    table: &mut Table,
    m: &MaxBlurOp,
    weights: &[cudakit::cudarc::driver::CudaView<'_, f32>],
) -> Result<(), CudaRunError> {
    let src = table.f32_read[m.src.slot].view();
    let mut dst = table.f32_write[m.dst.slot].view_mut();
    runner.conv.max_blur(
        &runner.stream,
        &m.shape,
        ConvOperand {
            data: &src,
            layout: m.src.layout,
        },
        &weights[m.weight.0 as usize],
        (&mut dst, m.dst.layout),
    )?;
    Ok(())
}

pub(super) fn window(runner: &Runner, table: &mut Table, w: &WindowOp) -> Result<(), CudaRunError> {
    let src = table.f32_read[w.src.slot].view();
    let mut dst = table.f32_write[w.dst.slot].view_mut();
    runner.conv.window(
        &runner.stream,
        (&w.shape, w.mode),
        ConvOperand {
            data: &src,
            layout: w.src.layout,
        },
        (&mut dst, w.dst.layout),
    )?;
    Ok(())
}

pub(super) fn prelu(
    runner: &Runner,
    table: &mut Table,
    p: &PreluOp,
    weights: &[cudakit::cudarc::driver::CudaView<'_, f32>],
) -> Result<(), CudaRunError> {
    let mut x = table.f32_write[p.x.slot].view_mut();
    runner.conv.prelu(
        &runner.stream,
        &p.shape,
        (&mut x, p.x.layout),
        &weights[p.slope.0 as usize],
    )?;
    Ok(())
}

pub(super) fn pool(runner: &Runner, table: &mut Table, p: &PoolOp) -> Result<(), CudaRunError> {
    let src = table.f32_read[p.src.slot].view();
    let mut dst = table.f32_write[p.dst.slot].view_mut();
    let from = ConvOperand {
        data: &src,
        layout: p.src.layout,
    };
    let to = Target {
        data: &mut dst,
        layout: p.dst.layout,
    };
    if p.upsample {
        runner.yolo.upsample2(&runner.stream, &p.shape, from, to)?;
    } else {
        runner.yolo.maxpool5(&runner.stream, &p.shape, from, to)?;
    }
    Ok(())
}
