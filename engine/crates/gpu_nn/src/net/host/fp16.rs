//! The FP16 forward pass on the host: what the FP16 device path computes, step by step.
//!
//! Activations live in the arena as FP32 words that hold FP16 values (every FP16 step rounds its
//! result once), so the same views, offsets and later FP32 steps serve both precisions. A step with an
//! FP16 kernel runs the emulation of that kernel ([`crate::reference::convmma`]): the dense and the
//! transposed convolution as the tensor-core kernel sums them (16 exact products per `mma`, FP32
//! accumulate), the first layer and the depthwise convolution with FP32 sums, the pools and the
//! upsample exact, the attention as the fused kernel where its shape fits (key dimension 32, value
//! dimension 64) and as the FP32 kernel with FP16 casts around it otherwise. Everything after the
//! last convolution (decode, DFL, softmax, the heads of the other tasks) is the FP32 island: it
//! reads the FP16 values exactly.
//!
//! Dense convolution weights are rounded to FP16 here (the device holds them as FP16 bits); a
//! convolution whose input has a channel count that is not a multiple of 8 has no tensor-core kernel and
//! is refused, as the device lowering refuses it. A step whose FP16 result is not finite sets the
//! overflow flag, and the run ends with [`HostError::Fp16Overflow`]: the batch has no FP16 answer.

use half::f16;

use super::{
    Attn, ConvKind, ConvShape, FirstConv, HostError, Layout, MapShape, MaxBlur, Memory, Pool,
    Residual, Step, View,
};
use crate::net::faces::Prelu;
use crate::net::fp16::{AttnForm, attention_form};
use crate::net::segpose::ConvT2;
use crate::net::{Conv, WeightId};
use crate::reference::convmma;
use crate::reference::storage::Storage;
use crate::reference::yolo::attn_emulate;
use crate::shape::AttnShape;

/// Whether a step runs in FP16 (the others are the FP32 island).
pub(super) fn is_fp16_step(step: &Step) -> bool {
    matches!(
        step,
        Step::First(_)
            | Step::MaxPool5(_)
            | Step::Upsample2(_)
            | Step::Attn(_)
            | Step::MaxBlur(_)
            | Step::Prelu(_)
            | Step::Conv(_)
            | Step::ConvT2(_)
    )
}

/// Runs a step [`is_fp16_step`] names in FP16. A step that list holds and this match does not is an
/// error, never a step left out of the run.
pub(super) fn run_step(
    mem: &mut Memory<'_>,
    weights: &[Vec<f32>],
    (index, step): (usize, &Step),
    planes: &[u8],
) -> Result<(), HostError> {
    match step {
        Step::First(f) => first(mem, weights, f, planes),
        Step::Conv(c) => convolve(mem, weights, c)?,
        Step::ConvT2(t) => convt2(mem, weights, (index, t))?,
        Step::MaxPool5(p) => pool(mem, p, false),
        Step::Upsample2(p) => pool(mem, p, true),
        Step::Attn(a) => attention(mem, a),
        Step::MaxBlur(m) => max_blur(mem, weights, m),
        Step::Prelu(p) => prelu(mem, weights, p),
        other => {
            return Err(HostError::Operands(format!(
                "step {index} has no FP16 emulation: {other:?}"
            )));
        }
    }
    Ok(())
}

/// The weights `id` as FP16 values.
fn halves(weights: &[Vec<f32>], id: WeightId) -> Vec<f16> {
    weights[id.0 as usize]
        .iter()
        .map(|w| f16::store(*w))
        .collect()
}

/// The values of `view` (and its offset) as FP16.
fn read(mem: &Memory<'_>, view: View) -> (Vec<f16>, usize) {
    let (values, base) = mem.read(view);
    (values.into_iter().map(f16::store).collect(), base)
}

/// Writes FP16 results into `view` and notes an overflow.
fn write(mem: &mut Memory<'_>, view: View, pixels: usize, out: &[f16]) {
    mem.overflow |= out.iter().any(|v| !v.is_finite());
    let wide: Vec<f32> = out.iter().map(|v| v.to_f32()).collect();
    mem.write(view, pixels, &wide);
}

fn first(mem: &mut Memory<'_>, weights: &[Vec<f32>], f: &FirstConv, input: &[u8]) {
    let shape = ConvShape {
        batch: mem.batch,
        h: f.in_hw.0,
        w: f.in_hw.1,
        c_in: 3,
        c_out: f.dst.c,
        k: f.k,
        stride: f.stride,
        pad: f.pad,
    };
    let out = convmma::first_u8(
        &shape,
        input,
        (&halves(weights, f.weight), f.wc),
        &weights[f.bias.0 as usize],
        (f.act, f.centred),
    );
    let (oh, ow) = shape.out_size().unwrap_or((0, 0));
    write(mem, f.dst, oh * ow, &out);
}

fn convolve(mem: &mut Memory<'_>, weights: &[Vec<f32>], c: &Conv) -> Result<(), HostError> {
    let shape = ConvShape {
        batch: mem.batch,
        h: c.in_hw.0,
        w: c.in_hw.1,
        c_in: c.src.c,
        c_out: c.dst.c,
        k: c.k,
        stride: c.stride,
        pad: c.pad,
    };
    let (src, base) = read(mem, c.src);
    let src_layout = mem.layout(c.src.buf);
    let residual = c.residual.map(|r| (read(mem, r), mem.layout(r.buf)));
    let residual = residual.as_ref().map(|((data, at), layout)| Residual {
        data: &data[*at..],
        layout: *layout,
    });
    let bias = &weights[c.bias.0 as usize];
    let out = match c.kind {
        ConvKind::Dense => {
            if !c.src.c.is_multiple_of(8) {
                return Err(HostError::Operands(format!(
                    "an FP16 convolution reads a multiple of 8 channels, not {}",
                    c.src.c
                )));
            }
            convmma::conv(
                &shape,
                c.wc,
                (&src[base..], src_layout),
                &halves(weights, c.weight),
                bias,
                c.act,
                residual,
            )
        }
        ConvKind::Depthwise => convmma::dw(
            &shape,
            (&src[base..], src_layout),
            (&weights[c.weight.0 as usize], c.wc),
            bias,
            c.act,
            residual,
        ),
    };
    let (oh, ow) = shape.out_size().unwrap_or((0, 0));
    write(mem, c.dst, oh * ow, &out);
    Ok(())
}

/// The transposed convolution as the device's two launches ([`convmma::convt2`]).
fn convt2(
    mem: &mut Memory<'_>,
    weights: &[Vec<f32>],
    (index, t): (usize, &ConvT2),
) -> Result<(), HostError> {
    if let Some(reason) = t.tensor_core_refusal(&mem.program.buffers) {
        return Err(HostError::Operands(format!(
            "step {index}: an FP16 transposed convolution {reason}"
        )));
    }
    let map = MapShape {
        batch: mem.batch,
        h: t.in_hw.0,
        w: t.in_hw.1,
        c: t.src.c,
    };
    let (src, base) = read(mem, t.src);
    let out = convmma::convt2(
        map,
        (&src[base..], mem.layout(t.src.buf)),
        &halves(weights, t.weight),
        &weights[t.bias.0 as usize],
        (t.dst.c, t.wc),
    );
    write(mem, t.dst, 4 * map.h * map.w, &out);
    Ok(())
}

fn pool(mem: &mut Memory<'_>, p: &Pool, up: bool) {
    let shape = MapShape {
        batch: mem.batch,
        h: p.in_hw.0,
        w: p.in_hw.1,
        c: p.src.c,
    };
    let (src, base) = read(mem, p.src);
    let layout = mem.layout(p.src.buf);
    let (out, pixels) = if up {
        (
            convmma::upsample2(&shape, &src[base..], layout),
            4 * shape.h * shape.w,
        )
    } else {
        (
            convmma::maxpool5(&shape, &src[base..], layout),
            shape.h * shape.w,
        )
    };
    write(mem, p.dst, pixels, &out);
}

fn attention(mem: &mut Memory<'_>, a: &Attn) {
    let shape = AttnShape {
        batch: mem.batch,
        tokens: a.hw.0 * a.hw.1,
        heads: a.heads,
        key_dim: a.key_dim,
        head_dim: a.head_dim,
        scale: a.scale,
    };
    let (qkv, base) = read(mem, a.qkv);
    let layout: Layout = mem.layout(a.qkv.buf);
    let qkv = &qkv[base..];
    let out = match attention_form(&shape) {
        AttnForm::Flash => convmma::attn_flash(&shape, qkv, layout),
        AttnForm::Island => {
            // The FP32 kernel between two casts.
            let wide: Vec<f32> = qkv.iter().map(|v| v.to_f32()).collect();
            let island = attn_emulate(&shape, &wide, layout);
            crate::reference::yolo::AttnOut {
                ctx: island.ctx.iter().map(|v| f16::store(*v)).collect(),
                v: island.v.iter().map(|v| f16::store(*v)).collect(),
            }
        }
    };
    write(mem, a.ctx, shape.tokens, &out.ctx);
    write(mem, a.v_out, shape.tokens, &out.v);
}

fn max_blur(mem: &mut Memory<'_>, weights: &[Vec<f32>], m: &MaxBlur) {
    let shape = MapShape {
        batch: mem.batch,
        h: m.in_hw.0,
        w: m.in_hw.1,
        c: m.src.c,
    };
    let (src, base) = read(mem, m.src);
    let out = convmma::max_blur(
        &shape,
        &src[base..],
        mem.layout(m.src.buf),
        &weights[m.weight.0 as usize],
    );
    let (oh, ow) = shape.max_blur_size().unwrap_or((0, 0));
    write(mem, m.dst, oh * ow, &out);
}

fn prelu(mem: &mut Memory<'_>, weights: &[Vec<f32>], p: &Prelu) {
    let shape = MapShape {
        batch: mem.batch,
        h: p.hw.0,
        w: p.hw.1,
        c: p.x.c,
    };
    let (x, base) = read(mem, p.x);
    let out = convmma::prelu(
        &shape,
        (&x[base..], mem.layout(p.x.buf)),
        &weights[p.slope.0 as usize],
    );
    write(mem, p.x, p.hw.0 * p.hw.1, &out);
}

#[cfg(test)]
mod tests {
    use super::{HostError, Memory, Step, is_fp16_step, run_step};
    use crate::net::host::Arena;
    use crate::net::{BufferId, LoadValues, Program, ProgramInput, View};

    #[test]
    fn a_step_with_no_fp16_emulation_is_an_error_that_names_it() {
        // The dispatch used to end in an arm that did nothing: a step listed as FP16 without its
        // emulation was left out of the run and its buffer kept whatever it held.
        let step = Step::LoadValues(LoadValues {
            dst: View {
                buf: BufferId(0),
                c_off: 0,
                c: 8,
                row_off: 0,
            },
        });
        assert!(!is_fp16_step(&step));
        let program = Program {
            buffers: Vec::new(),
            weights: Vec::new(),
            steps: Vec::new(),
            input: ProgramInput::Planes { hw: (1, 1) },
            output: BufferId(0),
        };
        let arena = Arena {
            offsets: Vec::new(),
            total_bytes: 0,
        };
        let mut mem = Memory {
            words: Vec::new(),
            arena: &arena,
            program: &program,
            batch: 1,
            ids: &[],
            suppression: &[],
            overflow: false,
        };
        let refused = run_step(&mut mem, &[], (7, &step), &[]);
        assert!(
            matches!(&refused, Err(HostError::Operands(what))
                if what.starts_with("step 7 has no FP16 emulation")),
            "{refused:?}"
        );
    }
}
