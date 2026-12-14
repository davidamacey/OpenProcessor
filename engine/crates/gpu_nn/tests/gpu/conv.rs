//! The `conv` area (dense, first layer, depthwise) and the DFL and attention kernels of the `yolo` area
//! on a real device: each result against the f64 oracle under the kernel's row of
//! `engine/kernels/tolerances.toml` (the device's figure, which with the host emulation's and the
//! oracle's against the framework sets the limit, plan section 7 rung 2), and against the host
//! emulation (printed). The cases are those of the host tests `numerics_yolo.rs`.
//!
//! `CUDAKIT_REQUIRE_GPU=1 OP_NUMERICS_MEASURE=1 cargo test -p gpu_nn --features kernels --test gpu -- --nocapture conv::`
//! prints every figure and judges nothing: the way to measure a limit.

use cudakit::Error;
use gpu_nn::kernels::NnRuntime;
use gpu_nn::kernels::conv::{Conv, ConvArgs, Operand};
use gpu_nn::kernels::yolo::{Target, Yolo};
use gpu_nn::reference::conv::{ConvOperands, Residual, conv as host_conv, conv_first_u8, dwconv};
use gpu_nn::reference::yolo::{attn_emulate, attn_oracle, dfl};
use gpu_nn::shape::{Activation, AttnShape, ConvShape, Layout, MapShape};

use crate::common::{cmp32, passes, round32, values, wide32};
use crate::device::open;

struct Case {
    name: &'static str,
    shape: ConvShape,
    act: Activation,
    residual: bool,
}

fn cases() -> Vec<Case> {
    let s = |batch, h, w, c_in, c_out, k, stride, pad| ConvShape {
        batch,
        h,
        w,
        c_in,
        c_out,
        k,
        stride,
        pad,
    };
    vec![
        Case {
            name: "3x3 s2 odd map",
            shape: s(2, 11, 13, 5, 7, 3, 2, 1),
            act: Activation::Silu,
            residual: false,
        },
        Case {
            name: "1x1 sigmoid",
            shape: s(2, 7, 9, 16, 9, 1, 1, 0),
            act: Activation::Sigmoid,
            residual: false,
        },
        Case {
            name: "3x3 s1 residual",
            shape: s(1, 10, 10, 24, 8, 3, 1, 1),
            act: Activation::Silu,
            residual: true,
        },
        Case {
            name: "3x3 s1 relu after residual",
            shape: s(2, 9, 9, 24, 8, 3, 1, 1),
            act: Activation::ReluAfterResidual,
            residual: true,
        },
        Case {
            name: "3x3 s1 pad 0, every tap read",
            shape: s(2, 9, 10, 5, 8, 3, 1, 0),
            act: Activation::Silu,
            residual: false,
        },
        Case {
            name: "3x3 s1 deep",
            shape: s(1, 8, 8, 96, 16, 3, 1, 1),
            act: Activation::None,
            residual: false,
        },
    ]
}

/// Weights `[oc][k * k][wc]`, the channels past `c_in` set to 1000 so a kernel that reads them fails.
fn weights(shape: &ConvShape, wc: usize, seed: u32) -> Vec<f32> {
    let mut w = values(shape.c_out * shape.k * shape.k * wc, seed, -0.5, 0.5);
    for (i, v) in w.iter_mut().enumerate() {
        if i % wc >= shape.c_in {
            *v = 1000.0;
        }
    }
    w
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_dense_conv_matches_the_oracle_on_the_device() -> Result<(), Error> {
    let runtime = open()?;
    let stream = runtime.stream();
    let kernel = Conv::load(&runtime)?;
    for (n, case) in cases().iter().enumerate() {
        let (s, seed) = (&case.shape, 100 + 10 * n as u32);
        let wc = s.c_in.next_multiple_of(8);
        let (oh, ow) = s.out_size().expect("a valid case");
        let src = values(s.batch * s.h * s.w * s.c_in, seed, -2.0, 2.0);
        let weight = weights(s, wc, seed + 1);
        let bias = values(s.c_out, seed + 2, -1.0, 1.0);
        let res = values(s.batch * oh * ow * s.c_out, seed + 3, -1.0, 1.0);
        let (src_layout, out_layout) = (
            Layout::dense(s.h, s.w, s.c_in),
            Layout::dense(oh, ow, s.c_out),
        );
        let (d_src, d_w, d_b, d_res) = (
            stream.clone_htod(&src)?,
            stream.clone_htod(&weight)?,
            stream.clone_htod(&bias)?,
            stream.clone_htod(&res)?,
        );
        let mut out = stream.alloc_zeros::<f32>(s.batch * oh * ow * s.c_out)?;
        kernel.conv(
            stream,
            &ConvArgs {
                shape: *s,
                src: Operand {
                    data: &d_src.as_view(),
                    layout: src_layout,
                },
                weight: &d_w.as_view(),
                wc,
                bias: &d_b.as_view(),
                act: case.act,
                residual: case.residual.then_some(Operand {
                    data: &d_res.as_view(),
                    layout: out_layout,
                }),
            },
            &mut out.as_view_mut(),
            out_layout,
        )?;
        let got = stream.clone_dtoh(&out)?;
        let run = |src: &[f64], w: &[f64], b: &[f64], r: &[f64]| {
            host_conv(
                s,
                &ConvOperands {
                    src,
                    src_layout,
                    weight: w,
                    wc,
                    bias: b,
                    act: case.act,
                    residual: case.residual.then_some(Residual {
                        data: r,
                        layout: out_layout,
                    }),
                },
            )
        };
        let want = round32(
            run(
                &wide32(&src),
                &wide32(&weight),
                &wide32(&bias),
                &wide32(&res),
            )
            .into_iter(),
        );
        passes("conv_nhwc_f32", case.name, &cmp32(&got, &want));
        let emulated = host_conv(
            s,
            &ConvOperands {
                src: &src,
                src_layout,
                weight: &weight,
                wc,
                bias: &bias,
                act: case.act,
                residual: case.residual.then_some(Residual {
                    data: &res,
                    layout: out_layout,
                }),
            },
        );
        eprintln!(
            "conv_nhwc_f32 [{}] device against emulation: {:?}",
            case.name,
            cmp32(&got, &emulated)
        );
    }
    Ok(())
}

/// The dense convolution of one pixel over `src` with unit weights on the device.
fn unit_sum_on_the_device(runtime: &NnRuntime, src: &[f32]) -> Result<f32, Error> {
    let stream = runtime.stream();
    let kernel = Conv::load(runtime)?;
    let c = src.len();
    let shape = ConvShape {
        batch: 1,
        h: 1,
        w: 1,
        c_in: c,
        c_out: 1,
        k: 1,
        stride: 1,
        pad: 0,
    };
    let (d_src, d_w, d_b) = (
        stream.clone_htod(src)?,
        stream.clone_htod(&vec![1.0f32; c])?,
        stream.clone_htod(&[0.0f32])?,
    );
    let mut out = stream.alloc_zeros::<f32>(1)?;
    kernel.conv(
        stream,
        &ConvArgs {
            shape,
            src: Operand {
                data: &d_src.as_view(),
                layout: Layout::dense(1, 1, c),
            },
            weight: &d_w.as_view(),
            wc: c,
            bias: &d_b.as_view(),
            act: Activation::None,
            residual: None,
        },
        &mut out.as_view_mut(),
        Layout::dense(1, 1, 1),
    )?;
    Ok(stream.clone_dtoh(&out)?[0])
}

/// The cases of `the_dense_sum_adds_*` in `reference_yolo_hand_values.rs`: the device's order is the
/// emulation's, 16 channels to a block sum and 16 block sums to a group sum (a sequential sum gives
/// 16 777 216 in both).
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_dense_conv_adds_in_blocks_on_the_device() -> Result<(), Error> {
    let runtime = open()?;
    let mut blocks = vec![1.0f32; 40];
    blocks[0] = 16_777_216.0;
    assert_eq!(unit_sum_on_the_device(&runtime, &blocks)?, 16_777_240.0);
    let mut groups = vec![0.0f32; 320];
    groups[0] = 16_777_216.0;
    for block in 1..20 {
        groups[16 * block] = 1.0;
    }
    assert_eq!(unit_sum_on_the_device(&runtime, &groups)?, 16_777_220.0);
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_first_layer_matches_the_oracle_on_the_device_plain_and_centred() -> Result<(), Error> {
    let runtime = open()?;
    let stream = runtime.stream();
    let kernel = Conv::load(&runtime)?;
    let shape = ConvShape {
        batch: 2,
        h: 15,
        w: 17,
        c_in: 3,
        c_out: 8,
        k: 3,
        stride: 2,
        pad: 1,
    };
    let bytes: Vec<u8> = values(2 * 3 * 15 * 17, 301, 0.0, 255.9)
        .iter()
        .map(|v| *v as u8)
        .collect();
    let w = weights(&shape, 8, 302);
    let b = values(8, 303, -1.0, 1.0);
    let (oh, ow) = shape.out_size().expect("a valid case");
    let out_layout = Layout::dense(oh, ow, 8);
    let (d_src, d_w, d_b) = (
        stream.clone_htod(&bytes)?,
        stream.clone_htod(&w)?,
        stream.clone_htod(&b)?,
    );
    for (act, centred, name) in [
        (Activation::Silu, false, "2 x 3 x 15 x 17, 3x3 s2"),
        (Activation::Relu, true, "2 x 3 x 15 x 17, 3x3 s2, centred"),
    ] {
        let mut out = stream.alloc_zeros::<f32>(2 * oh * ow * 8)?;
        kernel.conv_first_u8(
            stream,
            &shape,
            &d_src.as_view(),
            (&d_w.as_view(), 8, &d_b.as_view()),
            (act, centred),
            (&mut out.as_view_mut(), out_layout),
        )?;
        let got = stream.clone_dtoh(&out)?;
        let want = round32(
            conv_first_u8(&shape, &bytes, &wide32(&w), 8, &wide32(&b), act, centred).into_iter(),
        );
        passes("conv_first_u8_f32", name, &cmp32(&got, &want));
        eprintln!(
            "conv_first_u8_f32 [{name}] device against emulation: {:?}",
            cmp32(
                &got,
                &conv_first_u8(&shape, &bytes, &w, 8, &b, act, centred)
            )
        );
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_depthwise_conv_matches_the_oracle_on_the_device_with_and_without_a_multiplier()
-> Result<(), Error> {
    let runtime = open()?;
    let stream = runtime.stream();
    let kernel = Conv::load(&runtime)?;
    for (c_in, mult, stride, pad, act, name) in [
        (12, 1, 1, 1, Activation::Silu, "2 x 9 x 11 x 12"),
        (
            6,
            2,
            2,
            1,
            Activation::Relu,
            "multiplier 2, 2 x 9 x 11 x 6, stride 2",
        ),
        (
            12,
            1,
            1,
            0,
            Activation::Silu,
            "2 x 9 x 11 x 12, pad 0, every tap read",
        ),
    ] {
        let c_out = c_in * mult;
        let shape = ConvShape {
            batch: 2,
            h: 9,
            w: 11,
            c_in,
            c_out,
            k: 3,
            stride,
            pad,
        };
        let wc = 16;
        let (oh, ow) = shape.out_size().expect("a valid case");
        let src = values(2 * 9 * 11 * c_in, 311, -2.0, 2.0);
        let w = values(9 * wc, 312, -0.5, 0.5);
        let b = values(c_out, 313, -1.0, 1.0);
        let (src_layout, out_layout) = (Layout::dense(9, 11, c_in), Layout::dense(oh, ow, c_out));
        let (d_src, d_w, d_b) = (
            stream.clone_htod(&src)?,
            stream.clone_htod(&w)?,
            stream.clone_htod(&b)?,
        );
        let mut out = stream.alloc_zeros::<f32>(2 * oh * ow * c_out)?;
        kernel.conv_dw(
            stream,
            &ConvArgs {
                shape,
                src: Operand {
                    data: &d_src.as_view(),
                    layout: src_layout,
                },
                weight: &d_w.as_view(),
                wc,
                bias: &d_b.as_view(),
                act,
                residual: None,
            },
            &mut out.as_view_mut(),
            out_layout,
        )?;
        let got = stream.clone_dtoh(&out)?;
        let (ws, ww, wb) = (wide32(&src), wide32(&w), wide32(&b));
        let want = round32(
            dwconv(
                &shape,
                &ConvOperands {
                    src: &ws,
                    src_layout,
                    weight: &ww,
                    wc,
                    bias: &wb,
                    act,
                    residual: None,
                },
            )
            .into_iter(),
        );
        passes("conv_dw_f32", name, &cmp32(&got, &want));
        let emulated = dwconv(
            &shape,
            &ConvOperands {
                src: &src,
                src_layout,
                weight: &w,
                wc,
                bias: &b,
                act,
                residual: None,
            },
        );
        eprintln!(
            "conv_dw_f32 [{name}] device against emulation: {:?}",
            cmp32(&got, &emulated)
        );
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_dfl_matches_the_oracle_on_the_device() -> Result<(), Error> {
    let runtime = open()?;
    let stream = runtime.stream();
    let kernel = Yolo::load(&runtime)?;
    let shape = MapShape {
        batch: 2,
        h: 5,
        w: 7,
        c: 64,
    };
    let src = values(2 * 5 * 7 * 64, 331, -4.0, 4.0);
    let layout = Layout::dense(5, 7, 64);
    let out_layout = Layout::dense(5, 7, 4);
    let d_src = stream.clone_htod(&src)?;
    let mut out = stream.alloc_zeros::<f32>(2 * 5 * 7 * 4)?;
    kernel.dfl(
        stream,
        &shape,
        16,
        (
            Operand {
                data: &d_src.as_view(),
                layout,
            },
            Target {
                data: &mut out.as_view_mut(),
                layout: out_layout,
            },
        ),
    )?;
    let got = stream.clone_dtoh(&out)?;
    let want = round32(dfl(&shape, &wide32(&src), layout, 16).into_iter());
    passes("yolo_dfl_f32", "2 x 5 x 7, reg_max 16", &cmp32(&got, &want));
    eprintln!(
        "yolo_dfl_f32 device against emulation: {:?}",
        cmp32(&got, &dfl(&shape, &src, layout, 16))
    );
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_attention_matches_the_oracle_on_the_device() -> Result<(), Error> {
    let runtime = open()?;
    let stream = runtime.stream();
    let kernel = Yolo::load(&runtime)?;
    let shape = AttnShape {
        batch: 2,
        tokens: 37,
        heads: 2,
        key_dim: 8,
        head_dim: 16,
        scale: 8f32.powf(-0.5),
    };
    let layout = Layout::dense(1, 37, 2 * (2 * 8 + 16));
    let out_layout = Layout::dense(1, 37, 2 * 16);
    let qkv = values(2 * 37 * 64, 341, -1.5, 1.5);
    let d_qkv = stream.clone_htod(&qkv)?;
    let (mut ctx, mut v) = (
        stream.alloc_zeros::<f32>(2 * 37 * 32)?,
        stream.alloc_zeros::<f32>(2 * 37 * 32)?,
    );
    kernel.attn(
        stream,
        &shape,
        Operand {
            data: &d_qkv.as_view(),
            layout,
        },
        (
            Target {
                data: &mut ctx.as_view_mut(),
                layout: out_layout,
            },
            Target {
                data: &mut v.as_view_mut(),
                layout: out_layout,
            },
        ),
    )?;
    let (got_ctx, got_v) = (stream.clone_dtoh(&ctx)?, stream.clone_dtoh(&v)?);
    let want = attn_oracle::<f64>(&shape, &wide32(&qkv), layout);
    passes(
        "yolo_attn_f32",
        "2 x 37 tokens x 2 heads",
        &cmp32(&got_ctx, &round32(want.ctx.iter().copied())),
    );
    passes(
        "yolo_attn_f32",
        "value copy",
        &cmp32(&got_v, &round32(want.v.iter().copied())),
    );
    eprintln!(
        "yolo_attn_f32 device against emulation: {:?}",
        cmp32(&got_ctx, &attn_emulate(&shape, &qkv, layout).ctx)
    );
    Ok(())
}
