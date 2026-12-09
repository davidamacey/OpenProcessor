//! The `convmma` area (FP16 tensor cores, compute capability 8.0 and newer) on a real device: the five
//! convolution tiles, the fused attention kernel (arm B), the FP16 first layer and depthwise
//! convolution, and the two casts with the overflow flag, each against the f64 oracle on the same FP16
//! values under the kernel's row of `engine/kernels/tolerances.toml` (the device's figure, which with
//! the host emulation's and the oracle's against the framework sets the limit, plan section 7 rung 2),
//! and against the host emulation (printed). The cases are those of the host tests
//! `numerics_convmma.rs`. A card below compute capability 8.0 skips with a note.
//!
//! `CUDAKIT_REQUIRE_GPU=1 OP_NUMERICS_MEASURE=1 cargo test -p gpu_nn --features kernels --test gpu -- --nocapture convmma::`
//! prints every figure and judges nothing.

use cudakit::Error;
use gpu_nn::kernels::convmma::{ConvArgs, ConvMma, Geometry, Operand, Tile};
use gpu_nn::kernels::convmma_layers::{DwArgs, Layers};
use gpu_nn::reference::conv::{ConvOperands, Residual, conv as conv_oracle, conv_first_u8, dwconv};
use gpu_nn::reference::convmma::{self, attn_flash};
use gpu_nn::reference::yolo::attn_oracle;
use gpu_nn::shape::{Activation, AttnShape, ConvShape, Layout, MapShape};
use half::f16;

use crate::common::{cmp16, halves, passes, round16, values, wide, wide32};
use crate::device::open;

const TILES: [(Tile, &str); 5] = [
    (Tile::T64x128, "convmma_f16_t64x128"),
    (Tile::T64x64W8, "convmma_f16_t64x64w8"),
    (Tile::T64x64W4, "convmma_f16_t64x64w4"),
    (Tile::T64x32, "convmma_f16_t64x32"),
    (Tile::T32x32, "convmma_f16_t32x32"),
];

fn bits(v: &[f16]) -> Vec<u16> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn from_bits(v: &[u16]) -> Vec<f16> {
    v.iter().map(|x| f16::from_bits(*x)).collect()
}

struct Case {
    name: &'static str,
    shape: ConvShape,
    act: Activation,
    residual: bool,
    src_pix: usize,
}

const fn shape(
    batch: usize,
    (h, w): (usize, usize),
    (c_in, c_out): (usize, usize),
    (k, stride, pad): (usize, usize, usize),
) -> ConvShape {
    ConvShape {
        batch,
        h,
        w,
        c_in,
        c_out,
        k,
        stride,
        pad,
    }
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "1x1 s1",
            shape: shape(2, (7, 9), (16, 24), (1, 1, 0)),
            act: Activation::Silu,
            residual: false,
            src_pix: 16,
        },
        Case {
            name: "3x3 s1 residual",
            shape: shape(1, (10, 10), (24, 40), (3, 1, 1)),
            act: Activation::Silu,
            residual: true,
            src_pix: 24,
        },
        Case {
            name: "3x3 s2",
            shape: shape(2, (13, 11), (16, 33), (3, 2, 1)),
            act: Activation::Silu,
            residual: false,
            src_pix: 16,
        },
        Case {
            name: "3x3 s1 deep, view of a wider buffer",
            shape: shape(1, (8, 8), (96, 16), (3, 1, 1)),
            act: Activation::None,
            residual: false,
            src_pix: 104,
        },
        Case {
            name: "3x3 s1 relu after the residual",
            shape: shape(2, (10, 10), (24, 40), (3, 1, 1)),
            act: Activation::ReluAfterResidual,
            residual: true,
            src_pix: 24,
        },
        Case {
            name: "2x2 s2 pad 0, the pooled shortcut",
            shape: shape(2, (12, 14), (32, 24), (2, 2, 0)),
            act: Activation::None,
            residual: false,
            src_pix: 32,
        },
        Case {
            name: "3x3 s1 two output channels, the class head",
            shape: shape(1, (10, 12), (80, 2), (3, 1, 1)),
            act: Activation::Sigmoid,
            residual: false,
            src_pix: 80,
        },
        Case {
            name: "1x1 odd output channels",
            shape: shape(1, (6, 6), (32, 9), (1, 1, 0)),
            act: Activation::Relu,
            residual: false,
            src_pix: 32,
        },
    ]
}

/// Input (a view of a wider buffer whose other channels hold 1000, so a kernel that reads them
/// fails), weights, bias and residual of a case.
fn data(case: &Case, seed: u32) -> (Vec<f16>, Vec<f16>, Vec<f32>, Vec<f16>) {
    let s = &case.shape;
    let wc = s.c_in.next_multiple_of(8);
    let (oh, ow) = s.out_size().expect("a valid case");
    let mut raw = values(s.batch * s.h * s.w * case.src_pix, seed, -2.0, 2.0);
    for (i, v) in raw.iter_mut().enumerate() {
        if i % case.src_pix >= s.c_in {
            *v = 1000.0;
        }
    }
    (
        halves(&raw),
        halves(&values(s.c_out * s.k * s.k * wc, seed + 1, -0.5, 0.5)),
        values(s.c_out, seed + 2, -1.0, 1.0),
        halves(&values(s.batch * oh * ow * s.c_out, seed + 3, -1.0, 1.0)),
    )
}

#[test]
fn every_tile_of_the_tensor_core_conv_matches_the_oracle_on_the_device() -> Result<(), Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let Ok(kernel) = ConvMma::load(&runtime) else {
        eprintln!("skipping: the convmma kernels need compute capability 8.0");
        return Ok(());
    };
    let stream = runtime.stream();
    for (n, case) in cases().iter().enumerate() {
        let (s, seed) = (&case.shape, 11 + 10 * n as u32);
        let wc = s.c_in.next_multiple_of(8);
        let (oh, ow) = s.out_size().expect("a valid case");
        let (src, weight, bias, res) = data(case, seed);
        let src_layout = Layout {
            pix: case.src_pix,
            img: s.h * s.w * case.src_pix,
        };
        let out_layout = Layout::dense(oh, ow, s.c_out);
        let residual = case.residual.then_some(Residual {
            data: res.as_slice(),
            layout: out_layout,
        });
        let res64 = wide(&res);
        let want = round16(
            conv_oracle::<f64>(
                s,
                &ConvOperands {
                    src: &wide(&src),
                    src_layout,
                    weight: &wide(&weight),
                    wc,
                    bias: &wide32(&bias),
                    act: case.act,
                    residual: case.residual.then_some(Residual {
                        data: &res64,
                        layout: out_layout,
                    }),
                },
            )
            .into_iter(),
        );
        let emulated = convmma::conv(
            s,
            wc,
            (&src, src_layout),
            &weight,
            &bias,
            case.act,
            residual,
        );
        let (d_src, d_w, d_b, d_res) = (
            stream.clone_htod(&bits(&src))?,
            stream.clone_htod(&bits(&weight))?,
            stream.clone_htod(&bias)?,
            stream.clone_htod(&bits(&res))?,
        );
        for (tile, row) in TILES {
            let mut out = stream.alloc_zeros::<u16>(s.batch * oh * ow * s.c_out)?;
            kernel.conv(
                stream,
                tile,
                &ConvArgs {
                    geometry: Geometry {
                        shape: *s,
                        wc,
                        w_stride: s.k * s.k * wc,
                        src_z: 0,
                        w_z: 0,
                        dst_z: 0,
                        groups: 1,
                    },
                    src: Operand {
                        data: &d_src.as_view(),
                        layout: src_layout,
                    },
                    weight: &d_w.as_view(),
                    bias: &d_b.as_view(),
                    act: case.act,
                    alpha: 1.0,
                    residual: case.residual.then_some(Operand {
                        data: &d_res.as_view(),
                        layout: out_layout,
                    }),
                },
                (&mut out.as_view_mut(), out_layout),
            )?;
            let got = from_bits(&stream.clone_dtoh(&out)?);
            passes(row, case.name, &cmp16(&got, &want));
            eprintln!(
                "{row} [{}] device against emulation: {:?}",
                case.name,
                cmp16(&got, &emulated)
            );
        }
    }
    Ok(())
}

#[test]
fn the_fused_attention_matches_the_oracle_on_the_device() -> Result<(), Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let Ok(kernel) = ConvMma::load(&runtime) else {
        eprintln!("skipping: the convmma kernels need compute capability 8.0");
        return Ok(());
    };
    let stream = runtime.stream();
    let shape = AttnShape {
        batch: 2,
        tokens: 72,
        heads: 2,
        key_dim: 32,
        head_dim: 64,
        scale: 32f32.powf(-0.5),
    };
    let span = shape.heads * (2 * shape.key_dim + shape.head_dim);
    let layout = Layout::dense(shape.tokens, 1, span);
    let qkv = halves(&values(shape.batch * shape.tokens * span, 31, -1.5, 1.5));
    let out_c = shape.heads * shape.head_dim;
    let out_layout = Layout::dense(shape.tokens, 1, out_c);
    let d_qkv = stream.clone_htod(&bits(&qkv))?;
    let mut ctx = stream.alloc_zeros::<u16>(shape.batch * shape.tokens * out_c)?;
    let mut v = stream.alloc_zeros::<u16>(shape.batch * shape.tokens * out_c)?;
    kernel.attn_flash(
        stream,
        &shape,
        Operand {
            data: &d_qkv.as_view(),
            layout,
        },
        (&mut ctx.as_view_mut(), out_layout),
        (&mut v.as_view_mut(), out_layout),
    )?;
    let (got, got_v) = (
        from_bits(&stream.clone_dtoh(&ctx)?),
        from_bits(&stream.clone_dtoh(&v)?),
    );
    let oracle = attn_oracle::<f64>(&shape, &wide(&qkv), layout);
    let want = round16(oracle.ctx.iter().copied());
    passes("convmma_attn_f16", "arm B, fused", &cmp16(&got, &want));
    assert_eq!(
        bits(&got_v),
        bits(&round16(oracle.v.iter().copied())),
        "the value copy is exact"
    );
    eprintln!(
        "convmma_attn_f16 device against emulation: {:?}",
        cmp16(&got, &attn_flash(&shape, &qkv, layout).ctx)
    );
    Ok(())
}

fn byte_values(len: usize, seed: u32) -> Vec<u8> {
    values(len, seed, 0.0, 255.999)
        .into_iter()
        .map(|v| v as u8)
        .collect()
}

#[test]
fn the_fp16_first_layer_matches_the_oracle_on_the_device() -> Result<(), Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let stream = runtime.stream();
    let layers = Layers::load(&runtime)?;
    let s = shape(2, (11, 9), (3, 16), (3, 2, 1));
    let wc = 8;
    let (oh, ow) = s.out_size().expect("a valid case");
    let weight = halves(&values(16 * 9 * wc, 4, -0.5, 0.5));
    let bias = values(16, 5, -1.0, 1.0);
    let (d_w, d_b) = (
        stream.clone_htod(&bits(&weight))?,
        stream.clone_htod(&bias)?,
    );
    for (seed, centred, name) in [(3, false, "3x3 s2 silu"), (13, true, "3x3 s2 silu centred")] {
        let src = byte_values(2 * 3 * 11 * 9, seed);
        let d_src = stream.clone_htod(&src)?;
        let mut out = stream.alloc_zeros::<u16>(2 * oh * ow * 16)?;
        layers.first_u8(
            stream,
            &s,
            &d_src.as_view(),
            (&d_w.as_view(), wc, &d_b.as_view()),
            (Activation::Silu, centred),
            (&mut out.as_view_mut(), Layout::dense(oh, ow, 16)),
        )?;
        let got = from_bits(&stream.clone_dtoh(&out)?);
        let want = round16(
            conv_first_u8::<f64>(
                &s,
                &src,
                &wide(&weight),
                wc,
                &wide32(&bias),
                Activation::Silu,
                centred,
            )
            .into_iter(),
        );
        passes("convmma_first_u8_f16", name, &cmp16(&got, &want));
        eprintln!(
            "convmma_first_u8_f16 [{name}] device against emulation: {:?}",
            cmp16(
                &got,
                &convmma::first_u8(&s, &src, (&weight, wc), &bias, (Activation::Silu, centred))
            )
        );
    }
    Ok(())
}

#[test]
fn the_fp16_depthwise_conv_matches_the_oracle_on_the_device() -> Result<(), Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let stream = runtime.stream();
    let layers = Layers::load(&runtime)?;
    for (name, c_in, c_out, residual) in [("plain", 24, 24, true), ("multiplier 2", 12, 24, false)]
    {
        let s = shape(2, (9, 10), (c_in, c_out), (3, 1, 1));
        let (src_layout, res_layout) = (Layout::dense(9, 10, c_in), Layout::dense(9, 10, c_out));
        let src = halves(&values(2 * 9 * 10 * c_in, 7, -2.0, 2.0));
        let weight = values(9 * c_out, 8, -0.5, 0.5);
        let bias = values(c_out, 9, -1.0, 1.0);
        let res = halves(&values(2 * 9 * 10 * c_out, 10, -1.0, 1.0));
        let (d_src, d_w, d_b, d_res) = (
            stream.clone_htod(&bits(&src))?,
            stream.clone_htod(&weight)?,
            stream.clone_htod(&bias)?,
            stream.clone_htod(&bits(&res))?,
        );
        let mut out = stream.alloc_zeros::<u16>(2 * 9 * 10 * c_out)?;
        layers.depthwise(
            stream,
            &DwArgs {
                shape: s,
                src: Operand {
                    data: &d_src.as_view(),
                    layout: src_layout,
                },
                weight: &d_w.as_view(),
                wc: c_out,
                bias: &d_b.as_view(),
                act: Activation::Silu,
                residual: residual.then_some(Operand {
                    data: &d_res.as_view(),
                    layout: res_layout,
                }),
            },
            (&mut out.as_view_mut(), res_layout),
        )?;
        let got = from_bits(&stream.clone_dtoh(&out)?);
        let (src64, res64) = (wide(&src), wide(&res));
        let want = round16(
            dwconv::<f64>(
                &s,
                &ConvOperands {
                    src: &src64,
                    src_layout,
                    weight: &wide32(&weight),
                    wc: c_out,
                    bias: &wide32(&bias),
                    act: Activation::Silu,
                    residual: residual.then_some(Residual {
                        data: &res64,
                        layout: res_layout,
                    }),
                },
            )
            .into_iter(),
        );
        passes("convmma_dw_f16", name, &cmp16(&got, &want));
        let emulated = convmma::dw(
            &s,
            (&src, src_layout),
            (&weight, c_out),
            &bias,
            Activation::Silu,
            residual.then_some(Residual {
                data: &res,
                layout: res_layout,
            }),
        );
        eprintln!(
            "convmma_dw_f16 [{name}] device against emulation: {:?}",
            cmp16(&got, &emulated)
        );
    }
    Ok(())
}

#[test]
fn the_casts_are_exact_and_the_flag_names_an_overflow_on_the_device() -> Result<(), Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let stream = runtime.stream();
    let layers = Layers::load(&runtime)?;
    let m = MapShape {
        batch: 1,
        h: 10,
        w: 10,
        c: 1,
    };
    let layout = Layout::dense(10, 10, 1);
    let to_f32 = |halves: &[f16]| -> Result<(Vec<f32>, u32), Error> {
        let d_src = stream.clone_htod(&bits(halves))?;
        let mut out = stream.alloc_zeros::<f32>(halves.len())?;
        let mut flag = stream.alloc_zeros::<u32>(1)?;
        layers.cast_to_f32(
            stream,
            &m,
            Operand {
                data: &d_src.as_view(),
                layout,
            },
            (&mut out.as_view_mut(), layout),
            &mut flag.as_view_mut(),
        )?;
        Ok((stream.clone_dtoh(&out)?, stream.clone_dtoh(&flag)?[0]))
    };
    let to_f16 = |floats: &[f32]| -> Result<(Vec<f16>, u32), Error> {
        let d_src = stream.clone_htod(floats)?;
        let mut out = stream.alloc_zeros::<u16>(floats.len())?;
        let mut flag = stream.alloc_zeros::<u32>(1)?;
        layers.cast_to_f16(
            stream,
            &m,
            (&d_src.as_view(), layout),
            (&mut out.as_view_mut(), layout),
            &mut flag.as_view_mut(),
        )?;
        Ok((
            from_bits(&stream.clone_dtoh(&out)?),
            stream.clone_dtoh(&flag)?[0],
        ))
    };
    let finite = halves(&values(100, 13, -50.0, 50.0));
    let (wide_values, flag) = to_f32(&finite)?;
    assert_eq!(flag, 0);
    assert!(
        finite
            .iter()
            .zip(&wide_values)
            .all(|(h, f)| h.to_f32().to_bits() == f.to_bits()),
        "FP16 to FP32 is exact"
    );
    let mut with_inf = finite;
    with_inf[7] = f16::INFINITY;
    assert_eq!(to_f32(&with_inf)?.1, 1, "an infinity raises the flag");
    let inside = values(100, 14, -60_000.0, 60_000.0);
    let (narrow, flag) = to_f16(&inside)?;
    assert_eq!(flag, 0);
    assert_eq!(
        bits(&narrow),
        bits(&inside.iter().map(|v| f16::from_f32(*v)).collect::<Vec<_>>()),
        "FP32 to FP16 is the one correctly rounded conversion"
    );
    let mut over = inside.clone();
    over[3] = 70_000.0;
    assert_eq!(to_f16(&over)?.1, 1, "70,000 does not fit FP16");
    let mut nan = inside;
    nan[5] = f32::NAN;
    assert_eq!(to_f16(&nan)?.1, 1, "a NaN raises the flag");
    eprintln!(
        "convmma casts: exact one way, rounded once the other, flag set for overflow, infinity and NaN"
    );
    Ok(())
}

#[test]
fn the_fp16_max_blur_matches_the_oracle_on_the_device() -> Result<(), Error> {
    use gpu_nn::reference::conv::max_blur as max_blur_oracle;
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let stream = runtime.stream();
    let layers = Layers::load(&runtime)?;
    for (name, h, w, c) in [("even", 20, 24, 56), ("odd", 9, 11, 16)] {
        let m = MapShape { batch: 2, h, w, c };
        let layout = Layout::dense(h, w, c);
        let src = halves(&values(2 * h * w * c, 15, -3.0, 3.0));
        let weight = values(9 * c, 16, -0.5, 0.5);
        let (oh, ow) = m.max_blur_size().expect("a valid map");
        let out_layout = Layout::dense(oh, ow, c);
        let (d_src, d_w) = (stream.clone_htod(&bits(&src))?, stream.clone_htod(&weight)?);
        let mut out = stream.alloc_zeros::<u16>(2 * oh * ow * c)?;
        layers.max_blur(
            stream,
            &m,
            Operand {
                data: &d_src.as_view(),
                layout,
            },
            &d_w.as_view(),
            (&mut out.as_view_mut(), out_layout),
        )?;
        let got = from_bits(&stream.clone_dtoh(&out)?);
        let want =
            round16(max_blur_oracle::<f64>(&m, &wide(&src), layout, &wide32(&weight)).into_iter());
        passes("convmma_maxblur_f16", name, &cmp16(&got, &want));
        eprintln!(
            "convmma_maxblur_f16 [{name}] device against emulation: {:?}",
            cmp16(&got, &convmma::max_blur(&m, &src, layout, &weight))
        );
    }
    Ok(())
}

#[test]
fn the_fp16_prelu_matches_the_emulation_bit_for_bit_on_the_device() -> Result<(), Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let stream = runtime.stream();
    let layers = Layers::load(&runtime)?;
    let m = MapShape {
        batch: 2,
        h: 5,
        w: 7,
        c: 16,
    };
    let layout = Layout::dense(5, 7, 16);
    let src = halves(&values(2 * 5 * 7 * 16, 18, -3.0, 3.0));
    let slope = values(16, 19, 0.0, 0.5);
    let mut x = stream.clone_htod(&bits(&src))?;
    let d_slope = stream.clone_htod(&slope)?;
    layers.prelu(
        stream,
        &m,
        (&mut x.as_view_mut(), layout),
        &d_slope.as_view(),
    )?;
    let got = from_bits(&stream.clone_dtoh(&x)?);
    let want = convmma::prelu(&m, (&src, layout), &slope);
    assert_eq!(bits(&got), bits(&want));
    Ok(())
}
