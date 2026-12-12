//! The `convmma` area (FP16 tensor cores, compute capability 8.0 and newer) on a real device: the five
//! convolution tiles, the fused attention kernel (arm B), the FP16 first layer and depthwise
//! convolution, and the two casts with the overflow flag, each against the f64 oracle on the same FP16
//! values under the kernel's row of `engine/kernels/tolerances.toml` (the device's figure, which with
//! the host emulation's and the oracle's against the framework sets the limit, plan section 7 rung 2),
//! and against the host emulation (printed). The FP16 rows are judged under the derived bound of
//! `tests/common/fp16_bound.rs` (no measured figure sets it); on integer data (the CUTLASS testbed's
//! method) every tile must match the oracle bit for bit. The cases are those of the host tests
//! `numerics_convmma.rs`. A card below compute capability 8.0 skips with a note.
//!
//! `CUDAKIT_REQUIRE_GPU=1 OP_NUMERICS_MEASURE=1 cargo test -p gpu_nn --features kernels --test gpu -- --nocapture convmma::`
//! prints every figure and judges nothing.

use cudakit::Error;
use std::sync::Arc;

use cudakit::cudarc::driver::CudaStream;
use gpu_nn::kernels::convmma::{ConvArgs, ConvMma, Geometry, Operand, Tile};
use gpu_nn::kernels::convmma_layers::{DwArgs, Layers};
use gpu_nn::reference::conv::{ConvOperands, Residual, conv as conv_oracle, conv_first_u8, dwconv};
use gpu_nn::reference::convmma::{self, attn_flash};
use gpu_nn::reference::yolo::attn_oracle;
use gpu_nn::shape::{Activation, AttnShape, ConvShape, Layout, MapShape};
use half::f16;

use crate::common::{cmp16, halves, passes, round16, values, wide, wide32};
use crate::device::open;
use crate::fp16_bound::{
    attn_bound, cmp16_bounded, conv_bound, dw_bound, first_u8_bound, maxblur_bound,
};

const TILES: [(Tile, &str); 8] = [
    (Tile::T128x256, "convmma_f16_t128x256"),
    (Tile::T128x128, "convmma_f16_t128x128"),
    (Tile::T128x64, "convmma_f16_t128x64"),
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

#[derive(Clone, Copy)]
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
            name: "3x3 s1 pad 0, every tap read",
            shape: shape(1, (11, 12), (24, 40), (3, 1, 0)),
            act: Activation::Silu,
            residual: false,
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
fn data(case: &Case, seed: u32) -> Operands {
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

/// Integer operands in [-16, 16] (the CUTLASS testbeds' `bits = 0` fill, compared with
/// `TensorEquals`): every partial sum is an integer below 2^24, exact in FP32 in any order and under
/// truncation, so the output is the exact sum rounded once to FP16, ties included above 2,048.
fn integer_data(case: &Case, seed: u32) -> Operands {
    let (src, weight, bias, res) = data(case, seed);
    let int = |len: usize, seed: u32| -> Vec<f16> {
        values(len, seed, -16.0, 17.0)
            .into_iter()
            .map(|v| f16::from_f32(v.floor()))
            .collect()
    };
    let mut src_int = int(src.len(), seed + 7);
    for (i, v) in src_int.iter_mut().enumerate() {
        if i % case.src_pix >= case.shape.c_in {
            *v = f16::from_f32(1000.0);
        }
    }
    let bias_int = values(bias.len(), seed + 9, -16.0, 17.0)
        .into_iter()
        .map(f32::floor)
        .collect();
    (
        src_int,
        int(weight.len(), seed + 8),
        bias_int,
        int(res.len(), seed + 10),
    )
}

/// The operands of one case: FP16 input, weights, FP32 bias and FP16 residual.
type Operands = (Vec<f16>, Vec<f16>, Vec<f32>, Vec<f16>);

fn src_layout(case: &Case) -> Layout {
    Layout {
        pix: case.src_pix,
        img: case.shape.h * case.shape.w * case.src_pix,
    }
}

fn out_layout(case: &Case) -> Layout {
    let (oh, ow) = case.shape.out_size().expect("a valid case");
    Layout::dense(oh, ow, case.shape.c_out)
}

/// The f64 oracle of a case rounded once to FP16, and its derived bound.
fn conv_want(case: &Case, (src, weight, bias, res): &Operands) -> (Vec<f16>, Vec<f64>) {
    let s = &case.shape;
    let (src64, w64, bias64, res64) = (wide(src), wide(weight), wide32(bias), wide(res));
    let op = ConvOperands {
        src: &src64,
        src_layout: src_layout(case),
        weight: &w64,
        wc: s.c_in.next_multiple_of(8),
        bias: &bias64,
        act: case.act,
        residual: case.residual.then_some(Residual {
            data: &res64,
            layout: out_layout(case),
        }),
    };
    (
        round16(conv_oracle::<f64>(s, &op).into_iter()),
        conv_bound(s, &op),
    )
}

/// Every tile's output for one case on the device.
fn tile_outputs(
    kernel: &ConvMma,
    stream: &Arc<CudaStream>,
    case: &Case,
    (src, weight, bias, res): &Operands,
) -> Result<Vec<(&'static str, Vec<f16>)>, Error> {
    let s = &case.shape;
    let wc = s.c_in.next_multiple_of(8);
    let (d_src, d_w, d_b, d_res) = (
        stream.clone_htod(&bits(src))?,
        stream.clone_htod(&bits(weight))?,
        stream.clone_htod(bias)?,
        stream.clone_htod(&bits(res))?,
    );
    let mut outputs = Vec::new();
    for (tile, row) in TILES {
        let mut out = stream.alloc_zeros::<u16>(s.output_len().expect("a valid case"))?;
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
                    layout: src_layout(case),
                },
                weight: &d_w.as_view(),
                bias: &d_b.as_view(),
                act: case.act,
                alpha: 1.0,
                residual: case.residual.then_some(Operand {
                    data: &d_res.as_view(),
                    layout: out_layout(case),
                }),
            },
            (&mut out.as_view_mut(), out_layout(case)),
        )?;
        outputs.push((row, from_bits(&stream.clone_dtoh(&out)?)));
    }
    Ok(outputs)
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
    for (n, case) in cases().iter().enumerate() {
        let operands = data(case, 11 + 10 * n as u32);
        let (want, bound) = conv_want(case, &operands);
        eprintln!(
            "convmma_f16_t* [{}] derived bound per element: {:.2e} to {:.2e}",
            case.name,
            bound.iter().copied().fold(f64::INFINITY, f64::min),
            bound.iter().copied().fold(0.0, f64::max)
        );
        let (src, weight, bias, res) = &operands;
        let emulated = convmma::conv(
            &case.shape,
            case.shape.c_in.next_multiple_of(8),
            (src, src_layout(case)),
            weight,
            bias,
            case.act,
            case.residual.then_some(Residual {
                data: res.as_slice(),
                layout: out_layout(case),
            }),
        );
        for (row, got) in tile_outputs(&kernel, runtime.stream(), case, &operands)? {
            passes(row, case.name, &cmp16_bounded(&got, &want, &bound));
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
fn on_integer_data_every_tile_matches_the_oracle_bit_for_bit_on_the_device() -> Result<(), Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let Ok(kernel) = ConvMma::load(&runtime) else {
        eprintln!("skipping: the convmma kernels need compute capability 8.0");
        return Ok(());
    };
    for (n, case) in cases().iter().enumerate() {
        let case = Case {
            act: Activation::None,
            ..*case
        };
        let operands = integer_data(&case, 300 + n as u32);
        let (want, _) = conv_want(&case, &operands);
        for (row, got) in tile_outputs(&kernel, runtime.stream(), &case, &operands)? {
            assert_eq!(
                bits(&got),
                bits(&want),
                "{row} [{}]: integer sums are exact",
                case.name
            );
            eprintln!("{row} [{}] integer data: bit-exact", case.name);
        }
    }
    Ok(())
}

/// `(name, h, c_in, c_out, k, stride, residual)`: dense convolutions of the networks the tiles serve, square
/// maps, padding `k / 2`. ArcFace R50 at 112 x 112 (every stage: the 14 x 14 and 7 x 7 maps hold two thirds of
/// its arithmetic), YOLO at 640 (the 160 to 20 pyramid, the 4-channel class stub, the 80-channel head) and the
/// PP-OCRv6 detector (5 x 5 and 7 x 7 depthwise-neighbour 1 x 1s, the 640 input stem is the first layer, not here).
const LAYERS: &[(&str, usize, usize, usize, usize, usize, bool)] = &[
    ("arcface layer1 3x3", 112, 64, 64, 3, 1, false),
    ("arcface layer1 3x3 s2", 112, 64, 64, 3, 2, false),
    ("arcface layer2 shortcut 1x1 s2", 56, 64, 128, 1, 2, false),
    ("arcface layer2 3x3", 56, 64, 128, 3, 1, false),
    ("arcface layer3 3x3 residual", 14, 256, 256, 3, 1, true),
    ("arcface layer3 3x3 s2", 28, 256, 256, 3, 2, false),
    ("arcface layer4 3x3", 14, 256, 512, 3, 1, false),
    ("arcface layer4 3x3 residual", 7, 512, 512, 3, 1, true),
    ("yolo 160 3x3", 160, 128, 128, 3, 1, false),
    ("yolo 160 1x1 to 32", 160, 128, 32, 1, 1, false),
    ("yolo 80 3x3 s2", 80, 128, 128, 3, 2, false),
    ("yolo 80 1x1 residual", 80, 64, 64, 1, 1, true),
    ("yolo 40 3x3", 40, 64, 64, 3, 1, false),
    ("yolo 40 1x1 to 80", 40, 128, 80, 1, 1, false),
    ("yolo 20 1x1 wide", 20, 512, 512, 1, 1, false),
    ("yolo 20 3x3 to 4", 20, 32, 4, 3, 1, false),
    ("ocr det 160 1x1", 160, 64, 256, 1, 1, false),
    ("ocr det 80 1x1 residual", 80, 64, 64, 1, 1, true),
    ("ocr det 40 3x3 s2", 40, 64, 64, 3, 2, false),
];

/// A layer at a batch is skipped past this many input or output elements, so the largest ones run at the batches
/// that fit a shared 12 GB card.
const MOST_ELEMENTS: usize = 80_000_000;

/// `len` FP16 values in `[-bound, bound]` from a run of 65,521 (a prime, so the run does not line up with any
/// pixel or channel stride) random values repeated: drawing 100 million of them one by one is slow in a test build.
fn tiled16(len: usize, seed: u32, bound: f32) -> Vec<f16> {
    let run = halves(&values(65_521, seed, -bound, bound));
    run.iter().copied().cycle().take(len).collect()
}

fn run_tile(
    kernel: &ConvMma,
    stream: &Arc<CudaStream>,
    tile: Tile,
    (shape, act): (ConvShape, Activation),
    operands: &Device,
) -> Result<Vec<u16>, Error> {
    let wc = shape.c_in.next_multiple_of(8);
    let (oh, ow) = shape.out_size().expect("a valid layer");
    let out_layout = Layout::dense(oh, ow, shape.c_out);
    let mut out = stream.alloc_zeros::<u16>(shape.output_len().expect("a valid layer"))?;
    let res_view = operands.res.as_ref().map(|r| r.as_view());
    kernel.conv(
        stream,
        tile,
        &ConvArgs {
            geometry: Geometry {
                shape,
                wc,
                w_stride: shape.k * shape.k * wc,
                src_z: 0,
                w_z: 0,
                dst_z: 0,
                groups: 1,
            },
            src: Operand {
                data: &operands.src.as_view(),
                layout: Layout::dense(shape.h, shape.w, shape.c_in),
            },
            weight: &operands.weight.as_view(),
            bias: &operands.bias.as_view(),
            act,
            alpha: 1.0,
            residual: res_view.as_ref().map(|data| Operand {
                data,
                layout: out_layout,
            }),
        },
        (&mut out.as_view_mut(), out_layout),
    )?;
    Ok(stream.clone_dtoh(&out)?)
}

/// The operands of a layer on the device.
struct Device {
    src: cudakit::cudarc::driver::CudaSlice<u16>,
    weight: cudakit::cudarc::driver::CudaSlice<u16>,
    bias: cudakit::cudarc::driver::CudaSlice<f32>,
    res: Option<cudakit::cudarc::driver::CudaSlice<u16>>,
}

/// An FNV-1a hash of the output, printed so a run before a kernel change and one after can be compared.
fn digest(v: &[u16]) -> u64 {
    v.iter().fold(0xcbf2_9ce4_8422_2325, |h, x| {
        (h ^ u64::from(*x)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Plan 12 K1: a tile changes how the work is cut up, never the order of one output element's sum, so every
/// tile writes the bytes the 64 x 128 tile writes, on the layer shapes of the networks at batch 1, 8 and 32.
/// The printed digests of the 64 x 128 tile let a run on the build before a kernel change be compared with one
/// after it (the entries that existed must not change a byte either).
#[test]
fn every_tile_is_byte_identical_to_the_64x128_tile_on_the_layers_of_the_networks()
-> Result<(), Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let Ok(kernel) = ConvMma::load(&runtime) else {
        eprintln!("skipping: the convmma kernels need compute capability 8.0");
        return Ok(());
    };
    let stream = runtime.stream();
    let mut compared = 0;
    for (i, &(name, h, c_in, c_out, k, stride, residual)) in LAYERS.iter().enumerate() {
        for batch in [1, 8, 32] {
            let shape = ConvShape {
                batch,
                h,
                w: h,
                c_in,
                c_out,
                k,
                stride,
                pad: k / 2,
            };
            let (oh, ow) = shape.out_size().expect("a valid layer");
            let (in_len, out_len) = (batch * h * h * c_in, batch * oh * ow * c_out);
            if in_len.max(out_len) > MOST_ELEMENTS {
                continue;
            }
            let wc = c_in.next_multiple_of(8);
            let seed = 100 + i as u32;
            let operands = Device {
                src: stream.clone_htod(&bits(&tiled16(in_len, seed, 2.0)))?,
                weight: stream.clone_htod(&bits(&tiled16(c_out * k * k * wc, seed + 1, 0.3)))?,
                bias: stream.clone_htod(&values(c_out, seed + 2, -1.0, 1.0))?,
                res: residual
                    .then(|| stream.clone_htod(&bits(&tiled16(out_len, seed + 3, 1.0))))
                    .transpose()?,
            };
            let act = if residual {
                Activation::ReluAfterResidual
            } else {
                Activation::Silu
            };
            let want = run_tile(&kernel, stream, Tile::T64x128, (shape, act), &operands)?;
            eprintln!("{name} batch {batch}: 64x128 digest {:016x}", digest(&want));
            for tile in Tile::ALL.into_iter().filter(|t| *t != Tile::T64x128) {
                let got = run_tile(&kernel, stream, tile, (shape, act), &operands)?;
                assert!(
                    got == want,
                    "{} [{name}, batch {batch}]: not the bytes of the 64x128 tile",
                    tile.entry()
                );
                compared += 1;
            }
        }
    }
    assert!(compared > 100, "{compared} comparisons");
    eprintln!("{compared} tile outputs byte-identical to the 64x128 tile");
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
    let bound = attn_bound(&shape, &wide(&qkv), layout);
    passes(
        "convmma_attn_f16",
        "arm B, fused",
        &cmp16_bounded(&got, &want, &bound),
    );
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
        let bound = first_u8_bound(
            &s,
            &src,
            (&wide(&weight), wc),
            &wide32(&bias),
            (Activation::Silu, centred),
        );
        passes(
            "convmma_first_u8_f16",
            name,
            &cmp16_bounded(&got, &want, &bound),
        );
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
    for (name, c_in, c_out, residual, pad) in [
        ("plain", 24, 24, true, 1),
        ("multiplier 2", 12, 24, false, 1),
        ("pad 0, every tap read", 24, 24, false, 0),
    ] {
        let s = shape(2, (9, 10), (c_in, c_out), (3, 1, pad));
        let (oh, ow) = s.out_size().expect("a valid case");
        let (src_layout, res_layout) = (Layout::dense(9, 10, c_in), Layout::dense(oh, ow, c_out));
        let src = halves(&values(2 * 9 * 10 * c_in, 7, -2.0, 2.0));
        let weight = values(9 * c_out, 8, -0.5, 0.5);
        let bias = values(c_out, 9, -1.0, 1.0);
        let res = halves(&values(2 * oh * ow * c_out, 10, -1.0, 1.0));
        let (d_src, d_w, d_b, d_res) = (
            stream.clone_htod(&bits(&src))?,
            stream.clone_htod(&weight)?,
            stream.clone_htod(&bias)?,
            stream.clone_htod(&bits(&res))?,
        );
        let mut out = stream.alloc_zeros::<u16>(2 * oh * ow * c_out)?;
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
        let (src64, res64, w64, bias64) = (wide(&src), wide(&res), wide32(&weight), wide32(&bias));
        let op = ConvOperands {
            src: &src64,
            src_layout,
            weight: &w64,
            wc: c_out,
            bias: &bias64,
            act: Activation::Silu,
            residual: residual.then_some(Residual {
                data: &res64,
                layout: res_layout,
            }),
        };
        let want = round16(dwconv::<f64>(&s, &op).into_iter());
        let bound = dw_bound(&s, &op);
        passes("convmma_dw_f16", name, &cmp16_bounded(&got, &want, &bound));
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
        let bound = maxblur_bound(&m, &wide(&src), layout, &wide32(&weight));
        passes(
            "convmma_maxblur_f16",
            name,
            &cmp16_bounded(&got, &want, &bound),
        );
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
