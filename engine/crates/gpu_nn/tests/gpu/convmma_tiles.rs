//! Plan 12 K1 on a real device (compute capability 8.0 and newer): the block tiles of the `convmma`
//! convolution differ only in how the work is cut up, so every tile must write the bytes the 64 x 128 tile
//! writes on the layer shapes of the networks at batch 1, 8 and 32 (the digests printed let a run before a
//! kernel change be compared with one after it), and through a strided or misaligned output view every tile
//! must write exactly the dense output's values to the view's elements and nothing else (the 16-byte
//! epilogue store against the single-half one).
//!
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- --nocapture convmma_tiles::`

use std::sync::Arc;

use cudakit::Error;
use cudakit::cudarc::driver::CudaStream;
use gpu_nn::kernels::convmma::{ConvArgs, ConvMma, Geometry, Operand, Tile};
use gpu_nn::shape::{Activation, ConvShape, Layout};
use half::f16;

use crate::common::{halves, values};
use crate::convmma::bits;
use crate::device::open;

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
pub(crate) fn tiled16(len: usize, seed: u32, bound: f32) -> Vec<f16> {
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
            slope: None,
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

/// What the output view of a store case looks like: `c_out` channels of every pixel at `pix` elements apart
/// (a slice of a wider buffer, such as a concatenation written in place), starting `offset` elements into
/// the buffer. An `offset` that is not a multiple of 8 puts the view's base off a 16-byte address.
struct OutView {
    name: &'static str,
    c_out: usize,
    pix: usize,
    offset: usize,
}

const OUT_VIEWS: &[OutView] = &[
    OutView {
        name: "dense, 33 channels",
        c_out: 33,
        pix: 33,
        offset: 0,
    },
    OutView {
        name: "dense, whole 8-channel groups",
        c_out: 40,
        pix: 40,
        offset: 0,
    },
    OutView {
        name: "a slice of a wider buffer, 16-byte base",
        c_out: 40,
        pix: 64,
        offset: 8,
    },
    OutView {
        name: "a slice of a wider buffer, base 6 bytes off",
        c_out: 40,
        pix: 64,
        offset: 3,
    },
    OutView {
        name: "four channels of eight",
        c_out: 4,
        pix: 8,
        offset: 0,
    },
    OutView {
        name: "a partial last group",
        c_out: 20,
        pix: 24,
        offset: 8,
    },
    OutView {
        name: "pixel stride not a multiple of 8",
        c_out: 40,
        pix: 44,
        offset: 0,
    },
    OutView {
        name: "wide, 100 channels",
        c_out: 100,
        pix: 104,
        offset: 16,
    },
];

/// The bytes of the poison every element of the buffer outside the views starts with.
const POISON: u16 = 0xBEEF;

/// Plan 12 K1 (c): the epilogue stages the tile in shared memory and stores 16 bytes where the view allows
/// and single halves where it does not. Either way a tile writes exactly the values it writes to a dense
/// output, only to the view's elements: every other element of the buffer keeps its poison.
#[test]
fn every_tile_writes_a_strided_or_misaligned_view_what_it_writes_dense_and_nothing_else()
-> Result<(), Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let Ok(kernel) = ConvMma::load(&runtime) else {
        eprintln!("skipping: the convmma kernels need compute capability 8.0");
        return Ok(());
    };
    let stream = runtime.stream();
    let mut checked = 0;
    for (i, view) in OUT_VIEWS.iter().enumerate() {
        // Two images of 9 x 7 pixels: 126 rows, a partial last block of every tile.
        let shape = ConvShape {
            batch: 2,
            h: 9,
            w: 7,
            c_in: 24,
            c_out: view.c_out,
            k: 3,
            stride: 1,
            pad: 1,
        };
        let pixels = 9 * 7;
        let wc = shape.c_in.next_multiple_of(8);
        let seed = 500 + i as u32;
        let operands = Device {
            src: stream.clone_htod(&bits(&tiled16(2 * pixels * 24, seed, 2.0)))?,
            weight: stream.clone_htod(&bits(&tiled16(view.c_out * 9 * wc, seed + 1, 0.3)))?,
            bias: stream.clone_htod(&values(view.c_out, seed + 2, -1.0, 1.0))?,
            res: None,
        };
        let layout = Layout {
            pix: view.pix,
            img: pixels * view.pix,
        };
        let len = view.offset + 2 * layout.img;
        for tile in Tile::ALL {
            let dense = run_tile(&kernel, stream, tile, (shape, Activation::Silu), &operands)?;
            let mut buffer = stream.clone_htod(&vec![POISON; len])?;
            {
                let mut dst = buffer.slice_mut(view.offset..);
                kernel.conv(
                    stream,
                    tile,
                    &ConvArgs {
                        geometry: Geometry {
                            shape,
                            wc,
                            w_stride: 9 * wc,
                            src_z: 0,
                            w_z: 0,
                            dst_z: 0,
                            groups: 1,
                        },
                        src: Operand {
                            data: &operands.src.as_view(),
                            layout: Layout::dense(9, 7, 24),
                        },
                        weight: &operands.weight.as_view(),
                        bias: &operands.bias.as_view(),
                        act: Activation::Silu,
                        alpha: 1.0,
                        residual: None,
                        slope: None,
                    },
                    (&mut dst, layout),
                )?;
            }
            let got = stream.clone_dtoh(&buffer)?;
            let mut want = vec![POISON; len];
            for image in 0..2 {
                for pixel in 0..pixels {
                    for c in 0..view.c_out {
                        want[view.offset + image * layout.img + pixel * view.pix + c] =
                            dense[(image * pixels + pixel) * view.c_out + c];
                    }
                }
            }
            assert!(
                got == want,
                "{} [{}]: the view is not the dense output, or the store left its view",
                tile.entry(),
                view.name
            );
            checked += 1;
        }
    }
    eprintln!("{checked} tile and view cases write exactly their view");
    Ok(())
}
