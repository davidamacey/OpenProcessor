//! Plan 12 K2 on a real device (compute capability 8.0 and newer): a fused launch writes the bytes
//! of the sequence of launches it replaces. The unfused side is the kernels' own separate launches on
//! the same operands, so the test compares two device programs, not a device against a model of one;
//! the host emulations of the fused forms are proved equal to the sequences in `numerics_convmma`.
//!
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- --nocapture fusions::`

use cudakit::Error;
use gpu_nn::kernels::convmma::{ConvArgs, ConvMma, Geometry, Operand, Tile};
use gpu_nn::kernels::convmma_layers::Layers;
use gpu_nn::shape::{Activation, ConvShape, Layout, MapShape};

use crate::common::values;
use crate::convmma::bits;
use crate::convmma_tiles::tiled16;
use crate::device::open;

/// A layer or a launch at a batch is skipped past this many input or output elements, so the largest
/// run at the batches that fit a shared 12 GB card.
const MOST_ELEMENTS: usize = 80_000_000;

/// `(name, h, c_in, c_out)`: the first convolution of an ArcFace R50 block (3 x 3, stride 1, no
/// activation; the `PReLU` follows), one per stage and the widest of the 14 x 14 and 7 x 7 maps.
const PRELU_CONVS: &[(&str, usize, usize, usize)] = &[
    ("arcface layer1", 112, 64, 64),
    ("arcface layer2 first", 56, 64, 128),
    ("arcface layer3 first", 28, 128, 256),
    ("arcface layer3", 14, 256, 256),
    ("arcface layer4 first", 14, 256, 512),
    ("arcface layer4", 7, 512, 512),
];

/// Plan 12 K2 (a): the convolution with the slopes in its epilogue equals the convolution followed by
/// the separate `PReLU` launch, on every tile and at batch 1, 8 and 32.
#[test]
fn the_prelu_epilogue_is_the_conv_and_the_prelu_launch_on_every_tile() -> Result<(), Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let Ok(conv) = ConvMma::load(&runtime) else {
        eprintln!("skipping: the convmma kernels need compute capability 8.0");
        return Ok(());
    };
    let layers = Layers::load(&runtime)?;
    let stream = runtime.stream();
    let mut compared = 0;
    for (i, &(name, h, c_in, c_out)) in PRELU_CONVS.iter().enumerate() {
        for batch in [1, 8, 32] {
            let shape = ConvShape {
                batch,
                h,
                w: h,
                c_in,
                c_out,
                k: 3,
                stride: 1,
                pad: 1,
            };
            let (in_len, out_len) = (batch * h * h * c_in, batch * h * h * c_out);
            if in_len.max(out_len) > MOST_ELEMENTS {
                continue;
            }
            let seed = 300 + i as u32;
            let src = stream.clone_htod(&bits(&tiled16(in_len, seed, 2.0)))?;
            let weight = stream.clone_htod(&bits(&tiled16(c_out * 9 * c_in, seed + 1, 0.3)))?;
            let bias = stream.clone_htod(&values(c_out, seed + 2, -1.0, 1.0))?;
            let slope = stream.clone_htod(&values(c_out, seed + 3, 0.0, 0.5))?;
            let out_layout = Layout::dense(h, h, c_out);
            let map = MapShape {
                batch,
                h,
                w: h,
                c: c_out,
            };
            let (src_view, weight_view) = (src.as_view(), weight.as_view());
            let (bias_view, slope_view) = (bias.as_view(), slope.as_view());
            for tile in Tile::ALL {
                let args = |with_slope| ConvArgs {
                    geometry: Geometry {
                        shape,
                        wc: c_in,
                        w_stride: 9 * c_in,
                        src_z: 0,
                        w_z: 0,
                        dst_z: 0,
                        groups: 1,
                    },
                    src: Operand {
                        data: &src_view,
                        layout: Layout::dense(h, h, c_in),
                    },
                    weight: &weight_view,
                    bias: &bias_view,
                    act: Activation::None,
                    alpha: 1.0,
                    residual: None,
                    slope: with_slope,
                };
                let mut pair = stream.alloc_zeros::<u16>(out_len)?;
                conv.conv(
                    stream,
                    tile,
                    &args(None),
                    (&mut pair.as_view_mut(), out_layout),
                )?;
                layers.prelu(
                    stream,
                    &map,
                    (&mut pair.as_view_mut(), out_layout),
                    &slope_view,
                )?;
                let mut fused = stream.alloc_zeros::<u16>(out_len)?;
                conv.conv(
                    stream,
                    tile,
                    &args(Some(&slope_view)),
                    (&mut fused.as_view_mut(), out_layout),
                )?;
                let (pair, fused) = (stream.clone_dtoh(&pair)?, stream.clone_dtoh(&fused)?);
                assert!(
                    pair == fused,
                    "{} [{name}, batch {batch}]: the fused epilogue is not the pair's bytes",
                    tile.entry()
                );
                compared += 1;
            }
        }
    }
    assert!(compared > 100, "{compared} comparisons");
    eprintln!("{compared} fused PReLU outputs byte-identical to the two launches");
    Ok(())
}
