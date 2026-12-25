//! The FP16 transposed convolution on a real card: the launches of the tensor-core convolution
//! with two groups each (`ConvT2Products`) against the host emulation on integer data, bit for
//! bit, on every block tile; and the four launches of one group each, which write the same bytes
//! and are the form to take should a card refuse two groups.
//!
//! Needs `--features kernels` with the `convmma` area built, a card of compute capability 8.0 or
//! newer and `CUDAKIT_REQUIRE_GPU=1`.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test convt2_fp16_gpu -- --ignored`

#[expect(
    dead_code,
    reason = "the helpers of the shared module serve the numerics tests"
)]
mod common;

use std::sync::Arc;

use common::{halves, values};
use cudakit::Error;
use cudakit::cudarc::driver::CudaStream;
use gpu_nn::kernels::convmma::{ConvArgs, ConvMma, Geometry, Operand, Tile};
use gpu_nn::kernels::{NnRuntime, Options, open_runtime};
use gpu_nn::reference::convmma;
use gpu_nn::shape::{Activation, ConvT2Products, Layout, MapShape};
use half::f16;

/// Input map, output channels and the source buffer's channel count.
const CASES: [(MapShape, usize, usize); 3] = [
    (
        MapShape {
            batch: 1,
            h: 4,
            w: 6,
            c: 16,
        },
        16,
        16,
    ),
    // A view of the first channels of a wider buffer, an odd width.
    (
        MapShape {
            batch: 3,
            h: 9,
            w: 5,
            c: 32,
        },
        32,
        40,
    ),
    // More input rows than the largest block tile holds.
    (
        MapShape {
            batch: 2,
            h: 20,
            w: 20,
            c: 64,
        },
        64,
        64,
    ),
];

struct Operands {
    src: Vec<f16>,
    weight: Vec<f16>,
    bias: Vec<f32>,
}

/// Integers in [-16, 16], so every sum is exact in FP32 in any order; the source's other channels
/// hold 1000, so a launch that reads them fails.
fn operands((map, c_out, src_pix): (MapShape, usize, usize), seed: u32) -> Operands {
    let int = |len: usize, seed: u32| -> Vec<f32> {
        values(len, seed, -16.0, 17.0)
            .iter()
            .map(|v| v.floor())
            .collect()
    };
    let mut src = int(map.batch * map.h * map.w * src_pix, seed);
    for (i, v) in src.iter_mut().enumerate() {
        if i % src_pix >= map.c {
            *v = 1000.0;
        }
    }
    Operands {
        src: halves(&src),
        weight: halves(&int(4 * c_out * map.c, seed + 1)),
        bias: int(c_out, seed + 2),
    }
}

fn source_layout((map, _, src_pix): (MapShape, usize, usize)) -> Layout {
    Layout {
        pix: src_pix,
        img: map.h * map.w * src_pix,
    }
}

fn bits(v: &[f16]) -> Vec<u16> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The device's output with `groups` output columns per launch.
fn launched(
    (kernel, stream): (&ConvMma, &Arc<CudaStream>),
    tile: Tile,
    case: (MapShape, usize, usize),
    groups: usize,
    op: &Operands,
) -> Result<Vec<f16>, Error> {
    let (map, c_out, src_pix) = case;
    let p = ConvT2Products::new(map, src_pix, c_out, map.c);
    let src = stream.clone_htod(&bits(&op.src))?;
    let weight = stream.clone_htod(&bits(&op.weight))?;
    let bias = stream.clone_htod(&op.bias)?;
    let mut out = stream.alloc_zeros::<u16>(map.batch * 4 * map.h * map.w * c_out)?;
    for a in 0..ConvT2Products::LAUNCHES {
        for first in (0..ConvT2Products::GROUPS).step_by(groups) {
            let taps = weight.slice(p.weight_start(a) + first * p.w_z..);
            let mut rows = out.slice_mut(p.dst_start(a) + first * p.dst_z..);
            kernel.conv(
                stream,
                tile,
                &ConvArgs {
                    geometry: Geometry {
                        shape: p.shape,
                        wc: p.wc,
                        w_stride: p.wc,
                        src_z: 0,
                        w_z: p.w_z,
                        dst_z: p.dst_z,
                        groups,
                    },
                    src: Operand {
                        data: &src.as_view(),
                        layout: p.src,
                    },
                    weight: &taps,
                    bias: &bias.as_view(),
                    act: Activation::None,
                    alpha: 1.0,
                    residual: None,
                    slope: None,
                },
                (&mut rows, p.dst),
            )?;
        }
    }
    Ok(stream
        .clone_dtoh(&out)?
        .into_iter()
        .map(f16::from_bits)
        .collect())
}

fn every_tile_matches_the_host(groups: usize) -> Result<(), Error> {
    gpu_parity::inputs::require_gpu_switch();
    let runtime: Arc<NnRuntime> = Arc::new(open_runtime(0, Options::default())?);
    let kernel = ConvMma::load(&runtime)?;
    for (n, case) in CASES.into_iter().enumerate() {
        let (map, c_out, _) = case;
        let op = operands(case, 41 + 10 * n as u32);
        let want = convmma::convt2(
            map,
            (&op.src, source_layout(case)),
            &op.weight,
            &op.bias,
            (c_out, map.c),
        );
        for tile in Tile::ALL {
            let got = launched((&kernel, runtime.stream()), tile, case, groups, &op)?;
            assert_eq!(bits(&got), bits(&want), "case {n}, {}", tile.entry());
        }
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_launches_of_two_groups_match_the_host_on_every_tile() -> Result<(), Error> {
    every_tile_matches_the_host(ConvT2Products::GROUPS)
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn four_launches_of_one_group_write_the_same_bytes() -> Result<(), Error> {
    every_tile_matches_the_host(1)
}
