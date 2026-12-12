//! The convolution tile of the real IResNet-50 recogniser follows the batch it is lowered for, on any
//! machine (plan 12, card F1): two thirds of its arithmetic is in the 14 x 14 and 7 x 7 stages, which
//! fill the card only when the batch's rows are counted (`M = batch x pixels`). The tile cannot change
//! a bit (the `K` axis is walked in the same order), so only the lowering is checked here; the device
//! bytes are owed to the wave.

use faces_rs::arcface::{self, ArcfaceSpec};
use gpu_nn::kernels::convmma::Tile;
use gpu_nn::net::cuda::{Op, launches_fp16};
use gpu_nn::net::fp16::Fp16Program;
use gpu_nn::net::session::arena_fp16;
use gpu_nn::net::tune::{Tiles, TuneTable};
use gpu_nn::net::{ConvKind, Step};

fn r50() -> ArcfaceSpec {
    serde_json::from_value(serde_json::json!({
        "family": "iresnet",
        "input_size": [112, 112],
        "stem": 64,
        "stages": [
            {"blocks": 3, "planes": 64, "stride": 2},
            {"blocks": 4, "planes": 128, "stride": 2},
            {"blocks": 14, "planes": 256, "stride": 2},
            {"blocks": 3, "planes": 512, "stride": 2}
        ],
        "embedding": 512,
        "final_map": [7, 7],
        "normalize": {"mean": 127.5, "std": 127.5, "folded_into": "stem.weight", "scale": 2.0}
    }))
    .expect("the IResNet-50 attributes")
}

/// `(output channels, output side, kernel, tile)` of every dense convolution at `batch`.
fn tiles_at(batch: usize) -> Vec<(usize, usize, usize, Tile)> {
    let lowered = arcface::lower(&r50(), (112, 112)).expect("lowers");
    let fp = Fp16Program::new(&lowered.program).expect("an FP16 form");
    let arena = arena_fp16(&fp, batch).expect("a plan");
    let plan = launches_fp16(&fp, &arena, batch, &Tiles(&TuneTable::new())).expect("lowers");
    let convs: Vec<_> = fp
        .program
        .steps
        .iter()
        .filter_map(|s| match s {
            Step::Conv(c) if c.kind == ConvKind::Dense => Some(c),
            _ => None,
        })
        .collect();
    let ops: Vec<_> = plan
        .ops
        .iter()
        .filter_map(|o| match o {
            Op::ConvMma(m) => Some(m),
            _ => None,
        })
        .collect();
    assert_eq!(convs.len(), ops.len());
    convs
        .iter()
        .zip(ops)
        .map(|(c, o)| (c.dst.c, c.in_hw.0 / c.stride, c.k, o.tile))
        .collect()
}

/// The tiles of the convolutions of one stage: `c_out` channels on a map of `side`.
fn stage(rows: &[(usize, usize, usize, Tile)], c_out: usize, side: usize) -> Vec<(usize, Tile)> {
    rows.iter()
        .filter(|r| r.0 == c_out && r.1 == side)
        .map(|r| (r.2, r.3))
        .collect()
}

#[test]
fn layer3_takes_the_smallest_tile_alone_and_the_wide_one_at_batch_32() {
    let (alone, batch) = (stage(&tiles_at(1), 256, 14), stage(&tiles_at(32), 256, 14));
    assert_eq!(alone.len(), 28, "layer3 convolutions");
    assert!(alone.iter().all(|(_, t)| *t == Tile::T32x32), "{alone:?}");
    for (k, tile) in &batch {
        let want = if *k == 3 {
            Tile::T64x128
        } else {
            Tile::T64x64W8
        };
        assert_eq!(*tile, want, "a {k} x {k} convolution of layer3 at batch 32");
    }
}

#[test]
fn layer4_leaves_the_small_tiles_at_batch_32() {
    let (alone, batch) = (stage(&tiles_at(1), 512, 7), stage(&tiles_at(32), 512, 7));
    assert!(!alone.is_empty());
    assert!(alone.iter().all(|(_, t)| *t == Tile::T32x32), "{alone:?}");
    assert!(batch.iter().all(|(_, t)| *t != Tile::T32x32), "{batch:?}");
}
