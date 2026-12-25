//! A tune table changes how a convolution is cut into blocks, never an answer: the FP16 rows of the
//! tiny YOLO26 model with the rule's tiles are the rows with the narrow rule's table, and with a
//! table that forces one tile on every layer, to the bit, at batch 1 and 8.
//!
//! Needs `--features kernels` and `CUDAKIT_REQUIRE_GPU=1`:
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p yolors --features kernels --test device_tile_table_gpu -- --ignored`

mod common;
mod device_support;

use std::collections::BTreeSet;

use common::{tiny_w8, tiny_w8_dir};
use device_support::{card, rows};
use gpu_nn::kernels::convmma::Tile;
use gpu_nn::net::cuda::{Op, launches_fp16};
use gpu_nn::net::fp16::{Fp16Program, Precision};
use gpu_nn::net::session::arena_fp16;
use gpu_nn::net::tune::{BatchBucket, ConvKey, Tiles, TuneTable, layer_keys, narrow};
use gpu_runtime::ModelId;
use yolors::arch::lower;
use yolors::exec::{DeviceSession, ModelFiles};

const BATCHES: [usize; 2] = [1, 8];

fn noise(len: usize) -> Vec<u8> {
    let mut x = 0x9e37_79b9_u32;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 24) as u8
        })
        .collect()
}

/// A table with a row for every shape of `keys` and every batch bucket.
fn table_of(keys: &BTreeSet<ConvKey>, tile: impl Fn(&ConvKey, usize) -> Tile) -> TuneTable {
    let mut table = TuneTable::new();
    for key in keys {
        for bucket in BatchBucket::ALL {
            table.record(*key, bucket, tile(key, bucket.representative()));
        }
    }
    table
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_rows_are_the_same_bytes_whatever_tile_the_table_picks() {
    let card = card();
    let (manifest, spec) = tiny_w8();
    let folder = tiny_w8_dir();
    let hw = manifest.input_hw().expect("an input size");
    let program = lower(&spec, hw).expect("lowers").program;
    let keys = layer_keys(&program);
    let input = noise(BATCHES[1] * 3 * hw.0 * hw.1);

    let answers = |tag: &str, table: &TuneTable| -> Vec<Vec<Vec<u32>>> {
        let mut session = DeviceSession::with_precision(
            &card.runtime,
            (&card.store, &ModelId::new(tag)),
            ModelFiles {
                folder: &folder,
                manifest: &manifest,
                spec: &spec,
            },
            (hw, BATCHES[1]),
            (Precision::Fp16, table),
        )
        .expect("an FP16 session");
        BATCHES
            .iter()
            .map(|&batch| {
                let got = session
                    .run(batch, &input[..batch * 3 * hw.0 * hw.1])
                    .expect("a run");
                rows(&got)
                    .iter()
                    .map(|r| r.iter().map(|v| v.to_bits()).collect())
                    .collect()
            })
            .collect()
    };
    let rule = answers("tiles_rule", &TuneTable::new());
    assert!(
        rule.iter().flatten().all(|image| !image.is_empty()),
        "rows to compare"
    );

    let narrowed = table_of(&keys, narrow);
    assert_eq!(answers("tiles_narrow", &narrowed), rule, "the narrow table");

    let fp = Fp16Program::new(&program).expect("an FP16 form");
    for tile in Tile::ALL {
        let forced = table_of(&keys, |_, _| tile);
        // The table reaches the launches: without this the byte rows below could compare the rule
        // with itself.
        let arena = arena_fp16(&fp, BATCHES[1]).expect("a plan");
        let plan = launches_fp16(&fp, &arena, BATCHES[1], &Tiles(&forced)).expect("lowers");
        let taken: Vec<Tile> = plan
            .ops
            .iter()
            .filter_map(|op| match op {
                Op::ConvMma(c) => Some(c.tile),
                _ => None,
            })
            .collect();
        assert!(!taken.is_empty() && taken.iter().all(|t| *t == tile));
        assert_eq!(answers(tile.entry(), &forced), rule, "{}", tile.entry());
    }
}
