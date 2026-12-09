//! The tile table of a real model: every dense convolution layer of the tiny YOLO26 program has one
//! key, shapes repeat across layers (so the table is smaller than the layer count), and a measured
//! table overrides exactly the shape it names.

mod common;

use common::tiny;
use gpu_nn::net::Step;
use yolors::arch::lower;
use yolors::plan::tune::{TuneTable, choose, layer_keys};

#[test]
fn each_dense_layer_has_a_key_and_the_table_covers_the_distinct_shapes() {
    let (_, spec) = tiny();
    let lowered = lower(&spec, (64, 64)).expect("the model lowers");
    let keys = layer_keys(&lowered.program);
    let dense = lowered
        .program
        .steps
        .iter()
        .filter(|s| matches!(s, Step::Conv(c) if c.kind == gpu_nn::net::ConvKind::Dense))
        .count();
    assert!(
        !keys.is_empty() && keys.len() <= dense,
        "{} of {dense}",
        keys.len()
    );
    assert!(keys.iter().all(|k| k.k >= 1 && k.pixels() > 0));
}

#[test]
fn a_measured_choice_overrides_only_its_own_shape() {
    let (_, spec) = tiny();
    let lowered = lower(&spec, (64, 64)).expect("the model lowers");
    let keys: Vec<_> = layer_keys(&lowered.program).into_iter().collect();
    let (first, rest) = keys.split_first().expect("a layer");
    let other = gpu_nn::kernels::convmma::Tile::ALL
        .into_iter()
        .find(|t| *t != choose(first))
        .expect("another tile");
    let mut table = TuneTable::new();
    table.record(*first, other);
    assert_eq!(table.tile(first), other);
    for key in rest {
        assert_eq!(table.tile(key), choose(key));
    }
}
