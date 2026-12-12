//! The tile table of a real model: every dense convolution layer of the tiny YOLO26 program has one
//! key, shapes repeat across layers (so the table is smaller than the layer count), and a measured
//! table overrides exactly the shape it names.

mod common;

use common::tiny;
use gpu_nn::net::Step;
use gpu_nn::net::tune::{BatchBucket, TuneTable, choose, layer_keys, layer_keys_of};
use yolors::arch::lower;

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
        .find(|t| *t != choose(first, 1))
        .expect("another tile");
    let mut table = TuneTable::new();
    table.record(*first, BatchBucket::One, other);
    assert_eq!(table.tile(first, 1), other);
    for key in rest {
        assert_eq!(table.tile(key, 1), choose(key, 1));
    }
}

/// A model served at the rect shapes: the rectangles have layer rows of their own (a layer's key holds
/// its output height and width), a tune of the square leaves every one of them unmeasured, and the
/// heuristic gives each a tile meanwhile.
#[test]
fn the_rect_shapes_have_their_own_layer_rows_which_a_square_tune_does_not_cover() {
    let (_, spec) = tiny();
    let shapes = [(64, 64), (64, 96), (96, 64)];
    let programs: Vec<_> = shapes
        .iter()
        .map(|&hw| lower(&spec, hw).expect("the model lowers").program)
        .collect();
    let square = layer_keys(&programs[0]);
    let all = layer_keys_of(&programs);
    assert!(
        all.len() > square.len(),
        "{} rows for three shapes, {} for the square",
        all.len(),
        square.len()
    );
    assert!(square.is_subset(&all));
    for (hw, program) in shapes.iter().zip(&programs).skip(1) {
        let own = layer_keys(program);
        assert!(
            own.iter().any(|k| !square.contains(k)),
            "{hw:?} has layers of shapes the square lacks"
        );
    }
    let mut table = TuneTable::new();
    for key in &square {
        table.record(*key, BatchBucket::One, choose(key, 1));
    }
    let left = table.unmeasured(&all, BatchBucket::One);
    assert_eq!(left.len(), all.len() - square.len());
    assert!(left.iter().all(|k| !square.contains(k)));
    assert!(table.unmeasured(&square, BatchBucket::One).is_empty());
    assert_eq!(
        table.unmeasured(&square, BatchBucket::Many).len(),
        square.len()
    );
    for key in &all {
        assert_eq!(
            table.tile(key, 1),
            choose(key, 1),
            "the heuristic covers {key:?}"
        );
    }
}
