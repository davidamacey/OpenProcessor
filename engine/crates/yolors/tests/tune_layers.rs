//! The tile table of a real model: every dense convolution layer of the tiny YOLO26 program has one
//! key, shapes repeat across layers (so the table is smaller than the layer count), and a measured
//! table overrides exactly the shape it names. `yolors tune --write` makes the table files a test
//! gives the engine.

mod common;

use std::path::Path;
use std::process::{Command, Output};

use common::{fixtures, tiny};
use gpu_nn::net::Step;
use gpu_nn::net::tune::{
    BatchBucket, TableCard, TuneTable, choose, layer_keys, layer_keys_of, narrow,
};
use yolors::arch::{Spec, lower};
use yolors::manifest::Manifest;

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

/// `yolors tune <model> --write <out>` for a card, with `extra` arguments.
fn tune_write(model: &Path, out: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_yolors"))
        .arg("tune")
        .arg(model)
        .arg("--write")
        .arg(out)
        .args(["--card-name", "A Card", "--compute-capability", "8.6"])
        .args(extra)
        .output()
        .expect("the binary starts")
}

fn a_card() -> TableCard {
    TableCard {
        name: "A Card".to_owned(),
        compute_capability: "8.6".to_owned(),
    }
}

#[test]
fn a_written_narrow_table_has_a_row_without_a_128_row_tile_for_every_shape_and_bucket() {
    let model = fixtures().join("tiny_detect_v5");
    let dir = tempfile::tempdir().expect("a folder");
    let out = dir.path().join("narrow.json");
    let run = tune_write(&model, &out, &["--rule", "narrow"]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let table = TuneTable::read(&out).expect("a table");
    assert_eq!(table.card(), Some(&a_card()));

    let manifest = Manifest::read(&model).expect("model.json");
    let spec = Spec::from_manifest(&manifest).expect("the architecture");
    let lowered = lower(&spec, manifest.input_hw().expect("a size")).expect("lowers");
    let keys = layer_keys(&lowered.program);
    assert_eq!(table.len(), keys.len() * BatchBucket::ALL.len());
    for key in &keys {
        // A batch of each bucket takes the row written at the bucket's representative batch.
        for (batch, written_at) in [(1, 1), (2, 8), (8, 8), (9, 16), (64, 16)] {
            let tile = table.tile(key, batch);
            assert_eq!(tile, narrow(key, written_at), "{key:?} batch {batch}");
            assert!(tile.bm() < 128, "{key:?} batch {batch}");
        }
    }
}

/// The text detector's folder is no YOLO manifest: a table with no rows does not depend on a model.
#[test]
fn a_table_without_a_rule_holds_the_arms_and_no_row_and_reads_no_model() {
    let dir = tempfile::tempdir().expect("a folder");
    let out = dir.path().join("arm.json");
    let run = tune_write(dir.path(), &out, &["--arm", "gate_apart"]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let text = std::fs::read_to_string(&out).expect("written");
    let value: serde_json::Value = serde_json::from_str(&text).expect("an object");
    assert_eq!(value["format"], 2);
    assert_eq!(value["entries"], serde_json::json!([]));
    assert_eq!(value["test_arms"], serde_json::json!(["gate_apart"]));
    assert!(TuneTable::read(&out).expect("a table").is_empty());
}

#[test]
fn an_unknown_arm_or_a_table_without_its_card_is_not_written() {
    let dir = tempfile::tempdir().expect("a folder");
    let out = dir.path().join("none.json");
    let run = tune_write(dir.path(), &out, &["--arm", "gate_gone"]);
    assert_eq!(run.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&run.stderr).contains("gate_gone"));
    assert!(!out.exists());

    let run = Command::new(env!("CARGO_BIN_EXE_yolors"))
        .arg("tune")
        .arg(dir.path())
        .arg("--write")
        .arg(&out)
        .output()
        .expect("the binary starts");
    assert_eq!(run.status.code(), Some(2), "a usage error is clap's 2");
    assert!(!out.exists());
}
