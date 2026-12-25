//! The engine's tile table changes how a convolution is cut into blocks, never an answer: the
//! default detector, loaded as the engine loads it, answers the same bytes with the table of
//! `OP_FRAME_ENGINE_TILE_TABLE` as with the built-in rule.
//!
//! Needs a card, the model repository (`OP_TRT_TEST_MODELS`, for its converted
//! `yolov11_small_trt_end2end`) and photos (`OP_TRT_TEST_PHOTOS`):
//! `cargo test -p frame_engine --features gpu-tests --test tile_table_device -- --ignored`.
#![cfg(feature = "gpu-tests")]

mod device_rig;

use std::sync::Arc;

use device_rig::{photos, planes, rig};
use frame_engine::models::device::CudaSessions;
use frame_engine::models::families::{Folder, Sessions};
use frame_engine::models::yolo::DetectRun;
use frame_engine::settings::Settings;
use gpu_frame::DeviceRange;
use gpu_nn::kernels::convmma::Tile;
use gpu_nn::net::cuda::DeviceSource;
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::{BatchBucket, TableCard, TuneTable, layer_keys};
use gpu_runtime::{LoadContext, ModelId};
use yolors::Answer;

/// The larger of the two calls: a batch of its own bucket beside the call of one image.
const BATCH: usize = 8;

/// One image's rows as bits.
fn bits(answer: Answer) -> Vec<[u32; 6]> {
    let Answer::Detections(detections) = answer else {
        panic!("not a detector's answer");
    };
    detections
        .rows
        .iter()
        .map(|row| {
            let [left, top, right, bottom] = row.bbox.map(f32::to_bits);
            [left, top, right, bottom, row.score.to_bits(), row.class]
        })
        .collect()
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_detector_answers_the_same_bytes_with_and_without_a_tile_table() {
    let rig = rig();
    let at = Folder {
        dir: rig.root.join("yolov11_small_trt_end2end").join("1"),
        max_batch: BATCH,
    };
    let manifest = yolors::manifest::Manifest::read(&at.dir).expect("model.json");
    let hw = manifest.input_hw().expect("an input size");

    // The smallest tile on every layer, written for this card and read back through the setting,
    // as the engine's start reads it.
    let spec = yolors::arch::Spec::from_manifest(&manifest).expect("an architecture");
    let program = yolors::arch::lower(&spec, hw).expect("lowers").program;
    let keys = layer_keys(&program);
    let card = TableCard::of(&rig.runtime);
    let mut table = TuneTable::for_card(card.clone());
    for key in &keys {
        for bucket in BatchBucket::ALL {
            table.record(*key, bucket, Tile::T32x32);
        }
    }
    assert!(
        keys.iter()
            .any(|key| table.tile(key, 1) != TuneTable::new().tile(key, 1)),
        "the table picks no other tile than the rule"
    );
    let dir = tempfile::tempdir().expect("a folder");
    let path = dir.path().join("tiles.json");
    std::fs::write(&path, table.to_json().expect("json")).expect("written");
    let path = path.display().to_string();
    let settings =
        Settings::from_lookup(&|name| (name == "OP_FRAME_ENGINE_TILE_TABLE").then(|| path.clone()))
            .expect("the settings");
    let tiles = settings
        .native
        .tile_table
        .expect("a table")
        .for_card(&card)
        .expect("a table of this card");

    let photos = photos();
    let bytes: Vec<u8> = (0..BATCH)
        .flat_map(|i| planes(&photos[i % photos.len()], hw, (0, 1)))
        .collect();
    let input = rig.pool.upload(&bytes, &rig.stream).expect("on the card");

    let answers = |tag: &str, tiles: TuneTable| -> Vec<Vec<[u32; 6]>> {
        let sessions = CudaSessions::new(
            Arc::clone(&rig.runtime),
            Precision::Fp16,
            rig.metrics.models.clone(),
        )
        .with_tiles(tiles);
        let id = ModelId::new(tag);
        let ctx = LoadContext {
            id: &id,
            weights: &rig.weights,
            device: &rig.dev,
        };
        let mut run: Box<dyn DetectRun> = sessions
            .yolo(&ctx, &at, &manifest, &[hw])
            .expect("the detector loads");
        [1, BATCH]
            .into_iter()
            .flat_map(|count| {
                let part = [DeviceSource::new(
                    input.device_addr(),
                    count * 3 * hw.0 * hw.1,
                )];
                run.detect(hw, count, &part, None).expect("detections")
            })
            .map(bits)
            .collect()
    };
    let rule = answers("tiles_rule", TuneTable::new());
    assert!(
        rule.iter().any(|image| !image.is_empty()),
        "no detection to compare"
    );
    assert_eq!(answers("tiles_table", tiles), rule);
}
