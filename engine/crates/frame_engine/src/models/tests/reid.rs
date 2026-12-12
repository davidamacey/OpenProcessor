//! The `reid` family on the fake card (plan 14 card TK6b): a `reid` manifest routes to its own
//! family, a manifest that lacks a size or a width is refused before anything loads, and a model
//! with no current TensorRT engine is refused rather than served from another path (the family has
//! no `rust` executor). The engine run itself is the device row R2b.

use std::fs;

use super::*;
use crate::models::families::{Family, NativeFamilies, Sessions};
use crate::repository::config::parse;
use crate::repository::{Families, FamilyError, LoadRequest};

const CONFIG: &str = r#"
name: "reid_tiny"
platform: "tensorrt_plan"
max_batch_size: 8
input [ { name: "images" data_type: TYPE_UINT8 dims: [ 3, 128, 64 ] } ]
output [ { name: "reid_embeddings" data_type: TYPE_FP32 dims: [ 512 ] } ]
dynamic_batching { preferred_batch_size: [ 4, 8 ] max_queue_delay_microseconds: 2000 }
instance_group [ { count: 1 kind: KIND_GPU } ]
"#;

fn manifest(drop: Option<&str>) -> String {
    let mut v = serde_json::json!({
        "architecture": "reid", "name": "reid_tiny", "input_shape": [3, 128, 64],
        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "output_dim": 512,
        "onnx": {"name": "model.onnx", "sha256": "0".repeat(64), "bytes": 10},
        "verification": {"passed": true}
    });
    if let Some(key) = drop {
        v.as_object_mut().expect("object").remove(key);
    }
    v.to_string()
}

fn load(text: &str) -> Result<(), FamilyError> {
    let dir = tempfile::tempdir().expect("a folder");
    fs::write(dir.path().join("model.json"), text).expect("writes");
    let config = parse(CONFIG).expect("a config the reader takes");
    let batcher = config.batcher().expect("the config's batcher");
    let c = card_of(4096 * MIB);
    let sessions = family::FakeSessions::new();
    let f = NativeFamilies::new(
        sessions as Arc<dyn Sessions<FakeDevice>>,
        Arc::clone(&c.governor),
        Vec::new(),
        c.metrics.models.clone(),
    );
    f.load(
        &c.registry,
        LoadRequest {
            name: "reid_tiny",
            version_dir: dir.path(),
            config: &config,
            batcher,
        },
    )
}

#[test]
fn the_reid_architecture_routes_to_its_own_family() {
    assert_eq!(Family::of_architecture("reid"), Some(Family::Reid));
    assert_eq!(Family::named("reid"), Some(Family::Reid));
    assert_eq!(Family::Reid.name(), "reid");
}

#[test]
fn a_manifest_without_its_width_or_size_is_refused_by_name() {
    for key in ["output_dim", "input_shape"] {
        let why = format!("{:?}", load(&manifest(Some(key))).expect_err(key));
        assert!(why.contains(key), "{key}: {why}");
    }
}

#[test]
fn a_reid_model_without_a_current_engine_is_refused_not_served_elsewhere() {
    let why = format!("{:?}", load(&manifest(None)).expect_err("no engine"));
    assert!(
        why.contains("TensorRT"),
        "the refusal names the executor: {why}"
    );
    assert!(!matches!(
        load(&manifest(None)),
        Err(FamilyError::NotNative)
    ));
}
