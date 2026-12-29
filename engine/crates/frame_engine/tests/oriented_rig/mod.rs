//! What the device tests of a converted oriented-box model share (`yolo_tasks_device`,
//! `obb_device`): a repository that holds it at a side of the test's choosing.

use std::path::Path;

use yolors::manifest::Manifest;

/// A repository holding the oriented-box model of `source` as `name` at `side` square, with the
/// serving config an upload of it has. The network is fully convolutional, so the weights serve any
/// multiple of 32.
pub fn oriented_repository(name: &str, side: usize, source: &Path) -> tempfile::TempDir {
    let root = tempfile::tempdir().expect("a repository");
    let version = root.path().join(name).join("1");
    std::fs::create_dir_all(&version).expect("a version");
    let text = std::fs::read_to_string(source.join("model.json")).expect("model.json");
    let mut json: serde_json::Value = serde_json::from_str(&text).expect("model.json is JSON");
    let shape = serde_json::json!([3, side, side]);
    // at its own side the file is kept byte for byte: an engine built beside it is current only for those bytes
    let text = if json["input_shape"] == shape {
        text
    } else {
        json["input_shape"] = shape;
        json["spec"]["input"]["size"] = serde_json::json!([side, side]);
        json.to_string()
    };
    std::fs::write(version.join("model.json"), text).expect("the manifest");
    let manifest = Manifest::read(&version).expect("model.json");
    let weights = &manifest.file.name;
    std::fs::copy(source.join(weights), version.join(weights)).expect("the weights");
    let config = format!(
        "name: \"{name}\"\nplatform: \"op_native\"\nmax_batch_size: 4\n\
         input [ {{ name: \"images\" data_type: TYPE_UINT8 dims: [ 3, {side}, {side} ] }} ]\n\
         output [ {{ name: \"output0\" data_type: TYPE_FP32 dims: [ 300, 7 ] }} ]\n\
         dynamic_batching {{ preferred_batch_size: [ 2 ] max_queue_delay_microseconds: 100 }}\n\
         instance_group [ {{ count: 1 kind: KIND_GPU }} ]\n"
    );
    std::fs::write(root.path().join(name).join("config.pbtxt"), config).expect("the config");
    root
}
