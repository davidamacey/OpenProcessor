//! What the device tests of a converted classification model share (`yolo_tasks_device`,
//! `classify_crops_device`, `vision_goldens_device`): a repository that holds it.

use std::path::Path;

use yolors::manifest::Manifest;

/// A repository holding the model of `source` as `name`, with the serving config an upload of a
/// classifier of `classes` classes at `(h, w)` has.
pub fn classifier_repository(
    name: &str,
    source: &Path,
    manifest: &Manifest,
    ((h, w), classes): ((usize, usize), usize),
) -> tempfile::TempDir {
    let root = tempfile::tempdir().expect("a repository");
    let version = root.path().join(name).join("1");
    std::fs::create_dir_all(&version).expect("a version");
    for file in ["model.json", manifest.file.name.as_str()] {
        std::fs::copy(source.join(file), version.join(file)).expect("a model file");
    }
    let config = format!(
        "name: \"{name}\"\nplatform: \"op_native\"\nmax_batch_size: 4\n\
         input [ {{ name: \"images\" data_type: TYPE_UINT8 dims: [ 3, {h}, {w} ] }} ]\n\
         output [ {{ name: \"output0\" data_type: TYPE_FP32 dims: [ {classes} ] }} ]\n\
         dynamic_batching {{ preferred_batch_size: [ 2 ] max_queue_delay_microseconds: 100 }}\n\
         instance_group [ {{ count: 1 kind: KIND_GPU }} ]\n"
    );
    std::fs::write(root.path().join(name).join("config.pbtxt"), config).expect("the config");
    root
}
