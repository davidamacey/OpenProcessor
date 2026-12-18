//! The executor rule for the folder an upload leaves behind (plan 22 section 4.3): a version folder
//! written the way `src/services/models/native_export.py` writes it holds `model.json` and the
//! weights and no `trt/` folder, so its engine is missing. Under `auto` the model runs on the Rust
//! executor; under an explicit `tensorrt` the load is refused, never served from the wrong executor.

use std::fs;

use super::*;
use crate::models::executor::{
    Executor, ExecutorChoice, ExecutorRefusal, Reason, resolve, verdict,
};

const SHAPE: (usize, usize) = (640, 640);

fn host() -> TrtHost {
    TrtHost {
        version: "11.5.0.63".to_owned(),
        lib_version: 110_500,
        cuda: TRT_CUDA.to_owned(),
        compute_capability: "8.6".to_owned(),
        card_name: "NVIDIA RTX A6000".to_owned(),
    }
}

/// `<repository>/upload/1` as an upload leaves it: the verified manifest with its two hashes, the
/// weights, and nothing else.
fn uploaded_version() -> (tempfile::TempDir, Folder) {
    let repository = tempfile::tempdir().expect("a repository");
    let dir = repository.path().join("upload").join("1");
    fs::create_dir_all(&dir).expect("a version folder");
    fs::write(
        dir.join("model.json"),
        r#"{"source": {"sha256": "aa"}, "file": {"sha256": "bb"}}"#,
    )
    .expect("the manifest");
    fs::write(dir.join("model.safetensors"), b"weights").expect("the weights");
    (repository, Folder { dir, max_batch: 4 })
}

fn missing_engine_of_upload() -> EngineState {
    let (_repository, at) = uploaded_version();
    let found = find_engine(
        Ok(&host()),
        "upload",
        &at,
        Precision::Fp16,
        &[ShapeRange::fixed(SHAPE)],
    );
    assert!(found.current.is_none());
    found.state
}

#[test]
fn an_uploaded_version_folder_has_a_missing_engine() {
    assert!(
        matches!(missing_engine_of_upload(), EngineState::Missing(_)),
        "no trt/ folder is a missing engine, never a stale or a current one"
    );
}

#[test]
fn under_auto_an_upload_runs_on_rust_for_its_missing_engine() {
    let state = missing_engine_of_upload();
    let resolution = resolve(
        Family::Yolo,
        "upload",
        ExecutorChoice::Auto,
        verdict(Family::Yolo),
        &state,
    )
    .expect("auto never refuses");
    assert_eq!(
        (resolution.executor, resolution.reason),
        (Executor::Rust, Reason::EngineMissing)
    );
    assert!(
        resolution.detail.is_some(),
        "the refusal is kept as the detail"
    );
}

#[test]
fn under_tensorrt_an_upload_is_refused_naming_the_model_and_the_family() {
    let state = missing_engine_of_upload();
    let EngineState::Missing(cause) = &state else {
        panic!("the engine is missing");
    };
    let refusal = resolve(
        Family::Yolo,
        "upload",
        ExecutorChoice::TensorRt,
        verdict(Family::Yolo),
        &state,
    )
    .expect_err("tensorrt refuses a model with no engine");
    assert_eq!(
        refusal,
        ExecutorRefusal {
            model: "upload".to_owned(),
            family: "yolo",
            cause: cause.clone(),
        }
    );
}
