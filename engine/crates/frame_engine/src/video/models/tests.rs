use std::fs;

use super::*;

fn fixtures(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(sub)
        .join("tests/fixtures")
}

/// A repository with `name/<version>/model.json` copied from a crate's fixture.
fn repository(fixture: &Path, name: &str, versions: &[&str]) -> tempfile::TempDir {
    let root = tempfile::tempdir().expect("tempdir");
    for version in versions {
        let dir = root.path().join(name).join(version);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::copy(fixture.join("model.json"), dir.join("model.json")).expect("copy");
    }
    root
}

#[test]
fn the_object_detector_gives_its_classes_and_input_side() {
    let root = repository(&fixtures("yolors").join("tiny_detect"), "yolo", &["1"]);
    let facts = object_detector(root.path(), "yolo").expect("reads");
    assert_eq!(facts.input_size, 64);
    assert_eq!(facts.labels, ["class_0", "class_1", "class_2"]);
}

#[test]
fn the_face_detector_gives_its_input_side() {
    let root = repository(&fixtures("faces_rs").join("tiny_scrfd"), "scrfd", &["1"]);
    let facts = face_detector(root.path(), "scrfd").expect("reads");
    assert_eq!(facts.input_size, 640);
    assert!(facts.labels.is_empty());
}

#[test]
fn the_newest_numeric_version_is_the_one_read() {
    // version 2 is a face manifest, version 10 the detector: 10 is newest as a number, not as text
    let root = repository(&fixtures("faces_rs").join("tiny_scrfd"), "m", &["2"]);
    let dir = root.path().join("m/10");
    fs::create_dir_all(&dir).expect("mkdir");
    fs::copy(
        fixtures("yolors").join("tiny_detect/model.json"),
        dir.join("model.json"),
    )
    .expect("copy");
    assert!(object_detector(root.path(), "m").is_ok());
    assert!(face_detector(root.path(), "m").is_err());
}

#[test]
fn a_missing_model_or_version_is_missing_and_a_wrong_kind_is_invalid() {
    let root = tempfile::tempdir().expect("tempdir");
    assert!(matches!(
        object_detector(root.path(), "absent"),
        Err(ModelFactsError::Missing(_))
    ));
    fs::create_dir_all(root.path().join("m/notes")).expect("mkdir");
    assert!(matches!(
        object_detector(root.path(), "m"),
        Err(ModelFactsError::Missing(_))
    ));
    let faces = repository(&fixtures("faces_rs").join("tiny_scrfd"), "m", &["1"]);
    assert!(matches!(
        object_detector(faces.path(), "m"),
        Err(ModelFactsError::Invalid(_))
    ));
}

#[test]
fn a_manifest_of_another_task_is_not_a_detector_and_a_name_is_one_folder() {
    let pose = repository(&fixtures("yolors").join("tiny_pose11"), "pose", &["1"]);
    let refused = object_detector(pose.path(), "pose").expect_err("a pose model");
    assert!(
        matches!(&refused, ModelFactsError::NotDetect(why) if why.contains("pose")),
        "{refused:?}"
    );
    let root = repository(&fixtures("yolors").join("tiny_detect"), "yolo", &["1"]);
    assert!(object_detector(root.path(), "yolo").is_ok());
    for name in ["", ".", "..", "../yolo", "yolo/1", "a\\b", ".hidden"] {
        assert!(
            matches!(
                object_detector(root.path(), name),
                Err(ModelFactsError::Invalid(_))
            ),
            "{name:?} names no folder of the repository"
        );
    }
}
