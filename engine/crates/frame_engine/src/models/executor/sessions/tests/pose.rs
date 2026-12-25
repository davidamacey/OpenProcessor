//! A pose model on the TensorRT executor over the fake card: a current engine of its three maps
//! runs there, and one that lacks the key-point map is refused by that name.

use super::*;

fn pose_fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../yolors/tests/fixtures/tiny_pose26")
}

fn pose_spec() -> Spec {
    let manifest = yolors::manifest::Manifest::read(&pose_fixture()).expect("the fixture");
    let template = Template::builtin(&manifest.architecture, Task::Pose)
        .expect("a template")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    Spec::from_manifest_with(&manifest, &template).expect("a spec")
}

/// A version folder of the tiny pose model with an engine whose outputs fill `roles`.
fn pose_model(roles: &[&str]) -> (tempfile::TempDir, Folder) {
    let root = tempfile::tempdir().expect("a repository");
    let dir = root.path().join("1");
    std::fs::create_dir_all(&dir).expect("a version");
    std::fs::copy(pose_fixture().join("model.json"), dir.join("model.json")).expect("the manifest");
    let at = Folder {
        dir,
        max_batch: MAX_BATCH,
    };
    let tails = DetectorTails::of(&pose_spec(), &[HW]).expect("tails");
    write_tail_engine(&at, "NVIDIA RTX A6000", &tails, roles);
    (root, at)
}

#[test]
fn a_current_pose_engine_runs_on_tensorrt_and_one_without_key_points_is_refused_by_that_name() {
    let f = fixture_card();
    let (s, trt) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let (_current, at) = pose_model(&["box", "cls", "kpt"]);
    let placement = s
        .place_yolo("det", &at, &pose_spec(), &[HW], &f.governor)
        .expect("placed");
    assert_eq!(placement.resolution.executor, Executor::TensorRt);
    assert_eq!(placement.resolution.reason, Reason::Chosen);
    let p = placement.trt.as_ref().expect("an engine");
    let tails = DetectorTails::of(&pose_spec(), &[HW]).expect("tails");
    assert_eq!(
        placement.lease(),
        Some(detector_lease(&p.engine.record, &tails, MAX_BATCH, false).expect("a lease"))
    );
    let id = ModelId::new("det");
    let ctx = LoadContext {
        id: &id,
        weights: &f.weights,
        device: &f.dev,
    };
    let manifest = yolors::manifest::Manifest::read(&pose_fixture()).expect("the fixture");
    s.yolo_on(&ctx, &at, &manifest, &[HW], &placement)
        .expect("opens on TensorRT");
    assert_eq!(
        *trt.opened.lock().expect("lock"),
        std::slice::from_ref(&p.engine.dir)
    );

    let (_short, at) = pose_model(&["box", "cls"]);
    let why = s
        .place_yolo("det", &at, &pose_spec(), &[HW], &f.governor)
        .expect_err("no key-point map")
        .to_string();
    assert!(why.contains("\"kpt\""), "{why}");
}
