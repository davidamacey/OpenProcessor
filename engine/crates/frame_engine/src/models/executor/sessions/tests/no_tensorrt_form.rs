//! Models that have no TensorRT form (a text tower, a pose network, the face landmarker pair) run on the `rust` executor under every
//! executor setting (plan 09 section 4.4, plan 13 section 4.6).

use super::*;

#[test]
fn a_pose_network_runs_on_rust_whatever_the_executor_setting() {
    // a pose head has key points the detector tail does not read: no engine is built of it, and no setting
    // sends it to TensorRT or refuses it (plan 13 section 4.6); the real manifest of yolo26s-pose.pt
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/yolo26_small_pose");
    let manifest = yolors::manifest::Manifest::read(&dir).expect("the pose manifest");
    let spec = Spec::from_manifest(&manifest).expect("a spec");
    let hw = manifest.input_hw().expect("a size");
    let at = Folder {
        dir,
        max_batch: MAX_BATCH,
    };
    let named = ExecutorChoices {
        default: ExecutorChoice::Auto,
        families: vec![(Family::Yolo, ExecutorChoice::TensorRt)],
    };
    for (choices, reason) in [
        (every(ExecutorChoice::TensorRt), "pose_head"),
        (every(ExecutorChoice::Auto), "pose_head"),
        (named, "pose_head"),
        (every(ExecutorChoice::Rust), "chosen"),
    ] {
        let f = fixture_card();
        let (s, trt) = sessions(&f, Ok(host()), choices);
        let placement = s
            .place_yolo("pose", &at, &spec, &[hw], &f.governor)
            .expect("placed on rust");
        assert_eq!(placement.resolution.executor, Executor::Rust);
        assert!(placement.trt.is_none() && placement.lease().is_none());
        let id = ModelId::new("pose");
        let ctx = LoadContext {
            id: &id,
            weights: &f.weights,
            device: &f.dev,
        };
        s.yolo_on(&ctx, &at, &manifest, &[hw], &placement)
            .expect("opens on rust");
        ModelEvents(f.metrics.clone()).model_loaded(&id, true);
        assert!(
            trt.opened.lock().expect("lock").is_empty(),
            "no engine opened"
        );
        assert_eq!(
            gauge(&f.metrics),
            format!(
                "op_frame_engine_model_executor{{model=\"pose\",executor=\"rust\",reason=\"{reason}\"}} 1"
            )
        );
    }
}

#[test]
fn a_box_detector_still_looks_for_its_engine_and_is_refused_without_one() {
    // the pose rule must not widen: a detector under `tensorrt` with no engine is refused as before
    let f = fixture_card();
    let (s, _) = sessions(&f, Ok(host()), every(ExecutorChoice::TensorRt));
    let (_none, missing) = model(None);
    let why = load(&f, &s, &missing).expect_err("no engine").to_string();
    assert!(why.contains("found none"), "{why}");
}

#[test]
fn a_text_tower_runs_on_rust_whatever_the_executor_setting() {
    // a text tower has no TensorRT form (plan 09 section 4.4): no setting sends it there or refuses it
    let id = ModelId::new("clip_text");
    let named = ExecutorChoices {
        default: ExecutorChoice::Auto,
        families: vec![(Family::Clip, ExecutorChoice::TensorRt)],
    };
    let rust_named = ExecutorChoices {
        default: ExecutorChoice::TensorRt,
        families: vec![(Family::Clip, ExecutorChoice::Rust)],
    };
    for (choices, reason) in [
        (every(ExecutorChoice::TensorRt), "text_tower"),
        (every(ExecutorChoice::Auto), "text_tower"),
        (named, "text_tower"),
        (every(ExecutorChoice::Rust), "chosen"),
        (rust_named, "chosen"),
    ] {
        let f = fixture_card();
        let (s, _) = sessions(&f, Ok(host()), choices);
        s.text_tower(&id);
        ModelEvents(f.metrics.clone()).model_loaded(&id, true);
        assert_eq!(
            gauge(&f.metrics),
            format!(
                "op_frame_engine_model_executor{{model=\"clip_text\",executor=\"rust\",reason=\"{reason}\"}} 1"
            )
        );
    }
}

#[test]
fn a_landmark_model_runs_on_rust_whatever_the_executor_setting() {
    let named = ExecutorChoices {
        default: ExecutorChoice::Auto,
        families: vec![(Family::Faces, ExecutorChoice::TensorRt)],
    };
    for (choices, reason) in [
        (every(ExecutorChoice::TensorRt), "landmark_model"),
        (every(ExecutorChoice::Auto), "landmark_model"),
        (named, "landmark_model"),
        (every(ExecutorChoice::Rust), "chosen"),
    ] {
        for folder in ["tiny_facemesh", "tiny_blendshape"] {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../faces_rs/tests/fixtures")
                .join(folder);
            let manifest = faces_rs::manifest::Manifest::read(&dir).expect("the manifest");
            let hw = faces::manifest_hw(&manifest).expect("a size");
            let at = Folder {
                dir,
                max_batch: MAX_BATCH,
            };
            let f = fixture_card();
            let (s, _) = sessions(&f, Ok(host()), choices.clone());
            let placement = s
                .place_faces(folder, &at, &manifest, &[hw], &f.governor)
                .expect("placed on rust");
            assert_eq!(placement.resolution.executor, Executor::Rust);
            assert_eq!(placement.resolution.reason.name(), reason, "{folder}");
            assert!(placement.trt.is_none() && placement.lease().is_none());
        }
    }
}
