//! Models that have no TensorRT form (a text tower, a YOLO network that is neither a box detector nor a
//! pose model, the face landmarker pair) run on the `rust` executor under every executor setting (plan 09
//! section 4.4, plan 13 section 4.6). A pose model has one and is placed as a detector is.

use super::*;

#[test]
fn a_pose_network_with_no_engine_is_refused_under_tensorrt_and_under_auto_says_it_is_missing() {
    // the real manifest of yolo26s-pose.pt, in a version folder with no engine
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/yolo26_small_pose/model.json");
    let root = tempfile::tempdir().expect("a repository");
    let dir = root.path().join("1");
    std::fs::create_dir_all(&dir).expect("a version");
    std::fs::copy(fixture, dir.join("model.json")).expect("the pose manifest");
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
    for choices in [every(ExecutorChoice::TensorRt), named] {
        let f = fixture_card();
        let (s, _) = sessions(&f, Ok(host()), choices);
        let why = s
            .place_yolo("pose", &at, &spec, &[hw], &f.governor)
            .expect_err("no engine")
            .to_string();
        assert!(why.contains("found none"), "{why}");
    }
    for (choices, reason) in [
        (every(ExecutorChoice::Auto), "engine_missing"),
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
fn a_classifier_a_segmentation_and_an_oriented_box_network_run_on_rust_under_every_setting() {
    // their heads are not read by the detector tail and the export builds no engine of them: a setting of
    // `tensorrt` must neither refuse the load for a missing engine nor look for one
    for name in ["tiny_cls26", "tiny_seg26", "tiny_obb26"] {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../yolors/tests/fixtures")
            .join(name);
        let manifest = yolors::manifest::Manifest::read(&dir).expect("the manifest");
        let task = Task::parse(manifest.task.as_deref().unwrap_or("")).expect("a task");
        let template = Template::builtin(&manifest.architecture, task)
            .expect("a template")
            .with_scale("t", [0.5, 0.03125, 1024.0]);
        let spec = Spec::from_manifest_with(&manifest, &template).expect("a spec");
        let hw = manifest.input_hw().expect("a size");
        let at = Folder {
            dir,
            max_batch: MAX_BATCH,
        };
        for (choices, reason) in [
            (every(ExecutorChoice::TensorRt), "task_head"),
            (every(ExecutorChoice::Auto), "task_head"),
            (every(ExecutorChoice::Rust), "chosen"),
        ] {
            let f = fixture_card();
            let (s, _) = sessions(&f, Ok(host()), choices);
            let placement = s
                .place_yolo(name, &at, &spec, &[hw], &f.governor)
                .expect("placed on rust");
            assert_eq!(placement.resolution.executor, Executor::Rust, "{name}");
            assert_eq!(placement.resolution.reason.name(), reason, "{name}");
            assert!(placement.trt.is_none() && placement.lease().is_none());
        }
    }
}

#[test]
fn a_box_detector_still_looks_for_its_engine_and_is_refused_without_one() {
    // the rule for heads with no engine must not widen: a detector under `tensorrt` with no engine is
    // refused as before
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
