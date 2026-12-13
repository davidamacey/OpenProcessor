use super::*;

fn read(vars: &[(&str, &str)]) -> Result<VideoSettings, SettingsError> {
    let owned: Vec<(String, String)> = vars
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    VideoSettings::read(&|name| {
        owned
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.clone())
    })
}

#[test]
fn nothing_set_leaves_the_service_off_with_the_engine_images_defaults() {
    let s = read(&[]).expect("defaults");
    assert_eq!(s.port, None);
    assert_eq!((s.slots, s.fresh_slots), (16, 2));
    assert_eq!(
        s.media_roots,
        ["/data/store", "/data/source", "/var/lib/openprocessor"]
    );
    assert_eq!(s.object_model, "yolo26_small_trt");
    assert_eq!(s.face_model, "scrfd_10g_bnkps_uint8");
}

#[test]
fn a_port_turns_the_service_on() {
    assert_eq!(
        read(&[("OP_VIDEO_ENGINE_PORT", "50051")])
            .expect("port")
            .port,
        Some(50051)
    );
}

#[test]
fn a_port_that_is_not_a_port_is_refused_by_name() {
    for bad in ["0", "70000", "http", "-1"] {
        let err = read(&[("OP_VIDEO_ENGINE_PORT", bad)]).expect_err(bad);
        assert!(err.to_string().contains("OP_VIDEO_ENGINE_PORT"), "{err}");
    }
}

#[test]
fn the_held_slots_cannot_exceed_the_slots() {
    let err = read(&[
        ("OP_VIDEO_ENGINE_SLOTS", "4"),
        ("OP_VIDEO_ENGINE_FRESH_SLOTS", "5"),
    ])
    .expect_err("5 of 4");
    assert!(
        err.to_string().contains("OP_VIDEO_ENGINE_FRESH_SLOTS"),
        "{err}"
    );
    assert!(
        read(&[
            ("OP_VIDEO_ENGINE_SLOTS", "4"),
            ("OP_VIDEO_ENGINE_FRESH_SLOTS", "4")
        ])
        .is_ok()
    );
    assert!(read(&[("OP_VIDEO_ENGINE_SLOTS", "0")]).is_err());
}

#[test]
fn media_roots_must_be_absolute() {
    assert_eq!(
        read(&[("OP_VIDEO_MEDIA_ROOTS", "/a:/b/c")])
            .expect("roots")
            .media_roots,
        ["/a", "/b/c"]
    );
    for bad in ["relative", "/a::/b", "/a:rel"] {
        let err = read(&[("OP_VIDEO_MEDIA_ROOTS", bad)]).expect_err(bad);
        assert!(err.to_string().contains("OP_VIDEO_MEDIA_ROOTS"), "{err}");
    }
}

#[test]
fn model_names_follow_the_repository_rule() {
    assert_eq!(
        read(&[("OP_VIDEO_OBJECT_MODEL", "yolov11_small_trt_end2end")])
            .expect("name")
            .object_model,
        "yolov11_small_trt_end2end"
    );
    for var in ["OP_VIDEO_OBJECT_MODEL", "OP_VIDEO_FACE_MODEL"] {
        let err = read(&[(var, "../escape")]).expect_err("path");
        assert!(err.to_string().contains(var), "{err}");
    }
}

#[test]
fn the_interval_and_the_tracker_default_to_the_cpp_engines() {
    let s = read(&[]).expect("defaults");
    assert_eq!(s.object_interval, 1);
    assert_eq!(
        s.tracker_profile,
        TrackerProfile::Shipped("default".to_owned())
    );
}

#[test]
fn the_interval_reads_zero_to_four_and_refuses_the_rest_by_name() {
    for (text, value) in [("0", 0), ("2", 2), ("4", 4)] {
        assert_eq!(
            read(&[("OP_VIDEO_OBJECT_INTERVAL", text)])
                .expect(text)
                .object_interval,
            value
        );
    }
    for bad in ["5", "-1", "one", "1.5"] {
        let err = read(&[("OP_VIDEO_OBJECT_INTERVAL", bad)]).expect_err(bad);
        assert!(
            err.to_string().contains("OP_VIDEO_OBJECT_INTERVAL"),
            "{err}"
        );
    }
}

#[test]
fn the_tracker_profile_is_a_shipped_name_or_an_absolute_file() {
    assert_eq!(
        read(&[("OP_VIDEO_TRACKER_PROFILE", "sort")])
            .expect("a name")
            .tracker_profile,
        TrackerProfile::Shipped("sort".to_owned())
    );
    assert_eq!(
        read(&[("OP_VIDEO_TRACKER_PROFILE", "/etc/op/tracker/mine.toml")])
            .expect("a path")
            .tracker_profile,
        TrackerProfile::File("/etc/op/tracker/mine.toml".into())
    );
}

#[test]
fn a_tracker_profile_that_is_neither_is_refused_by_name() {
    for bad in [
        "../default",
        "mine.toml/..",
        "relative/profile.toml",
        "a b",
        "/",
    ] {
        let err = read(&[("OP_VIDEO_TRACKER_PROFILE", bad)]).expect_err(bad);
        assert!(
            err.to_string().contains("OP_VIDEO_TRACKER_PROFILE"),
            "{bad}: {err}"
        );
    }
}

#[test]
fn nothing_set_is_the_default_and_the_square_inputs_of_today() {
    let s = read(&[]).expect("defaults");
    assert_eq!(s, VideoSettings::default());
    assert_eq!(s.inputs, DetectorInputs::default());
    assert_eq!(s.inputs.objects, DetectorShapes::Square);
    assert_eq!(s.inputs.faces, FaceInput::Square);
    assert!(!s.inputs.rect_shapes());
}

#[test]
fn the_detector_shapes_are_square_or_rect_and_anything_else_is_refused_by_name() {
    for (text, want) in [
        ("square", DetectorShapes::Square),
        ("rect", DetectorShapes::Rect),
        ("RECT", DetectorShapes::Rect),
    ] {
        let s = read(&[("OP_VIDEO_DETECTOR_SHAPES", text)]).expect(text);
        assert_eq!(s.inputs.objects, want);
        assert_eq!(s.inputs.rect_shapes(), want == DetectorShapes::Rect);
    }
    for bad in ["wide", "1", "640x384"] {
        let err = read(&[("OP_VIDEO_DETECTOR_SHAPES", bad)]).expect_err(bad);
        assert!(
            err.to_string().contains("OP_VIDEO_DETECTOR_SHAPES"),
            "{err}"
        );
    }
}

#[test]
fn the_face_input_is_a_shape_of_the_640_model_and_the_rect_needs_the_rect_set() {
    let rect = |face: &'static str| {
        read(&[
            ("OP_VIDEO_DETECTOR_SHAPES", "rect"),
            ("OP_VIDEO_FACE_INPUT", face),
        ])
    };
    assert_eq!(rect("640x384").expect("rect").inputs.faces, FaceInput::Rect);
    assert_eq!(
        rect("640x640").expect("square").inputs.faces,
        FaceInput::Square
    );
    assert_eq!(
        read(&[("OP_VIDEO_FACE_INPUT", "640x640")])
            .expect("square")
            .inputs
            .faces,
        FaceInput::Square
    );
    let err = read(&[("OP_VIDEO_FACE_INPUT", "640x384")]).expect_err("no rect set");
    assert!(err.to_string().contains("OP_VIDEO_FACE_INPUT"), "{err}");
    assert!(
        err.to_string().contains("OP_VIDEO_DETECTOR_SHAPES"),
        "{err}"
    );
    for bad in ["384x640", "512x512", "big", "960x544", "1280x736"] {
        let err = rect(bad).expect_err(bad);
        assert!(err.to_string().contains("OP_VIDEO_FACE_INPUT"), "{err}");
    }
}

#[test]
fn the_decode_ahead_defaults_to_zero_reads_zero_to_four_and_refuses_the_rest_by_name() {
    assert_eq!(read(&[]).expect("default").decode_ahead, 0);
    for (text, value) in [("0", 0), ("2", 2), ("4", 4)] {
        assert_eq!(
            read(&[("OP_VIDEO_DECODE_AHEAD", text)])
                .expect(text)
                .decode_ahead,
            value
        );
    }
    for bad in ["5", "-1", "two", "1.5"] {
        let err = read(&[("OP_VIDEO_DECODE_AHEAD", bad)]).expect_err(bad);
        assert!(err.to_string().contains("OP_VIDEO_DECODE_AHEAD"), "{err}");
    }
}
