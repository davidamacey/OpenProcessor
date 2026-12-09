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
