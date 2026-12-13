//! Every tracked `models/*/config.pbtxt` of the repository parses and stays inside the subset the
//! engine serves, with the batcher each yields (a golden table: a new or edited config fails here
//! until the table says what it should be).

use std::path::PathBuf;
use std::time::Duration;

use frame_engine::repository::config::parse;

struct Golden {
    name: &'static str,
    max_batch: u32,
    preferred: &'static [u32],
    delay_us: u64,
    max_queue: usize,
    instances: u32,
}

const fn g(
    name: &'static str,
    max_batch: u32,
    preferred: &'static [u32],
    delay_us: u64,
    max_queue: usize,
    instances: u32,
) -> Golden {
    Golden {
        name,
        max_batch,
        preferred,
        delay_us,
        max_queue,
        instances,
    }
}

const GOLDEN: &[Golden] = &[
    g("arcface_w600k_r50", 128, &[8, 16, 32, 64], 5000, 4096, 1),
    g(
        "arcface_w600k_r50_uint8",
        128,
        &[8, 16, 32, 64],
        5000,
        4096,
        1,
    ),
    g("facemesh_v2", 32, &[], 2000, 4096, 1),
    g("blendshape_v2", 64, &[], 2000, 4096, 1),
    g("plate_detector", 8, &[8], 5000, 4096, 1),
    g("plate_reader", 32, &[], 2000, 4096, 1),
    g(
        "mobileclip2_s2_image_encoder",
        64,
        &[8, 16, 32, 64],
        2000,
        4096,
        1,
    ),
    g(
        "mobileclip2_s2_text_encoder",
        64,
        &[8, 16, 32, 64],
        5000,
        128,
        1,
    ),
    g("paddleocr_det_trt_uint8", 1, &[], 0, 4096, 1),
    g("paddleocr_rec_trt_uint8", 16, &[], 0, 4096, 1),
    g("pe_crop_encoder", 32, &[4, 8, 16, 32], 2000, 4096, 1),
    g("pe_crop_encoder_112", 32, &[4, 8, 16, 32], 2000, 4096, 1),
    g("pe_crop_encoder_168", 32, &[4, 8, 16, 32], 2000, 4096, 1),
    g("pe_b16_crop_encoder", 32, &[4, 8, 16, 32], 2000, 4096, 1),
    g("pe_b16_text_encoder", 32, &[4, 8, 16, 32], 2000, 4096, 1),
    g("pe_s16_crop_encoder", 32, &[4, 8, 16, 32], 2000, 4096, 1),
    g("pe_t16_crop_encoder", 32, &[4, 8, 16, 32], 2000, 4096, 1),
    g("pe_image_encoder", 32, &[4, 8, 16, 32], 2000, 4096, 1),
    g("pe_text_encoder", 32, &[4, 8, 16, 32], 2000, 4096, 1),
    g("scrfd_10g_bnkps", 16, &[4, 8, 16], 5000, 4096, 1),
    g("scrfd_10g_bnkps_uint8", 16, &[4, 8, 16], 5000, 4096, 1),
    g("yolo26_small_pose", 8, &[8], 5000, 4096, 1),
    g("yolo26_small_trt", 16, &[4, 8, 16], 5000, 4096, 2),
    g(
        "yolov11_small_trt_end2end",
        64,
        &[8, 16, 32, 64],
        5000,
        4096,
        2,
    ),
];

fn models_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../models")
}

#[test]
fn every_tracked_model_config_parses_inside_the_subset_to_its_golden_batcher() {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(models_dir()).expect("the models directory") {
        let path = entry.expect("an entry").path().join("config.pbtxt");
        if !path.is_file() {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("readable");
        let config = parse(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let name = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .expect("a directory name")
            .to_owned();
        assert_eq!(config.name(), name, "the config names its directory");
        let b = config.batcher().expect("a batcher");
        let want = GOLDEN
            .iter()
            .find(|g| g.name == name)
            .unwrap_or_else(|| panic!("{name} is tracked but not in the golden table"));
        assert_eq!(
            (
                b.max_batch,
                b.preferred_batch_sizes.as_slice(),
                b.max_queue_delay,
                b.max_queue_size,
                config.instance_count()
            ),
            (
                want.max_batch,
                want.preferred,
                Duration::from_micros(want.delay_us),
                want.max_queue,
                want.instances
            ),
            "{name}"
        );
        found.push(name);
    }
    found.sort();
    let mut table: Vec<&str> = GOLDEN.iter().map(|g| g.name).collect();
    table.sort_unstable();
    assert_eq!(
        found, table,
        "the golden table lists exactly the tracked configs"
    );
}

/// The video service loads these two models by name from the same repository, so their configs are
/// the video sessions' sizes: an arena is planned at the largest batch, linear in it, and a graph is
/// captured for every size up to it (plan 16, card V5). A video call is at most about 4 rows.
#[test]
fn the_video_detectors_are_planned_for_at_most_16_rows() {
    for name in ["yolo26_small_trt", "scrfd_10g_bnkps_uint8"] {
        let text = std::fs::read_to_string(models_dir().join(name).join("config.pbtxt"))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let b = parse(&text)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .batcher()
            .expect("a batcher");
        assert_eq!(b.max_batch, 16, "{name}: max batch");
        assert!(
            b.preferred_batch_sizes.iter().all(|p| *p <= 16),
            "{name}: preferred sizes {:?}",
            b.preferred_batch_sizes
        );
    }
}
