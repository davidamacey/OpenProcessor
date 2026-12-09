//! The correlation-filter tracker on synthetic patches with known shifts, and its pieces.

mod common;

use std::path::Path;

use common::{background, render};
use gpu_track::BBox;
use gpu_track::config::TrackerConfig;
use gpu_track::dcf::{
    CpuBackend, Dcf, DcfError, DcfParams, RgbFrame, Update, VisualBackend, search_region,
};
use gpu_track::visual::{Localization, ResponseMap, Visual};

const SHIPPED_CONFIG: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../video_engine/configs/tracker_nvdcf_perf.yml"
);
const SIZE: (usize, usize) = (320, 240);

fn shipped() -> TrackerConfig {
    TrackerConfig::from_file(Path::new(SHIPPED_CONFIG)).expect("the shipped config reads")
}

fn dcf(config: &TrackerConfig) -> Dcf<CpuBackend> {
    Dcf::new(CpuBackend::new(
        DcfParams::from_config(config).expect("the config selects the correlation filter"),
    ))
}

fn object(left: f32, top: f32) -> BBox {
    BBox::new(left, top, 60.0, 44.0)
}

/// Learns object 7 at `at` in the first frame, then localizes it in a frame where it sits at `to`.
fn follow(config: &TrackerConfig, at: BBox, to: BBox) -> Localization {
    let bg = background(SIZE.0, SIZE.1);
    let mut tracker = dcf(config);
    let first = render(&bg, SIZE, &[(at, 7)]);
    tracker.frame(&first).learn(&[(1, at)]).expect("learns");
    let second = render(&bg, SIZE, &[(to, 7)]);
    let mut located = tracker
        .frame(&second)
        .localize(&[(1, at)])
        .expect("localizes");
    located.remove(0).expect("a learned target is localized")
}

#[test]
fn the_search_region_is_the_box_grown_by_the_padding_times_its_geometric_mean_size() {
    // Documentation: SearchRegion_width = w + searchRegionPaddingScale * sqrt(w * h).
    let r = search_region(&BBox::new(100.0, 50.0, 40.0, 10.0), 1.0);
    let grow = 20.0;
    assert_eq!(
        r,
        [
            120.0 - (40.0 + grow) / 2.0,
            55.0 - (10.0 + grow) / 2.0,
            40.0 + grow,
            10.0 + grow
        ]
    );
    let r3 = search_region(&BBox::new(0.0, 0.0, 16.0, 16.0), 3.0);
    assert_eq!(r3[2], 16.0 + 48.0);
}

#[test]
fn the_response_map_gives_the_peak_ratio_at_a_displacement() {
    // 4 x 4 samples, 10 frame pixels each; a peak of 0.8 at the origin and 0.4 one sample right.
    let mut values = vec![0.0f32; 16];
    values[0] = 0.8;
    values[1] = 0.4;
    let map = ResponseMap::new(4, (10.0, 10.0), values, 0.8);
    assert!((map.similarity_at(0.0, 0.0) - 1.0).abs() < 1e-6);
    assert!((map.similarity_at(10.0, 0.0) - 0.5).abs() < 1e-6);
    assert!((map.similarity_at(5.0, 0.0) - 0.75).abs() < 1e-6);
    // The circle: one sample to the left is sample 3, which is empty.
    assert!(map.similarity_at(-10.0, 0.0).abs() < 1e-6);
    // Outside the search region (half the map is 2 samples).
    assert_eq!(map.similarity_at(30.0, 0.0), 0.0);
    assert_eq!(map.similarity_at(0.0, -30.0), 0.0);
}

#[test]
fn a_translated_patch_is_followed_to_within_a_pixel() {
    let config = shipped();
    for (dx, dy) in [
        (0.0, 0.0),
        (6.0, 0.0),
        (-7.0, 4.0),
        (0.0, -9.0),
        (10.0, 8.0),
    ] {
        let at = object(120.0, 90.0);
        let found = follow(&config, at, object(120.0 + dx, 90.0 + dy));
        eprintln!(
            "({dx}, {dy}) -> {:?} confidence {}",
            found.shift, found.confidence
        );
        assert!(
            (found.shift.0 - dx).abs() < 2.0 && (found.shift.1 - dy).abs() < 2.0,
            "moved ({dx}, {dy}), found {:?}",
            found.shift
        );
        assert!(
            found.confidence > config.targets.min_tracker_confidence,
            "a true match is confident: {}",
            found.confidence
        );
    }
}

#[test]
fn a_vanished_target_has_a_much_lower_confidence_than_a_present_one() {
    let config = shipped();
    let at = object(120.0, 90.0);
    let present = follow(&config, at, object(124.0, 92.0)).confidence;
    // The target has gone: the same place with nothing in it.
    let bg = background(SIZE.0, SIZE.1);
    let mut tracker = dcf(&config);
    let first = render(&bg, SIZE, &[(at, 7)]);
    tracker.frame(&first).learn(&[(1, at)]).expect("learns");
    let empty_frame = render(&bg, SIZE, &[]);
    let empty = tracker
        .frame(&empty_frame)
        .localize(&[(1, at)])
        .expect("localizes")[0]
        .clone()
        .expect("a learned target is localized")
        .confidence;
    eprintln!("present {present}, empty {empty}");
    assert!(empty < present - 0.3, "empty {empty}, present {present}");
    assert!(empty < config.targets.min_tracker_confidence, "{empty}");
}

#[test]
fn the_tracker_follows_a_patch_that_moves_every_frame() {
    // 2.5 px right and 1.5 px down per frame for 24 frames, the filter learning at its own pace.
    let config = shipped();
    let bg = background(SIZE.0, SIZE.1);
    let mut tracker = dcf(&config);
    let mut bbox = object(40.0, 40.0);
    let first = render(&bg, SIZE, &[(bbox, 5)]);
    tracker.frame(&first).learn(&[(1, bbox)]).expect("learns");
    for step in 1..=24 {
        let truth = object(40.0 + 2.5 * step as f32, 40.0 + 1.5 * step as f32);
        let frame = render(&bg, SIZE, &[(truth, 5)]);
        let mut view = tracker.frame(&frame);
        let found = view
            .localize(&[(1, bbox)])
            .expect("localizes")
            .remove(0)
            .expect("localized");
        bbox = BBox::new(
            bbox.left + found.shift.0,
            bbox.top + found.shift.1,
            bbox.width,
            bbox.height,
        );
        view.learn(&[(1, bbox)]).expect("learns");
        assert!(found.confidence > 0.4, "frame {step}: {}", found.confidence);
    }
    assert!(
        (bbox.left - 100.0).abs() < 3.0 && (bbox.top - 76.0).abs() < 3.0,
        "{bbox:?}"
    );
}

#[test]
fn a_target_without_a_filter_or_outside_the_frame_is_not_localized() {
    let config = shipped();
    let bg = background(SIZE.0, SIZE.1);
    let mut tracker = dcf(&config);
    let frame = render(&bg, SIZE, &[]);
    let at = object(100.0, 100.0);
    assert_eq!(
        tracker
            .frame(&frame)
            .localize(&[(9, at)])
            .expect("localizes"),
        vec![None]
    );
    tracker.frame(&frame).learn(&[(9, at)]).expect("learns");
    let off = object(900.0, 900.0);
    assert_eq!(
        tracker
            .frame(&frame)
            .localize(&[(9, off)])
            .expect("localizes"),
        vec![None]
    );
    // An empty box has no region either.
    assert_eq!(
        tracker
            .frame(&frame)
            .localize(&[(9, BBox::new(5.0, 5.0, 0.0, 0.0))])
            .expect("localizes"),
        vec![None]
    );
}

#[test]
fn forgetting_frees_the_slot_and_a_full_backend_refuses_a_new_target() {
    let mut config = shipped();
    config.targets.max_targets_per_stream = 2;
    let bg = background(SIZE.0, SIZE.1);
    let frame = render(&bg, SIZE, &[]);
    let mut backend = CpuBackend::new(DcfParams::from_config(&config).expect("params"));
    let region = |left| search_region(&object(left, 80.0), 1.0);
    let learn = |backend: &mut CpuBackend, id, left| {
        backend.learn(
            &frame,
            &[Update {
                id,
                region: region(left),
            }],
        )
    };
    learn(&mut backend, 1, 20.0).expect("first");
    learn(&mut backend, 2, 120.0).expect("second");
    assert_eq!(backend.held(), 2);
    assert_eq!(
        learn(&mut backend, 3, 200.0),
        Err(DcfError::Capacity { capacity: 2 })
    );
    backend.forget(&[1]);
    assert_eq!(backend.held(), 1);
    learn(&mut backend, 3, 200.0).expect("the freed slot is reused");
    // Learning an existing target again takes no new slot.
    learn(&mut backend, 3, 202.0).expect("update");
    assert_eq!(backend.held(), 2);
}

#[test]
fn a_frame_buffer_of_the_wrong_size_is_refused() {
    assert_eq!(
        RgbFrame::new(4, 4, vec![0; 10]),
        Err(DcfError::FrameSize {
            width: 4,
            height: 4,
            expected: 48,
            got: 10
        })
    );
    assert!(RgbFrame::new(0, 4, vec![]).is_err());
}

#[test]
fn params_need_the_correlation_filter_and_follow_the_keys() {
    assert_eq!(
        DcfParams::from_config(&TrackerConfig::default()),
        Err(DcfError::NotConfigured)
    );
    let p = DcfParams::from_config(&shipped()).expect("params");
    // featureImgSizeLevel 2 with the colour feature only: 16 x 16 and ten channels.
    assert_eq!((p.n, p.channels()), (16, 10));
    assert_eq!(p.window.len(), 256);
    assert_eq!(p.desired.len(), 512);
    assert_eq!(p.max_targets, 150);
    let both = TrackerConfig::parse(
        "VisualTracker:\n  visualTrackerType: 2\n  useColorNames: 1\n  useHog: 1\n  featureImgSizeLevel: 5\n",
    )
    .expect("config");
    let p = DcfParams::from_config(&both).expect("params");
    assert_eq!((p.n, p.channels()), (32, 28));
}
