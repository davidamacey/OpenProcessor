//! `lanes_that_fit` against `engine/crates/frame_engine/tests/golden/lane_budget.json`: the cases
//! `scripts/codegen/frame_engine_lane_budget.py` answered, and the constants it was run with.

use frame_engine::lane_budget::{
    HEADROOM_PERCENT, LaneFit, MEASURED_KNEE_LANES, NVJPEG_BYTES_PER_MEGAPIXEL_PER_LANE,
    SIZED_FOR_MEGAPIXELS, default_lanes, default_lanes_unfitted, lanes_that_fit, sized_megapixels,
};
use serde_json::Value;

const CASES: &str = include_str!("golden/lane_budget.json");

#[test]
fn every_case_of_the_python_function_is_answered_the_same() {
    let doc: Value = serde_json::from_str(CASES).expect("JSON");
    assert_eq!(
        doc["bytes_per_megapixel"],
        NVJPEG_BYTES_PER_MEGAPIXEL_PER_LANE
    );
    assert_eq!(doc["headroom_percent"], HEADROOM_PERCENT);
    assert_eq!(
        doc["sized_for_megapixels"].as_f64(),
        Some(SIZED_FOR_MEGAPIXELS)
    );
    let cases = doc["cases"].as_array().expect("cases");
    assert!(cases.len() > 90);
    for c in cases {
        let got = lanes_that_fit(
            c["free_bytes"].as_u64().expect("free"),
            c["pool_bytes"].as_u64().expect("pool"),
            c["megapixels"].as_f64().expect("mp"),
        );
        assert_eq!(got.lanes, c["lanes"], "{c}");
        assert_eq!(got.fits, c["fits"], "{c}");
    }
}

#[test]
fn the_photo_size_lanes_are_sized_for_is_the_pythons() {
    let doc: Value = serde_json::from_str(CASES).expect("JSON");
    for c in doc["sized"].as_array().expect("sized") {
        let got = sized_megapixels(c["max_megapixels"].as_f64().expect("max"));
        assert_eq!(Some(got), c["sized"].as_f64(), "{c}");
    }
}

#[test]
fn never_more_than_fit_and_never_fewer_than_one() {
    let mib = 1u64 << 20;
    let none = lanes_that_fit(100 * mib, 4096 * mib, 26.0);
    assert_eq!(
        none,
        LaneFit {
            lanes: 1,
            fits: false
        }
    );
    let some = lanes_that_fit(10_000 * mib, 4096 * mib, 26.0);
    let per_lane = 26 * NVJPEG_BYTES_PER_MEGAPIXEL_PER_LANE;
    assert!(u64::from(some.lanes) * per_lane <= (10_000 - 4096) * mib);
    assert!(u64::from(some.lanes + 1) * per_lane > (10_000 - 4096) * mib * 90 / 100);
    assert_eq!(lanes_that_fit(u64::MAX, 0, 1.0).lanes, 256);
}

#[test]
fn the_default_is_the_cores_or_what_fits() {
    let tight = LaneFit {
        lanes: 6,
        fits: true,
    };
    assert_eq!(default_lanes(24, tight), 6);
    assert_eq!(default_lanes(4, tight), 4);
    assert_eq!(sized_megapixels(100.0), 26.0);
    assert_eq!(sized_megapixels(12.0), 12.0);
}

/// Cards by total memory in GiB: what the engine sees free once the context and the region are
/// taken is the total less 1.5 GiB, and the pool cap is 2 GiB.
const CARD_GIB: [u64; 8] = [4, 8, 12, 16, 24, 48, 80, 141];

#[test]
fn the_default_never_passes_the_measured_knee_on_any_card_or_core_count() {
    let gib = 1u64 << 30;
    for total in CARD_GIB {
        let free = total * gib - gib * 3 / 2;
        let fit = lanes_that_fit(free, 2 * gib, SIZED_FOR_MEGAPIXELS);
        for cores in [1, 2, 4, 8, 16, 24, 25, 32, 48, 64, 128, 256] {
            let got = default_lanes(cores, fit);
            assert!(
                got <= MEASURED_KNEE_LANES,
                "{total} GiB, {cores} cores: {got} lanes"
            );
            assert!(
                got <= cores && got <= fit.lanes.max(1),
                "{total} GiB, {cores} cores"
            );
            assert!(got >= 1);
        }
    }
    let roomy = lanes_that_fit(80 * gib, 2 * gib, SIZED_FOR_MEGAPIXELS);
    assert!(
        roomy.lanes > MEASURED_KNEE_LANES,
        "the memory alone would allow more"
    );
    assert_eq!(default_lanes(128, roomy), MEASURED_KNEE_LANES);
    assert_eq!(MEASURED_KNEE_LANES, 24, "the A6000 sweep's peak");
}

#[test]
fn the_lanes_keep_buffers_for_exactly_the_photo_size_the_budget_assumes() {
    let sized_pixels = SIZED_FOR_MEGAPIXELS * 1e6;
    assert_eq!(gpu_frame::nvjpeg::RETAIN_PIXELS as f64, sized_pixels);
    assert!(!gpu_frame::nvjpeg::exceeds_retention(5_000, 5_200));
    assert!(gpu_frame::nvjpeg::exceeds_retention(5_001, 5_200));
}

#[test]
fn without_a_card_reading_the_cores_are_still_capped_at_the_knee() {
    assert_eq!(default_lanes_unfitted(128), MEASURED_KNEE_LANES);
    assert_eq!(default_lanes_unfitted(25), MEASURED_KNEE_LANES);
    assert_eq!(default_lanes_unfitted(24), 24);
    assert_eq!(default_lanes_unfitted(6), 6);
}
