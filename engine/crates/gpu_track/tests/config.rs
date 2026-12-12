//! The tracker configuration against the real `tracker_nvdcf_perf.yml` and the error cases.

use gpu_track::config::{ConfigError, MatcherType, TrackerConfig, VisualTrackerType};
use gpu_track::kalman::EstimatorKind;
use gpu_track::lifecycle::LifecycleError;

const REAL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../video_engine/configs/tracker_nvdcf_perf.yml"
);

fn close32(a: f32, b: f32) {
    assert!((a - b).abs() < 1e-6, "{a} != {b}");
}

fn close64(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} != {b}");
}

#[test]
fn the_real_nvdcf_perf_file_is_read_key_by_key() {
    let c = TrackerConfig::from_file(std::path::Path::new(REAL)).unwrap();
    close32(c.base.min_detector_confidence, 0.0430);
    assert!(c.base.check_class_match);

    let t = &c.targets;
    assert!(t.enable_bbox_unclipping);
    assert_eq!(t.max_targets_per_stream, 150);
    close32(t.min_iou_diff_for_new_target, 0.7418);
    close32(t.min_tracker_confidence, 0.4009);
    assert_eq!(t.probation_age, 2);
    assert_eq!(t.max_shadow_tracking_age, 51);
    assert_eq!(t.early_termination_age, 1);

    let a = &c.association;
    assert_eq!(a.matcher, MatcherType::Cascaded);
    close32(a.min_overall, 0.4290);
    close32(a.min_size_similarity, 0.3627);
    close32(a.min_iou, 0.2575);
    close32(a.min_visual_similarity, 0.5356);
    close32(a.weight_visual_similarity, 0.3370);
    close32(a.weight_size_similarity, 0.4354);
    close32(a.weight_iou, 0.3656);
    close32(a.tentative_detector_confidence, 0.2008);
    close32(a.min_tentative_iou, 0.5296);

    let e = &c.estimator;
    close64(e.process_noise_loc, 1.5110);
    close64(e.process_noise_size, 1.3159);
    close64(e.process_noise_vel, 0.0300);
    close64(e.measurement_noise_detector, 3.0283);
    close64(e.measurement_noise_tracker, 8.1505);

    // The VisualTracker group and the search region key (defaults: padding scale 1).
    assert_eq!(t.search_region_padding_scale, 1);
    let v = &c.visual;
    assert_eq!(v.tracker, VisualTrackerType::Dcf);
    assert!(v.use_color_names);
    assert!(!v.use_hog);
    assert_eq!(v.feature_img_size_level, 2);
    close32(v.feature_focus_offset_y, -0.2);
    close32(v.filter_lr, 0.075);
    close32(v.filter_channel_weights_lr, 0.1);
    close32(v.gaussian_sigma, 0.75);
}

#[test]
fn the_derived_views_carry_the_keys_over() {
    let c = TrackerConfig::from_file(std::path::Path::new(REAL)).unwrap();
    let l = c.lifecycle_params();
    assert_eq!(
        (
            l.probation_age,
            l.early_termination_age,
            l.max_shadow_tracking_age
        ),
        (2, 1, 51)
    );
    close32(l.min_tracker_confidence, 0.4009);
    let n = c.noise_params();
    close64(n.process_loc, 1.5110);
    close64(n.process_size, 1.3159);
    close64(n.process_vel, 0.0300);
    let r = c.score_rule();
    close32(r.weight_iou, 0.3656);
    close32(r.weight_size, 0.4354);
    close32(r.min_iou, 0.2575);
    close32(r.min_size, 0.3627);
    close32(r.min_overall, 0.4290);
}

#[test]
fn an_empty_file_gives_the_documented_defaults() {
    let c = TrackerConfig::parse("").unwrap();
    assert_eq!(c, TrackerConfig::default());
    assert_eq!(c.targets.max_targets_per_stream, 30);
    assert_eq!(c.targets.probation_age, 5);
    assert_eq!(c.targets.max_shadow_tracking_age, 38);
    assert_eq!(c.targets.early_termination_age, 2);
    close32(c.targets.min_iou_diff_for_new_target, 0.5);
    close32(c.targets.min_tracker_confidence, 0.6);
    assert_eq!(c.association.matcher, MatcherType::Greedy);
    close32(c.association.weight_iou, 1.0);
    close32(c.association.tentative_detector_confidence, 0.5);
    close64(c.estimator.process_noise_loc, 2.0);
    close64(c.estimator.measurement_noise_tracker, 16.0);
    // No VisualTracker group: no visual tracker, the documented key defaults.
    assert_eq!(c.visual.tracker, VisualTrackerType::None);
    assert_eq!(c.targets.search_region_padding_scale, 1);
    assert!(c.visual.use_color_names);
    assert!(!c.visual.use_hog);
    assert_eq!(c.visual.feature_img_size_level, 2);
    close32(c.visual.filter_lr, 0.075);
}

#[test]
fn a_file_with_one_key_keeps_the_defaults_of_the_rest() {
    let c =
        TrackerConfig::parse("%YAML:1.0\nTargetManagement:\n  maxShadowTrackingAge: 51\n").unwrap();
    assert_eq!(c.targets.max_shadow_tracking_age, 51);
    assert_eq!(c.targets.probation_age, 5);
}

#[test]
fn the_expiry_check_ports_the_config_check_of_the_video_engine() {
    let ok = TrackerConfig::parse(
        "%YAML:1.0\n# note\nBaseConfig:\n  minDetectorConfidence: 0.1894\nTargetManagement:\n  maxShadowTrackingAge: 51\n",
    )
    .unwrap();
    assert_eq!(ok.targets.max_shadow_tracking_age, 51);
    assert!(ok.check_expiry(150).is_ok());
    let long = TrackerConfig::parse("%YAML:1.0\nTargetManagement:\n  maxShadowTrackingAge: 150\n")
        .unwrap();
    assert_eq!(long.targets.max_shadow_tracking_age, 150);
    assert_eq!(
        long.check_expiry(150).unwrap_err(),
        LifecycleError::ExpiryNotAboveShadowAge {
            expiry: 150,
            max_shadow: 150
        }
    );
}

fn err(text: &str) -> ConfigError {
    match TrackerConfig::parse(text) {
        Err(e) => e,
        Ok(c) => panic!("{text:?} was accepted as {c:?}"),
    }
}

#[test]
fn an_unknown_key_names_its_group_and_line() {
    match err("BaseConfig:\n  minDetectorConfidnce: 0.1\n") {
        ConfigError::UnknownKey { line, section, key } => {
            assert_eq!(
                (line, section.as_str(), key.as_str()),
                (2, "BaseConfig", "minDetectorConfidnce")
            );
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_repeated_key_is_refused() {
    assert!(matches!(
        err("TargetManagement:\n  probationAge: 2\n  probationAge: 3\n"),
        ConfigError::DuplicateKey { line: 3, .. }
    ));
}

#[test]
fn a_value_of_the_wrong_type_or_range_is_refused() {
    assert!(matches!(
        err("TargetManagement:\n  probationAge: two\n"),
        ConfigError::BadValue { line: 2, .. }
    ));
    assert!(matches!(
        err("TargetManagement:\n  probationAge: -1\n"),
        ConfigError::BadValue { .. }
    ));
    assert!(matches!(
        err("BaseConfig:\n  minDetectorConfidence: 1.5\n"),
        ConfigError::BadValue { .. }
    ));
    assert!(matches!(
        err("BaseConfig:\n  checkClassMatch: 2\n"),
        ConfigError::BadValue { .. }
    ));
    assert!(matches!(
        err("StateEstimator:\n  processNoiseVar4Loc: 0\n"),
        ConfigError::BadValue { .. }
    ));
    assert!(matches!(
        err("TargetManagement:\n  maxTargetsPerStream: 0\n"),
        ConfigError::BadValue { .. }
    ));
}

#[test]
fn options_the_tracker_does_not_implement_are_refused_not_ignored() {
    // 0 is DUMMY and 3 is SIMPLE_LOC (no shipped sample uses it): neither is implemented.
    for kind in ["0", "3"] {
        assert!(matches!(
            err(&format!("StateEstimator:\n  stateEstimatorType: {kind}\n")),
            ConfigError::Unsupported { .. }
        ));
    }
    assert!(matches!(
        err("DataAssociator:\n  dataAssociatorType: 1\n"),
        ConfigError::Unsupported { .. }
    ));
    // The documented "unset" value of the noise weights is fine.
    assert!(TrackerConfig::parse("StateEstimator:\n  noiseWeightVar4Loc: -0.1\n").is_ok());
}

fn estimator(body: &str) -> Result<TrackerConfig, ConfigError> {
    TrackerConfig::parse(&format!("StateEstimator:\n{body}"))
}

#[test]
fn the_regular_estimator_and_the_aspect_ratio_state_parse() {
    let c = TrackerConfig::parse("").unwrap();
    assert_eq!(c.noise_params().kind, EstimatorKind::Simple);
    assert_eq!(c.noise_params().height, None);
    let c = estimator("  stateEstimatorType: 2\n").unwrap();
    assert_eq!(c.noise_params().kind, EstimatorKind::Regular);
    let c = estimator(
        "  useAspectRatio: 1\n  stateEstimatorType: 2\n  noiseWeightVar4Loc: 0.05\n  noiseWeightVar4Vel: 0.00625\n",
    )
    .unwrap();
    let n = c.noise_params();
    assert_eq!(n.kind, EstimatorKind::RegularAspect);
    let h = n.height.unwrap();
    close64(h.loc, 0.05);
    close64(h.vel, 0.00625);
}

#[test]
fn height_proportional_noise_parses_with_either_estimator_and_needs_both_weights() {
    let c = estimator("  noiseWeightVar4Loc: 0.1\n  noiseWeightVar4Vel: 0.01\n").unwrap();
    assert_eq!(c.noise_params().kind, EstimatorKind::Simple);
    assert!(c.noise_params().height.is_some());
    // One weight alone, or one set and one unset, is refused.
    for body in [
        "  noiseWeightVar4Loc: 0.1\n",
        "  noiseWeightVar4Vel: 0.01\n",
        "  noiseWeightVar4Loc: 0.1\n  noiseWeightVar4Vel: -0.1\n",
    ] {
        assert!(
            matches!(estimator(body), Err(ConfigError::Unsupported { .. })),
            "{body}"
        );
    }
    // Zero would mean no noise at all.
    assert!(matches!(
        estimator("  noiseWeightVar4Loc: 0\n"),
        Err(ConfigError::BadValue { .. })
    ));
}

#[test]
fn the_aspect_ratio_needs_the_regular_estimator_and_the_height_weights() {
    // The simple estimator has no aspect-ratio state.
    assert!(matches!(
        estimator(
            "  useAspectRatio: 1\n  noiseWeightVar4Loc: 0.05\n  noiseWeightVar4Vel: 0.00625\n"
        ),
        Err(ConfigError::Unsupported { .. })
    ));
    // The ratio is a pure number: pixel variances do not fit it.
    assert!(matches!(
        estimator("  stateEstimatorType: 2\n  useAspectRatio: 1\n"),
        Err(ConfigError::Unsupported { .. })
    ));
    // Off is fine.
    assert!(estimator("  useAspectRatio: 0\n").is_ok());
}

#[test]
fn text_outside_the_supported_subset_is_refused() {
    assert!(matches!(
        err("  probationAge: 2\n"),
        ConfigError::Syntax { line: 1, .. }
    ));
    assert!(matches!(
        err("TargetManagement:\n\tprobationAge: 2\n"),
        ConfigError::Syntax { line: 2, .. }
    ));
    assert!(matches!(
        err("TargetManagement:\n  probationAge\n"),
        ConfigError::Syntax { line: 2, .. }
    ));
    assert!(matches!(
        err("TargetManagement:\n  probationAge:\n"),
        ConfigError::Syntax { line: 2, .. }
    ));
    assert!(matches!(
        err("%TAG ! tag:x\n"),
        ConfigError::Syntax { line: 1, .. }
    ));
    assert!(matches!(
        err("TargetManagement\n"),
        ConfigError::Syntax { line: 1, .. }
    ));
}

#[test]
fn the_trajectory_group_is_skipped_whole() {
    let c = TrackerConfig::parse("TrajectoryManagement:\n  useUniqueID: 0\n").unwrap();
    assert_eq!(c, TrackerConfig::default());
}

#[test]
fn an_unknown_visual_tracker_key_is_refused() {
    match err("VisualTracker:\n  anything: 1\n") {
        ConfigError::UnknownKey { line, section, key } => {
            assert_eq!(
                (line, section.as_str(), key.as_str()),
                (2, "VisualTracker", "anything")
            );
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn visual_tracker_values_are_range_checked() {
    for text in [
        "VisualTracker:\n  featureImgSizeLevel: 0\n",
        "VisualTracker:\n  featureImgSizeLevel: 6\n",
        "VisualTracker:\n  featureFocusOffsetFactor_y: 0.6\n",
        "VisualTracker:\n  filterLr: 1.5\n",
        "VisualTracker:\n  filterChannelWeightsLr: -0.1\n",
        "VisualTracker:\n  gaussianSigma: 0\n",
        "VisualTracker:\n  useHog: 2\n",
        "TargetManagement:\n  searchRegionPaddingScale: 0\n",
        "TargetManagement:\n  searchRegionPaddingScale: 4\n",
    ] {
        assert!(matches!(err(text), ConfigError::BadValue { .. }), "{text}");
    }
}

#[test]
fn a_visual_tracker_without_any_feature_is_refused() {
    assert!(matches!(
        err("VisualTracker:\n  visualTrackerType: 2\n  useColorNames: 0\n  useHog: 0\n"),
        ConfigError::BadValue { .. }
    ));
    // Both features at once are the documented 28-channel case.
    let c = TrackerConfig::parse(
        "VisualTracker:\n  visualTrackerType: 2\n  useColorNames: 1\n  useHog: 1\n",
    )
    .unwrap();
    assert!(c.visual.use_color_names && c.visual.use_hog);
}

#[test]
fn visual_options_the_tracker_does_not_implement_are_refused() {
    assert!(matches!(
        err("VisualTracker:\n  visualTrackerType: 1\n"),
        ConfigError::Unsupported { .. }
    ));
    assert!(matches!(
        err("VisualTracker:\n  visualTrackerType: 3\n"),
        ConfigError::BadValue { .. }
    ));
    assert!(matches!(
        err("VisualTracker:\n  vpiBackend4DcfTracker: 2\n"),
        ConfigError::Unsupported { .. }
    ));
    // The CUDA backend and the precision switch are read; the precision is FP32 either way.
    assert!(
        TrackerConfig::parse(
            "VisualTracker:\n  vpiBackend4DcfTracker: 1\n  useHighPrecisionFeature: 1\n"
        )
        .is_ok()
    );
}

#[test]
fn a_missing_file_is_an_io_error() {
    assert!(matches!(
        TrackerConfig::from_file(std::path::Path::new("/nonexistent/tracker.yml")),
        Err(ConfigError::Io { .. })
    ));
}

#[test]
fn the_trackers_own_rules_are_off_in_the_file_and_by_default() {
    // The recovery rules are this tracker's own (gpu_track::sort), not
    // documented keys: the shipped file and an empty one leave them off, as does the default.
    let real = TrackerConfig::from_file(std::path::Path::new(REAL)).unwrap();
    for c in [
        real,
        TrackerConfig::parse("").unwrap(),
        TrackerConfig::default(),
    ] {
        let t = &c.targets;
        assert!(!t.age_skipped_frames);
        assert!(!t.recovery.by_overlap);
        assert!(!t.recovery.where_last_seen);
    }
}

#[test]
fn a_file_cannot_set_the_trackers_own_rules() {
    for key in ["recoverUnmatched: 1", "recoverLastSeen: 1", "recovery: 1"] {
        let e = err(&format!("%YAML:1.0\nTargetManagement:\n  {key}\n"));
        assert!(
            matches!(e, ConfigError::UnknownKey { ref section, .. } if section == "TargetManagement"),
            "{key}: {e}"
        );
    }
}
