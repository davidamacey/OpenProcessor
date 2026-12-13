//! The tracker configuration against the real `tracker_nvdcf_perf.yml` and the error cases.

use gpu_track::config::{
    ColorFormat, ConfigError, InputOrder, MatcherType, ReidType, TrackerConfig, VisualTrackerType,
};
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

fn reid(body: &str) -> Result<TrackerConfig, ConfigError> {
    TrackerConfig::parse(&format!("ReID:\n{body}"))
}

/// The key a refusal names, with its group, whichever variant carries it.
fn refused(result: Result<TrackerConfig, ConfigError>) -> (String, String) {
    match result {
        Err(
            ConfigError::Unsupported { section, key, .. }
            | ConfigError::BadValue { section, key, .. }
            | ConfigError::UnknownKey { section, key, .. },
        ) => (section, key),
        other => panic!("expected a refusal naming a key, got {other:?}"),
    }
}

#[test]
fn the_reid_group_parses_with_the_documented_keys() {
    let c = TrackerConfig::parse(
        "TrajectoryManagement:\n  enableReAssoc: 1\nReID:\n  reidType: 3\n  reidFeatureSize: 512\n  reidHistorySize: 30\n  addFeatureNormalization: 1\n  keepAspc: 0\n  outputReidTensor: 1\n  inferDims: [256, 192, 3]\n  inputOrder: 0\n  colorFormat: 1\n  offsets: [123.675, 116.28, 103.53]\n  netScaleFactor: 0.01735\n  useVPICropScaler: 0\n",
    )
    .unwrap();
    let r = &c.reid;
    assert_eq!(r.reid_type, ReidType::Both);
    assert!(r.reid_type.is_on() && r.reid_type.scores_association());
    assert_eq!((r.feature_size, r.history_size), (512, 30));
    assert!(r.add_feature_normalization && !r.keep_aspect && r.output_tensor);
    assert_eq!(r.infer_dims, [256, 192, 3]);
    assert_eq!(r.input_order, InputOrder::Nchw);
    assert_eq!(r.color_format, ColorFormat::Bgr);
    close32(r.offsets[0], 123.675);
    close32(r.net_scale_factor, 0.01735);
}

#[test]
fn without_a_reid_group_there_is_no_appearance_feature() {
    let r = TrackerConfig::parse("").unwrap().reid;
    assert_eq!(r.reid_type, ReidType::Dummy);
    assert!(!r.reid_type.is_on());
    // The key table's defaults.
    assert_eq!((r.feature_size, r.history_size), (128, 100));
    assert!(r.keep_aspect && !r.output_tensor && !r.add_feature_normalization);
    assert_eq!(r.infer_dims, [128, 64, 3]);
    assert_eq!(r.input_order, InputOrder::Nhwc);
    assert_eq!(r.color_format, ColorFormat::Rgb);
}

#[test]
fn reid_type_two_and_three_need_the_reassociation_switch() {
    for reid_type in [2, 3] {
        let alone = format!("ReID:\n  reidType: {reid_type}\n");
        match TrackerConfig::parse(&alone) {
            Err(ConfigError::Unsupported { key, reason, .. }) => {
                assert_eq!(key, "reidType");
                assert!(reason.contains("enableReAssoc"), "{reason}");
            }
            other => panic!("reidType {reid_type} alone: {other:?}"),
        }
        let on =
            format!("ReID:\n  reidType: {reid_type}\nTrajectoryManagement:\n  enableReAssoc: 1\n");
        TrackerConfig::parse(&on).expect("re-association on takes the ReID types that use it");
    }
    assert_eq!(refused(reid("  reidType: 4\n")).1, "reidType");
}

#[test]
fn the_keys_of_a_served_model_are_refused_in_the_tracker_file() {
    for body in [
        "  onnxFile: encoder.onnx\n",
        "  modelEngineFile: encoder.engine\n",
        "  tltEncodedModel: encoder.etlt\n",
        "  tltModelKey: key\n",
        "  batchSize: 100\n",
        "  workspaceSize: 1000\n",
        "  networkMode: 0\n",
        "  networkMode: 2\n",
        "  useVPICropScaler: 1\n",
    ] {
        match reid(body) {
            Err(ConfigError::Unsupported { reason, .. }) => {
                assert!(reason.contains("served model"), "{body}: {reason}");
            }
            other => panic!("{body}: {other:?}"),
        }
    }
    // Switched off, the crop scaler key is the documented default.
    assert!(reid("  useVPICropScaler: 0\n").is_ok());
}

#[test]
fn reid_values_outside_their_range_are_refused_naming_the_key() {
    for (body, key) in [
        ("  reidFeatureSize: 0\n", "reidFeatureSize"),
        ("  reidHistorySize: 0\n", "reidHistorySize"),
        ("  inferDims: [128, 64]\n", "inferDims"),
        ("  inferDims: [128, 0, 3]\n", "inferDims"),
        ("  inferDims: 128\n", "inferDims"),
        ("  inputOrder: 2\n", "inputOrder"),
        ("  colorFormat: 2\n", "colorFormat"),
        ("  offsets: [0.0, nan, 0.0]\n", "offsets"),
        ("  netScaleFactor: 0\n", "netScaleFactor"),
        ("  keepAspc: 2\n", "keepAspc"),
        ("  reidFiles: 2\n", "reidFiles"),
    ] {
        assert_eq!(
            refused(reid(body)),
            ("ReID".to_owned(), key.to_owned()),
            "{body}"
        );
    }
}

#[test]
fn the_feature_output_needs_an_appearance_feature() {
    assert_eq!(
        refused(reid("  outputReidTensor: 1\n")),
        ("ReID".to_owned(), "outputReidTensor".to_owned())
    );
    assert!(reid("  reidType: 1\n  outputReidTensor: 1\n").is_ok());
}

fn associator(reid_type: u32, body: &str) -> Result<TrackerConfig, ConfigError> {
    TrackerConfig::parse(&format!(
        "ReID:\n  reidType: {reid_type}\nDataAssociator:\n{body}"
    ))
}

#[test]
fn the_association_reid_keys_take_both_documented_spellings() {
    for weight_key in [
        "matchingScoreWeight4ReIDSimilarity",
        "matchingScoreWeight4ReidSimilarity",
    ] {
        let c = associator(
            1,
            &format!("  {weight_key}: 0.4\n  minMatchingScore4ReidSimilarity: 0.25\n"),
        )
        .unwrap();
        close32(c.association.weight_reid_similarity, 0.4);
        close32(c.association.min_reid_similarity, 0.25);
        close32(c.score_rule().weight_reid, 0.4);
        close32(c.score_rule().min_reid, 0.25);
    }
    // Both spellings are one key: giving both is a repeated key.
    assert!(matches!(
        associator(
            1,
            "  matchingScoreWeight4ReIDSimilarity: 0.4\n  matchingScoreWeight4ReidSimilarity: 0.4\n"
        ),
        Err(ConfigError::DuplicateKey { .. })
    ));
    // A spelling NVIDIA does not use is an unknown key.
    assert_eq!(
        refused(associator(1, "  matchingScoreWeight4ReIdSimilarity: 0.4\n")).1,
        "matchingScoreWeight4ReIdSimilarity"
    );
    let defaults = TrackerConfig::parse("").unwrap().association;
    close32(defaults.weight_reid_similarity, 0.0);
    close32(defaults.min_reid_similarity, 0.0);
}

#[test]
fn a_reid_term_without_an_appearance_feature_is_refused() {
    for body in [
        "  matchingScoreWeight4ReidSimilarity: 0.4\n",
        "  minMatchingScore4ReidSimilarity: 0.4\n",
    ] {
        assert!(
            matches!(associator(0, body), Err(ConfigError::Unsupported { .. })),
            "{body}"
        );
    }
    assert!(associator(0, "  matchingScoreWeight4ReidSimilarity: 0\n").is_ok());
}

#[test]
fn trajectory_management_reads_the_reassociation_keys() {
    let c = TrackerConfig::parse(
        "TrajectoryManagement:\n  useUniqueID: 1\n  reidExtractionInterval: -1\n",
    )
    .unwrap();
    assert!(c.trajectory.use_unique_id);
    assert_eq!(c.trajectory.reid_extraction_interval, -1);
    assert_eq!(
        TrackerConfig::parse("")
            .unwrap()
            .trajectory
            .reid_extraction_interval,
        0
    );
    for key in [
        "enableReAssoc: 1",
        "enableReAssoc: 0",
        "minMatchingScore4Overall: 0.4",
        "minTrackletMatchingScore: 0.4",
        "minMatchingScore4ReidSimilarity: 0.8",
        "matchingScoreWeight4TrackletSimilarity: 1.0",
        "minTrajectoryLength4Projection: 20",
        "prepLength4TrajectoryProjection: 10",
        "trajectoryProjectionLength: 90",
        "maxAngle4TrackletMatching: 40",
        "minSpeedSimilarity4TrackletMatching: 0.3",
        "minBboxSizeSimilarity4TrackletMatching: 0.6",
        "maxTrackletMatchingTimeSearchRange: 20",
        "trajectoryProjectionProcessNoiseScale: 1.0",
        "trajectoryProjectionMeasurementNoiseScale: 1.0",
        "trackletSpacialSearchRegionScale: 0.0",
    ] {
        TrackerConfig::parse(&format!("TrajectoryManagement:\n  {key}\n"))
            .unwrap_or_else(|e| panic!("{key}: {e}"));
    }
    assert_eq!(
        refused(TrackerConfig::parse(
            "TrajectoryManagement:\n  reidExtractionInterval: -2\n"
        ))
        .1,
        "reidExtractionInterval"
    );
    assert_eq!(
        refused(TrackerConfig::parse(
            "TrajectoryManagement:\n  noSuchKey: 1\n"
        ))
        .1,
        "noSuchKey"
    );
}

const NVIDIA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/nvidia");

#[test]
fn nvidias_nvsort_sample_loads() {
    let c = TrackerConfig::from_file(&std::path::Path::new(NVIDIA).join("nvsort.yml")).unwrap();
    assert_eq!(c.targets.max_shadow_tracking_age, 42);
    assert_eq!(c.noise_params().kind, EstimatorKind::RegularAspect);
    assert_eq!(c.reid.reid_type, ReidType::Dummy);
}

#[test]
fn nvidias_nvdeepsort_reid_block_loads_once_the_served_model_keys_are_gone() {
    let path = std::path::Path::new(NVIDIA).join("nvdeepsort_reid.yml");
    // As NVIDIA ships it the block names the tracker's own engine (batch size, workspace, precision).
    match TrackerConfig::from_file(&path) {
        Err(ConfigError::Unsupported { key, reason, .. }) => {
            assert_eq!(key, "batchSize");
            assert!(reason.contains("served model"), "{reason}");
        }
        other => panic!("{other:?}"),
    }
    let text = std::fs::read_to_string(&path).unwrap();
    let served: Vec<&str> = text
        .lines()
        .filter(|l| {
            !["batchSize", "workspaceSize", "networkMode"]
                .iter()
                .any(|k| l.trim_start().starts_with(k))
        })
        .collect();
    let c = TrackerConfig::parse(&served.join("\n")).unwrap();
    assert_eq!(c.reid.reid_type, ReidType::NvDeepSort);
    assert_eq!((c.reid.feature_size, c.reid.history_size), (128, 100));
    assert_eq!(c.reid.infer_dims, [128, 64, 3]);
    assert_eq!(c.reid.input_order, InputOrder::Nhwc);
}

#[test]
fn nvidias_nvdcf_accuracy_reassociation_block_loads() {
    let path = std::path::Path::new(NVIDIA).join("nvdcf_accuracy_reid.yml");
    let c = TrackerConfig::from_file(&path).unwrap();
    assert_eq!(c.reid.reid_type, ReidType::Reassociation);
    assert!(c.reid.reid_type.reassociates() && !c.reid.reid_type.scores_association());
    assert_eq!(c.reid.history_size, 148);
    let t = &c.trajectory;
    assert!(t.enable_reassoc && !t.use_unique_id);
    assert_eq!(t.reid_extraction_interval, 2);
    close32(t.min_overall, 0.0);
    close32(t.min_tracklet_score, 0.5644);
    close32(t.weight_tracklet, 1.0);
    // Not in the sample: the key table's defaults.
    close32(t.min_reid_similarity, 0.8);
    close32(t.weight_reid, 0.0);
    assert_eq!(
        (
            t.min_trajectory_length,
            t.prep_length,
            t.projection_length,
            t.max_angle,
            t.max_time_search_range
        ),
        (36, 50, 94, 106, 20)
    );
    close32(t.min_speed_similarity, 0.0967);
    close32(t.min_bbox_size_similarity, 0.5577);
    close64(t.process_noise_scale, 0.01);
    close64(t.measurement_noise_scale, 100.0);
    close32(t.spatial_search_region_scale, 0.2598);
}

#[test]
fn the_reassociation_keys_have_the_documented_defaults_and_ranges() {
    let t = TrackerConfig::parse("").unwrap().trajectory;
    assert!(!t.enable_reassoc);
    close32(t.min_overall, 0.4);
    close32(t.min_tracklet_score, 0.4);
    close32(t.min_reid_similarity, 0.8);
    close32(t.weight_tracklet, 1.0);
    close32(t.weight_reid, 0.0);
    assert_eq!(
        (
            t.min_trajectory_length,
            t.prep_length,
            t.projection_length,
            t.max_angle,
            t.max_time_search_range
        ),
        (20, 10, 90, 40, 20)
    );
    close32(t.min_speed_similarity, 0.3);
    close32(t.min_bbox_size_similarity, 0.6);
    close64(t.process_noise_scale, 1.0);
    close64(t.measurement_noise_scale, 1.0);
    close32(t.spatial_search_region_scale, 0.0);
    for key in [
        "maxAngle4TrackletMatching: 181",
        "minTrackletMatchingScore: 1.5",
        "trajectoryProjectionLength: -1",
        "trajectoryProjectionProcessNoiseScale: 0",
        "trackletSpacialSearchRegionScale: -0.1",
        "enableReAssoc: 2",
    ] {
        let name = key.split(':').next().unwrap();
        assert_eq!(
            refused(TrackerConfig::parse(&format!(
                "TrajectoryManagement:\n  {key}\n"
            )))
            .1,
            name,
            "{key}"
        );
    }
}

#[test]
fn reassociation_keys_that_could_never_act_are_refused() {
    // A ReID weight with no ReID in re-association.
    let weight =
        "TrajectoryManagement:\n  enableReAssoc: 1\n  matchingScoreWeight4ReidSimilarity: 0.5\n";
    assert_eq!(
        refused(TrackerConfig::parse(weight)).1,
        "matchingScoreWeight4ReidSimilarity"
    );
    assert!(TrackerConfig::parse(&format!("ReID:\n  reidType: 2\n{weight}")).is_ok());
    // No weight on either term: no pair can score.
    assert_eq!(
        refused(TrackerConfig::parse(
            "TrajectoryManagement:\n  enableReAssoc: 1\n  matchingScoreWeight4TrackletSimilarity: 0\n"
        ))
        .1,
        "matchingScoreWeight4TrackletSimilarity"
    );
}

#[test]
fn threshold_mahalanobis_is_off_by_default_and_set_above_zero() {
    assert_eq!(
        TrackerConfig::parse("")
            .unwrap()
            .association
            .threshold_mahalanobis,
        None
    );
    let parse = |value: &str| {
        TrackerConfig::parse(&format!(
            "DataAssociator:\n  thresholdMahalanobis: {value}\n"
        ))
        .map(|c| c.association.threshold_mahalanobis)
    };
    assert_eq!(parse("9.4877").unwrap(), Some(9.4877));
    assert_eq!(parse("-1").unwrap(), None);
    for bad in ["0", "-2", "nan"] {
        assert_eq!(
            refused(parse(bad).map(|_| TrackerConfig::default())).1,
            "thresholdMahalanobis"
        );
    }
}
