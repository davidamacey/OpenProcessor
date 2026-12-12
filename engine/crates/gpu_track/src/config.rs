//! The tracker configuration: the keys `tracker_nvdcf_perf.yml` sets, read from the YAML file.
//!
//! Key names, groups and defaults are those of the Gst-nvtracker documentation, "Configuration
//! File Settings" (`DeepStream` 9.2): `BaseConfig`, `TargetManagement`, `DataAssociator`,
//! `StateEstimator`. The file is the OpenCV-style `YAML` 1.0 subset `DeepStream` reads: a `%YAML:1.0`
//! line (no space, no `---`), then groups of `key: value` scalars with `#` comments. A strict
//! YAML 1.2 parser refuses that header and the files hold nothing else, so the reader here is a
//! line reader; it fails closed on a key or shape it does not know.
//!
//! `VisualTracker` is the `NvDCF`-equivalent's group ([`VisualConfig`]; keys and defaults from the
//! same page, "`NvDCF` Visual Tracker"). The group `TrajectoryManagement` is skipped whole. A key the
//! file leaves out takes the documented default.

use std::collections::BTreeSet;
use std::path::Path;

use crate::assoc::ScoreRule;
use crate::kalman::{EstimatorKind, HeightNoise, NoiseParams};
use crate::lifecycle::{LifecycleError, LifecycleParams, expiry_exceeds_shadow_age};

/// A refused configuration.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// The file could not be read.
    #[error("cannot read {path}: {source}")]
    Io {
        /// The file.
        path: String,
        /// The cause.
        source: std::io::Error,
    },
    /// A line is not part of the supported YAML subset.
    #[error("line {line}: {reason}")]
    Syntax {
        /// 1-based line number.
        line: usize,
        /// What is wrong.
        reason: String,
    },
    /// A key is not one the tracker documentation lists for its group.
    #[error("line {line}: unknown key {key} in {section}")]
    UnknownKey {
        /// 1-based line number.
        line: usize,
        /// The group.
        section: String,
        /// The key.
        key: String,
    },
    /// A key is given twice in one group.
    #[error("line {line}: {key} is set twice in {section}")]
    DuplicateKey {
        /// 1-based line number of the second one.
        line: usize,
        /// The group.
        section: String,
        /// The key.
        key: String,
    },
    /// A value is not of the key's type or outside its range.
    #[error("line {line}: {section}.{key} = {value}: expected {expected}")]
    BadValue {
        /// 1-based line number.
        line: usize,
        /// The group.
        section: String,
        /// The key.
        key: String,
        /// The text given.
        value: String,
        /// What was expected.
        expected: &'static str,
    },
    /// A documented option this tracker does not implement.
    #[error("line {line}: {section}.{key} = {value} is not supported: {reason}")]
    Unsupported {
        /// 1-based line number.
        line: usize,
        /// The group.
        section: String,
        /// The key.
        key: String,
        /// The text given.
        value: String,
        /// Why.
        reason: &'static str,
    },
}

/// `associationMatcherType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatcherType {
    /// One greedy matching of every detection against every target.
    Greedy,
    /// The three-stage cascade (confirmed, tentative, probation targets).
    Cascaded,
}

/// The `BaseConfig` group.
#[derive(Debug, Clone, PartialEq)]
pub struct BaseConfig {
    /// `minDetectorConfidence`: a detection below it is not considered.
    pub min_detector_confidence: f32,
    /// `checkClassMatch`: only same-class objects are associated.
    pub check_class_match: bool,
}

/// The `TargetManagement` group.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetManagement {
    /// `enableBboxUnClipping`. Read and kept; the `NvSORT`-equivalent does not apply it.
    pub enable_bbox_unclipping: bool,
    /// `maxTargetsPerStream`: a new detection is discarded at the cap, shadow targets included.
    pub max_targets_per_stream: u32,
    /// `minIouDiff4NewTarget`: a new detection overlapping a target at least this much is discarded.
    pub min_iou_diff_for_new_target: f32,
    /// `minTrackerConfidence`: below it a visually tracked target goes to shadow mode.
    pub min_tracker_confidence: f32,
    /// `probationAge`.
    pub probation_age: u32,
    /// `maxShadowTrackingAge`.
    pub max_shadow_tracking_age: u32,
    /// `earlyTerminationAge`.
    pub early_termination_age: u32,
    /// `searchRegionPaddingScale`: the visual tracker's search region is the box grown by this
    /// multiple of `sqrt(w * h)` in each direction of size.
    pub search_region_padding_scale: u32,
    /// Whether a frame the detector skipped counts toward a target's age (not a file key).
    pub age_skipped_frames: bool,
    /// The recovery stage after the cascade (not file keys; see `sort`).
    pub recovery: Recovery,
}

/// The tracker's recovery stage (`sort`): what may give a confirmed detection the cascade left over
/// to a validated target before it may start a new one. Not file keys; both rules off by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Recovery {
    /// A target it overlaps at `minMatchingScore4TentativeIou`, on overlap alone.
    pub by_overlap: bool,
    /// A target the detector missed, where the target was last seen: overlap at
    /// `minMatchingScore4Iou` with the size-similarity floor.
    pub where_last_seen: bool,
    /// The most detector frames a target may have gone without a detection and still be
    /// recovered; one missed for longer is left to the cascade's visual floor, as another object
    /// at the same place is then likelier than the target.
    pub max_age: u32,
}

/// [`Recovery::max_age`] by default: 15 detector frames, `ByteTrack`'s lost-track buffer of 30 frames
/// at detector interval 1.
pub const RECOVERY_MAX_AGE: u32 = 15;

impl Default for Recovery {
    fn default() -> Self {
        Self {
            by_overlap: false,
            where_last_seen: false,
            max_age: RECOVERY_MAX_AGE,
        }
    }
}

/// `visualTrackerType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisualTrackerType {
    /// `DUMMY` (0): no visual tracker; a target the detector misses goes to shadow mode at once.
    None,
    /// The correlation-filter tracker (the file's `NvDCF_VPI`, 2), see `dcf`.
    Dcf,
}

/// The `VisualTracker` group (`NvDCF`).
#[derive(Debug, Clone, PartialEq)]
pub struct VisualConfig {
    /// `visualTrackerType`.
    pub tracker: VisualTrackerType,
    /// `useColorNames`: the 10-channel colour feature.
    pub use_color_names: bool,
    /// `useHog`: the 18-channel gradient-orientation feature.
    pub use_hog: bool,
    /// `featureImgSizeLevel`, 1 to 5: the feature image size, smallest to largest.
    pub feature_img_size_level: u32,
    /// `featureFocusOffsetFactor_y`: the window centre's vertical offset, as a fraction of the
    /// feature height, from -0.5 to 0.5.
    pub feature_focus_offset_y: f32,
    /// `filterLr`: the learning rate of the filter's moving average.
    pub filter_lr: f32,
    /// `filterChannelWeightsLr`: the learning rate of the channel weights.
    pub filter_channel_weights_lr: f32,
    /// `gaussianSigma`: the standard deviation of the desired response, in feature pixels.
    pub gaussian_sigma: f32,
}

/// The `DataAssociator` group.
#[derive(Debug, Clone, PartialEq)]
pub struct DataAssociation {
    /// `associationMatcherType`.
    pub matcher: MatcherType,
    /// `minMatchingScore4Overall`.
    pub min_overall: f32,
    /// `minMatchingScore4SizeSimilarity`.
    pub min_size_similarity: f32,
    /// `minMatchingScore4Iou`.
    pub min_iou: f32,
    /// `minMatchingScore4VisualSimilarity`. Applies to a pair a visual tracker scored; the
    /// `NvSORT`-equivalent has no visual term.
    pub min_visual_similarity: f32,
    /// `matchingScoreWeight4VisualSimilarity`. As above.
    pub weight_visual_similarity: f32,
    /// `matchingScoreWeight4SizeSimilarity`.
    pub weight_size_similarity: f32,
    /// `matchingScoreWeight4Iou`.
    pub weight_iou: f32,
    /// `tentativeDetectorConfidence`: a detection below it (and not below the detector floor) is
    /// tentative.
    pub tentative_detector_confidence: f32,
    /// `minMatchingScore4TentativeIou`.
    pub min_tentative_iou: f32,
}

/// The `StateEstimator` group (the bbox Kalman filters, `stateEstimatorType` 1 and 2).
#[derive(Debug, Clone, PartialEq)]
pub struct StateEstimatorConfig {
    /// `stateEstimatorType: 2` (`REGULAR`, eight states); `false` is `SIMPLE` (1, six states).
    pub regular: bool,
    /// `useAspectRatio`: the aspect ratio in place of the width in the state (`REGULAR` only).
    pub use_aspect_ratio: bool,
    /// `noiseWeightVar4Loc`: above zero when set, `None` when the file leaves it negative (unset).
    pub noise_weight_loc: Option<f64>,
    /// `noiseWeightVar4Vel`: as above.
    pub noise_weight_vel: Option<f64>,
    /// `processNoiseVar4Loc`.
    pub process_noise_loc: f64,
    /// `processNoiseVar4Size`.
    pub process_noise_size: f64,
    /// `processNoiseVar4Vel`.
    pub process_noise_vel: f64,
    /// `measurementNoiseVar4Detector`.
    pub measurement_noise_detector: f64,
    /// `measurementNoiseVar4Tracker`: the variance of a visual tracker's localization.
    pub measurement_noise_tracker: f64,
}

impl StateEstimatorConfig {
    /// The filter the group asks for.
    #[must_use]
    pub fn kind(&self) -> EstimatorKind {
        match (self.regular, self.use_aspect_ratio) {
            (false, _) => EstimatorKind::Simple,
            (true, false) => EstimatorKind::Regular,
            (true, true) => EstimatorKind::RegularAspect,
        }
    }

    /// The height-proportional noise, when both weights are set.
    #[must_use]
    pub fn height_noise(&self) -> Option<HeightNoise> {
        Some(HeightNoise {
            loc: self.noise_weight_loc?,
            vel: self.noise_weight_vel?,
        })
    }

    /// Refuses a combination of keys the filters cannot honour (the keys are read one by one, so
    /// the combination is only known at the end of the file).
    fn check(&self) -> Result<(), ConfigError> {
        let refuse = |key: &str, value: &str, reason: &'static str| ConfigError::Unsupported {
            line: 0,
            section: "StateEstimator".to_owned(),
            key: key.to_owned(),
            value: value.to_owned(),
            reason,
        };
        if self.noise_weight_loc.is_some() != self.noise_weight_vel.is_some() {
            return Err(refuse(
                "noiseWeightVar4Loc/noiseWeightVar4Vel",
                "one of the two set",
                "the weights apply together: set both above 0 or neither",
            ));
        }
        if self.use_aspect_ratio && !self.regular {
            return Err(refuse(
                "useAspectRatio",
                "1",
                "the aspect-ratio state needs stateEstimatorType 2 (regular)",
            ));
        }
        if self.use_aspect_ratio && self.height_noise().is_none() {
            return Err(refuse(
                "useAspectRatio",
                "1",
                "the aspect ratio is a pure number, so its noise is not the fixed pixel variances: set noiseWeightVar4Loc and noiseWeightVar4Vel",
            ));
        }
        Ok(())
    }
}

/// A whole tracker configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackerConfig {
    /// `BaseConfig`.
    pub base: BaseConfig,
    /// `TargetManagement`.
    pub targets: TargetManagement,
    /// `DataAssociator`.
    pub association: DataAssociation,
    /// `StateEstimator`.
    pub estimator: StateEstimatorConfig,
    /// `VisualTracker`.
    pub visual: VisualConfig,
}

impl Default for TrackerConfig {
    /// The defaults of the documentation's key tables; `minDetectorConfidence` and the visual
    /// terms, which the tables give none for, are 0.
    fn default() -> Self {
        Self {
            base: BaseConfig {
                min_detector_confidence: 0.0,
                check_class_match: true,
            },
            targets: TargetManagement {
                enable_bbox_unclipping: false,
                max_targets_per_stream: 30,
                min_iou_diff_for_new_target: 0.5,
                min_tracker_confidence: 0.6,
                probation_age: 5,
                max_shadow_tracking_age: 38,
                early_termination_age: 2,
                search_region_padding_scale: 1,
                age_skipped_frames: false,
                recovery: Recovery::default(),
            },
            association: DataAssociation {
                matcher: MatcherType::Greedy,
                min_overall: 0.0,
                min_size_similarity: 0.0,
                min_iou: 0.0,
                min_visual_similarity: 0.0,
                weight_visual_similarity: 0.0,
                weight_size_similarity: 0.0,
                weight_iou: 1.0,
                tentative_detector_confidence: 0.5,
                min_tentative_iou: 0.0,
            },
            estimator: StateEstimatorConfig {
                regular: false,
                use_aspect_ratio: false,
                noise_weight_loc: None,
                noise_weight_vel: None,
                process_noise_loc: 2.0,
                process_noise_size: 1.0,
                process_noise_vel: 0.1,
                measurement_noise_detector: 4.0,
                measurement_noise_tracker: 16.0,
            },
            visual: VisualConfig {
                tracker: VisualTrackerType::None,
                use_color_names: true,
                use_hog: false,
                feature_img_size_level: 2,
                feature_focus_offset_y: 0.0,
                filter_lr: 0.075,
                filter_channel_weights_lr: 0.1,
                gaussian_sigma: 0.75,
            },
        }
    }
}

impl TrackerConfig {
    /// Reads a configuration file.
    ///
    /// # Errors
    /// [`ConfigError::Io`] when the file cannot be read, otherwise as [`TrackerConfig::parse`].
    pub fn from_file(path: &Path) -> Result<Self, ConfigError> {
        let text = std::fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::parse(&text)
    }

    /// Reads a configuration from text.
    ///
    /// # Errors
    /// A [`ConfigError`] naming the line for any key, value or shape outside the supported subset.
    pub fn parse(text: &str) -> Result<Self, ConfigError> {
        let mut config = Self::default();
        let mut seen_sections = BTreeSet::new();
        let mut seen_keys = BTreeSet::new();
        let mut section: Option<String> = None;
        for (index, raw) in text.lines().enumerate() {
            let line = index + 1;
            let content = raw.split('#').next().unwrap_or_default().trim_end();
            if content.trim().is_empty() || content == "---" {
                continue;
            }
            if let Some(directive) = content.strip_prefix('%') {
                if section.is_some() || !directive.starts_with("YAML") {
                    return Err(syntax(
                        line,
                        "only a %YAML directive before the first group is supported",
                    ));
                }
                continue;
            }
            if content.contains('\t') {
                return Err(syntax(line, "tabs are not allowed"));
            }
            if content.starts_with(' ') {
                let Some(name) = section.as_deref() else {
                    return Err(syntax(line, "a key before any group"));
                };
                let entry = entry_of(line, content)?;
                if !seen_keys.insert(entry.key.clone()) {
                    return Err(ConfigError::DuplicateKey {
                        line,
                        section: name.to_owned(),
                        key: entry.key,
                    });
                }
                config.apply(name, &entry)?;
            } else {
                let name = content
                    .strip_suffix(':')
                    .filter(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_alphanumeric()))
                    .ok_or_else(|| syntax(line, "expected a group name ending in a colon"))?;
                if !seen_sections.insert(name.to_owned()) {
                    return Err(syntax(line, "a group is given twice"));
                }
                seen_keys.clear();
                section = Some(name.to_owned());
            }
        }
        let v = &config.visual;
        if v.tracker == VisualTrackerType::Dcf && !v.use_color_names && !v.use_hog {
            return Err(ConfigError::BadValue {
                line: 0,
                section: "VisualTracker".to_owned(),
                key: "useColorNames/useHog".to_owned(),
                value: "0/0".to_owned(),
                expected: "at least one feature on",
            });
        }
        config.estimator.check()?;
        Ok(config)
    }

    /// The lifecycle keys.
    #[must_use]
    pub fn lifecycle_params(&self) -> LifecycleParams {
        LifecycleParams {
            probation_age: self.targets.probation_age,
            early_termination_age: self.targets.early_termination_age,
            max_shadow_tracking_age: self.targets.max_shadow_tracking_age,
            min_tracker_confidence: self.targets.min_tracker_confidence,
            age_skipped_frames: self.targets.age_skipped_frames,
        }
    }

    /// The filter: its kind and its noise.
    #[must_use]
    pub fn noise_params(&self) -> NoiseParams {
        let e = &self.estimator;
        NoiseParams {
            kind: e.kind(),
            process_loc: e.process_noise_loc,
            process_size: e.process_noise_size,
            process_vel: e.process_noise_vel,
            height: e.height_noise(),
        }
    }

    /// The pair score of the full-score stage: `IoU`, size similarity and, for a target a visual
    /// tracker located, the visual similarity.
    #[must_use]
    pub fn score_rule(&self) -> ScoreRule {
        let a = &self.association;
        ScoreRule {
            weight_iou: a.weight_iou,
            weight_size: a.weight_size_similarity,
            min_iou: a.min_iou,
            min_size: a.min_size_similarity,
            min_overall: a.min_overall,
            weight_visual: a.weight_visual_similarity,
            min_visual: a.min_visual_similarity,
        }
    }

    /// Checks the video service's expiry against this tracker's shadow age (a target in shadow
    /// tracking must not be ended by the safety net, which would split one object in two).
    ///
    /// # Errors
    /// [`LifecycleError::ExpiryNotAboveShadowAge`] when `expiry_frames` does not exceed
    /// `maxShadowTrackingAge`.
    pub fn check_expiry(&self, expiry_frames: u32) -> Result<(), LifecycleError> {
        let max_shadow = self.targets.max_shadow_tracking_age;
        if expiry_exceeds_shadow_age(expiry_frames, max_shadow) {
            Ok(())
        } else {
            Err(LifecycleError::ExpiryNotAboveShadowAge {
                expiry: expiry_frames,
                max_shadow,
            })
        }
    }

    fn apply(&mut self, section: &str, e: &Entry) -> Result<(), ConfigError> {
        match section {
            "BaseConfig" => self.apply_base(e),
            "TargetManagement" => self.apply_targets(e),
            "DataAssociator" => self.apply_association(e),
            "StateEstimator" => self.apply_estimator(e),
            "VisualTracker" => self.apply_visual(e),
            "TrajectoryManagement" => Ok(()),
            other => Err(syntax(e.line, &format!("unknown group {other}"))),
        }
    }

    fn apply_base(&mut self, e: &Entry) -> Result<(), ConfigError> {
        let s = "BaseConfig";
        match e.key.as_str() {
            "minDetectorConfidence" => self.base.min_detector_confidence = e.unit(s)?,
            "checkClassMatch" => self.base.check_class_match = e.flag(s)?,
            // Selects the frame numbering of a multi-stream batch; one stream per tracker here.
            "useBatchNumForFrameId" => {}
            _ => return Err(e.unknown(s)),
        }
        Ok(())
    }

    fn apply_targets(&mut self, e: &Entry) -> Result<(), ConfigError> {
        let s = "TargetManagement";
        let t = &mut self.targets;
        match e.key.as_str() {
            "enableBboxUnClipping" => t.enable_bbox_unclipping = e.flag(s)?,
            "maxTargetsPerStream" => {
                t.max_targets_per_stream = e.count(s)?;
                if t.max_targets_per_stream == 0 {
                    return Err(e.bad(s, "a whole number from 1"));
                }
            }
            "minIouDiff4NewTarget" => t.min_iou_diff_for_new_target = e.unit(s)?,
            "minTrackerConfidence" => t.min_tracker_confidence = e.unit(s)?,
            "probationAge" => t.probation_age = e.count(s)?,
            "maxShadowTrackingAge" => t.max_shadow_tracking_age = e.count(s)?,
            "earlyTerminationAge" => t.early_termination_age = e.count(s)?,
            "searchRegionPaddingScale" => {
                t.search_region_padding_scale = e.count(s)?;
                if !(1..=3).contains(&t.search_region_padding_scale) {
                    return Err(e.bad(s, "a whole number from 1 to 3"));
                }
            }
            // Ids are deterministic here, and the output options are debugging aids.
            "preserveStreamUpdateOrder"
            | "outputTerminatedTracks"
            | "outputShadowTracks"
            | "outputVisibility"
            | "terminatedTrackFilename" => {}
            _ => return Err(e.unknown(s)),
        }
        Ok(())
    }

    fn apply_association(&mut self, e: &Entry) -> Result<(), ConfigError> {
        let s = "DataAssociator";
        let a = &mut self.association;
        match e.key.as_str() {
            "dataAssociatorType" => {
                if e.count(s)? != 0 {
                    return Err(e.unsupported(s, "only the default associator (0) exists"));
                }
            }
            "associationMatcherType" => {
                a.matcher = match e.count(s)? {
                    0 => MatcherType::Greedy,
                    1 => MatcherType::Cascaded,
                    _ => return Err(e.bad(s, "0 (greedy) or 1 (cascaded)")),
                };
            }
            "minMatchingScore4Overall" => a.min_overall = e.unit(s)?,
            "minMatchingScore4SizeSimilarity" => a.min_size_similarity = e.unit(s)?,
            "minMatchingScore4Iou" => a.min_iou = e.unit(s)?,
            "minMatchingScore4VisualSimilarity" => a.min_visual_similarity = e.unit(s)?,
            "matchingScoreWeight4VisualSimilarity" => a.weight_visual_similarity = e.weight(s)?,
            "matchingScoreWeight4SizeSimilarity" => a.weight_size_similarity = e.weight(s)?,
            "matchingScoreWeight4Iou" => a.weight_iou = e.weight(s)?,
            "tentativeDetectorConfidence" => a.tentative_detector_confidence = e.unit(s)?,
            "minMatchingScore4TentativeIou" => a.min_tentative_iou = e.unit(s)?,
            _ => return Err(e.unknown(s)),
        }
        Ok(())
    }

    fn apply_visual(&mut self, e: &Entry) -> Result<(), ConfigError> {
        let s = "VisualTracker";
        let v = &mut self.visual;
        match e.key.as_str() {
            "visualTrackerType" => v.tracker = e.tracker_type(s)?,
            "useColorNames" => v.use_color_names = e.flag(s)?,
            "useHog" => v.use_hog = e.flag(s)?,
            "featureImgSizeLevel" => {
                v.feature_img_size_level = e.count(s)?;
                if !(1..=5).contains(&v.feature_img_size_level) {
                    return Err(e.bad(s, "a whole number from 1 to 5"));
                }
            }
            "featureFocusOffsetFactor_y" => {
                let value = e.float(s)?;
                if !(-0.5..=0.5).contains(&value) {
                    return Err(e.bad(s, "a number from -0.5 to 0.5"));
                }
                v.feature_focus_offset_y = value as f32;
            }
            "filterLr" => v.filter_lr = e.unit(s)?,
            "filterChannelWeightsLr" => v.filter_channel_weights_lr = e.unit(s)?,
            "gaussianSigma" => v.gaussian_sigma = e.variance(s)? as f32,
            // Features are FP32 here whatever the switch says (it picks 8 or 16 bits in the original).
            "useHighPrecisionFeature" => {
                e.flag(s)?;
            }
            "vpiBackend4DcfTracker" => e.cuda_backend(s)?,
            _ => return Err(e.unknown(s)),
        }
        Ok(())
    }

    fn apply_estimator(&mut self, e: &Entry) -> Result<(), ConfigError> {
        let s = "StateEstimator";
        let t = &mut self.estimator;
        match e.key.as_str() {
            "stateEstimatorType" => match e.count(s)? {
                1 => t.regular = false,
                2 => t.regular = true,
                _ => {
                    return Err(e.unsupported(
                        s,
                        "only the simple (1) and regular (2) bbox filters are implemented",
                    ));
                }
            },
            "useAspectRatio" => t.use_aspect_ratio = e.flag(s)?,
            "noiseWeightVar4Loc" => t.noise_weight_loc = e.noise_weight(s)?,
            "noiseWeightVar4Vel" => t.noise_weight_vel = e.noise_weight(s)?,
            "processNoiseVar4Loc" => t.process_noise_loc = e.variance(s)?,
            "processNoiseVar4Size" => t.process_noise_size = e.variance(s)?,
            "processNoiseVar4Vel" => t.process_noise_vel = e.variance(s)?,
            "measurementNoiseVar4Detector" => t.measurement_noise_detector = e.variance(s)?,
            "measurementNoiseVar4Tracker" => t.measurement_noise_tracker = e.variance(s)?,
            _ => return Err(e.unknown(s)),
        }
        Ok(())
    }
}

fn syntax(line: usize, reason: &str) -> ConfigError {
    ConfigError::Syntax {
        line,
        reason: reason.to_owned(),
    }
}

/// One `key: value` line.
struct Entry {
    line: usize,
    key: String,
    value: String,
}

fn entry_of(line: usize, content: &str) -> Result<Entry, ConfigError> {
    let (key, value) = content
        .trim()
        .split_once(':')
        .ok_or_else(|| syntax(line, "expected key: value"))?;
    let (key, value) = (key.trim(), value.trim());
    if key.is_empty() || value.is_empty() {
        return Err(syntax(line, "expected key: value with a scalar value"));
    }
    Ok(Entry {
        line,
        key: key.to_owned(),
        value: value.to_owned(),
    })
}

impl Entry {
    fn tracker_type(&self, section: &str) -> Result<VisualTrackerType, ConfigError> {
        match self.count(section)? {
            0 => Ok(VisualTrackerType::None),
            1 => Err(self.unsupported(
                section,
                "the legacy NvDCF (1) is not implemented; 2 is the correlation-filter tracker",
            )),
            2 => Ok(VisualTrackerType::Dcf),
            _ => Err(self.bad(section, "0 (none) or 2 (correlation filter)")),
        }
    }

    fn cuda_backend(&self, section: &str) -> Result<(), ConfigError> {
        match self.count(section)? {
            1 => Ok(()),
            2 => Err(self.unsupported(section, "the PVA backend is a Jetson one")),
            _ => Err(self.bad(section, "1 (CUDA) or 2 (PVA)")),
        }
    }

    fn bad(&self, section: &str, expected: &'static str) -> ConfigError {
        ConfigError::BadValue {
            line: self.line,
            section: section.to_owned(),
            key: self.key.clone(),
            value: self.value.clone(),
            expected,
        }
    }

    fn unknown(&self, section: &str) -> ConfigError {
        ConfigError::UnknownKey {
            line: self.line,
            section: section.to_owned(),
            key: self.key.clone(),
        }
    }

    fn unsupported(&self, section: &str, reason: &'static str) -> ConfigError {
        ConfigError::Unsupported {
            line: self.line,
            section: section.to_owned(),
            key: self.key.clone(),
            value: self.value.clone(),
            reason,
        }
    }

    fn float(&self, section: &str) -> Result<f64, ConfigError> {
        self.value
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| self.bad(section, "a number"))
    }

    fn unit(&self, section: &str) -> Result<f32, ConfigError> {
        let v = self.float(section)?;
        if (0.0..=1.0).contains(&v) {
            Ok(v as f32)
        } else {
            Err(self.bad(section, "a number from 0 to 1"))
        }
    }

    fn weight(&self, section: &str) -> Result<f32, ConfigError> {
        let v = self.float(section)?;
        if v >= 0.0 {
            Ok(v as f32)
        } else {
            Err(self.bad(section, "a number from 0"))
        }
    }

    fn variance(&self, section: &str) -> Result<f64, ConfigError> {
        let v = self.float(section)?;
        if v > 0.0 {
            Ok(v)
        } else {
            Err(self.bad(section, "a number above 0"))
        }
    }

    /// A noise weight: negative leaves it unset (the documented default is -0.1), above zero sets
    /// it; zero would mean no noise at all and is refused.
    fn noise_weight(&self, section: &str) -> Result<Option<f64>, ConfigError> {
        let v = self.float(section)?;
        if v < 0.0 {
            Ok(None)
        } else if v > 0.0 {
            Ok(Some(v))
        } else {
            Err(self.bad(
                section,
                "a number above 0 to set the weight or below 0 to leave it unset",
            ))
        }
    }

    fn count(&self, section: &str) -> Result<u32, ConfigError> {
        self.value
            .parse::<u32>()
            .map_err(|_| self.bad(section, "a whole number from 0"))
    }

    fn flag(&self, section: &str) -> Result<bool, ConfigError> {
        match self.value.as_str() {
            "0" => Ok(false),
            "1" => Ok(true),
            _ => Err(self.bad(section, "0 or 1")),
        }
    }
}
