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
//! same page, "`NvDCF` Visual Tracker"); `ReID` is the appearance group ([`ReidConfig`]) and
//! `TrajectoryManagement` reads the keys of the gallery (`reidExtractionInterval`) and of target
//! re-association ([`TrajectoryConfig`]). A key the file leaves out takes the documented default.

mod association;
mod base;
mod entry;
mod estimator;
mod reid;
mod targets;
mod trajectory;
mod visual;

pub use association::{DataAssociation, MatcherType};
pub use base::BaseConfig;
pub use estimator::StateEstimatorConfig;
pub use reid::{ColorFormat, InputOrder, ReidConfig, ReidType};
pub use targets::{RECOVERY_MAX_AGE, Recovery, TargetManagement};
pub use trajectory::TrajectoryConfig;
pub use visual::{VisualConfig, VisualTrackerType};

use std::collections::BTreeSet;
use std::path::Path;

use entry::{Entry, entry_of};

use crate::assoc::ScoreRule;
use crate::kalman::NoiseParams;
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
    /// `ReID`.
    pub reid: ReidConfig,
    /// `TrajectoryManagement`.
    pub trajectory: TrajectoryConfig,
}

impl Default for TrackerConfig {
    /// The defaults of the documentation's key tables; `minDetectorConfidence` and the visual
    /// terms, which the tables give none for, are 0.
    fn default() -> Self {
        Self {
            base: BaseConfig::default(),
            targets: TargetManagement::default(),
            association: DataAssociation::default(),
            estimator: StateEstimatorConfig::default(),
            visual: VisualConfig::default(),
            reid: ReidConfig::default(),
            trajectory: TrajectoryConfig::default(),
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
                if !seen_keys.insert(canonical_key(&entry.key).to_owned()) {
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
        config.reid.check(&config.association)?;
        config.trajectory.check(&config.reid)?;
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
            weight_reid: a.weight_reid_similarity,
            min_reid: a.min_reid_similarity,
        }
    }

    /// Checks the video service's expiry against this tracker's shadow age and, with re-association
    /// on, the frames a target that ended is still held (a target in shadow tracking or held for
    /// re-association must not be ended by the safety net, which would split one object in two).
    ///
    /// # Errors
    /// [`LifecycleError::ExpiryNotAboveShadowAge`] when `expiry_frames` does not exceed
    /// `maxShadowTrackingAge`, [`LifecycleError::ExpiryNotAboveReassociationWindow`] when it does not
    /// exceed that plus `maxTrackletMatchingTimeSearchRange`.
    pub fn check_expiry(&self, expiry_frames: u32) -> Result<(), LifecycleError> {
        let max_shadow = self.targets.max_shadow_tracking_age;
        if !expiry_exceeds_shadow_age(expiry_frames, max_shadow) {
            return Err(LifecycleError::ExpiryNotAboveShadowAge {
                expiry: expiry_frames,
                max_shadow,
            });
        }
        let search_range = self.trajectory.hold_frames();
        if expiry_exceeds_shadow_age(expiry_frames, max_shadow.saturating_add(search_range)) {
            Ok(())
        } else {
            Err(LifecycleError::ExpiryNotAboveReassociationWindow {
                expiry: expiry_frames,
                max_shadow,
                search_range,
            })
        }
    }

    fn apply(&mut self, section: &str, e: &Entry) -> Result<(), ConfigError> {
        match section {
            "BaseConfig" => self.base.apply(e),
            "TargetManagement" => self.targets.apply(e),
            "DataAssociator" => self.association.apply(e),
            "StateEstimator" => self.estimator.apply(e),
            "VisualTracker" => self.visual.apply(e),
            "ReID" => self.reid.apply(e),
            "TrajectoryManagement" => self.trajectory.apply(e),
            other => Err(syntax(e.line, &format!("unknown group {other}"))),
        }
    }
}

/// The key as the file's duplicate check sees it: the one `DataAssociator` key NVIDIA spells two ways
/// (`ReID` in its key table, `Reid` in its samples) is one key.
fn canonical_key(key: &str) -> &str {
    if key == "matchingScoreWeight4ReIDSimilarity" {
        "matchingScoreWeight4ReidSimilarity"
    } else {
        key
    }
}

fn syntax(line: usize, reason: &str) -> ConfigError {
    ConfigError::Syntax {
        line,
        reason: reason.to_owned(),
    }
}
