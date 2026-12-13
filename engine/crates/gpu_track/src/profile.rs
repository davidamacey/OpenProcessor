//! The tracker profile: which classes are tracked as which group, and with what settings.
//!
//! NVIDIA's Gst-nvtracker documents one configuration per tracker instance and no per-class
//! configuration ("Configuration File Settings", `DeepStream` 9.2), so the grouping is this
//! crate's own (plan 14 section 4.6). A profile is a TOML file of `[[group]]` tables; each
//! group keeps its tracker settings in NVIDIA's own `YAML` format, read by
//! [`TrackerConfig::parse`], so NVIDIA's sample files and ours read the same way:
//!
//! ```toml
//! crop_encoder = "encoder_model"     # optional: the library's crop encoder, the space track vectors are made in
//!
//! [[group]]
//! name = "person"                    # unique; "default" takes every class no other group names
//! classes = ["person"]               # class NAMES, never indices; "face" is the face class
//! mode = "cascade"                   # the association mode: cascade | deepsort | bytetrack | botsort
//! tracker = "person_group.yml"       # NVIDIA-format settings, relative to the profile file
//! reid = "encoder_model"             # optional: the served model that makes the appearance feature
//! crop = "box_rule"                  # with `reid`: box_rule | letterbox | squash | { rect = { height, width } }
//! rules = "adopted"                  # the tracking rules over the file's keys (plan 05 section 3.5)
//! ```
//!
//! A mode other than the cascade keeps its thresholds in `mode_params` (an inline table of the mode's
//! own names, the papers' published defaults where a key is left out); the rest of its settings
//! (lifecycle, target cap, class match, the `ReID` feature size and history, `thresholdMahalanobis`)
//! are the tracker file's keys. `bytetrack` takes no visual tracker and no encoder, `deepsort` needs an
//! encoder and `reidType: 1`, `botsort` takes no visual tracker and an optional encoder; none of the three
//! has target re-association, and a file that turns it on is refused.
//!
//! `crop_encoder` is the served model of the library's crop encoder (plan 14 section 4.8): a group whose `reid`
//! is that model with the box-rule crop has its track vectors from the tracker's gallery, any other group with an
//! encoder and the feature output has them made by this model. A profile with no `crop_encoder` stores no track
//! vectors.
//!
//! A group's `rules` is not a key of NVIDIA's format: `adopted` counts frames the detector skipped
//! toward a target's age and turns the recovery stage on, `previous` leaves the file's keys alone.
//! With `reid`, a `crop` of `letterbox` needs the tracker file's `keepAspc: 1` and `squash` or `rect` need
//! `keepAspc: 0` (the library's own `box_rule` has none), so the two statements of one fact cannot disagree.
//! A class a detector lacks may be named (a profile serves several detectors); a class in two groups,
//! a profile with no `default` group, an unknown field or mode and a class given by index are
//! refused, each naming the group.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;

use crate::config::{ConfigError, ReidType, TrackerConfig, VisualTrackerType};
use crate::ids::IdSource;
use crate::modes::ModeError;
use crate::modes::botsort::{BotSort, BotSortParams};
use crate::modes::bytetrack::{ByteTrack, ByteTrackParams};
use crate::modes::deepsort::{DeepSort, DeepSortParams};

/// The name of the group that takes every class no other group names.
pub const DEFAULT_GROUP: &str = "default";

/// The class name of a face, as the video service names a face box. A group that lists it takes the
/// faces; with no such group the faces go to the default group.
pub const FACE_CLASS: &str = "face";

/// Field names that would key a class by position instead of by name.
const INDEX_KEYED: [&str; 5] = [
    "class_id",
    "class_ids",
    "class_index",
    "class_indices",
    "indices",
];

/// A refused profile.
#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    /// The profile file could not be read.
    #[error("cannot read {path}: {source}")]
    Io {
        /// The file.
        path: String,
        /// The cause.
        source: std::io::Error,
    },
    /// The text is not a profile (TOML syntax, a missing or unknown top-level field).
    #[error("not a tracker profile: {reason}")]
    Syntax {
        /// What is wrong.
        reason: String,
    },
    /// A group is refused.
    #[error("group `{group}`: {reason}")]
    Group {
        /// The group's name (or its position when it has none).
        group: String,
        /// What is wrong.
        reason: String,
    },
    /// A group's tracker file is refused.
    #[error("group `{group}`: tracker file {path}: {source}")]
    Tracker {
        /// The group's name.
        group: String,
        /// The file, as the profile names it.
        path: String,
        /// The cause.
        source: Box<ConfigError>,
    },
    /// The profile has no group named `default`.
    #[error("no group is named `default`: it takes every class no other group names")]
    NoDefault,
    /// The label list cannot be resolved against this profile.
    #[error("labels: {reason}")]
    Labels {
        /// What is wrong.
        reason: String,
    },
}

/// A group's association mode (plan 14 section 4.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// The `NvSORT` and `NvDCF` equivalent cascade (greedy association, the recovery stage).
    Cascade,
    /// The `NvDeepSORT`-equivalent: Mahalanobis gate, the cascade, an appearance term.
    #[serde(rename = "deepsort")]
    DeepSort,
    /// `ByteTrack`: two passes, confident then weak detections.
    #[serde(rename = "bytetrack")]
    ByteTrack,
    /// `BoT-SORT`: `ByteTrack`'s passes with a fused overlap and appearance cost.
    #[serde(rename = "botsort")]
    BotSort,
}

/// A group's mode with its settings: the profile's `mode_params` over the papers' defaults, and the
/// tracker file's keys the mode reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModeSettings {
    /// The cascade reads the tracker file alone ([`crate::sort::SortTracker`]).
    Cascade,
    /// See [`DeepSortParams`].
    DeepSort(DeepSortParams),
    /// See [`ByteTrackParams`].
    ByteTrack(ByteTrackParams),
    /// See [`BotSortParams`].
    BotSort(BotSortParams),
}

impl ModeSettings {
    /// Builds a throwaway tracker to have the mode's own constructor judge the settings and the file.
    ///
    /// # Errors
    /// The constructor's [`ModeError`].
    pub fn check(&self, tracker: &TrackerConfig) -> Result<(), ModeError> {
        let ids = Arc::new(IdSource::new());
        match *self {
            Self::Cascade => Ok(()),
            Self::DeepSort(params) => DeepSort::new(tracker, params, ids).map(drop),
            Self::ByteTrack(params) => ByteTrack::new(params, ids).map(drop),
            Self::BotSort(params) => BotSort::new(params, ids).map(drop),
        }
    }
}

/// The tracking rules over a tracker file's keys (plan 05 section 3.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrackingRules {
    /// Skipped frames count toward a target's age and the recovery stage runs (by overlap and where
    /// last seen).
    #[default]
    Adopted,
    /// The tracker file's keys alone.
    Previous,
}

impl TrackingRules {
    fn apply(self, tracker: &mut TrackerConfig) {
        if self == Self::Adopted {
            tracker.targets.age_skipped_frames = true;
            tracker.targets.recovery.by_overlap = true;
            tracker.targets.recovery.where_last_seen = true;
        }
    }
}

/// How a detection is cut out and fed to a group's appearance encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Crop {
    /// The photo path's crop rule for the encoder, so a track's feature is made as a photo's box
    /// vector is.
    #[default]
    BoxRule,
    /// The box fitted into the input with its aspect kept (`keepAspc: 1`).
    Letterbox,
    /// The box stretched to the input (`keepAspc: 0`).
    Squash,
    /// The box resampled to a rectangular input (tall people, tractor-trailers).
    Rect {
        /// Input height in pixels.
        height: u32,
        /// Input width in pixels.
        width: u32,
    },
}

/// One class group of a profile, its tracker file read.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    /// The group's name, unique in the profile.
    pub name: String,
    /// The class names the group takes (none for the default group).
    pub classes: Vec<String>,
    /// The association mode.
    pub mode: Mode,
    /// The mode's settings, checked by the mode's own constructor.
    pub settings: ModeSettings,
    /// The tracker file, resolved against the profile's folder.
    pub tracker_file: PathBuf,
    /// The tracker file's settings with the group's [`TrackingRules`] applied.
    pub tracker: TrackerConfig,
    /// The tracking rules.
    pub rules: TrackingRules,
    /// The served model that makes the group's appearance feature, when it has one.
    pub reid: Option<String>,
    /// How a detection is cropped for that model.
    pub crop: Crop,
}

/// What a profile makes of a detector's label list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolution {
    /// For each label, in the list's order, the index (in [`Profile::groups`]) of its group.
    pub label_groups: Vec<usize>,
    /// The group that takes the faces.
    pub face_group: usize,
}

/// A parsed profile: its groups, every tracker file read.
#[derive(Debug, Clone, PartialEq)]
pub struct Profile {
    groups: Vec<Group>,
    default: usize,
    by_class: BTreeMap<String, usize>,
    crop_encoder: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawProfile {
    crop_encoder: Option<String>,
    group: Vec<toml::Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGroup {
    name: String,
    #[serde(default)]
    classes: Vec<String>,
    mode: Mode,
    #[serde(default)]
    mode_params: toml::Table,
    tracker: String,
    reid: Option<String>,
    crop: Option<Crop>,
    #[serde(default)]
    rules: TrackingRules,
}

impl Profile {
    /// Reads and parses the profile file; its groups' tracker files are read relative to it.
    ///
    /// # Errors
    /// [`ProfileError::Io`] when the file cannot be read, otherwise as [`Profile::parse`].
    pub fn from_file(path: &Path) -> Result<Self, ProfileError> {
        let text = std::fs::read_to_string(path).map_err(|source| ProfileError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::parse(&text, path.parent().unwrap_or_else(|| Path::new("")))
    }

    /// Parses profile text; each group's tracker file is read from `dir` (the profile's folder).
    ///
    /// # Errors
    /// A [`ProfileError`] naming the group for any group that is malformed, names an index in place
    /// of a class, shares a class with another group, or whose tracker file is missing or refused;
    /// [`ProfileError::NoDefault`] without a `default` group.
    pub fn parse(text: &str, dir: &Path) -> Result<Self, ProfileError> {
        let raw: RawProfile = toml::from_str(text).map_err(|e| ProfileError::Syntax {
            reason: e.to_string(),
        })?;
        let mut groups: Vec<Group> = Vec::with_capacity(raw.group.len());
        for (position, value) in raw.group.into_iter().enumerate() {
            let group = read_group(value, position, dir)?;
            if groups.iter().any(|g| g.name == group.name) {
                return Err(group_error(
                    &group.name,
                    "its name is used by another group",
                ));
            }
            groups.push(group);
        }
        let default = groups
            .iter()
            .position(|g| g.name == DEFAULT_GROUP)
            .ok_or(ProfileError::NoDefault)?;
        let by_class = index_classes(&groups)?;
        if raw
            .crop_encoder
            .as_deref()
            .is_some_and(|m| m.trim().is_empty())
        {
            return Err(ProfileError::Syntax {
                reason: "crop_encoder names no model".to_owned(),
            });
        }
        Ok(Self {
            groups,
            default,
            by_class,
            crop_encoder: raw.crop_encoder,
        })
    }

    /// The served model of the library's crop encoder, the space track vectors are made in.
    #[must_use]
    pub fn crop_encoder(&self) -> Option<&str> {
        self.crop_encoder.as_deref()
    }

    /// The groups, in the profile's order.
    #[must_use]
    pub fn groups(&self) -> &[Group] {
        &self.groups
    }

    /// The group that takes the classes no other group names.
    #[must_use]
    pub fn default_group(&self) -> &Group {
        &self.groups[self.default]
    }

    /// The group of each of a detector's labels, and the group of the faces.
    ///
    /// # Errors
    /// [`ProfileError::Labels`] when a label is the face class' name: a face box and an object
    /// would then share one class name on the wire.
    pub fn resolve(&self, labels: &[String]) -> Result<Resolution, ProfileError> {
        if labels.iter().any(|label| label == FACE_CLASS) {
            return Err(ProfileError::Labels {
                reason: format!("the detector has a class named `{FACE_CLASS}`, the faces' own"),
            });
        }
        let group_of = |name: &str| self.by_class.get(name).copied().unwrap_or(self.default);
        Ok(Resolution {
            label_groups: labels.iter().map(|label| group_of(label)).collect(),
            face_group: group_of(FACE_CLASS),
        })
    }
}

fn group_error(group: &str, reason: &str) -> ProfileError {
    ProfileError::Group {
        group: group.to_owned(),
        reason: reason.to_owned(),
    }
}

/// The class → group index, refusing a class two groups name.
fn index_classes(groups: &[Group]) -> Result<BTreeMap<String, usize>, ProfileError> {
    let mut by_class = BTreeMap::new();
    for (index, group) in groups.iter().enumerate() {
        for class in &group.classes {
            if let Some(first) = by_class.insert(class.clone(), index) {
                return Err(group_error(
                    &group.name,
                    &format!(
                        "class `{class}` is also in group `{}`; a class belongs to one group",
                        groups[first].name
                    ),
                ));
            }
        }
    }
    Ok(by_class)
}

fn read_group(value: toml::Value, position: usize, dir: &Path) -> Result<Group, ProfileError> {
    let label = value
        .get("name")
        .and_then(toml::Value::as_str)
        .map_or_else(|| format!("#{}", position + 1), str::to_owned);
    refuse_index_keyed(&value, &label)?;
    let raw: RawGroup = value
        .try_into()
        .map_err(|e: toml::de::Error| group_error(&label, e.message()))?;
    check_group(&raw, &label)?;
    let tracker_file = tracker_path(&raw.tracker, dir, &label)?;
    let mut tracker =
        TrackerConfig::from_file(&tracker_file).map_err(|source| ProfileError::Tracker {
            group: label.clone(),
            path: raw.tracker.clone(),
            source: Box::new(source),
        })?;
    check_keep_aspect(&raw, &tracker, &label)?;
    raw.rules.apply(&mut tracker);
    let settings = mode_settings(&raw, &tracker, &label)?;
    Ok(Group {
        name: raw.name,
        classes: raw.classes,
        mode: raw.mode,
        settings,
        tracker_file,
        tracker,
        rules: raw.rules,
        crop: raw.crop.unwrap_or_default(),
        reid: raw.reid,
    })
}

/// A class is its name; a field or a list entry that is a position is refused before any other check.
fn refuse_index_keyed(value: &toml::Value, label: &str) -> Result<(), ProfileError> {
    let refuse = || {
        group_error(
            label,
            "a class is given by name, never by index (class identity is the name)",
        )
    };
    if INDEX_KEYED.iter().any(|key| value.get(key).is_some()) {
        return Err(refuse());
    }
    let numeric = value
        .get("classes")
        .and_then(toml::Value::as_array)
        .is_some_and(|classes| classes.iter().any(|c| !c.is_str()));
    if numeric { Err(refuse()) } else { Ok(()) }
}

fn check_group(raw: &RawGroup, label: &str) -> Result<(), ProfileError> {
    let bad = |reason: &str| Err(group_error(label, reason));
    if raw.name.trim().is_empty() {
        return bad("the name is empty");
    }
    if raw.name == DEFAULT_GROUP && !raw.classes.is_empty() {
        return bad("the default group names no classes: it takes the ones no other group names");
    }
    for (i, class) in raw.classes.iter().enumerate() {
        if class.trim().is_empty() {
            return bad("a class name is empty");
        }
        if raw.classes[..i].contains(class) {
            return bad(&format!("class `{class}` is listed twice"));
        }
    }
    if !raw.mode_params.is_empty() && matches!(raw.mode, Mode::Cascade | Mode::DeepSort) {
        return bad(
            "mode_params: this mode takes no mode parameters (the cascade and deepsort read the tracker file alone)",
        );
    }
    check_encoder(raw, label)
}

fn check_encoder(raw: &RawGroup, label: &str) -> Result<(), ProfileError> {
    let bad = |reason: &str| Err(group_error(label, reason));
    if raw
        .reid
        .as_deref()
        .is_some_and(|name| name.trim().is_empty())
    {
        return bad("reid names no model");
    }
    if raw.crop.is_some() && raw.reid.is_none() {
        return bad(
            "crop is how a detection is cut for the reid encoder, and the group names none",
        );
    }
    if let Some(Crop::Rect { height, width }) = raw.crop
        && (height == 0 || width == 0)
    {
        return bad("crop rect: height and width are whole numbers from 1");
    }
    Ok(())
}

/// The tracker file's `keepAspc` (whether the crop keeps its aspect ratio in the encoder's input)
/// must agree with the group's `crop`: `letterbox` keeps it, `squash` and `rect` stretch the box to
/// the input. The library's own `box_rule` is the photo path's crop and has no `keepAspc`. A group
/// with no encoder has no crop to check.
fn check_keep_aspect(
    raw: &RawGroup,
    tracker: &TrackerConfig,
    label: &str,
) -> Result<(), ProfileError> {
    let wants = match (raw.reid.as_ref(), raw.crop) {
        (Some(_), Some(Crop::Letterbox)) => true,
        (Some(_), Some(Crop::Squash | Crop::Rect { .. })) => false,
        _ => return Ok(()),
    };
    if tracker.reid.keep_aspect == wants {
        return Ok(());
    }
    let crop = raw.crop.map_or_else(String::new, crop_name);
    Err(group_error(
        label,
        &format!(
            "the tracker file says keepAspc: {} but crop = \"{crop}\" needs keepAspc: {}",
            u8::from(tracker.reid.keep_aspect),
            u8::from(wants)
        ),
    ))
}

fn crop_name(crop: Crop) -> String {
    match crop {
        Crop::BoxRule => "box_rule".to_owned(),
        Crop::Letterbox => "letterbox".to_owned(),
        Crop::Squash => "squash".to_owned(),
        Crop::Rect { .. } => "rect".to_owned(),
    }
}

/// The tracker file's path: relative to the profile's folder, never absolute.
fn tracker_path(file: &str, dir: &Path, label: &str) -> Result<PathBuf, ProfileError> {
    let path = Path::new(file);
    if file.trim().is_empty() || path.is_absolute() {
        return Err(group_error(
            label,
            "tracker is a file path relative to the profile's folder",
        ));
    }
    Ok(dir.join(path))
}

/// The overrides a profile may give `ByteTrack`; a key left out is the paper's default.
#[expect(
    clippy::struct_field_names,
    reason = "the keys are the reference implementation's own names"
)]
#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct ByteTable {
    track_thresh: Option<f32>,
    low_thresh: Option<f32>,
    new_track_thresh: Option<f32>,
    match_thresh: Option<f32>,
    second_match_thresh: Option<f32>,
    unconfirmed_match_thresh: Option<f32>,
}

/// The overrides a profile may give `BoT-SORT`.
#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct BotTable {
    track_high_thresh: Option<f32>,
    track_low_thresh: Option<f32>,
    new_track_thresh: Option<f32>,
    match_thresh: Option<f32>,
    second_match_thresh: Option<f32>,
    unconfirmed_match_thresh: Option<f32>,
    proximity_thresh: Option<f32>,
    appearance_thresh: Option<f32>,
    alpha: Option<f32>,
}

fn table<T: serde::de::DeserializeOwned>(raw: &RawGroup, label: &str) -> Result<T, ProfileError> {
    toml::Value::Table(raw.mode_params.clone())
        .try_into()
        .map_err(|e: toml::de::Error| group_error(label, &format!("mode_params: {}", e.message())))
}

/// The mode's settings out of the profile's `mode_params` and the tracker file, with every setting
/// the mode cannot use refused and the mode's own constructor consulted.
fn mode_settings(
    raw: &RawGroup,
    tracker: &TrackerConfig,
    label: &str,
) -> Result<ModeSettings, ProfileError> {
    if raw.mode == Mode::Cascade {
        return Ok(ModeSettings::Cascade);
    }
    let bad = |reason: &str| Err(group_error(label, reason));
    if tracker.trajectory.enable_reassoc {
        return bad("this mode has no target re-association: enableReAssoc is the cascade's");
    }
    if tracker.visual.tracker != VisualTrackerType::None {
        return bad("this mode has no visual tracker: visualTrackerType must be 0");
    }
    let reid_type = tracker.reid.reid_type;
    let lifecycle = tracker.lifecycle_params();
    let max_targets = tracker.targets.max_targets_per_stream as usize;
    let check_class_match = tracker.base.check_class_match;
    let settings = match raw.mode {
        Mode::Cascade => return Ok(ModeSettings::Cascade),
        Mode::DeepSort => {
            if raw.reid.is_none() || reid_type != ReidType::NvDeepSort {
                return bad(
                    "deepsort scores pairs on appearance: it needs a ReID encoder (`reid`) and the tracker file's reidType: 1",
                );
            }
            let Ok(interval) = u32::try_from(tracker.trajectory.reid_extraction_interval) else {
                return bad("deepsort needs reidExtractionInterval from 0");
            };
            ModeSettings::DeepSort(DeepSortParams {
                feature_dim: tracker.reid.feature_size,
                history: tracker.reid.history_size,
                weight_reid: tracker.association.weight_reid_similarity,
                min_reid: tracker.association.min_reid_similarity,
                mahalanobis: tracker.association.threshold_mahalanobis,
                gallery_interval: interval,
                output_tensor: tracker.reid.output_tensor,
            })
        }
        Mode::ByteTrack => {
            if raw.reid.is_some() || reid_type.is_on() {
                return bad("bytetrack has no appearance term: no ReID encoder and reidType 0");
            }
            let t: ByteTable = table(raw, label)?;
            let d = ByteTrackParams::default();
            ModeSettings::ByteTrack(ByteTrackParams {
                track_thresh: t.track_thresh.unwrap_or(d.track_thresh),
                low_thresh: t.low_thresh.unwrap_or(d.low_thresh),
                new_track_thresh: t.new_track_thresh.unwrap_or(d.new_track_thresh),
                match_thresh: t.match_thresh.unwrap_or(d.match_thresh),
                second_match_thresh: t.second_match_thresh.unwrap_or(d.second_match_thresh),
                unconfirmed_match_thresh: t
                    .unconfirmed_match_thresh
                    .unwrap_or(d.unconfirmed_match_thresh),
                lifecycle,
                max_targets,
                check_class_match,
            })
        }
        Mode::BotSort => {
            let with_encoder = raw.reid.is_some();
            if with_encoder != (reid_type == ReidType::NvDeepSort)
                || (!with_encoder && reid_type.is_on())
            {
                return bad(
                    "botsort takes an encoder with the tracker file's reidType: 1, or neither (reidType 0)",
                );
            }
            let t: BotTable = table(raw, label)?;
            let d = BotSortParams::default();
            ModeSettings::BotSort(BotSortParams {
                track_high_thresh: t.track_high_thresh.unwrap_or(d.track_high_thresh),
                track_low_thresh: t.track_low_thresh.unwrap_or(d.track_low_thresh),
                new_track_thresh: t.new_track_thresh.unwrap_or(d.new_track_thresh),
                match_thresh: t.match_thresh.unwrap_or(d.match_thresh),
                second_match_thresh: t.second_match_thresh.unwrap_or(d.second_match_thresh),
                unconfirmed_match_thresh: t
                    .unconfirmed_match_thresh
                    .unwrap_or(d.unconfirmed_match_thresh),
                proximity_thresh: t.proximity_thresh.unwrap_or(d.proximity_thresh),
                appearance_thresh: t.appearance_thresh.unwrap_or(d.appearance_thresh),
                alpha: t.alpha.unwrap_or(d.alpha),
                feature_dim: with_encoder.then_some(tracker.reid.feature_size),
                lifecycle,
                max_targets,
                check_class_match,
                output_tensor: tracker.reid.output_tensor,
            })
        }
    };
    settings
        .check(tracker)
        .map_err(|error| group_error(label, &error.to_string()))?;
    Ok(settings)
}
