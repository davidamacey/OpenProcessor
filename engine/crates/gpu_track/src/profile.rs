//! The tracker profile: which classes are tracked as which group, and with what settings.
//!
//! NVIDIA's Gst-nvtracker documents one configuration per tracker instance and no per-class
//! configuration ("Configuration File Settings", `DeepStream` 9.2), so the grouping is this
//! crate's own (plan 14 section 4.6). A profile is a TOML file of `[[group]]` tables; each
//! group keeps its tracker settings in NVIDIA's own `YAML` format, read by
//! [`TrackerConfig::parse`], so NVIDIA's sample files and ours read the same way:
//!
//! ```toml
//! [[group]]
//! name = "person"                    # unique; "default" takes every class no other group names
//! classes = ["person"]               # class NAMES, never indices; "face" is the face class
//! mode = "cascade"                   # the association mode (only the cascade is built so far)
//! tracker = "person_group.yml"       # NVIDIA-format settings, relative to the profile file
//! reid = "encoder_model"             # optional: the served model that makes the appearance feature
//! crop = "box_rule"                  # with `reid`: box_rule | letterbox | squash | { rect = { height, width } }
//! rules = "adopted"                  # the tracking rules over the file's keys (plan 05 section 3.5)
//! ```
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

use serde::Deserialize;

use crate::config::{ConfigError, TrackerConfig};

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

/// A group's association mode. Only the cascade exists here; the other modes join this enum with
/// their trackers (plan 14 section 4.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// The `NvSORT` and `NvDCF` equivalent cascade (greedy association, the recovery stage).
    Cascade,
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
    /// The mode's own parameters, as the profile gave them (empty for the cascade).
    pub mode_params: toml::Table,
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
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawProfile {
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
        Ok(Self {
            groups,
            default,
            by_class,
        })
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
    Ok(Group {
        name: raw.name,
        classes: raw.classes,
        mode: raw.mode,
        mode_params: raw.mode_params,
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
    match raw.mode {
        Mode::Cascade if !raw.mode_params.is_empty() => {
            return bad("mode_params: the cascade takes no mode parameters");
        }
        Mode::Cascade => {}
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
