//! The settings of the video service, read once from `OP_VIDEO_*` (`env.template`).
//!
//! The service is opt-in: it listens only when `OP_VIDEO_ENGINE_PORT` is set. The slot counts keep
//! the names the C++ engine's entrypoint read; the models default to the ones its configs named
//! (YOLO26 small and SCRFD 10G). The object detector's frame interval and the tracker are settings
//! (plan 05 L-s); what else the C++ engine fixed in its configs is fixed here as constants: the
//! detectors' thresholds, the idle bound and the drain.

use std::time::Duration;

use crate::models::config::valid_name;
use crate::pyfmt::repr_str;
use crate::settings::{Env, SettingsError, refuse};

const PORT: &str = "OP_VIDEO_ENGINE_PORT";
const SLOTS: &str = "OP_VIDEO_ENGINE_SLOTS";
const FRESH_SLOTS: &str = "OP_VIDEO_ENGINE_FRESH_SLOTS";
const MEDIA_ROOTS: &str = "OP_VIDEO_MEDIA_ROOTS";
const OBJECT_MODEL: &str = "OP_VIDEO_OBJECT_MODEL";
const FACE_MODEL: &str = "OP_VIDEO_FACE_MODEL";
const OBJECT_INTERVAL: &str = "OP_VIDEO_OBJECT_INTERVAL";
const TRACKER: &str = "OP_VIDEO_TRACKER";
const TRACKING_RULES: &str = "OP_VIDEO_FACE_TRACKING";
const FEATURE_LEVEL: &str = "OP_VIDEO_TRACKER_FEATURE_LEVEL";

/// The read-only mounts the engine image carried.
const DEFAULT_MEDIA_ROOTS: &str = "/data/store:/data/source:/var/lib/openprocessor";
/// `objects.txt`'s `pre-cluster-threshold`.
pub const OBJECT_THRESHOLD: f32 = 0.25;
/// `faces_primary.txt`'s `pre-cluster-threshold`.
pub const FACE_THRESHOLD: f32 = 0.5;
/// `objects.txt`'s `interval`: frames the object detector skips between two runs, unless
/// `OP_VIDEO_OBJECT_INTERVAL` says otherwise.
const DEFAULT_OBJECT_INTERVAL: u32 = 1;
/// The largest interval: at 30 frames a second, a detector run every fifth frame.
const MAX_OBJECT_INTERVAL: i64 = 4;
/// A call with no event taken by its client for this long is freed (`VE_IDLE_SECONDS`).
pub const IDLE: Duration = Duration::from_secs(600);
/// Grace for running videos on SIGTERM (`--drain-seconds`).
pub const DRAIN: Duration = Duration::from_secs(30);
/// Events a run may have in flight to its client.
pub const EVENT_QUEUE: usize = 8;

/// The multi-object tracker (`OP_VIDEO_TRACKER`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackerKind {
    /// The `NvDCF`-equivalent: the tracker file's keys with its correlation-filter visual tracker.
    Nvdcf,
    /// The `NvSORT`-equivalent: the same keys with no visual tracker (`visualTrackerType: 0`).
    Sort,
}

/// The tracking rules over the tracker file's keys (`OP_VIDEO_FACE_TRACKING`; plan 05 section 3.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackingRules {
    /// Arm Y3: skipped frames count toward a target's age and the recovery stage runs (by
    /// overlap and where last seen, within its age bound). The default.
    Adopted,
    /// Arm B0: the tracker file's keys alone, as before the video gate.
    Previous,
}

/// What the service is told.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoSettings {
    /// The gRPC port; `None` leaves the service off.
    pub port: Option<u16>,
    /// K, the videos analysed at once.
    pub slots: u32,
    /// How many of the K are held for fresh videos.
    pub fresh_slots: u32,
    /// The mounts a video's path must lie under.
    pub media_roots: Vec<String>,
    /// The object detector's model name.
    pub object_model: String,
    /// The face detector's model name.
    pub face_model: String,
    /// Frames the object detector skips between two runs, 0 to 4.
    pub object_interval: u32,
    /// The tracker.
    pub tracker: TrackerKind,
    /// The tracking rules over the file's keys.
    pub tracking_rules: TrackingRules,
    /// The visual tracker's `featureImgSizeLevel` (1 to 5); `None` keeps the tracker file's.
    pub feature_level: Option<u32>,
}

impl VideoSettings {
    /// The settings `lookup` gives (a variable's text, or `None` when unset).
    ///
    /// # Errors
    ///
    /// A value is malformed or out of range, or the fresh slots exceed the slots.
    pub fn read(lookup: &dyn Fn(&str) -> Option<String>) -> Result<Self, SettingsError> {
        let env = Env(lookup);
        let port = match env.raw(PORT) {
            None => None,
            Some(_) => Some(env.int(PORT, 0u16, 1, 65_535)?),
        };
        let slots = env.int(SLOTS, 16u32, 1, 256)?;
        let fresh_slots = env.int(FRESH_SLOTS, 2u32, 0, 256)?;
        if fresh_slots > slots {
            return refuse(format!(
                "{FRESH_SLOTS}={fresh_slots} is above {SLOTS}={slots}: the held slots are part of the slots"
            ));
        }
        let roots = env
            .raw(MEDIA_ROOTS)
            .unwrap_or_else(|| DEFAULT_MEDIA_ROOTS.to_owned());
        let media_roots = read_roots(&roots)?;
        let (tracker, feature_level) = read_tracker(&env)?;
        Ok(Self {
            port,
            slots,
            fresh_slots,
            media_roots,
            object_model: read_model(&env, OBJECT_MODEL, "yolo26_small_trt")?,
            face_model: read_model(&env, FACE_MODEL, "scrfd_10g_bnkps_uint8")?,
            object_interval: env.int(
                OBJECT_INTERVAL,
                DEFAULT_OBJECT_INTERVAL,
                0,
                MAX_OBJECT_INTERVAL,
            )?,
            tracker,
            tracking_rules: read_tracking_rules(&env)?,
            feature_level,
        })
    }
}

fn read_tracker(env: &Env<'_>) -> Result<(TrackerKind, Option<u32>), SettingsError> {
    let raw = env.raw(TRACKER);
    let tracker = match raw.as_deref().map(str::to_lowercase).as_deref() {
        None | Some("nvdcf") => TrackerKind::Nvdcf,
        Some("sort") => TrackerKind::Sort,
        Some(_) => {
            return refuse(format!(
                "{TRACKER}={}: expected nvdcf or sort",
                repr_str(raw.as_deref().unwrap_or_default())
            ));
        }
    };
    let feature_level = match env.raw(FEATURE_LEVEL) {
        None => None,
        Some(_) => Some(env.int(FEATURE_LEVEL, 0u32, 1, 5)?),
    };
    if feature_level.is_some() && tracker == TrackerKind::Sort {
        return refuse(format!(
            "{FEATURE_LEVEL} sets the visual tracker's feature size, and {TRACKER}=sort has no visual tracker"
        ));
    }
    Ok((tracker, feature_level))
}

fn read_tracking_rules(env: &Env<'_>) -> Result<TrackingRules, SettingsError> {
    let raw = env.raw(TRACKING_RULES);
    match raw.as_deref().map(str::to_lowercase).as_deref() {
        None | Some("adopted") => Ok(TrackingRules::Adopted),
        Some("previous") => Ok(TrackingRules::Previous),
        Some(_) => refuse(format!(
            "{TRACKING_RULES}={}: expected adopted or previous",
            repr_str(raw.as_deref().unwrap_or_default())
        )),
    }
}

fn read_roots(raw: &str) -> Result<Vec<String>, SettingsError> {
    let roots: Vec<String> = raw.split(':').map(str::to_owned).collect();
    for root in &roots {
        if !root.starts_with('/') || root.contains('\0') {
            return refuse(format!(
                "{MEDIA_ROOTS}={}: every entry must be an absolute folder, separated by ':'",
                repr_str(raw)
            ));
        }
    }
    Ok(roots)
}

fn read_model(env: &Env<'_>, name: &str, default: &str) -> Result<String, SettingsError> {
    let model = env.raw(name).unwrap_or_else(|| default.to_owned());
    if !valid_name(&model) {
        return refuse(format!(
            "{name}={}: not a model name (letters, digits, '_', '-' and '.')",
            repr_str(&model)
        ));
    }
    Ok(model)
}

#[cfg(test)]
mod tests;
