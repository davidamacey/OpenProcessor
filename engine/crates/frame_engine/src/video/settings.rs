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
const DETECTOR_SHAPES: &str = "OP_VIDEO_DETECTOR_SHAPES";
const FACE_INPUT: &str = "OP_VIDEO_FACE_INPUT";
const DECODE_AHEAD: &str = "OP_VIDEO_DECODE_AHEAD";

/// The read-only mounts the engine image carried.
const DEFAULT_MEDIA_ROOTS: &str = "/data/store:/data/source:/var/lib/openprocessor";
/// `objects.txt`'s `pre-cluster-threshold`.
pub const OBJECT_THRESHOLD: f32 = 0.25;
/// `faces_primary.txt`'s `pre-cluster-threshold`.
pub const FACE_THRESHOLD: f32 = 0.5;
/// `objects.txt`'s `interval`: frames the object detector skips between two runs, unless
/// `OP_VIDEO_OBJECT_INTERVAL` says otherwise.
const DEFAULT_OBJECT_INTERVAL: u32 = 1;
const DEFAULT_SLOTS: u32 = 16;
const DEFAULT_FRESH_SLOTS: u32 = 2;
const DEFAULT_OBJECT_MODEL: &str = "yolo26_small_trt";
const DEFAULT_FACE_MODEL: &str = "scrfd_10g_bnkps_uint8";
/// The largest interval: at 30 frames a second, a detector run every fifth frame.
const MAX_OBJECT_INTERVAL: i64 = 4;
/// The most pictures NVDEC may work ahead of the display (`OP_VIDEO_DECODE_AHEAD`). The Video Codec
/// SDK guide states no upper bound for `ulMaxDisplayDelay`; each picture ahead holds one more decode
/// surface per video, so the arm of plan 06a C2 stops at 4.
const MAX_DECODE_AHEAD: i64 = 4;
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

/// The input shapes of the video's detectors (`OP_VIDEO_DETECTOR_SHAPES`; plan 06a F1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DetectorShapes {
    /// Every frame goes into the square the model was converted at (arm R0, today's input).
    #[default]
    Square,
    /// Each video takes the shape its own frame size picks from the fixed set of three
    /// ([`crate::geometry::DetShape::of_frame`]); the models lower and capture all three at load.
    Rect,
}

/// The face detector's input (`OP_VIDEO_FACE_INPUT`), named by the shape of a landscape video at
/// the 640-pixel model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FaceInput {
    /// `640x640`: the faces' own whole-frame input as before (arm R0).
    #[default]
    Square,
    /// `640x384`: the whole frame fitted into the shape of the video's own set (arm R1).
    Rect,
}

/// What the video path feeds its two detectors: the arms R0 and R1 of plan 06a F1. After the
/// arms ran, plan 06 section 5.3 picks the one default and the loser's code and values are
/// deleted in a follow-up.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DetectorInputs {
    /// The object detector's input shapes.
    pub objects: DetectorShapes,
    /// The face detector's input.
    pub faces: FaceInput,
}

impl DetectorInputs {
    /// Whether the models are lowered at the fixed set of three shapes: only then does either
    /// detector have a rectangle to serve.
    pub fn rect_shapes(self) -> bool {
        self.objects == DetectorShapes::Rect
    }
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
    /// The detectors' input shapes.
    pub inputs: DetectorInputs,
    /// Pictures NVDEC works ahead of the display, 0 to 4: the parser's `ulMaxDisplayDelay`, an arm
    /// of plan 06a C2 (0 shows a picture as soon as it is decoded).
    pub decode_ahead: u32,
}

/// What an unset variable means: the service off, the defaults of [`VideoSettings::read`].
impl Default for VideoSettings {
    fn default() -> Self {
        Self {
            port: None,
            slots: DEFAULT_SLOTS,
            fresh_slots: DEFAULT_FRESH_SLOTS,
            media_roots: DEFAULT_MEDIA_ROOTS.split(':').map(str::to_owned).collect(),
            object_model: DEFAULT_OBJECT_MODEL.to_owned(),
            face_model: DEFAULT_FACE_MODEL.to_owned(),
            object_interval: DEFAULT_OBJECT_INTERVAL,
            tracker: TrackerKind::Nvdcf,
            tracking_rules: TrackingRules::Adopted,
            feature_level: None,
            inputs: DetectorInputs::default(),
            decode_ahead: 0,
        }
    }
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
        let slots = env.int(SLOTS, DEFAULT_SLOTS, 1, 256)?;
        let fresh_slots = env.int(FRESH_SLOTS, DEFAULT_FRESH_SLOTS, 0, 256)?;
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
            object_model: read_model(&env, OBJECT_MODEL, DEFAULT_OBJECT_MODEL)?,
            face_model: read_model(&env, FACE_MODEL, DEFAULT_FACE_MODEL)?,
            object_interval: env.int(
                OBJECT_INTERVAL,
                DEFAULT_OBJECT_INTERVAL,
                0,
                MAX_OBJECT_INTERVAL,
            )?,
            tracker,
            tracking_rules: read_tracking_rules(&env)?,
            feature_level,
            inputs: read_inputs(&env)?,
            decode_ahead: env.int(DECODE_AHEAD, 0, 0, MAX_DECODE_AHEAD)?,
        })
    }
}

fn read_inputs(env: &Env<'_>) -> Result<DetectorInputs, SettingsError> {
    let raw = env.raw(DETECTOR_SHAPES);
    let objects = match raw.as_deref().map(str::to_lowercase).as_deref() {
        None | Some("square") => DetectorShapes::Square,
        Some("rect") => DetectorShapes::Rect,
        Some(_) => {
            return refuse(format!(
                "{DETECTOR_SHAPES}={}: expected square or rect",
                repr_str(raw.as_deref().unwrap_or_default())
            ));
        }
    };
    let raw = env.raw(FACE_INPUT);
    let faces = match raw.as_deref().map(str::to_lowercase).as_deref() {
        None | Some("640x640") => FaceInput::Square,
        Some("640x384") => FaceInput::Rect,
        Some("960x544" | "1280x736") => {
            return refuse(format!(
                "{FACE_INPUT}={}: the face detector has no shape set of that size yet (arms R2 and R3 of plan 06a F1); expected 640x640 or 640x384",
                repr_str(raw.as_deref().unwrap_or_default())
            ));
        }
        Some(_) => {
            return refuse(format!(
                "{FACE_INPUT}={}: expected 640x640 or 640x384",
                repr_str(raw.as_deref().unwrap_or_default())
            ));
        }
    };
    if faces == FaceInput::Rect && objects == DetectorShapes::Square {
        return refuse(format!(
            "{FACE_INPUT}=640x384 needs the models lowered at the rectangles, and {DETECTOR_SHAPES}=square lowers none"
        ));
    }
    Ok(DetectorInputs { objects, faces })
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
