//! The settings of the video service, read once from `OP_VIDEO_*` (`env.template`).
//!
//! The service is opt-in: it listens only when `OP_VIDEO_ENGINE_PORT` is set. The slot counts keep
//! the names the C++ engine's entrypoint read; the models default to the ones its configs named
//! (YOLO26 small and SCRFD 10G). What the C++ engine fixed in its configs is fixed here as
//! constants: the detectors' thresholds, the frame interval, the idle bound and the drain.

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

/// The read-only mounts the engine image carried.
const DEFAULT_MEDIA_ROOTS: &str = "/data/store:/data/source:/var/lib/openprocessor";
/// `objects.txt`'s `pre-cluster-threshold`.
pub const OBJECT_THRESHOLD: f32 = 0.25;
/// `faces_primary.txt`'s `pre-cluster-threshold`.
pub const FACE_THRESHOLD: f32 = 0.5;
/// `objects.txt`'s `interval`: frames the detectors skip between two runs.
pub const DETECTOR_INTERVAL: u32 = 1;
/// A call with no event taken by its client for this long is freed (`VE_IDLE_SECONDS`).
pub const IDLE: Duration = Duration::from_secs(600);
/// Grace for running videos on SIGTERM (`--drain-seconds`).
pub const DRAIN: Duration = Duration::from_secs(30);
/// Events a run may have in flight to its client.
pub const EVENT_QUEUE: usize = 8;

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
        Ok(Self {
            port,
            slots,
            fresh_slots,
            media_roots,
            object_model: read_model(&env, OBJECT_MODEL, "yolo26_small_trt")?,
            face_model: read_model(&env, FACE_MODEL, "scrfd_10g_bnkps_uint8")?,
        })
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
