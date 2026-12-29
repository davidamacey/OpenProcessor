//! The TensorRT executor of the networks (plan 09 sections 3 and 4): the engines a model's
//! repository folder holds, which of them may run, and the sessions that run them inside the frame
//! engine's process on its own streams and device memory.
//!
//! - [`engine_dir`]: finding a model's engines and refusing a stale one, naming the cause (section
//!   4.4), over [`engine_json`], the strict reader of `engine.json`.
//! - [`trunk`]: a deserialized engine as the trunk of a `gpu_nn` trunk session, checked against its
//!   record and bound by role.
//! - [`detect`]: the box detectors, pose, oriented-box and classification models: their tails,
//!   their lease, their run and the guard's `fp16_non_finite` refusal.
//! - [`faces`]: SCRFD and ArcFace: their empty tails, the compact read of the detector, their run.
//! - [`embed`], [`ocr`]: the one-output networks (the encoders, PP-OCR, the line reader): their
//!   tails, lease, run and placement.
//! - [`range`]: an engine whose one profile is a range of shapes (the PP-OCR networks): its plan,
//!   its per-shape trunk and the sessions made per shape on first use.
//! - [`device`]: the same on the card ([`device::TrtSessions`]).
//! - [`needed`]: the engines the settings need, for the build, and their status.
//! - [`TrtSide`]: what the executor's sessions ask of the TensorRT side, so the choice of executor
//!   is tested on the fake card.
//!
//! The families the TensorRT executor serves in this build are [`SERVED`]; the others run on `rust`
//! (the text towers have no engine).

pub mod detect;
pub mod device;
pub mod embed;
pub mod engine_dir;
pub mod engine_json;
pub mod faces;
pub mod needed;
pub mod ocr;
pub mod range;
pub(crate) mod strict_json;
#[cfg(test)]
mod tests;
pub mod trunk;

use std::path::Path;

use gpu_nn::net::fp16::Precision;
use gpu_runtime::{DeviceBackend, LoadContext, LoadError};

use self::embed::TrtRowsPlacement;
use self::engine_dir::{CurrentEngine, Expected, RECIPE_VERSION, Status, TRT_DIR, sha256_file};
use self::engine_json::ShapeRange;
use super::executor::{EngineState, TrtPlacement};
use super::families::{Family, Folder};
use super::rows::RowsRun;
use super::yolo::DetectRun;

/// The CUDA flavour of the TensorRT runtime the frame-engine image carries
/// (`tensorrt-cu13-libs`, `docker/frame-engine/cuda-pins.txt`): the library does not report it.
pub const TRT_CUDA: &str = "cu13";

/// The families the TensorRT executor runs in this build.
pub const SERVED: [Family; 7] = [
    Family::Yolo,
    Family::Faces,
    Family::Pe,
    Family::Clip,
    Family::Ocr,
    Family::Plate,
    Family::Reid,
];

/// The library and the card an engine must have been built for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrtHost {
    /// The opened library's version, `11.5.0.63`.
    pub version: String,
    /// `getInferLibVersion()`.
    pub lib_version: i64,
    /// [`TRT_CUDA`].
    pub cuda: String,
    /// The card's compute capability, `8.6`.
    pub compute_capability: String,
    /// The card's NVML name.
    pub card_name: String,
}

/// What the executor's sessions ask of the TensorRT side.
pub trait TrtSide<D: DeviceBackend>: Send + Sync + 'static {
    /// The library and card engines are checked against, or why no engine can run (the library
    /// did not open).
    ///
    /// # Errors
    ///
    /// The reason no engine can run.
    fn host(&self) -> Result<&TrtHost, String>;

    /// A YOLO network (a box detector, pose, oriented-box or classification model) on the engine
    /// `placement` names, serving its tails; an FP16 engine's flagged images fail their calls with
    /// `fp16_non_finite`.
    ///
    /// # Errors
    ///
    /// The load refusal: an over-budget lease, an engine that does not match its record.
    fn yolo(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        placement: &TrtPlacement,
    ) -> Result<Box<dyn DetectRun>, LoadError>;

    /// SCRFD or ArcFace on the engine `placement` names, serving its tails; an FP16 engine's
    /// flagged images fail their calls with `fp16_non_finite`.
    ///
    /// # Errors
    ///
    /// The load refusal: an over-budget lease, an engine that does not match its record.
    fn faces(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        placement: &TrtPlacement,
    ) -> Result<Box<dyn RowsRun>, LoadError>;

    /// A one-output network (an encoder, a PP-OCR network, the line reader) on the engine
    /// `placement` names.
    ///
    /// # Errors
    ///
    /// The load refusal: an over-budget lease, an engine that does not match its record.
    fn rows(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        placement: &TrtRowsPlacement,
    ) -> Result<Box<dyn RowsRun>, LoadError>;
}

/// The identity of a model's converted weights, as an engine records it.
struct Weights {
    version: i64,
    model_json_sha256: String,
    source_sha256: String,
    safetensors_sha256: String,
}

fn weights_of(dir: &Path) -> Result<Weights, String> {
    let manifest = dir.join("model.json");
    let (model_json_sha256, _) =
        sha256_file(&manifest).map_err(|e| format!("{}: {e}", manifest.display()))?;
    let text =
        std::fs::read_to_string(&manifest).map_err(|e| format!("{}: {e}", manifest.display()))?;
    let value: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", manifest.display()))?;
    let sha = |section: &str| {
        value[section]["sha256"]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| format!("{} names no {section}.sha256", manifest.display()))
    };
    let version = dir
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.parse::<i64>().ok())
        .ok_or_else(|| format!("{} is not a numbered version folder", dir.display()))?;
    Ok(Weights {
        version,
        model_json_sha256,
        source_sha256: sha("source")?,
        safetensors_sha256: sha("file")?,
    })
}

/// The precision's name in `engine.json`.
#[must_use]
pub fn precision_name(precision: Precision) -> &'static str {
    match precision {
        Precision::Fp16 => "fp16",
        Precision::Fp32 => "fp32",
    }
}

/// What an engine of model `name` (folder `at`) must be to serve `profiles` at `precision` on `host`.
///
/// # Errors
///
/// The model's `model.json` could not be read.
pub fn expected_of(
    host: &TrtHost,
    name: &str,
    at: &Folder,
    precision: Precision,
    profiles: &[ShapeRange],
) -> Result<Expected, String> {
    let w = weights_of(&at.dir)?;
    Ok(Expected {
        model: name.to_owned(),
        version: w.version,
        source_sha256: w.source_sha256,
        model_json_sha256: w.model_json_sha256,
        safetensors_sha256: w.safetensors_sha256,
        trt_version: host.version.clone(),
        trt_lib_version: host.lib_version,
        trt_cuda: host.cuda.clone(),
        compute_capability: host.compute_capability.clone(),
        card_name: host.card_name.clone(),
        precision: precision_name(precision).to_owned(),
        profiles: profiles.to_vec(),
        max_batch: at.max_batch,
        tf32: true,
        recipe: RECIPE_VERSION,
    })
}

/// A model's engine for what it is asked to serve now.
#[derive(Debug)]
pub struct Found {
    /// Current, missing or stale, with the refusal.
    pub state: EngineState,
    /// The current engine.
    pub current: Option<CurrentEngine>,
}

/// The engine of model `name` (folder `at`) that may serve `profiles` at `precision`, or why none
/// may: no library (`host` is the reason), an unreadable `model.json`, or the refusal of section
/// 4.4.
pub fn find_engine(
    host: Result<&TrtHost, String>,
    name: &str,
    at: &Folder,
    precision: Precision,
    profiles: &[ShapeRange],
) -> Found {
    let missing = |why: String| Found {
        state: EngineState::Missing(why),
        current: None,
    };
    let host = match host {
        Ok(host) => host,
        Err(why) => return missing(why),
    };
    let expected = match expected_of(host, name, at, precision, profiles) {
        Ok(expected) => expected,
        Err(why) => return missing(why),
    };
    match engine_dir::verdict(&at.dir.join(TRT_DIR), &expected) {
        Ok(current) => Found {
            state: EngineState::Current,
            current: Some(current),
        },
        Err(refusal) => Found {
            state: if refusal.status == Status::Missing {
                EngineState::Missing(refusal.to_string())
            } else {
                EngineState::Stale(refusal.to_string())
            },
            current: None,
        },
    }
}
