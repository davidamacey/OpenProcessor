//! Which engines the engine's settings need, and whether each is current (plan 09 section 4.3):
//! `op-frame-engine engines needed` prints one request line per engine for the build
//! (`export/trt/build_engines.py --needed`), and `op-frame-engine engines check` the status of each.
//! One source of truth: the build never re-derives the families, shapes or batch sizes.
//!
//! A request line is the JSON object `{"model", "version", "family", "precision", "profiles",
//! "max_batch", "opt_batch", "required"}`, each profile `{"min": [h, w], "opt": [h, w], "max": [h, w]}` (a fixed
//! shape is the range with the three equal; the OCR networks ask for one true range each, plan 29
//! section 3.2), written as Python's `json.dumps` writes it (the accepted lines of
//! `tests/golden/engines_needed_cases.json` are this writer's output, byte for byte). `auto`
//! precision asks for an FP16 and an FP32 engine, so the engine of either resolution is built
//! whatever card the build runs on; a named precision asks for its engine only (one precision per
//! loaded model: no FP32 engine is kept to rerun a flagged image on). That holds
//! for every family: the detectors (`OP_FRAME_ENGINE_YOLO_PRECISION`), the face networks
//! (`..._FACES_PRECISION`), the image encoders (`..._ENCODER_PRECISION`) and the OCR networks
//! with the plate reader (`..._OCR_PRECISION`). `required` is true when the settings name `tensorrt`
//! for the model's family: the engine then refuses the model without the engine, where `auto` serves
//! it on `rust` (the build treats a failed engine of a person's model by that flag).
//!
//! The running engine answers the lines of one model at `GET /engines/needed?model=<name>` on its
//! metrics port ([`NeedsSource`]): a job that places a model (an upload, a promote) asks there and
//! hands the lines to the same build.

use std::fs;
use std::path::{Path, PathBuf};

use gpu_nn::net::fp16::Precision;
use yolors::arch::Task;

use super::device::host_of;
use super::embed::{self, Rows, Serving};
use super::engine_dir::{CurrentEngine, verdict};
use super::engine_json::{ShapeRange, fixed_profiles};
use super::{SERVED, TrtHost, expected_of, precision_name};
use crate::engine::native::default_ocr_shapes;
use crate::models::config::{NativeSettings, PrecisionChoice};
use crate::models::executor::{Executor, ExecutorChoice, verdict as family_verdict};
use crate::models::faces::{self, manifest_hw};
use crate::models::families::{Family, Folder, detector_shapes};
use crate::models::rows_precision::{AUTO_TABLE, Switch, TextSwitches};
use crate::models::yolo::{has_tensorrt_form, planned_shapes};
use crate::repository::{ServingConfig, read_config, versions};

/// One engine the settings need.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Needed {
    /// The repository name.
    pub model: String,
    /// The version served (the highest).
    pub version: u64,
    /// The family.
    pub family: Family,
    /// The engine's precision.
    pub precision: Precision,
    /// Every optimisation profile of the engine: a range of input shapes `(height, width)`.
    pub profiles: Vec<ShapeRange>,
    /// The largest batch.
    pub max_batch: usize,
    /// The batch the tactics are tuned for: the largest preferred size, else the largest.
    pub opt_batch: usize,
    /// The settings name `tensorrt` for the family: without this engine the model is refused (under
    /// `auto` it is served on `rust`).
    pub required: bool,
    /// `<repository>/<model>/<version>`.
    pub dir: PathBuf,
}

impl Needed {
    /// The request line.
    #[must_use]
    pub fn line(&self) -> String {
        let pair = |(h, w): (usize, usize)| format!("[{h}, {w}]");
        let profiles: Vec<String> = self
            .profiles
            .iter()
            .map(|p| {
                format!(
                    "{{\"min\": {}, \"opt\": {}, \"max\": {}}}",
                    pair(p.min),
                    pair(p.opt),
                    pair(p.max)
                )
            })
            .collect();
        format!(
            "{{\"model\": \"{}\", \"version\": {}, \"family\": \"{}\", \"precision\": \"{}\", \"profiles\": [{}], \"max_batch\": {}, \"opt_batch\": {}, \"required\": {}}}",
            self.model,
            self.version,
            self.family.name(),
            precision_name(self.precision),
            profiles.join(", "),
            self.max_batch,
            self.opt_batch,
            self.required
        )
    }
}

/// The precisions a family's engines are built at for `choice`: both under `auto` (either
/// resolution), the named one otherwise. A text network whose value of the `[auto]` table on this executor
/// (`switch`) is `fp32` is never served at FP16 under `auto`, so it has no FP16 engine unless `fp16` names it:
/// the engine is built once the value is `evidence`.
fn precisions(choice: PrecisionChoice, switch: Option<Switch>) -> &'static [Precision] {
    match choice {
        PrecisionChoice::Fp32 => &[Precision::Fp32],
        PrecisionChoice::Auto if switch == Some(Switch::Fp32) => &[Precision::Fp32],
        PrecisionChoice::Auto => &[Precision::Fp16, Precision::Fp32],
        PrecisionChoice::Fp16 => &[Precision::Fp16],
    }
}

fn architecture(dir: &Path) -> Result<String, String> {
    let path = dir.join("model.json");
    let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str::<serde_json::Value>(&text)
        .ok()
        .and_then(|v| v.get("architecture")?.as_str().map(str::to_owned))
        .ok_or_else(|| format!("{} names no architecture", path.display()))
}

/// What the TensorRT executor serves of a model: its profiles, the setting that chooses the
/// precisions of its engines and, for the one-network families, what its rows are.
type Served = (Vec<ShapeRange>, PrecisionChoice, Option<Rows>);

/// The profiles `family`'s model (`manifest` its `model.json` text, `architecture` its
/// `architecture`, `config` its serving config) is served by, and the precision setting that
/// chooses its engines: one fixed profile per input shape (photos and video share the detectors'
/// shape set, which a YOLO network has only for the tasks of [`planned_shapes`]; an oriented-box
/// model and the face recogniser serve their one), one range for each OCR network. The encoders and the OCR networks take the precision of their own
/// settings, as the detectors and the face networks do. `None` for a model the executor builds no
/// engine of (a text tower, a YOLO classifier or segmentation network, a landmark model).
fn served_shapes(
    family: Family,
    (architecture, manifest): (&str, &str),
    config: &ServingConfig,
    settings: &NativeSettings,
) -> Result<Option<Served>, String> {
    match family {
        Family::Yolo => {
            let m = yolors::manifest::Manifest::parse(manifest).map_err(|e| e.to_string())?;
            let own = m.input_hw().map_err(|e| e.to_string())?;
            let task = Task::parse(m.task.as_deref().unwrap_or("")).map_err(|e| e.to_string())?;
            if !has_tensorrt_form(task) {
                return Ok(None);
            }
            Ok(Some((
                fixed_profiles(&planned_shapes(task, own, true)),
                settings.yolo_precision,
                None,
            )))
        }
        Family::Faces if !faces::has_tensorrt_form(architecture) => Ok(None),
        Family::Faces => {
            let m = faces_rs::manifest::Manifest::parse(manifest).map_err(|e| e.to_string())?;
            let own = manifest_hw(&m).map_err(|e| e.to_string())?;
            let detector = m.architecture == "scrfd";
            Ok(Some((
                fixed_profiles(&detector_shapes(own, detector)),
                settings.faces_precision,
                None,
            )))
        }
        // no engine recipe builds a reid network's engine until the owner picks weights (plan 14
        // TK6b); a repository model of it is served from an engine placed beside it, or refused
        Family::Reid => Ok(None),
        Family::Pe | Family::Clip | Family::Ocr | Family::Plate => {
            let choice = settings
                .rows_precisions()
                .of(family)
                .ok_or_else(|| format!("{} has no rows precision setting", family.name()))?;
            Ok(
                embed::serving(family, architecture, config, &default_ocr_shapes())?
                    .map(|Serving { kind, profiles, .. }| (profiles, choice, Some(kind))),
            )
        }
    }
}

/// The engines model `name` of the repository at `root` needs under `settings`; none for a family
/// the TensorRT executor does not serve or the settings keep on `rust`.
///
/// # Errors
///
/// The model's folder, config or manifest cannot be read.
pub fn needed_for(
    root: &Path,
    name: &str,
    settings: &NativeSettings,
) -> Result<Vec<Needed>, String> {
    needed_with(root, name, settings, AUTO_TABLE)
}

/// [`needed_for`] with `switches` as the values of the `[auto]` table.
fn needed_with(
    root: &Path,
    name: &str,
    settings: &NativeSettings,
    switches: TextSwitches,
) -> Result<Vec<Needed>, String> {
    let dir = root.join(name);
    let config = read_config(&dir, name).map_err(|e| e.to_string())?;
    let batcher = config.batcher().map_err(|e| format!("{name}: {e}"))?;
    let version = versions(&dir)
        .last()
        .copied()
        .ok_or_else(|| format!("{name}: no version directory beside config.pbtxt"))?;
    let version_dir = dir.join(version.to_string());
    let architecture = architecture(&version_dir)?;
    let Some(family) = Family::of_architecture(&architecture) else {
        return Ok(Vec::new());
    };
    let choice = settings.executor.of(family);
    let skipped = choice == ExecutorChoice::Rust
        || (choice == ExecutorChoice::Auto && family_verdict(family) == Executor::Rust);
    if skipped || !SERVED.contains(&family) {
        return Ok(Vec::new());
    }
    let text =
        fs::read_to_string(version_dir.join("model.json")).map_err(|e| format!("{name}: {e}"))?;
    let Some((profiles, setting, kind)) =
        served_shapes(family, (&architecture, &text), &config, settings)
            .map_err(|e| format!("{name}: {e}"))?
    else {
        return Ok(Vec::new());
    };
    let required = choice == ExecutorChoice::TensorRt;
    let max_batch = batcher.max_batch as usize;
    let opt_batch = batcher
        .preferred_batch_sizes
        .iter()
        .map(|b| *b as usize)
        .filter(|b| *b <= max_batch)
        .max()
        .unwrap_or(max_batch);
    Ok(
        precisions(setting, kind.and_then(|k| k.auto_switch(switches)))
            .iter()
            .map(|&precision| Needed {
                model: name.to_owned(),
                version,
                family,
                precision,
                profiles: profiles.clone(),
                max_batch,
                opt_batch,
                required,
                dir: version_dir.clone(),
            })
            .collect(),
    )
}

/// The models of the repository at `root`: every folder with a `config.pbtxt`, by name.
#[must_use]
pub fn every_model(root: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().join("config.pbtxt").is_file())
        .filter_map(|e| e.file_name().to_str().map(str::to_owned))
        .collect();
    names.sort();
    names
}

/// The default models the project does not publish: the user supplies the source file
/// (`<model cache>/pytorch_models/<model>/<model>.pt` or `.onnx`, `export/model_sources.py`), and an
/// install without one has the model's config and no weights. Plate finding then stays off
/// (`system_capabilities.plate_text_status_of`); no other model may be missing its weights
/// without stopping the list.
pub const USER_SUPPLIED: [&str; 1] = ["plate_detector"];

/// What the engines of a repository need, and the supplied models left out.
#[derive(Debug, Default)]
pub struct Needs {
    /// Every engine the settings need.
    pub engines: Vec<Needed>,
    /// One sentence for each user-supplied model that has no weights, so no engine is requested.
    pub unsupplied: Vec<String>,
    /// The models of the repository left out because no version of them is installed.
    pub not_installed: Vec<String>,
}

/// Why `name` is left out of the list: a user-supplied model whose newest version holds no weights
/// file. `None` for every other model, or a supplied one that is installed.
fn unsupplied(root: &Path, name: &str) -> Option<String> {
    if !USER_SUPPLIED.contains(&name) {
        return None;
    }
    let dir = root.join(name);
    let weights = versions(&dir)
        .last()
        .map(|v| dir.join(v.to_string()).join("model.safetensors"));
    if weights.is_some_and(|w| fs::metadata(w).is_ok_and(|m| m.len() > 0)) {
        return None;
    }
    Some(format!(
        "{name}: no engine is requested: the model is the project's own and is not published, and no weights are installed; \
         put a one-class detector at <model cache>/pytorch_models/{name}/{name}.pt (or {name}.onnx), then run \
         `./openprocessor models install --only {name}`; plate finding stays off until then"
    ))
}

/// Whether the repository at `root` holds the weights of `name`: the seed puts the `config.pbtxt` of
/// every model there, and an install adds the version folder of the models whose weights it installed.
/// A newest version with no `model.json` holds no weights the engine reads: a detector uploaded or
/// promoted in 0.7.0 keeps only its old engine file there until the upgrade converts it again
/// (`export/convert_legacy.py`), which then builds its engines.
fn installed(root: &Path, name: &str) -> bool {
    let dir = root.join(name);
    versions(&dir)
        .last()
        .is_some_and(|v| dir.join(v.to_string()).join("model.json").is_file())
}

/// Every engine the models of `root` need under `settings`: the models of the start list
/// (`OP_FRAME_ENGINE_PRELOAD`), or with `all` every installed model of the repository; none, and
/// nothing read, when every family runs on `rust`. A user-supplied model without weights is named
/// in [`Needs::unsupplied`] and asks for no engine. With `all`, a model that has its config and no
/// version folder is not installed on this machine (the faces, a second encoder or the FP32 pair
/// no group installs): it is named in [`Needs::not_installed`] and asks for none. A model the start
/// list names must have its files, so it stops the list.
///
/// # Errors
///
/// A model's folder, config or manifest cannot be read.
pub fn needed(root: &Path, settings: &NativeSettings, all: bool) -> Result<Needs, String> {
    let mut out = Needs::default();
    if !settings.executor.may_use_tensorrt() {
        return Ok(out);
    }
    let names = if all {
        every_model(root)
    } else {
        settings.preload.clone()
    };
    for name in &names {
        if let Some(why) = unsupplied(root, name) {
            out.unsupplied.push(why);
            continue;
        }
        if all && !installed(root, name) {
            out.not_installed.push(name.clone());
            continue;
        }
        out.engines.extend(needed_for(root, name, settings)?);
    }
    Ok(out)
}

/// The path of the running engine's answer to `engines needed` for one model.
pub const NEEDED_PATH: &str = "/engines/needed";

/// The repository and the settings the running engine answers [`NEEDED_PATH`] from: the lines
/// `engines needed --all` prints for one model, so a job that places a model builds the engines the
/// engine will ask for, from the same settings it loads the model with.
#[derive(Debug, Clone)]
pub struct NeedsSource {
    /// The model repository.
    pub root: PathBuf,
    /// The engine's settings.
    pub settings: NativeSettings,
}

/// An answer of [`NeedsSource::answer`]: the HTTP status and the body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Answer {
    /// 200, 400 (no or a bad model name), 404 (no such model) or 500 (its files cannot be read).
    pub status: u16,
    /// The request lines (one per line, none when no engine is needed), or the sentence of a refusal.
    pub body: String,
}

impl NeedsSource {
    /// The answer to the query string `query` (`model=<name>`; a model name needs no escaping).
    #[must_use]
    pub fn answer(&self, query: Option<&str>) -> Answer {
        let refuse = |status, body: String| Answer { status, body };
        let name = query
            .into_iter()
            .flat_map(|q| q.split('&'))
            .find_map(|pair| pair.strip_prefix("model="));
        let Some(name) = name.filter(|n| crate::models::config::valid_name(n)) else {
            return refuse(
                400,
                "ask for one model: ?model=<repository name>".to_owned(),
            );
        };
        if !self.root.join(name).join("config.pbtxt").is_file() {
            return refuse(404, format!("{name}: no such model in the repository"));
        }
        let wanted = if self.settings.executor.may_use_tensorrt() && installed(&self.root, name) {
            needed_for(&self.root, name, &self.settings)
        } else {
            Ok(Vec::new())
        };
        match wanted {
            Ok(engines) => Answer {
                status: 200,
                body: engines.iter().map(|n| n.line() + "\n").collect(),
            },
            Err(why) => refuse(500, why),
        }
    }
}

/// The library of `settings` and card 0 of this process (as `CUDA_VISIBLE_DEVICES` numbers it),
/// read through NVML: what `engines check` holds the engines to.
///
/// # Errors
///
/// The library does not open, or the card cannot be identified.
pub fn host(settings: &NativeSettings) -> Result<TrtHost, String> {
    let library = gpu_trt::Library::open(&settings.trt_lib_dir).map_err(|e| e.to_string())?;
    let selected = gpu_runtime::DeviceSelection::new(0)
        .resolve_system()
        .map_err(|e| format!("card 0: {e}"))?;
    let identity = gpu_runtime::GpuIdentity::of_system(&selected.card().uuid)?;
    Ok(host_of(
        gpu_trt::TrtApi::version(&library),
        identity.compute_capability,
        identity.name,
    ))
}

/// The status line of one needed engine and whether it is current.
#[must_use]
pub fn check_line(needed: &Needed, host: Result<&TrtHost, String>) -> (String, bool) {
    let head = format!(
        "\"model\": \"{}\", \"precision\": \"{}\"",
        needed.model,
        precision_name(needed.precision)
    );
    let at = Folder {
        dir: needed.dir.clone(),
        max_batch: needed.max_batch,
    };
    let found: Result<CurrentEngine, (String, String)> = host
        .map_err(|why| ("missing".to_owned(), why))
        .and_then(|host| {
            expected_of(host, &needed.model, &at, needed.precision, &needed.profiles)
                .map_err(|why| ("missing".to_owned(), why))
        })
        .and_then(|expected| {
            verdict(&at.dir.join(super::engine_dir::TRT_DIR), &expected)
                .map_err(|r| (r.status.name().to_owned(), r.to_string()))
        });
    match found {
        Ok(current) => {
            let key = current.record.key;
            (
                format!("{{{head}, \"status\": \"current\", \"key\": \"{key}\"}}"),
                true,
            )
        }
        Err((status, reason)) => {
            let reason = serde_json::to_string(&reason).unwrap_or_default();
            (
                format!("{{{head}, \"status\": \"{status}\", \"reason\": {reason}}}"),
                false,
            )
        }
    }
}

#[cfg(test)]
mod tests;
