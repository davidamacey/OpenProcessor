//! What a model is called in an answer: its class names and the revision of its weights. A class
//! number never leaves the engine.
//!
//! The revision is that of the `model.json` of the newest version folder, the file the engine loads
//! the model from. The names are those of the `labels.txt` beside the version folders, the file the
//! product names classes from (`src/utils/class_names.py`): promoting a trained model writes the
//! project's own names there, and `model.json` keeps what the weights were saved with. Only a model
//! with no `labels.txt` is named by its manifest.

use std::collections::HashMap;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};

use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1 as pb;
use yolors::manifest::Manifest;

use crate::photo::derived_files::sha256_hex;
use crate::video::models::{ModelFactsError, latest_version};

/// The key points of a 17-point pose model, in the model's order (the COCO person key points). No
/// manifest names them; a model with another count has unnamed points.
pub const COCO_KEYPOINTS: [&str; 17] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
];

/// The task of a manifest that names none: the `YOLOv5` graphs, which are detectors.
const DETECT: &str = "detect";

/// One class name a line, in the order of the class numbers.
const CLASS_FILE: &str = "labels.txt";

/// Hexadecimal characters of a revision: a whole SHA-256.
const REVISION_CHARS: usize = 64;

/// Why a model cannot be named.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LabelsError {
    /// The model has no version folder, or the name is no model name.
    #[error(transparent)]
    Folder(#[from] ModelFactsError),
    /// The manifest is unreadable, unverified or not a model's.
    #[error("{0}")]
    Manifest(String),
    /// The class name file exists and cannot be read.
    #[error("{0}")]
    ClassFile(String),
    /// No class has a name.
    #[error("{0} has no class name")]
    NoNames(String),
}

impl LabelsError {
    /// What a caller is told.
    pub const REASON: Reason = Reason::ModelNotInstalled;
}

/// The manifest text of the newest version of `model` and its content hash.
fn installed(root: &Path, model: &str) -> Result<(String, String), LabelsError> {
    let folder = latest_version(root, model)?;
    let text = gpu_runtime::manifest::read_text(&folder)
        .map_err(|e| LabelsError::Manifest(format!("{model}: {e}")))?;
    let revision = sha256_hex(&text, REVISION_CHARS);
    Ok((text, revision))
}

/// The name and revision of any model of the repository at `root`, whatever its family. Reads
/// files: call it off the async workers.
///
/// # Errors
///
/// [`LabelsError`] when the model has no readable manifest.
pub fn model_ref(root: &Path, model: &str) -> Result<pb::ModelRef, LabelsError> {
    let (_, revision) = installed(root, model)?;
    Ok(pb::ModelRef {
        name: model.to_owned(),
        revision,
    })
}

/// The text of the model's class name file; `None` for a model without one.
fn class_file(folder: &Path) -> Result<Option<String>, LabelsError> {
    let path = folder.join(CLASS_FILE);
    match std::fs::read_to_string(&path) {
        Ok(text) => Ok(Some(text)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(LabelsError::ClassFile(format!("{}: {e}", path.display()))),
    }
}

/// The class names of one revision of a model.
#[derive(Debug, PartialEq, Eq)]
pub struct Labels {
    model: String,
    revision: String,
    task: String,
    /// The class name file the names were read from.
    class_file: Option<String>,
    names: Vec<String>,
}

/// The last names read of each model folder; a new manifest or class name file replaces its entry.
fn cache() -> MutexGuard<'static, HashMap<PathBuf, Arc<Labels>>> {
    static CACHE: LazyLock<Mutex<HashMap<PathBuf, Arc<Labels>>>> = LazyLock::new(Mutex::default);
    CACHE.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Labels {
    /// The names of the newest version of `model` under `root`. Both files are read on every call, so
    /// an upload or a promotion is seen, and parsed only when one changed. Reads files: call it off the
    /// async workers.
    ///
    /// # Errors
    ///
    /// [`LabelsError`] when the model has no verified detector-family manifest, its class name file
    /// cannot be read, or no class has a name.
    pub fn of(root: &Path, model: &str) -> Result<Arc<Self>, LabelsError> {
        let (text, revision) = installed(root, model)?;
        let folder = root.join(model);
        let class_file = class_file(&folder)?;
        let held = cache().get(&folder).cloned();
        if let Some(labels) =
            held.filter(|labels| labels.revision == revision && labels.class_file == class_file)
        {
            return Ok(labels);
        }
        let manifest =
            Manifest::parse(&text).map_err(|e| LabelsError::Manifest(format!("{model}: {e}")))?;
        let names = class_file.as_ref().map_or(manifest.class_names, |text| {
            text.lines().map(|line| line.trim().to_owned()).collect()
        });
        if names.iter().all(String::is_empty) {
            return Err(LabelsError::NoNames(model.to_owned()));
        }
        let labels = Arc::new(Self {
            model: model.to_owned(),
            revision,
            task: manifest.task.unwrap_or_else(|| DETECT.to_owned()),
            class_file,
            names,
        });
        cache().insert(folder, Arc::clone(&labels));
        Ok(labels)
    }

    /// The name of class number `class`; `None` when the model gives it none.
    pub fn name(&self, class: i32) -> Option<&str> {
        let name = self.names.get(usize::try_from(class).ok()?)?;
        (!name.is_empty()).then_some(name.as_str())
    }

    /// What the model does, as its manifest says it: `detect`, `pose`, `classify`, `segment` or `obb`.
    pub fn task(&self) -> &str {
        &self.task
    }

    /// Every class name the model gives, in the order of the class numbers.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.names
            .iter()
            .map(String::as_str)
            .filter(|name| !name.is_empty())
    }

    /// The numbers of the classes called one of `names`: what a plan names a class by.
    pub fn numbers(&self, names: &[String]) -> impl Iterator<Item = u32> {
        self.names
            .iter()
            .zip(0..)
            .filter(|&(name, _)| !name.is_empty() && names.contains(name))
            .map(|(_, number)| number)
    }

    /// Whether the model has a class of this name.
    pub fn has(&self, name: &str) -> bool {
        !name.is_empty() && self.names.iter().any(|known| known == name)
    }

    /// The model as an answer names it.
    pub fn model_ref(&self) -> pb::ModelRef {
        pb::ModelRef {
            name: self.model.clone(),
            revision: self.revision.clone(),
        }
    }
}
