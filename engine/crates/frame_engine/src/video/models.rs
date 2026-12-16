//! What the service reads of its two detectors before it serves: the object detector's class
//! names and input size, and the face detector's input size, from the `model.json` of the latest
//! version directory of each, the file the in-process families load them from.

use std::path::{Path, PathBuf};

/// What a detector's manifest tells the analyser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectorFacts {
    /// Side of the square input.
    pub input_size: u32,
    /// The class names in index order (empty for the face detector).
    pub labels: Vec<String>,
    /// The version folder the facts were read from.
    pub version: PathBuf,
}

/// Why a detector's facts could not be read.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ModelFactsError {
    /// The model has no version folder with a manifest.
    #[error("{0}")]
    Missing(String),
    /// The manifest is unreadable or not a model of this kind.
    #[error("{0}")]
    Invalid(String),
    /// The manifest is a model of another task than detect (segment, pose, classify, obb).
    #[error("{0}")]
    NotDetect(String),
}

/// The manifest task of a detector.
const DETECT: &str = "detect";

/// The newest numeric version folder of `<root>/<name>`; `name` is one folder of the repository,
/// so a request cannot name a path outside it.
pub(super) fn latest_version(root: &Path, name: &str) -> Result<PathBuf, ModelFactsError> {
    if name.is_empty() || name.starts_with('.') || name.contains(['/', '\\', '\0']) {
        return Err(ModelFactsError::Invalid(format!(
            "{name:?} is not a model name"
        )));
    }
    let dir = root.join(name);
    let newest = std::fs::read_dir(&dir)
        .map_err(|e| ModelFactsError::Missing(format!("{}: {e}", dir.display())))?
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| Some((e.file_name().to_str()?.parse::<u64>().ok()?, e.path())))
        .max_by_key(|(version, _)| *version);
    newest.map(|(_, path)| path).ok_or_else(|| {
        ModelFactsError::Missing(format!(
            "{}: no version folder with model.json",
            dir.display()
        ))
    })
}

fn square(height: usize, width: usize, name: &str) -> Result<u32, ModelFactsError> {
    match (u32::try_from(height), u32::try_from(width)) {
        (Ok(h), Ok(w)) if h == w && h > 0 => Ok(h),
        _ => Err(ModelFactsError::Invalid(format!(
            "{name}: input {height}x{width} is not a square the letterbox fits"
        ))),
    }
}

/// The object detector `name` of the repository at `root`.
///
/// # Errors
///
/// [`ModelFactsError`] when the model has no manifest, it is not a YOLO detector manifest (a
/// manifest of another task is [`ModelFactsError::NotDetect`]; one with no task is a detector, as
/// the model loader reads it), or its input is not square.
pub fn object_detector(root: &Path, name: &str) -> Result<DetectorFacts, ModelFactsError> {
    let folder = latest_version(root, name)?;
    let manifest = yolors::manifest::Manifest::read(&folder)
        .map_err(|e| ModelFactsError::Invalid(format!("{name}: {e}")))?;
    if let Some(task) = manifest.task.as_deref().filter(|t| *t != DETECT) {
        return Err(ModelFactsError::NotDetect(format!(
            "{name} is a {task} model, not a detector"
        )));
    }
    let (h, w) = manifest
        .input_hw()
        .map_err(|e| ModelFactsError::Invalid(format!("{name}: {e}")))?;
    if manifest.class_names.is_empty() {
        return Err(ModelFactsError::Invalid(format!("{name}: no class names")));
    }
    Ok(DetectorFacts {
        input_size: square(h, w, name)?,
        labels: manifest.class_names,
        version: folder,
    })
}

/// The face detector `name` of the repository at `root`.
///
/// # Errors
///
/// As [`object_detector`], for a SCRFD manifest.
pub fn face_detector(root: &Path, name: &str) -> Result<DetectorFacts, ModelFactsError> {
    let folder = latest_version(root, name)?;
    let manifest = faces_rs::manifest::Manifest::read(&folder)
        .map_err(|e| ModelFactsError::Invalid(format!("{name}: {e}")))?;
    let [3, h, w] = manifest.input_shape.as_slice() else {
        return Err(ModelFactsError::Invalid(format!(
            "{name}: input_shape {:?} is not [3, h, w]",
            manifest.input_shape
        )));
    };
    Ok(DetectorFacts {
        input_size: square(*h, *w, name)?,
        labels: Vec::new(),
        version: folder,
    })
}

#[cfg(test)]
mod tests;
