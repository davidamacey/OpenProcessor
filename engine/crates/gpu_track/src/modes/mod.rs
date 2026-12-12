//! Association modes beyond the `NvSORT` cascade, each a tracker of its own over the shared parts
//! ([`crate::kalman`], [`crate::lifecycle`], [`crate::appearance`], [`crate::ids`], [`crate::lap`])
//! (plan 14 section 4.5):
//!
//! - [`bytetrack`]: `ByteTrack`, two passes (confident then weak detections) and optimal assignment;
//!
//! They report through [`crate::sort::FrameResult`] like [`crate::sort::SortTracker`], and take the
//! video's [`crate::ids::IdSource`], so trackers of several class groups never share an id.

mod core;
mod two_stage;

pub mod bytetrack;

use crate::appearance::AppearanceError;
use crate::lap::LapError;

/// Why a mode refused its settings or a frame.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ModeError {
    /// A setting is outside what the mode can run.
    #[error("invalid setting: {0}")]
    Setting(&'static str),
    /// A detection's feature does not fit the gallery.
    #[error(transparent)]
    Feature(#[from] AppearanceError),
    /// The assignment refused its input.
    #[error(transparent)]
    Assignment(#[from] LapError),
    /// `features` must have one entry per detection.
    #[error("{features} features for {detections} detections")]
    FeatureCount {
        /// Detections in the frame.
        detections: usize,
        /// Entries in the features slice.
        features: usize,
    },
    /// A feature was given to a mode that has no appearance term.
    #[error("this mode has no appearance term, but a detection came with a feature")]
    UnexpectedFeature,
}
