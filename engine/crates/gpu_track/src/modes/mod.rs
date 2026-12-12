//! Association modes beyond the `NvSORT` cascade, each a tracker of its own over the shared parts
//! ([`crate::kalman`], [`crate::lifecycle`], [`crate::appearance`], [`crate::ids`], [`crate::lap`])
//! (plan 14 section 4.5):
//!
//! - [`deepsort`]: the `NvDeepSORT`-equivalent, the cascade with a Mahalanobis gate and an appearance term;
//! - [`bytetrack`]: `ByteTrack`, two passes (confident then weak detections) and optimal assignment;
//! - [`botsort`]: `BoT-SORT`, `ByteTrack`'s passes with a fused overlap and appearance cost.
//!
//! They report through [`crate::sort::FrameResult`] like [`crate::sort::SortTracker`], and take the
//! video's [`crate::ids::IdSource`], so trackers of several class groups never share an id.

mod core;
mod two_stage;

pub mod botsort;
pub mod bytetrack;
pub mod deepsort;

use crate::appearance::{AppearanceError, Feature};
use crate::lap::LapError;
use crate::sort::{Detection, FrameResult};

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

/// A mode that takes one appearance feature per detection ([`deepsort::DeepSort`], [`botsort::BotSort`]).
pub trait FeatureTracker {
    /// One frame on which only some detectors ran: `ran` says, per class, whether a detector of that
    /// class ran. A target of a class none ran on is handled as on a skipped frame (nothing is
    /// associated, nothing ages). `features` has one entry per detection, `None` where the crop gave none.
    ///
    /// # Errors
    /// [`ModeError::FeatureCount`] for a features slice of another length, [`ModeError::Feature`] for a
    /// feature of another size than the mode's, and the mode's own refusals.
    fn step_classes(
        &mut self,
        detections: &[Detection],
        features: &[Option<Feature>],
        ran: impl Fn(i32) -> bool,
    ) -> Result<FrameResult, ModeError>;

    /// One frame the detector ran on, every class.
    ///
    /// # Errors
    /// As [`Self::step_classes`].
    fn step(
        &mut self,
        detections: &[Detection],
        features: &[Option<Feature>],
    ) -> Result<FrameResult, ModeError> {
        self.step_classes(detections, features, |_| true)
    }
}

fn check_features<T>(detections: &[T], features: &[Option<Feature>]) -> Result<(), ModeError> {
    if detections.len() == features.len() {
        Ok(())
    } else {
        Err(ModeError::FeatureCount {
            detections: detections.len(),
            features: features.len(),
        })
    }
}
