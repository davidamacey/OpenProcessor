//! What the tracker keeps and checks for appearance (`ReID`): one gallery per target, the rule that decides
//! which frames add to it, and the refusal of features the tracker cannot use.
//!
//! The documentation (Gst-nvtracker, `DeepStream` 9.2, "Object Re-ID" and "Trajectory Management"): each
//! target keeps a gallery of its recent features (`reidHistorySize`); the similarity of a detection is the
//! maximum cosine similarity over it; a target's features are extracted every `reidExtractionInterval`
//! frames, or only on its first frame when that is -1.

use crate::appearance::{AppearanceError, Feature, Gallery, GalleryRule};
use crate::config::ReidConfig;

/// Why a frame's features were refused (nothing was stepped).
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ReidInputError {
    /// There is not one entry (`None` where a detection has no feature) per detection.
    #[error("{features} features for {detections} detections: one entry per detection is needed")]
    Count {
        /// Detections in the frame.
        detections: usize,
        /// Entries given.
        features: usize,
    },
    /// The configuration has no appearance feature (`reidType: 0`) and a feature was given.
    #[error("a feature was given but the tracker's reidType is 0")]
    Off,
    /// A feature has another size than `reidFeatureSize`, or the gallery settings are unusable.
    #[error(transparent)]
    Feature(#[from] AppearanceError),
}

/// Why a frame stepped with features failed: the features, or the visual tracker.
#[derive(Debug, Clone, PartialEq)]
pub enum StepError<E> {
    /// See [`ReidInputError`].
    Input(ReidInputError),
    /// The visual tracker's own error.
    Visual(E),
}

/// Checks one frame's features against the configuration. Entries that are all `None` are always fine.
pub(super) fn check_features(
    reid: &ReidConfig,
    detections: usize,
    features: &[Option<Feature>],
) -> Result<(), ReidInputError> {
    if features.len() != detections {
        return Err(ReidInputError::Count {
            detections,
            features: features.len(),
        });
    }
    if features.iter().all(Option::is_none) {
        return Ok(());
    }
    if !reid.reid_type.is_on() {
        return Err(ReidInputError::Off);
    }
    // The gallery every target will build from these settings.
    Gallery::new(GalleryRule::Max, reid.history_size, reid.feature_size)?;
    for feature in features.iter().flatten() {
        if feature.dim() != reid.feature_size {
            return Err(AppearanceError::Dimension {
                expected: reid.feature_size,
                got: feature.dim(),
            }
            .into());
        }
    }
    Ok(())
}

/// One target's appearance memory.
#[derive(Debug)]
pub(super) struct TargetReid {
    gallery: Gallery,
    /// The detector frame the gallery last took a feature on.
    last_extraction: Option<u64>,
    /// The feature taken on the frame being stepped, for the output.
    extracted: Option<Feature>,
}

impl TargetReid {
    /// An empty memory, or `None` when the configuration has no appearance feature (or its gallery
    /// settings are unusable, which a frame with features refuses before any target is built).
    pub(super) fn new(reid: &ReidConfig) -> Option<Self> {
        if !reid.reid_type.is_on() {
            return None;
        }
        let gallery = Gallery::new(GalleryRule::Max, reid.history_size, reid.feature_size).ok()?;
        Some(Self {
            gallery,
            last_extraction: None,
            extracted: None,
        })
    }

    /// The similarity of a detection's feature to this target.
    pub(super) fn similarity(&self, feature: &Feature) -> Option<f32> {
        self.gallery.similarity(feature)
    }

    /// Starts a frame: nothing is extracted yet.
    pub(super) fn begin_frame(&mut self) {
        self.extracted = None;
    }

    /// The target was matched to a detection with `feature` on detector frame `frame`: the gallery takes it
    /// when `interval` (`reidExtractionInterval`) says this frame is due.
    pub(super) fn offer(&mut self, frame: u64, feature: &Feature, interval: i32) {
        let due = if interval < 0 {
            self.gallery.is_empty()
        } else {
            self.last_extraction
                .is_none_or(|last| frame.saturating_sub(last) > u64::from(interval.unsigned_abs()))
        };
        // The feature's size was checked against the gallery's, so a push cannot fail.
        if due && self.gallery.push(frame, feature.clone()).is_ok() {
            self.last_extraction = Some(frame);
            self.extracted = Some(feature.clone());
        }
    }

    /// The feature taken on this frame.
    pub(super) fn extracted(&self) -> Option<&Feature> {
        self.extracted.as_ref()
    }

    /// The gallery, for the tracklet a lost target leaves.
    pub(super) fn gallery(&self) -> &Gallery {
        &self.gallery
    }

    /// Folds the gallery of a tracklet this target was re-associated with into its own.
    pub(super) fn absorb(&mut self, other: Gallery) {
        // Both galleries are made from one configuration, so they agree; a mismatch cannot occur.
        let _ = self.gallery.merge(other);
    }

    /// The target's track vector (see `Gallery::summary`).
    pub(super) fn summary(&self) -> Option<Feature> {
        self.gallery.summary()
    }
}
