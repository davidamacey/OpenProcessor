//! How a track's appearance vector is made (plan 14 section 4.8): per class, which source the
//! vector of a track of that class comes from and the served model whose space it is in.
//!
//! The vector of a track is in the space of the library's crop encoder (the profile's
//! `crop_encoder`), so it is comparable with a photo's box vectors. A group whose appearance
//! encoder is that crop encoder cut by the box rule has the track vector for free: the summary of
//! its gallery. Any other group with an encoder has the engine make the vector with the crop
//! encoder itself, on the frames the track's best box improves. A group with no encoder, no
//! feature output or a face class has none.

use std::collections::BTreeMap;

/// Where a track's vector comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorSource {
    /// The tracker's gallery summary of the target (its appearance features are the search
    /// features).
    Gallery,
    /// A crop of the track's best box through the crop encoder.
    CropEncoder,
}

/// The vector rule of one class.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorRule {
    /// Where the vector comes from.
    pub source: VectorSource,
    /// The served model that makes it: the vector's `appearance_model`.
    pub model: String,
}

/// The vector rule of each class of a video, by class name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrackVectors(BTreeMap<String, VectorRule>);

impl TrackVectors {
    /// A plan from `(class name, rule)` pairs.
    #[must_use]
    pub fn new(rules: impl IntoIterator<Item = (String, VectorRule)>) -> Self {
        Self(rules.into_iter().collect())
    }

    /// The rule of a class, when its tracks have a vector.
    #[must_use]
    pub fn of(&self, class_name: &str) -> Option<&VectorRule> {
        self.0.get(class_name)
    }
}
