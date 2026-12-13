//! Appearance (`ReID`) features and the per-target gallery (plan 14 section 4.2).
//!
//! Written from NVIDIA's Gst-nvtracker documentation (`ReID`: `reidFeatureSize`, `reidHistorySize`,
//! `addFeatureNormalization`; "the similarity is the maximum cosine similarity over the stored
//! features", `DeepStream` 9.2) and the BoT-SORT paper (Aharon et al., arXiv 2206.14651, the
//! exponential moving average of a track's feature with `alpha = 0.9`; reference repository
//! `NirAharon/BoT-SORT`, MIT). No code is copied.

use std::collections::VecDeque;

use thiserror::Error;

/// BoT-SORT's published smoothing factor for [`GalleryRule::Ema`].
pub const BOT_SORT_ALPHA: f32 = 0.9;

/// Why a feature or a gallery operation was refused.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum AppearanceError {
    /// The vector's length is not the group's `reidFeatureSize`.
    #[error("feature has {got} values, expected {expected}")]
    Dimension {
        /// The configured feature size.
        expected: usize,
        /// The length received.
        got: usize,
    },
    /// The norm is zero or a value is not finite: there is no direction to compare.
    #[error("feature has a zero or non-finite norm")]
    Degenerate,
    /// A gallery was asked for a capacity or an `alpha` outside the documented range.
    #[error("invalid gallery setting: {0}")]
    Setting(&'static str),
    /// Two galleries with different rules, capacities or dimensions cannot merge.
    #[error("galleries differ in rule, capacity or dimension")]
    Mismatch,
    /// Only the maximum rule keeps individual features to interleave by time.
    #[error("the moving-average rule keeps one smoothed vector and cannot merge")]
    MergeEma,
}

/// Scale `values` to unit L2 norm (`addFeatureNormalization: 1`). A vector whose norm is zero or not
/// finite, or that holds a non-finite value, is refused and left unchanged.
///
/// # Errors
/// [`AppearanceError::Degenerate`] for such a vector.
pub fn normalize(values: &mut [f32]) -> Result<(), AppearanceError> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(AppearanceError::Degenerate);
    }
    // Accumulate in f64 so a long vector's norm does not lose its low bits.
    let norm = values
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        return Err(AppearanceError::Degenerate);
    }
    for v in values.iter_mut() {
        *v = (f64::from(*v) / norm) as f32;
    }
    Ok(())
}

/// An L2-normalised appearance vector of a known dimension.
#[derive(Debug, Clone, PartialEq)]
pub struct Feature(Box<[f32]>);

impl Feature {
    /// Build a feature from raw values: checks the dimension, then normalises.
    ///
    /// # Errors
    /// [`AppearanceError::Dimension`] when `values.len() != dim`; [`AppearanceError::Degenerate`]
    /// for a zero or non-finite vector.
    pub fn new(values: Vec<f32>, dim: usize) -> Result<Self, AppearanceError> {
        if values.len() != dim {
            return Err(AppearanceError::Dimension {
                expected: dim,
                got: values.len(),
            });
        }
        let mut values = values;
        normalize(&mut values)?;
        Ok(Self(values.into_boxed_slice()))
    }

    /// The unit-norm values.
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        &self.0
    }

    /// The feature size.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.0.len()
    }

    /// Cosine similarity (both sides are unit-norm, so the dot product); `None` for different sizes.
    #[must_use]
    pub fn cosine(&self, other: &Self) -> Option<f32> {
        (self.dim() == other.dim()).then(|| dot(&self.0, &other.0))
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// How a gallery combines what it has seen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GalleryRule {
    /// NVIDIA's documented rule: keep the last `reidHistorySize` features, similarity is the maximum.
    Max,
    /// BoT-SORT: one smoothed vector, `e = alpha * e + (1 - alpha) * f`, renormalised.
    Ema {
        /// Weight of the previous vector, in `[0, 1)`.
        alpha: f32,
    },
}

/// The appearance memory of one target.
#[derive(Debug, Clone, PartialEq)]
pub struct Gallery {
    rule: GalleryRule,
    capacity: usize,
    dim: usize,
    // Oldest first; `Max` keeps up to `capacity` entries, `Ema` exactly one (stamped with its last update).
    entries: VecDeque<(u64, Feature)>,
}

impl Gallery {
    /// An empty gallery of at most `capacity` features (`reidHistorySize`) of size `dim`.
    ///
    /// # Errors
    /// [`AppearanceError::Setting`] for a zero capacity or dimension, or an `alpha` outside `[0, 1)`.
    pub fn new(rule: GalleryRule, capacity: usize, dim: usize) -> Result<Self, AppearanceError> {
        if capacity == 0 {
            return Err(AppearanceError::Setting("capacity must be at least 1"));
        }
        if dim == 0 {
            return Err(AppearanceError::Setting("dimension must be at least 1"));
        }
        if let GalleryRule::Ema { alpha } = rule
            && !(0.0..1.0).contains(&alpha)
        {
            return Err(AppearanceError::Setting("alpha must be in [0, 1)"));
        }
        Ok(Self {
            rule,
            capacity,
            dim,
            entries: VecDeque::new(),
        })
    }

    /// Number of stored features.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True before the first feature.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Record a feature seen at `time` (a frame index; later calls carry later times).
    ///
    /// # Errors
    /// [`AppearanceError::Dimension`] for a feature of another size.
    pub fn push(&mut self, time: u64, feature: Feature) -> Result<(), AppearanceError> {
        if feature.dim() != self.dim {
            return Err(AppearanceError::Dimension {
                expected: self.dim,
                got: feature.dim(),
            });
        }
        match self.rule {
            GalleryRule::Max => {
                if self.entries.len() == self.capacity {
                    self.entries.pop_front();
                }
                self.entries.push_back((time, feature));
            }
            GalleryRule::Ema { alpha } => {
                let next = match self.entries.pop_front() {
                    None => feature,
                    Some((_, previous)) => {
                        let mixed: Vec<f32> = previous
                            .as_slice()
                            .iter()
                            .zip(feature.as_slice())
                            .map(|(p, f)| alpha * p + (1.0 - alpha) * f)
                            .collect();
                        // A mix that cancels to zero keeps the previous direction rather than failing the update.
                        Feature::new(mixed, self.dim).unwrap_or(previous)
                    }
                };
                self.entries.push_back((time, next));
            }
        }
        Ok(())
    }

    /// Similarity of a detection's feature to this target: the maximum cosine over the ring (`Max`) or
    /// the cosine to the smoothed vector (`Ema`); `None` while empty or for a feature of another size.
    #[must_use]
    pub fn similarity(&self, feature: &Feature) -> Option<f32> {
        if feature.dim() != self.dim {
            return None;
        }
        self.entries
            .iter()
            .map(|(_, stored)| dot(stored.as_slice(), feature.as_slice()))
            .max_by(f32::total_cmp)
    }

    /// Similarity of two galleries: the maximum cosine similarity over every pair of their features
    /// (target re-association compares what a lost target looked like with what a new one looks like);
    /// `None` while either is empty or for galleries of another size.
    #[must_use]
    pub fn similarity_to(&self, other: &Self) -> Option<f32> {
        if self.dim != other.dim {
            return None;
        }
        self.entries
            .iter()
            .filter_map(|(_, stored)| other.similarity(stored))
            .max_by(f32::total_cmp)
    }

    /// The track vector: the L2-normalised mean of the stored features (`Max`) or the smoothed vector
    /// (`Ema`). `None` while empty, or when the features cancel exactly.
    #[must_use]
    pub fn summary(&self) -> Option<Feature> {
        if self.entries.is_empty() {
            return None;
        }
        let mut sum = vec![0.0f32; self.dim];
        for (_, stored) in &self.entries {
            for (s, v) in sum.iter_mut().zip(stored.as_slice()) {
                *s += v;
            }
        }
        // The mean and its normalisation differ only by a positive scale.
        Feature::new(sum, self.dim).ok()
    }

    /// Fold `other` (a target re-associated with this one, TK10) into this gallery: the union in time
    /// order, keeping the newest `capacity` features. Equal times keep this gallery's feature first.
    ///
    /// # Errors
    /// [`AppearanceError::Mismatch`] for another capacity, dimension or rule, and
    /// [`AppearanceError::MergeEma`] for the moving-average rule.
    pub fn merge(&mut self, other: Self) -> Result<(), AppearanceError> {
        if self.rule != other.rule || self.capacity != other.capacity || self.dim != other.dim {
            return Err(AppearanceError::Mismatch);
        }
        if matches!(self.rule, GalleryRule::Ema { .. }) {
            return Err(AppearanceError::MergeEma);
        }
        let mut all: Vec<(u64, Feature)> = self.entries.drain(..).chain(other.entries).collect();
        all.sort_by_key(|(time, _)| *time); // stable: ties keep this gallery's first
        let skip = all.len().saturating_sub(self.capacity);
        self.entries = all.into_iter().skip(skip).collect();
        Ok(())
    }
}
