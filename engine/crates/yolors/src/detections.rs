//! The answers of the heads: detection rows `[x1, y1, x2, y2, score, class]` (boxes in network input
//! pixels, best score first), oriented rows `[x, y, w, h, score, class, angle]`, and a classifier's
//! class probabilities. [`Answer`] is what a session returns for one image, by task.

use gpu_nn::reference::select::topk;

use crate::arch::Task;

/// One detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Detection {
    /// Left, top, right and bottom in input pixels.
    pub bbox: [f32; 4],
    /// The class probability.
    pub score: f32,
    /// The class index in the head's order (identity is the class name, never this index).
    pub class: u32,
}

/// The detections of one image.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Detections {
    /// Best first.
    pub rows: Vec<Detection>,
}

impl Detections {
    /// One image's detections from `[k][6]` values.
    #[must_use]
    pub fn from_rows(values: &[f32]) -> Self {
        Self {
            rows: values
                .as_chunks::<6>()
                .0
                .iter()
                .map(|r| Detection {
                    bbox: [r[0], r[1], r[2], r[3]],
                    score: r[4],
                    class: r[5] as u32,
                })
                .collect(),
        }
    }

    /// The detections of every image of a `[batch][k][6]` buffer.
    #[must_use]
    pub fn split(values: &[f32], batch: usize) -> Vec<Self> {
        values
            .chunks(values.len() / batch.max(1))
            .map(Self::from_rows)
            .collect()
    }
}

/// One oriented detection: a rotated box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrientedDetection {
    /// Centre x, centre y, width and height in input pixels.
    pub rbox: [f32; 4],
    /// The angle in radians, as the head produced it (`OBB`: `(sigmoid - 0.25) * pi`, `OBB26`: raw;
    /// no `regularize_rboxes`, which Ultralytics 8.4.220 never calls).
    pub angle: f32,
    /// The class probability.
    pub score: f32,
    /// The class index in the head's order (identity is the class name, never this index).
    pub class: u32,
}

/// The oriented detections of one image, best first.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OrientedDetections {
    /// Best first.
    pub rows: Vec<OrientedDetection>,
}

impl OrientedDetections {
    /// One image's detections from `[k][7]` values; a row with a score of zero is the padding of
    /// the suppression's fixed-size output (a real score is a sigmoid above its floor).
    #[must_use]
    pub fn from_rows(values: &[f32]) -> Self {
        Self {
            rows: values
                .as_chunks::<7>()
                .0
                .iter()
                .filter(|r| r[4] > 0.0)
                .map(|r| OrientedDetection {
                    rbox: [r[0], r[1], r[2], r[3]],
                    angle: r[6],
                    score: r[4],
                    class: r[5] as u32,
                })
                .collect(),
        }
    }
}

/// A classifier's answer for one image: the probability of every class, in the head's order.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Classification {
    /// One probability per class.
    pub probs: Vec<f32>,
}

impl Classification {
    /// The probabilities of the first `classes` of a padded row (the logits are padded to a
    /// multiple of four with probability zero).
    #[must_use]
    pub fn from_padded(values: &[f32], classes: usize) -> Self {
        Self {
            probs: values[..classes.min(values.len())].to_vec(),
        }
    }

    /// The `k` best classes as `(index, probability)`, best first, equal probabilities to the lower
    /// index (`Probs.top5` of Ultralytics takes `argsort(descending)`; ties are the engine's rule,
    /// as in every selection of the engine).
    #[must_use]
    pub fn top_k(&self, k: usize) -> Vec<(u32, f32)> {
        if self.probs.is_empty() {
            return Vec::new();
        }
        topk(&self.probs, self.probs.len(), k.min(self.probs.len()))
    }
}

/// What a session answers for one image.
#[derive(Debug, Clone, PartialEq)]
pub enum Answer {
    /// A detector's rows.
    Detections(Detections),
    /// An oriented-box detector's rows.
    Oriented(OrientedDetections),
    /// A classifier's probabilities.
    Classes(Classification),
}

impl Answer {
    /// The answers of every image of a `[batch][rows][width]` output buffer of a model of `task`
    /// with `classes` classes.
    #[must_use]
    pub fn split(task: Task, classes: usize, values: &[f32], batch: usize) -> Vec<Self> {
        let each = values.len() / batch.max(1);
        values
            .chunks(each.max(1))
            .map(|image| match task {
                Task::Classify => Self::Classes(Classification::from_padded(image, classes)),
                Task::Obb => Self::Oriented(OrientedDetections::from_rows(image)),
                Task::Detect | Task::Segment | Task::Pose => {
                    Self::Detections(Detections::from_rows(image))
                }
            })
            .collect()
    }

    /// The detections, for a detector.
    #[must_use]
    pub fn detections(&self) -> Option<&Detections> {
        match self {
            Self::Detections(d) => Some(d),
            Self::Oriented(_) | Self::Classes(_) => None,
        }
    }

    /// The oriented detections, for an oriented-box detector.
    #[must_use]
    pub fn oriented(&self) -> Option<&OrientedDetections> {
        match self {
            Self::Oriented(d) => Some(d),
            Self::Detections(_) | Self::Classes(_) => None,
        }
    }

    /// The class probabilities, for a classifier.
    #[must_use]
    pub fn classes(&self) -> Option<&Classification> {
        match self {
            Self::Classes(c) => Some(c),
            Self::Detections(_) | Self::Oriented(_) => None,
        }
    }
}
