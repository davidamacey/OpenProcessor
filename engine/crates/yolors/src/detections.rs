//! The answers of the heads: detection rows `[x1, y1, x2, y2, score, class]` (boxes in network input
//! pixels, best score first), oriented rows `[x, y, w, h, score, class, angle]`, rows with the mask
//! coefficients and the instance mask of each (segmentation) or with the keypoints (pose), and a
//! classifier's class probabilities. [`Answer`] is what a session returns for one image, by task.

use gpu_nn::net::segpose::Masks;
use gpu_nn::reference::segpose::unpack;
use gpu_nn::reference::select::topk;

use crate::arch::{Module, Spec, Task};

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

/// One detection with its instance mask.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentedDetection {
    /// The box, score and class.
    pub detection: Detection,
    /// The mask coefficients (`nm` values), before the prototypes.
    pub coefficients: Vec<f32>,
    /// The mask at the network input's size, `height * width` values of 0 or 1: what Ultralytics'
    /// `process_mask(upsample=True)` gives, zero outside the box.
    pub mask: Vec<u8>,
}

/// The segmented detections of one image, best first.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Segmentations {
    /// Best first.
    pub rows: Vec<SegmentedDetection>,
    /// The height and width of every mask.
    pub mask_hw: (usize, usize),
}

/// One keypoint of a pose detection, in network input pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Keypoint {
    /// Horizontal position.
    pub x: f32,
    /// Vertical position.
    pub y: f32,
    /// The visibility probability, when the model predicts one (three values per keypoint).
    pub visible: Option<f32>,
}

/// One detection with its keypoints.
#[derive(Debug, Clone, PartialEq)]
pub struct PosedDetection {
    /// The box, score and class.
    pub detection: Detection,
    /// The keypoints, in the model's order.
    pub keypoints: Vec<Keypoint>,
}

/// The pose detections of one image, best first.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Poses {
    /// Best first.
    pub rows: Vec<PosedDetection>,
}

/// What an answer's buffer holds per image, from the model's spec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnswerShape {
    /// The task.
    pub task: Task,
    /// Classes.
    pub classes: usize,
    /// Columns after the six of a row: mask coefficients or keypoint values.
    pub extra: usize,
    /// Values per keypoint (pose).
    pub kpt_dims: usize,
    /// The network input's height and width (the masks').
    pub input_hw: (usize, usize),
    /// Whether the rows are the NMS recipe's, zero padded to 300 (a row without a score is padding), as
    /// against the one-to-one head's, which are all real candidates.
    pub padded: bool,
}

impl AnswerShape {
    /// The shape of the answers of `spec` run at `input_hw`.
    #[must_use]
    pub fn of(spec: &Spec, input_hw: (usize, usize)) -> Self {
        let (extra, kpt_dims) = match spec.layers.last().map(|l| &l.module) {
            Some(Module::Segment { nm, .. }) => (*nm, 0),
            Some(Module::Pose { kpt, .. }) => (kpt[0] * kpt[1], kpt[1]),
            _ => (0, 0),
        };
        Self {
            task: spec.task,
            classes: spec.class_names.len(),
            extra,
            kpt_dims,
            input_hw,
            padded: !spec.end2end && spec.task != Task::Classify,
        }
    }

    fn segmented(&self, image: &[f32]) -> Segmentations {
        let width = 6 + self.extra + Masks::words(self.input_hw);
        let pixels = self.input_hw.0 * self.input_hw.1;
        let rows = image
            .chunks(width)
            .filter(|r| r[4] > 0.0)
            .map(|r| {
                let words: Vec<u32> = r[6 + self.extra..].iter().map(|v| v.to_bits()).collect();
                SegmentedDetection {
                    detection: Detections::from_rows(&r[..6]).rows[0],
                    coefficients: r[6..6 + self.extra].to_vec(),
                    mask: unpack(&words, pixels),
                }
            })
            .collect();
        Segmentations {
            rows,
            mask_hw: self.input_hw,
        }
    }

    fn posed(&self, image: &[f32]) -> Poses {
        let rows = image
            .chunks(6 + self.extra)
            .filter(|r| r[4] > 0.0)
            .map(|r| PosedDetection {
                detection: Detections::from_rows(&r[..6]).rows[0],
                keypoints: r[6..]
                    .chunks(self.kpt_dims)
                    .map(|k| Keypoint {
                        x: k[0],
                        y: k[1],
                        visible: k.get(2).copied(),
                    })
                    .collect(),
            })
            .collect();
        Poses { rows }
    }
}

/// What a session answers for one image.
#[derive(Debug, Clone, PartialEq)]
pub enum Answer {
    /// A segmentation model's rows with their masks.
    Segmented(Segmentations),
    /// A pose model's rows with their keypoints.
    Posed(Poses),
    /// A detector's rows.
    Detections(Detections),
    /// An oriented-box detector's rows.
    Oriented(OrientedDetections),
    /// A classifier's probabilities.
    Classes(Classification),
}

impl Answer {
    /// The answers of every image of a `[batch][rows][width]` output buffer of a model of `shape`.
    #[must_use]
    pub fn split(shape: &AnswerShape, values: &[f32], batch: usize) -> Vec<Self> {
        let each = values.len() / batch.max(1);
        values
            .chunks(each.max(1))
            .map(|image| match shape.task {
                Task::Classify => Self::Classes(Classification::from_padded(image, shape.classes)),
                Task::Obb => Self::Oriented(OrientedDetections::from_rows(image)),
                Task::Segment => Self::Segmented(shape.segmented(image)),
                Task::Pose => Self::Posed(shape.posed(image)),
                Task::Detect if shape.padded => Self::Detections(Detections::from_rows(
                    &image
                        .chunks(6)
                        .filter(|r| r[4] > 0.0)
                        .flatten()
                        .copied()
                        .collect::<Vec<_>>(),
                )),
                Task::Detect => Self::Detections(Detections::from_rows(image)),
            })
            .collect()
    }

    /// The segmented detections, for a segmentation model.
    #[must_use]
    pub fn segmented(&self) -> Option<&Segmentations> {
        match self {
            Self::Segmented(s) => Some(s),
            _ => None,
        }
    }

    /// The pose detections, for a pose model.
    #[must_use]
    pub fn posed(&self) -> Option<&Poses> {
        match self {
            Self::Posed(p) => Some(p),
            _ => None,
        }
    }

    /// The detections, for a detector.
    #[must_use]
    pub fn detections(&self) -> Option<&Detections> {
        match self {
            Self::Detections(d) => Some(d),
            _ => None,
        }
    }

    /// The oriented detections, for an oriented-box detector.
    #[must_use]
    pub fn oriented(&self) -> Option<&OrientedDetections> {
        match self {
            Self::Oriented(d) => Some(d),
            _ => None,
        }
    }

    /// The class probabilities, for a classifier.
    #[must_use]
    pub fn classes(&self) -> Option<&Classification> {
        match self {
            Self::Classes(c) => Some(c),
            _ => None,
        }
    }
}
