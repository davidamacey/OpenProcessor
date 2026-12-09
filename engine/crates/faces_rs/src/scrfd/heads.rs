//! The detector's answer: the raw heads of the shipped graph, level by level.

use super::graph::level_hw;
use super::spec::{STRIDES, ScrfdSpec};

/// One level of the head: what the nine tensors of the shipped graph hold for one image.
#[derive(Debug, Clone, PartialEq)]
pub struct Level {
    /// The level's stride in pixels.
    pub stride: usize,
    /// Class scores after the sigmoid, one per anchor (`score_<stride>`).
    pub scores: Vec<f32>,
    /// Box distances to the four sides in units of the stride, four per anchor (`bbox_<stride>`).
    pub boxes: Vec<f32>,
    /// Keypoint offsets in units of the stride, ten per anchor (`kps_<stride>`).
    pub points: Vec<f32>,
}

/// The three levels of one image. Anchors are ordered row, column, anchor of the cell, as the
/// shipped graph's outputs are.
#[derive(Debug, Clone, PartialEq)]
pub struct Heads {
    /// Strides 8, 16 and 32.
    pub levels: Vec<Level>,
}

/// The cells of each level for an input of `input_hw`.
#[must_use]
pub fn cells_per_level(input_hw: (usize, usize)) -> [usize; 3] {
    level_hw(input_hw).map(|(h, w)| h * w)
}

impl Heads {
    /// Splits the output buffer of a run (`[batch][cells][anchors * 15]`, the levels one after the
    /// other) into each image's heads.
    ///
    /// # Panics
    ///
    /// When `rows` is shorter than `batch` images of the input size's output.
    #[must_use]
    pub fn split(
        spec: &ScrfdSpec,
        input_hw: (usize, usize),
        rows: &[f32],
        batch: usize,
    ) -> Vec<Self> {
        let a = spec.head.anchors;
        let per_cell = 15 * a;
        let cells = cells_per_level(input_hw);
        let image = cells.iter().sum::<usize>() * per_cell;
        (0..batch)
            .map(|n| {
                let mut at = n * image;
                let levels = cells
                    .iter()
                    .zip(STRIDES)
                    .map(|(cells, stride)| {
                        let mut level = Level {
                            stride,
                            scores: Vec::with_capacity(cells * a),
                            boxes: Vec::with_capacity(cells * a * 4),
                            points: Vec::with_capacity(cells * a * 10),
                        };
                        for _ in 0..*cells {
                            let cell = &rows[at..at + per_cell];
                            level.scores.extend_from_slice(&cell[..a]);
                            level.boxes.extend_from_slice(&cell[a..5 * a]);
                            level.points.extend_from_slice(&cell[5 * a..]);
                            at += per_cell;
                        }
                        level
                    })
                    .collect();
                Self { levels }
            })
            .collect()
    }
}
