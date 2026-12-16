//! Lowering: the two networks as flat `gpu_nn::net::Program`s of launches over buffers, one per
//! input shape (a shape bucket, [`crate::buckets`]).
//!
//! The same steps the YOLO and `ViT` families use, plus the window pool and the hard-sigmoid epilogue
//! of this card. What the ONNX graphs do that no step does is folded at lowering, each exactly:
//!
//! - the input normalisation, whose zero padding is the normalised image's, not the raw image's,
//!   is a 1 x 1 first layer from the `uint8` planes with `1 / std` on the diagonal and `-mean /
//!   std` as the bias, so the convolutions after it pad zeros of the normalised map;
//! - a 2 x 2 convolution padded at the end (`SAME_UPPER`) is a 3 x 3 padded on both sides whose
//!   first row and column are zero ([`crate::weights::Recipe::EndPadded2To3`]);
//! - the max pool of the stems is a [`gpu_nn::net::Window`] padded at the end; the recogniser's
//!   3 x 2 average pool is a mean window; a depthwise convolution at stride `(2, 1)` is the
//!   stride-1 convolution then a 1 x 1 window at stride `(2, 1)`;
//! - a nearest-neighbour resize by 4 or 8 is two or three upsamples by 2; a sum with a map is the
//!   epilogue's residual;
//! - the detector's `ConvTranspose` 2 x 2 at stride 2 is a 1 x 1 convolution into four phases per
//!   pixel; the two of them together write `[rows][16]`, one value per full-resolution pixel of a
//!   4 x 4 cell, which [`crate::decode::unshuffle_map`] puts in place;
//! - `x + y` of two maps that no convolution computes is a depthwise 1 x 1 convolution of weight 1
//!   with the other as the residual.

mod body;
pub(crate) mod builder;
mod det;
mod rec;

use std::collections::BTreeMap;

pub use body::FP16_INPUT_CHANNELS;
pub use det::{MAX_SIDE, MIN_SIDE, lower_det, lower_det_at};
pub use rec::{MAX_WIDTH, MIN_WIDTH, PAD_LOGIT, lower_rec, lower_rec_at};

use gpu_nn::net::{Program, View};

use crate::weights::WeightPlan;

/// Where a stage of the forward pass lives: after how many steps it is complete, and its channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stage {
    /// Steps of the program that compute it.
    pub steps: usize,
    /// The channels of its buffer.
    pub view: View,
    /// Height and width in pixels.
    pub hw: (usize, usize),
}

/// A lowered network: the launches, the recipe of each weight and the stages by the names the
/// converter and the reference use.
#[derive(Debug, Clone, PartialEq)]
pub struct Lowered {
    /// The launches.
    pub program: Program,
    /// The weights the program reads.
    pub weights: Vec<WeightPlan>,
    /// The stages.
    pub stages: BTreeMap<String, Stage>,
}

impl Lowered {
    /// The network cut after `stage` and answering its buffer (the whole buffer: a stage that is a
    /// range of channels is read from it), with the stage.
    #[must_use]
    #[cfg(any(test, feature = "test-support"))]
    pub fn stopped_at(&self, stage: &str) -> Option<(Self, Stage)> {
        let found = *self.stages.get(stage)?;
        let mut cut = self.clone();
        cut.program.steps.truncate(found.steps);
        cut.program.output = found.view.buf;
        Some((cut, found))
    }
}
