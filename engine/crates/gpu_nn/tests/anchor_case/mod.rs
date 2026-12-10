//! The anchor decode's test case (`numerics_anchor.rs`, `gpu/anchor.rs`): two images of a 64 x 64 input's three
//! levels (84 pixels), three anchors per pixel, five classes.

use gpu_nn::shape::AnchorLevels;

pub const BATCH: usize = 2;
pub const NA: usize = 3;
pub const NC: usize = 5;
pub const PIXELS: usize = 84;
pub const LEVELS: AnchorLevels = AnchorLevels {
    count: 3,
    widths: [8, 4, 2, 0],
    offsets: [0, 64, 80, 0],
    strides: [8.0, 16.0, 32.0, 0.0],
};
/// The anchors of yolov5 v7.0 `models/yolov5s.yaml` in input pixels.
pub const ANCHORS: [f32; 18] = [
    10.0, 13.0, 16.0, 30.0, 33.0, 23.0, 30.0, 61.0, 62.0, 45.0, 59.0, 119.0, 116.0, 90.0, 156.0,
    198.0, 373.0, 326.0,
];
