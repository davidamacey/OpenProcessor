//! The FP32 reference of the face networks: each forward as `PyTorch` states it, over single images in
//! channel-first maps and the checkpoint's own layouts, with sums in `f64`. It shares nothing with the
//! lowering (no `gpu_nn` step, no recipe), so a lowered program that equals it at every stage is a
//! program that computes the network.

mod ops;
pub mod tflite;

pub use ops::{
    Map, add, affine, avg_pool2, centred, conv, fc, max_pool2, prelu, relu, sigmoid, upsample_to,
};
