//! The FP32 host reference: every operation and block of the YOLO family written straight from the
//! Ultralytics modules (NCHW, the checkpoint's own tensor layouts, convolution sums in `f64`), with
//! no view, no fused epilogue and no re-laid weight. It is the oracle the lowering is judged by:
//! `tests/` compares it with `PyTorch`'s outputs on committed synthetic fixtures, and the host runner
//! of `gpu_nn` with it, block by block and layer by layer.

mod blocks;
mod decode;
mod model;
mod ops;
pub mod oriented;
mod tasks;
mod tensor;

pub use blocks::{Block, BlockKind, C3k2Mode};
pub use decode::{Level, postprocess};
pub use model::{Forward, forward};
pub use tasks::masks_of;
pub use tensor::{Tensor, Weights};
