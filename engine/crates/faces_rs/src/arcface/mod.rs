//! `ArcFace` IResNet-50 (`w600k_r50` of insightface), the face recogniser: a `ResNet` of pre-activation
//! blocks with `PReLU`, a flatten and one fully connected layer, answering the raw embedding of an
//! aligned 112 x 112 face. The embedding's L2 normalisation stays in the frame engine.
//!
//! [`ArcfaceSpec`] reads the converter's `spec`, [`tensors`] names the checkpoint tensors it needs,
//! [`lower`] builds the `gpu_nn` program (the classifier is a `cuBLASLt` product over the whole last
//! map) and [`mod@reference`] is the FP32 forward.

mod graph;
pub mod reference;
mod spec;

pub use graph::lower;
pub use spec::{ArcfaceSpec, StageSpec, tensors};
