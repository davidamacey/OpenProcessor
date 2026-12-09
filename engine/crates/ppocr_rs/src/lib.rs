//! The OCR family of the native engine (plan section 4.1, card P4.3): the PP-OCRv6 medium text
//! detector (DB, a convolutional body with a feature-pyramid neck, any input size that is a
//! multiple of 32) and recogniser (a convolutional body with a transformer over the text line's
//! columns, 48 rows by any width), each from a converted model: the architecture from the model's
//! manifest, the weights, the memory plan of a forward pass at one input shape, execution on
//! `gpu_nn`, and an FP32 host reference (`reference`) that is the oracle of the lowering.
//!
//! The crate names no driver and no kernel: it lowers to a `gpu_nn::net::Program` per input shape
//! (a shape bucket, [`buckets`]) and `gpu_nn` runs it (plan section 4.2). DB boxes, Clipper and
//! CTC stay in `frame_engine`.

#![forbid(unsafe_code)]

pub mod buckets;
pub mod decode;
mod error;
pub mod exec;
pub mod graph;
pub mod manifest;
pub mod plan;
pub mod reference;
pub mod spec;
pub mod tensors;
pub mod weights;

pub use error::SpecError;
pub use spec::{BlockSpec, DetSpec, InputSpec, LayerSpec, NeckSpec, RecSpec};
