//! The face family of the native engine (plan section 4.1, card P4.2): the SCRFD 10G detector, the
//! ArcFace IResNet-50 recogniser and the two models of `MediaPipe`'s Face Landmarker (`FaceMesh` V2's
//! landmarks, Blendshape V2's expression scores) from their converted manifests
//! (`export/weights/{scrfd,arcface,face_landmarker}.py`), their weights, the memory plan of a forward pass, execution on `gpu_nn` and an FP32 host reference
//! of each network that is the oracle of the lowering.
//!
//! What stays in the frame engine: the SCRFD anchors and box decode, the non-maximum suppression, the
//! five-point alignment and the embedding's L2 normalisation. This crate answers the raw heads
//! ([`scrfd::Heads`]) and the raw embedding.
//!
//! Module layout: [`manifest`], [`weights`] (a verified [`weights::Checkpoint`] and the [`recipe`] of
//! each weight a program reads), [`scrfd`] and [`arcface`] (spec, tensors, `lower`, the reference
//! forward), [`facemesh`] and [`blendshape`] (the same over the `TFLite` graph a manifest carries, see
//! [`graph`], with [`reference::tflite`] as the oracle), [`plan`], [`exec`] (`HostSession`,
//! `DeviceSession`).
//!
//! The crate names no driver and no kernel: it lowers to a `gpu_nn::net::Program` and `gpu_nn`
//! runs it (plan section 4.2).

#![forbid(unsafe_code)]

pub mod arcface;
pub mod blendshape;
mod builder;
mod error;
pub mod exec;
pub mod facemesh;
pub mod graph;
pub mod manifest;
mod normalize;
pub mod plan;
pub mod recipe;
pub mod reference;
pub mod scrfd;
pub mod weights;

pub use builder::{Fusion, Lowered};
pub use error::SpecError;
