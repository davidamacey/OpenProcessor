//! The YOLO family of the native engine (plan section 4.1, card P2.2): the architecture of a
//! model from its manifest, its weights, the memory plan of a forward pass, execution on
//! `gpu_nn`, and an FP32 host reference of every block (`reference`) that is the oracle of the
//! lowering and of the kernels.
//!
//! Module layout (card phase 2): [`arch`] (`spec`, `graph`, `blocks/`), [`heads`], [`weights`],
//! [`plan`], [`exec`], [`mod@reference`], and the `yolors` command (`src/bin/yolors.rs`).
//! The detect, segment, pose, oriented-box and classification heads of YOLO26 and YOLO11 are built. A
//! one-to-many head (YOLO11's detect, segment and pose) is suppressed by the recipe its spec records;
//! a spec without one is refused with a typed error.
//!
//! The box-detector families it builds are `arch::spec::ARCHITECTURES`; the Python side refuses an upload
//! whose architecture is not in the same list (`contracts/json/yolo_architectures.json`).
//!
//! The crate names no driver and no kernel: it lowers to a `gpu_nn::net::Program` and
//! `gpu_nn` runs it (plan section 4.2).

#![forbid(unsafe_code)]

pub mod arch;
mod detections;
mod error;
pub mod exec;
pub mod heads;
pub mod manifest;
pub mod plan;
pub mod reference;
pub mod weights;

pub use detections::{
    Answer, AnswerShape, Classification, Detection, Detections, Keypoint, OrientedDetection,
    OrientedDetections, PosedDetection, Poses, Segmentations, SegmentedDetection,
};
pub use error::SpecError;
