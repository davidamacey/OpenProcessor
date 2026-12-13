//! FaceMesh V2 (`face_landmarks_detector.tflite` of MediaPipe's Face Landmarker bundle, Apache-2.0):
//! 478 landmarks and a face-presence logit from a 256 x 256 face crop.
//!
//! The manifest's `spec` is the TFLite graph itself ([`crate::graph::GraphSpec`]); [`FacemeshSpec`]
//! reads and checks it, [`tensors`] names the checkpoint tensors it needs, [`lower`] builds the
//! `gpu_nn` program from the operator list and [`Mesh`] splits its answer. The FP32 reference is
//! [`crate::reference::tflite`].
//!
//! **The program is fed the crop turned 180 degrees** ([`TURNED`]): the source graph's first layer is a
//! `SAME` 3 x 3 convolution at stride 2 on 256 pixels, which TensorFlow pads by one pixel at the bottom
//! and the right only, and the engine's first layer pads every side. Turning the crop and every spatial
//! kernel of the network by 180 degrees is exact (every later layer is a symmetric `SAME` convolution,
//! a pool or a `VALID` window that tiles its map, so each map is the source's turned map and the heads'
//! 1 x 1 outputs are unchanged), and the turn of the crop is free in the warp's matrix.

mod graph;
mod mesh;
mod spec;

pub use graph::lower;
pub use mesh::{LANDMARK_VALUES, Mesh, OUTPUT_CHANNELS, PRESENCE_CHANNEL};
pub use spec::{FacemeshSpec, tensors};

/// Whether the lowered program reads the crop turned 180 degrees (it does).
pub const TURNED: bool = true;
