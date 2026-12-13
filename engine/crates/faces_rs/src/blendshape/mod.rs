//! Blendshape V2 (`face_blendshapes.tflite` of MediaPipe's Face Landmarker bundle, Apache-2.0): 52
//! expression scores from the 146 landmark points a face crop's landmarks hold, an MLP-Mixer of four
//! blocks over 97 tokens (one learned, 96 from the points) of 64 channels.
//!
//! [`BlendshapeSpec`] reads the manifest's TFLite graph and matches it against that structure,
//! [`tensors`] names the checkpoint tensors it needs, [`lower`] builds the `gpu_nn` program and
//! [`points`] makes its input. The FP32 reference is [`crate::reference::tflite`].
//!
//! **The input is made on the host.** The model's first nine operators centre the 146 points and
//! divide them by their mean distance from the centre ([`points::normalise`]); the program is fed the
//! result as two rows of 146 values (x, then y), padded with zeros to the 16-byte rows the FP16 products
//! read ([`points::INPUT_ROWS`] by [`points::INPUT_CHANNELS`]). The model's factor of one half is
//! folded into the first product's weights (a power of two, exact), and the layer-norm epsilon is the
//! program's own; [`BlendshapeSpec::check_constants`] holds the file to the published values.
//!
//! **Padded tokens.** A product on the tensor cores reads whole rows of eight channels, and the token
//! mixing reads the 97 tokens as channels: the program holds 104 tokens (the last seven zero), and
//! the weights that read or write a token past 97 are zero, so a real token's value is the model's.

mod graph;
pub mod points;
mod spec;

pub use graph::lower;
pub use spec::{BlendshapeSpec, Block, INPUT_SCALE, LAYER_NORM_EPS, POINTS, Product, tensors};
