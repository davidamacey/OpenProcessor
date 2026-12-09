//! The MobileCLIP2-S2 image tower (card P4.4): an FP32 reference forward of the converted, folded
//! tower, from the manifest's spec and the tensors of `export/weights/mobileclip.py`.
//!
//! The structural reparameterisation (every `MobileOne` and large-kernel block as one convolution, the
//! `RepMixer` and the position encoding as one depthwise convolution) and the batch norm and layer-scale
//! folds were made at conversion; what runs here is a plain network of convolutions, linear layers,
//! GELU, squeeze-excite gates and attention. Not yet lowered to a `gpu_nn` program: see the README.

pub mod reference;
pub mod spec;
pub mod tensors;

pub use reference::{ImageStages, forward};
pub use spec::{MciSpec, Mixer};
pub use tensors::expected_tensors;
