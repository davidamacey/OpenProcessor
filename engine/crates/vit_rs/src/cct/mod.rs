//! The plate reader of card P3.2: `cct-s-v2-global-model` of `fast-plate-ocr`, a compact
//! convolutional transformer over one 64 x 128 RGB plate crop that answers, for each of ten character
//! slots, the class of its character.
//!
//! The architecture is read from the manifest ([`CctSpec`]), lowered to a `gpu_nn` program
//! ([`graph`]) whose every step is an existing one except the max-blur pool, given weights
//! ([`weights`]) and run ([`exec`]); [`mod@reference`] is the FP32 forward written the way the source
//! graph states the model, the oracle of the lowering, and [`decode`] turns the logits into the
//! engine's per-slot classes and probabilities and the text they spell.

pub mod decode;
pub mod exec;
pub mod graph;
pub mod reference;
pub mod spec;
pub mod tensors;
pub mod weights;

pub use decode::{DecodeError, Read, read};
pub use graph::{CctWeight, Lowered, Stop, lower};
pub use spec::CctSpec;
pub use tensors::expected_tensors;
