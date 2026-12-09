//! The CLIP-style text towers (card P4.4): MobileCLIP2-S2's (non-causal, 77 tokens) and PE-Core's
//! (causal, up to 32), one network with two parameter sets. The input is token ids; the tokenizer
//! stays where the product keeps it (`src/clients/pe_text_backends.py`,
//! `src/services/clip_text_encoder.py`). An FP32 reference forward of the converted tower and its
//! lowering to a `gpu_nn` program ([`graph`]).

pub mod graph;
pub mod reference;
pub mod spec;
pub mod tensors;

pub use graph::{Stop, lower};
pub use reference::{TextError, TextStages, eot_position, forward};
pub use spec::TextSpec;
pub use tensors::expected_tensors;
