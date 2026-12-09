//! The vision-transformer family of the native engine (plan section 4.1, card P3.1): the PE-Core
//! image encoder at two shape buckets (336 and 224) from one weight file. The architecture comes
//! from the model's manifest, then the weights, the memory plan of a forward pass, execution on
//! `gpu_nn`, and an FP32 host reference of every block (`reference`) that is the oracle of the
//! lowering and of the kernels.
//!
//! Module layout (card phase 3): [`arch`] (`spec`, `tensors`, `graph`), [`weights`] (`layout`,
//! `tables`), [`plan`], [`exec`], [`mod@reference`]; the CLIP family (card P4.4): [`mobileclip`], [`text`]
//! and [`clip`] (their sessions). The plate reader (card P3.2) joins this crate
//! later. The crate names no driver and no kernel: it lowers to a `gpu_nn::net::Program` and
//! `gpu_nn` runs it (plan section 4.2).

#![forbid(unsafe_code)]

pub mod arch;
pub mod cct;
pub mod clip;
mod error;
pub mod exec;
pub mod manifest;
pub mod mobileclip;
pub mod plan;
pub mod reference;
pub mod text;
pub mod weights;

pub use error::SpecError;
