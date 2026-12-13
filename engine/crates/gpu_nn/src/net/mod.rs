//! Static networks of the engine's NHWC kernels: a [`Program`] is the flat list of launches of
//! one forward pass, over buffers that a memory plan packs into one arena, run by the [`host`]
//! runner (the reference path, CPU-only) and by the [`cuda`] runner, which issues the launchers of
//! [`crate::kernels`] on the same arena offsets.
//!
//! A model family (`yolors`, later `faces_rs`) lowers its architecture to a [`Program`] and plans
//! its buffers; it never launches a kernel itself. This keeps every `cudakit` call in this crate
//! (plan section 4.2: family crates never name the driver) and lets one CPU test run exactly the
//! steps the GPU runs, in the same views, on the same arena offsets.
//!
//! Buffers are NHWC: `rows` pixel rows of `c` channels per image. A [`View`] is a channel range
//! and a row offset of one buffer, so a concatenation is several convolutions writing into
//! disjoint channel ranges of one buffer, and a channel split is a view with an offset. Every
//! step names its input and output views and its spatial size; the sizes are checked by
//! [`Program::validate`] before anything runs.

pub mod anchor;
pub mod clip;
pub mod cuda;
pub mod faces;
pub mod fp16;
pub mod half;
pub mod heads;
pub mod host;
pub mod nms;
mod program;
pub mod segpose;
pub mod session;
pub mod tune;
mod values;
pub mod vit;

pub use program::{
    Attn, BufferDesc, BufferId, Conv, ConvKind, Decode, DecodeBuffers, FirstConv, MAX_MAPS, Maps,
    MaxBlur, Pool, Program, ProgramError, ProgramInput, RowForm, Step, TooManyMaps, View,
    WeightDesc, WeightId, Window,
};
pub use values::LoadValues;
