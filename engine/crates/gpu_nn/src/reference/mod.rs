//! The host side of every kernel.
//!
//! - [`elementwise`], [`norm`] and [`select`] are the oracles: f64 arithmetic (or integer
//!   selection) in the order a textbook states, the reference of rung 2 of the parity ladder
//!   (plan section 7).
//! - [`emulate`] runs each kernel's arithmetic as written, FP32 and the same reduction order, so
//!   a limit can be set as twice the larger of its error and the device's.
//!
//! Both are CUDA-free and tested on any machine; the GPU legs compare the device against them.

pub mod anchor;
pub mod attn;
pub mod clip;
pub mod conv;
pub mod convmma;
pub mod elementwise;
pub mod emulate;
pub mod linear;
pub mod nms;
pub mod norm;
pub mod obb;
pub mod real;
pub mod segpose;
pub mod select;
pub mod storage;
pub mod track;
pub mod vprep;
pub mod yolo;
