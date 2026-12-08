//! The FP32 host reference of every block ([`ops`]) and of the whole model ([`model`]): the
//! oracle of the lowering and of the kernels, written the way `PyTorch` states the model.

pub mod model;
pub mod ops;

pub use model::{ReferenceError, Stages, forward};
