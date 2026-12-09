//! The architecture: [`spec`] (what the manifest says), [`tensors`] (the checkpoint tensors it
//! needs) and [`graph`] (the flat op list it lowers to at a shape bucket).

pub mod builder;
pub mod graph;
pub mod spec;
pub mod tensors;

pub use builder::WeightPlan;
pub use graph::{Lowered, Stop, WeightSource, lower};
pub use spec::{Bucket, PeSpec};
pub use tensors::{TensorPlan, check_manifest, expected_tensors};
