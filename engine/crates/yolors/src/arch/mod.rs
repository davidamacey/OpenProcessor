//! The architecture: [`spec`] (what the manifest says), [`graph`] (the flat op list it lowers to)
//! and [`blocks`] (one lowering per module). Module layout of the card, phase 2 of
//! `docs/design/v080_rust/01_lane_cards.md`.

pub mod blocks;
pub mod graph;
pub mod spec;

pub use graph::{
    Lowered, Lowering, Map, Params, WeightLayout, WeightPlan, expected_tensors, lower,
};
pub use spec::{Layer, Module, Spec, Task, Template};

#[cfg(test)]
mod tests;
