//! The architecture: [`live`] (the manifest's live graph), [`spec`] (the architecture built from it and checked against the family's template), [`graph`] (the flat op list it lowers to)
//! and [`blocks`] (one lowering per module). Module layout of the card, phase 2 of
//! `docs/design/v080_rust/01_lane_cards.md`.

pub mod blocks;
pub mod graph;
pub mod live;
pub mod spec;

pub use graph::{
    Lowered, Lowering, Map, Params, WeightLayout, WeightPlan, expected_tensors, lower,
};
pub use live::{LiveFrom, LiveInput, LiveLayer, LiveModule, LivePost, LiveSpec};
pub use spec::{ClassTower, Layer, Module, Spec, Task, Template};

#[cfg(test)]
mod tests;
