//! The architecture: [`live`] (the manifest's live graph), [`spec`] (the architecture built from it and checked against the family's template), [`graph`] (the flat op list it lowers to)
//! and [`blocks`] (one lowering per module); `pad` widens a head's hidden maps to whole 16-byte rows; [`tail`] cuts a lowered program into the trunk a `TensorRT` engine runs and the tail `gpu_nn` runs. Module layout of the card, phase 2 of
//! `docs/design/v080_rust/01_lane_cards.md`.

pub mod blocks;
pub mod graph;
pub mod live;
mod pad;
pub mod spec;
pub mod tail;

pub use graph::{
    Fusion, Lowered, Lowering, Map, Params, Part, WeightLayout, WeightPlan, expected_tensors,
    lower, lower_with,
};
pub use live::{LiveFrom, LiveInput, LiveLayer, LiveModule, LivePost, LiveSpec};
pub use spec::{ClassTower, Layer, Module, Spec, Task, Template};
pub use tail::{Tail, TailError, lower_tail};

#[cfg(test)]
mod tests;
