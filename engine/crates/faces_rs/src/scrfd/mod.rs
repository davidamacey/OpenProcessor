//! SCRFD 10G (`scrfd_10g_bnkps` of insightface), the face detector: a `ResNet`-V1e backbone, a PAFPN neck
//! and a three-level head, answering the raw heads of the shipped graph (scores, box distances and
//! five keypoints per anchor). The anchors, the box decode and the non-maximum suppression stay in the
//! frame engine.
//!
//! [`ScrfdSpec`] reads the converter's `spec`, [`tensors`] names the checkpoint tensors it needs,
//! [`lower`] builds the `gpu_nn` program and [`Heads`] splits its output; the FP32 reference forward is
//! [`reference::forward`](mod@reference).

mod graph;
mod heads;
pub mod reference;
mod spec;

pub use graph::{lower, lower_with};
pub use heads::{Heads, Level, cells_per_level};
pub use spec::{ScrfdSpec, StageSpec, tensors};
