//! The heads: what turns the last feature maps into the answer of a task.
//!
//! The task is an explicit enum read from the manifest ([`Task`]); a task whose head is not
//! implemented is refused with [`SpecError::TaskNotBuilt`], never served as a detector. Built:
//! [`detect_e2e`] (the NMS-free one-to-one detection head of YOLO26, output `[rows, 6]`),
//! [`classify`] (the classification head of both families, output the class probabilities) and
//! [`obb`] (the oriented-box heads of YOLO11 and YOLO26, output `[rows, 7]`). Each further head is
//! one module here, in the order of the plan: `detect_dfl` (YOLO11, with kernel K8 and the NMS
//! K10), `segment`, `pose`. What the heads over three levels share is the private `branches` module.

mod branches;
pub mod classify;
pub mod detect_e2e;
pub mod obb;

use crate::SpecError;
use crate::arch::graph::{Lowered, Lowering, Map};
use crate::arch::spec::{Layer, Module, Spec, Task};

/// Rows kept by the end-to-end decode and the suppression (`Detect.max_det`).
pub const MAX_DET: usize = 300;

/// Refuses a spec whose task or head form has no implementation yet.
///
/// # Errors
///
/// [`SpecError::TaskNotBuilt`] for segment and pose; [`SpecError::NotBuilt`] for a detect head
/// without the one-to-one branch.
pub fn check_task(spec: &Spec) -> Result<(), SpecError> {
    match spec.task {
        Task::Detect if spec.end2end => Ok(()),
        Task::Detect => Err(SpecError::NotBuilt(
            "the detect head without the one-to-one branch (DFL decode and NMS)".to_owned(),
        )),
        Task::Classify | Task::Obb => Ok(()),
        task @ (Task::Segment | Task::Pose) => Err(SpecError::TaskNotBuilt { task }),
    }
}

/// Lowers the head at layer `i` over the maps of the layers before it.
pub(crate) fn lower(
    lw: Lowering,
    spec: &Spec,
    values: &[Map],
    (i, layer): (usize, &Layer),
) -> Result<Lowered, SpecError> {
    check_task(spec)?;
    match layer.module {
        Module::Detect => detect_e2e::lower(lw, spec, values, (i, layer)),
        Module::Obb { .. } => obb::lower(lw, spec, values, (i, layer)),
        Module::Classify => classify::lower(lw, spec, values, (i, layer)),
        Module::Conv { .. }
        | Module::C3k2 { .. }
        | Module::Sppf { .. }
        | Module::C2psa { .. }
        | Module::Upsample { .. }
        | Module::Concat => Err(SpecError::NotBuilt(
            "the last layer is not a head".to_owned(),
        )),
    }
}
