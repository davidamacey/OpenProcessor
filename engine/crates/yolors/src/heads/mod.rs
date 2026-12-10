//! The heads: what turns the last feature maps into the answer of a task.
//!
//! The task is an explicit enum read from the manifest ([`Task`]); a task whose head is not
//! implemented is refused with [`SpecError::TaskNotBuilt`], never served as a detector. Built:
//! [`detect_e2e`] (the NMS-free one-to-one detection head of YOLO26, output `[rows, 6]`),
//! [`detect_dfl`] (YOLO11's one-to-many detection head with its DFL and the export's NMS, same output),
//! [`classify`] (the classification head of both families, output the class probabilities),
//! [`obb`] (the oriented-box heads of YOLO11 and YOLO26, output `[rows, 7]`), [`segment`] (YOLO26's
//! segmentation head: rows with mask coefficients and the packed masks) and [`pose`] (YOLO26's pose
//! head: rows with keypoints). The segmentation and pose heads serve both families: YOLO26's one-to-one
//! decode, or YOLO11's DFL and axis-aligned NMS (kernel K10, the private `branches::nms_rows`). What the
//! heads over three levels share is the private `branches` module.

mod branches;
pub mod classify;
pub mod detect_anchors;
pub mod detect_dfl;
pub mod detect_e2e;
pub mod obb;
pub mod pose;
mod proto;
pub mod segment;

use crate::SpecError;
use crate::arch::graph::{Lowered, Lowering, Map};
use crate::arch::spec::{Layer, Module, Spec, Task};

/// Rows kept by the end-to-end decode and the suppression (`Detect.max_det`).
pub const MAX_DET: usize = 300;

/// Refuses a spec whose task or head form has no implementation yet.
///
/// # Errors
///
/// [`SpecError::TaskNotBuilt`] for a head that serves another task; [`SpecError::NotBuilt`] for a detect,
/// segmentation or pose head with neither the one-to-one branch nor a suppression recipe.
pub fn check_task(spec: &Spec) -> Result<(), SpecError> {
    // A spec whose head serves another task (a detector's rows under a segmentation task) is refused,
    // never served as the other.
    if spec
        .layers
        .last()
        .and_then(|l| l.module.task())
        .is_some_and(|served| served != spec.task)
    {
        return Err(SpecError::TaskNotBuilt { task: spec.task });
    }
    match spec.task {
        Task::Detect | Task::Segment | Task::Pose if spec.end2end || spec.nms.is_some() => Ok(()),
        Task::Detect | Task::Segment | Task::Pose => Err(SpecError::NotBuilt(
            "a one-to-many head whose spec records no suppression recipe".to_owned(),
        )),
        Task::Classify | Task::Obb => Ok(()),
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
        Module::Detect if spec.end2end => detect_e2e::lower(lw, spec, values, (i, layer)),
        Module::Detect => detect_dfl::lower(lw, spec, values, (i, layer)),
        Module::DetectAnchors { na } => detect_anchors::lower(lw, spec, values, (i, layer, na)),
        Module::Obb { .. } => obb::lower(lw, spec, values, (i, layer)),
        Module::Segment { .. } => segment::lower(lw, spec, values, (i, layer)),
        Module::Pose { .. } => pose::lower(lw, spec, values, (i, layer)),
        Module::Classify => classify::lower(lw, spec, values, (i, layer)),
        Module::Conv { .. }
        | Module::C2 { .. }
        | Module::C2f { .. }
        | Module::C3 { .. }
        | Module::C3k2 { .. }
        | Module::Sppf { .. }
        | Module::C2psa { .. }
        | Module::Upsample { .. }
        | Module::Concat => Err(SpecError::NotBuilt(
            "the last layer is not a head".to_owned(),
        )),
    }
}
