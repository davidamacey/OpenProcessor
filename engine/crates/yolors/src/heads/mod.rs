//! The heads: what turns the last feature maps into the answer of a task.
//!
//! The task is an explicit enum read from the manifest ([`Task`]); a task whose head is not
//! implemented is refused with [`SpecError::TaskNotBuilt`], never served as a detector. Built:
//! [`detect_e2e`] (the NMS-free one-to-one detection head of YOLO26, output `[rows, 6]`). Each
//! further head is one module here, in the order of the plan: `detect_dfl` (YOLO11, with kernel
//! K8 and the NMS K10), `segment`, `pose`, `classify`, `obb`.

pub mod detect_e2e;

use crate::SpecError;
use crate::arch::graph::{Lowered, Lowering, Map};
use crate::arch::spec::{Layer, Spec, Task};

/// Refuses a spec whose task or head form has no implementation yet.
///
/// # Errors
///
/// [`SpecError::TaskNotBuilt`] for every task but detect; [`SpecError::NotBuilt`] for a detect
/// head that is not the one-to-one form.
pub fn check_task(spec: &Spec) -> Result<(), SpecError> {
    match spec.task {
        Task::Detect if spec.end2end => Ok(()),
        Task::Detect => Err(SpecError::NotBuilt(
            "the detect head without the one-to-one branch (DFL decode and NMS)".to_owned(),
        )),
        task => Err(SpecError::TaskNotBuilt { task }),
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
    detect_e2e::lower(lw, spec, values, (i, layer))
}
