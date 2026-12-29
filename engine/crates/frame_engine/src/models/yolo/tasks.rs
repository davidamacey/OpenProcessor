//! What a model's task changes beside the values of its rows: the shapes it is planned at, and the
//! packing of a classifier's answer, which has no rows of boxes.

use gpu_runtime::Fault;
use yolors::Answer;
use yolors::arch::Task;

use crate::models::families::detector_shapes;

/// The shapes a network of `task`, converted at `own` (`(height, width)`), is served at. `rect` asks
/// for the video shape set ([`detector_shapes`]): boxes and key points are found in a frame of any
/// aspect, a classifier reads a square crop of its own size, so it has that one shape. So does an
/// oriented-box model: the photo plan's `obb` branch letterboxes to that one shape and no video
/// branch reads it, so no video frame reaches it. Its `TensorRT` engine is built for the same
/// shapes (`trt::needed`).
pub(crate) fn planned_shapes(task: Task, own: (usize, usize), rect: bool) -> Vec<(usize, usize)> {
    detector_shapes(own, rect && matches!(task, Task::Detect | Task::Pose))
}

/// The rows of a classifier's `answers` as the server's `output0`: the probability of each of its
/// `classes` classes in the head's order, one row per image. A caller names a column from this
/// model's own `class_names`; the column number means nothing for another model.
///
/// # Errors
///
/// [`Fault::Failed`] for an answer that is not a classifier's, or that has another number of
/// classes.
pub(super) fn pack_classes(answers: &[Answer], classes: usize) -> Result<Vec<f32>, Fault> {
    let mut out = Vec::with_capacity(answers.len() * classes);
    for answer in answers {
        let found = answer
            .classes()
            .ok_or_else(|| Fault::Failed("a classifier gave another task's answer".into()))?;
        if found.probs.len() != classes {
            return Err(Fault::Failed(format!(
                "{} probabilities for a classifier of {classes} classes",
                found.probs.len()
            )));
        }
        out.extend_from_slice(&found.probs);
    }
    Ok(out)
}
