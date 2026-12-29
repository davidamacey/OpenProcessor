//! An oriented-box model on the TensorRT executor over the fake card: a current engine of its
//! three maps runs there, one that lacks the angle map is refused by that name, and with no engine
//! the model is served as a detector without one is.

use super::*;

#[test]
fn a_current_oriented_engine_runs_on_tensorrt_and_one_without_angles_is_refused_by_that_name() {
    for name in ["tiny_obb26", "tiny_obb11"] {
        a_current_engine_runs_on_tensorrt(name, &["box", "cls", "angle"]);
        an_engine_without_a_map_is_refused(name, &["box", "cls", "angle"], "angle");
    }
}

#[test]
fn an_oriented_model_with_no_engine_says_it_is_missing_under_auto_and_is_refused_under_tensorrt() {
    with_no_engine_it_is_missing("tiny_obb26");
}
