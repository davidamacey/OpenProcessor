//! A classifier on the TensorRT executor over the fake card: a current engine of its logits runs
//! there, and with no engine it is served as a detector without one is. The refusal of another map
//! is the lease's (`trt::detect`): an engine of no output at all is not a valid `engine.json`.

use super::*;

#[test]
fn a_current_classifier_engine_runs_on_tensorrt() {
    for name in ["tiny_cls26", "tiny_cls11"] {
        a_current_engine_runs_on_tensorrt(name, &["logits"]);
    }
}

#[test]
fn a_classifier_with_no_engine_says_it_is_missing_under_auto_and_is_refused_under_tensorrt() {
    with_no_engine_it_is_missing("tiny_cls26");
}
