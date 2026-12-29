//! An oriented-box model on the TensorRT executor over the fake card: a current engine of its
//! three maps runs there, one that lacks the angle map is refused by that name, and with no engine
//! the model is served as a detector without one is.

use super::*;

#[test]
fn a_current_oriented_engine_runs_on_tensorrt_and_one_without_angles_is_refused_by_that_name() {
    for name in ["tiny_obb26", "tiny_obb11"] {
        runs_on_tensorrt_and_is_refused_without(name, &["box", "cls", "angle"], "angle");
    }
}

#[test]
fn an_oriented_model_with_no_engine_says_it_is_missing_under_auto_and_is_refused_under_tensorrt() {
    let spec = task_spec("tiny_obb26");
    let (_root, at) = task_version("tiny_obb26");
    let f = fixture_card();
    let (s, _) = sessions(&f, Ok(host()), every(ExecutorChoice::TensorRt));
    let why = s
        .place_yolo("obb", &at, &spec, &[HW], &f.governor)
        .expect_err("no engine")
        .to_string();
    assert!(why.contains("found none"), "{why}");

    let (s, _) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let placement = s
        .place_yolo("obb", &at, &spec, &[HW], &f.governor)
        .expect("placed on rust");
    assert_eq!(placement.resolution.executor, Executor::Rust);
    assert_eq!(placement.resolution.reason.name(), "engine_missing");
    assert!(placement.trt.is_none() && placement.lease().is_none());
}
