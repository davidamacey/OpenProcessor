//! A pose model on the TensorRT executor over the fake card: a current engine of its three maps
//! runs there, and one that lacks the key-point map is refused by that name.

use super::*;

#[test]
fn a_current_pose_engine_runs_on_tensorrt_and_one_without_key_points_is_refused_by_that_name() {
    runs_on_tensorrt_and_is_refused_without("tiny_pose26", &["box", "cls", "kpt"], "kpt");
}
