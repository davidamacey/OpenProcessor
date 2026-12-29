//! A pose model on the TensorRT executor over the fake card: a current engine of its three maps
//! runs there, and one that lacks the key-point map is refused by that name.

use super::*;

#[test]
fn a_current_pose_engine_runs_on_tensorrt_and_one_without_key_points_is_refused_by_that_name() {
    a_current_engine_runs_on_tensorrt("tiny_pose26", &["box", "cls", "kpt"]);
    an_engine_without_a_map_is_refused("tiny_pose26", &["box", "cls", "kpt"], "kpt");
}
