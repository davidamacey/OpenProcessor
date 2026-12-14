//! A missing input of a device test fails it, naming the variable and what it is.

use gpu_parity::inputs::{optional, required, required_path};

const UNSET: &str = "OP_GPU_PARITY_TEST_VARIABLE_THAT_IS_NEVER_SET";

#[test]
#[should_panic(
    expected = "missing input OP_GPU_PARITY_TEST_VARIABLE_THAT_IS_NEVER_SET: a model folder"
)]
fn a_missing_input_fails_naming_the_variable_and_what_it_is() {
    let _ = required(UNSET, "a model folder");
}

#[test]
#[should_panic(
    expected = "missing input OP_GPU_PARITY_TEST_VARIABLE_THAT_IS_NEVER_SET: a photo set"
)]
fn a_missing_path_fails_the_same_way() {
    let _ = required_path(UNSET, "a photo set");
}

#[test]
fn an_unset_knob_is_none() {
    assert_eq!(optional(UNSET), None);
}

#[test]
fn a_set_input_is_returned() {
    assert!(!required("PATH", "the search path").is_empty());
}
