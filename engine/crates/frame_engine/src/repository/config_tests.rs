//! The `config.pbtxt` reader: what it reads, what the batcher gets, and what it refuses.

use std::time::Duration;

use super::config::{ConfigError, DEFAULT_MAX_QUEUE_SIZE, parse};

const BASE: &str = r#"
name: "m"
platform: "tensorrt_plan"
max_batch_size: 32
input [ { name: "images" data_type: TYPE_UINT8 dims: [ 3, 336, 336 ] } ]
output [ { name: "image_embeddings" data_type: TYPE_FP32 dims: [ 1024 ] } ]
dynamic_batching { preferred_batch_size: [ 4, 8, 16, 32 ] max_queue_delay_microseconds: 2000 }
instance_group [ { count: 2 kind: KIND_GPU gpus: [ 0 ] } ]
parameters: { key: "GPU_MIB_PER_INSTANCE" value: { string_value: "1536" } }
"#;

fn refused(extra: &str) -> ConfigError {
    parse(&format!("{BASE}\n{extra}")).expect_err("refused")
}

#[test]
fn a_config_in_the_subset_gives_the_batcher_and_the_facts_the_callers_read() {
    let c = parse(BASE).expect("parses");
    assert_eq!(
        (c.name(), c.platform(), c.instance_count()),
        ("m", "tensorrt_plan", 2)
    );
    assert_eq!(c.parameters().get("GPU_MIB_PER_INSTANCE"), Some(&"1536"));
    let b = c.batcher().expect("a batcher");
    assert_eq!(b.preferred_batch_sizes, [4, 8, 16, 32]);
    assert_eq!(b.max_batch, 32);
    assert_eq!(b.max_queue_delay, Duration::from_millis(2));
    assert_eq!(
        b.max_queue_size, DEFAULT_MAX_QUEUE_SIZE,
        "a queue is always bounded"
    );
    assert_eq!(c.proto().input[0].dims, [3, 336, 336]);
}

#[test]
fn the_queue_policy_sets_the_bound() {
    let text = BASE.replace(
        "max_queue_delay_microseconds: 2000 }",
        "max_queue_delay_microseconds: 2000 default_queue_policy { max_queue_size: 128 timeout_action: REJECT } }",
    );
    assert_eq!(
        parse(&text)
            .expect("parses")
            .batcher()
            .expect("batcher")
            .max_queue_size,
        128
    );
}

#[test]
fn a_model_that_does_not_batch_has_a_batch_of_one() {
    let text = "name: \"m\"\nplatform: \"p\"\n";
    let b = parse(text).expect("parses").batcher().expect("batcher");
    assert_eq!((b.max_batch, b.preferred_batch_sizes.len()), (1, 0));
    assert_eq!(parse(text).expect("parses").instance_count(), 1);
}

#[test]
fn a_set_field_outside_the_subset_refuses_the_model_naming_its_path() {
    for (extra, path) in [
        (
            "model_warmup [ { name: \"w\" batch_size: 1 } ]",
            "model_warmup",
        ),
        ("response_cache { enable: true }", "response_cache"),
        (
            "model_transaction_policy { decoupled: true }",
            "model_transaction_policy",
        ),
        (
            "optimization { priority: PRIORITY_MAX }",
            "optimization.priority",
        ),
        (
            "default_model_filename: \"x.plan\"",
            "default_model_filename",
        ),
    ] {
        let why = refused(extra);
        assert!(
            matches!(&why, ConfigError::OutsideSubset { path: p } if p == path),
            "{extra}: {why}"
        );
    }
    assert!(matches!(
        parse("name: \"m\"\nsequence_batching { max_sequence_idle_microseconds: 5 }"),
        Err(ConfigError::OutsideSubset { path }) if path == "sequence_batching"
    ));
    let nested = BASE.replace(
        "max_queue_delay_microseconds: 2000 }",
        "max_queue_delay_microseconds: 2000 priority_levels: 3 }",
    );
    assert!(matches!(
        parse(&nested),
        Err(ConfigError::OutsideSubset { path }) if path == "dynamic_batching.priority_levels"
    ));
    let input = BASE.replace(
        "dims: [ 3, 336, 336 ]",
        "dims: [ 3, 336, 336 ] allow_ragged_batch: true",
    );
    assert!(matches!(
        parse(&input),
        Err(ConfigError::OutsideSubset { path }) if path == "input.allow_ragged_batch"
    ));
}

#[test]
fn a_value_the_batcher_does_not_build_is_refused() {
    for (from, to, field) in [
        (
            "max_queue_delay_microseconds: 2000 }",
            "max_queue_delay_microseconds: 2000 preserve_ordering: true }",
            "preserve_ordering",
        ),
        (
            "max_queue_delay_microseconds: 2000 }",
            "max_queue_delay_microseconds: 2000 default_queue_policy { timeout_action: DELAY } }",
            "timeout_action",
        ),
        ("kind: KIND_GPU", "kind: KIND_CPU", "instance_group.kind"),
        (
            "preferred_batch_size: [ 4, 8, 16, 32 ]",
            "preferred_batch_size: [ 8, 4 ]",
            "batcher",
        ),
        (
            "preferred_batch_size: [ 4, 8, 16, 32 ]",
            "preferred_batch_size: [ 64 ]",
            "batcher",
        ),
        ("max_batch_size: 32", "max_batch_size: -1", "max_batch_size"),
        ("dims: [ 1024 ]", "dims: [ 0 ]", "output"),
    ] {
        let why = parse(&BASE.replace(from, to)).expect_err(field);
        assert!(why.to_string().contains(field), "{field}: {why}");
    }
}

#[test]
fn text_that_is_not_a_model_config_is_a_parse_error() {
    for text in [
        "name: ",
        "nme: \"m\"",
        "name: \"m\" max_batch_size: \"x\"",
        "{",
    ] {
        assert!(matches!(parse(text), Err(ConfigError::Parse(_))), "{text}");
    }
    assert!(matches!(
        parse(""),
        Err(ConfigError::Invalid { field: "name", .. })
    ));
}

#[test]
fn a_default_valued_field_is_not_set_and_costs_nothing() {
    let text = format!("{BASE}\nbackend: \"\"\n");
    assert!(parse(&text).is_ok());
}

#[test]
fn a_message_list_without_its_colon_reads_as_the_shipped_configs_write_it_and_strings_and_comments_are_left_alone()
 {
    let text = "name: \"a [ b\" # input [ not a field\nplatform: 'c\\' [ d'\ninput [ { name: \"x\" data_type: TYPE_FP32 dims: [ 2 ] } ]\n";
    let c = parse(text).expect("parses");
    assert_eq!((c.name(), c.platform()), ("a [ b", "c' [ d"));
    assert_eq!(c.proto().input[0].dims, [2]);
}

fn tracked(name: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../models")
        .join(name)
        .join("config.pbtxt");
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[test]
fn a_config_gives_the_tensor_table_the_contract_pins_for_every_shipped_model() {
    let pinned = &crate::wire::contract::contract().tensor_models;
    assert!(!pinned.is_empty());
    for want in pinned {
        let got = parse(&tracked(&want.name))
            .expect("a tracked config parses")
            .tensor_model()
            .expect("a table");
        assert_eq!(&got, want, "{}", want.name);
    }
}

#[test]
fn a_tensor_table_needs_a_tensor_of_a_datatype_with_a_size() {
    let no_inputs = "name: \"m\"\nmax_batch_size: 4\noutput [ { name: \"o\" data_type: TYPE_FP32 dims: [ 2 ] } ]\n";
    let no_outputs = "name: \"m\"\nmax_batch_size: 4\ninput [ { name: \"i\" data_type: TYPE_FP32 dims: [ 2 ] } ]\n";
    let text = BASE.replace("TYPE_FP32", "TYPE_STRING");
    for (case, config) in [
        ("no inputs", no_inputs.to_owned()),
        ("no outputs", no_outputs.to_owned()),
        ("a string tensor", text),
    ] {
        let parsed = parse(&config).expect("parses");
        assert!(
            matches!(parsed.tensor_model(), Err(ConfigError::Invalid { .. })),
            "{case}"
        );
    }
}
