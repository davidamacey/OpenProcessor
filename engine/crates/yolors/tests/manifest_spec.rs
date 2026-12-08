//! The manifest's `spec` is the source of the architecture and the family's template only checks
//! it: a `model.json` the P2.1 converter wrote (`export/weights/yolo.py` `convert` and `verify`,
//! run by `tests/fixtures/make_fixtures.py` on a tiny synthetic YOLO26) builds the architecture the
//! template describes, and every way the two can differ is a typed refusal. The task names are the
//! converter's and the schema's, spelled the same.

mod common;

use std::path::PathBuf;

use common::{tiny, tiny_dir};
use serde_json::{Value, json};
use yolors::SpecError;
use yolors::arch::{Spec, Task, Template, lower};
use yolors::manifest::Manifest;

fn fixture() -> Value {
    let text = std::fs::read_to_string(tiny_dir().join("model.json")).expect("model.json");
    serde_json::from_str(&text).expect("json")
}

/// The tiny template: the family's own with the fixture's scale.
fn template() -> Template {
    Template::builtin("yolo26", Task::Detect)
        .expect("the yolo26 template")
        .with_scale("t", [0.5, 0.03125, 1024.0])
}

/// The fixture's manifest after `edit`, built against the template.
fn build_with(edit: impl FnOnce(&mut Value)) -> Result<Spec, SpecError> {
    let mut value = fixture();
    edit(&mut value);
    let manifest = Manifest::parse(&value.to_string())?;
    Spec::from_manifest_with(&manifest, &template())
}

#[test]
fn the_converters_spec_builds_what_the_template_checks() {
    let (manifest, spec) = tiny();
    let from_template = Spec::from_template(&template(), &manifest).expect("the template's spec");
    assert_eq!(spec.layers, from_template.layers);
    assert_eq!((spec.reg_max, spec.end2end), (1, true));
    assert_eq!(spec.strides, [8, 16, 32]);
    assert!(from_template.strides.is_empty());
    assert_eq!(spec.task, Task::Detect);
    assert_eq!(manifest.spec.layers.len(), spec.layers.len());
    lower(&spec, (64, 64)).expect("the model lowers at the converter's input size");
}

#[test]
fn the_task_names_are_the_ones_the_schema_and_the_converter_write() {
    let schema: Value = serde_json::from_str(
        &std::fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../../contracts/json/model_manifest_v1.json"),
        )
        .expect("the manifest schema"),
    )
    .expect("json");
    let schema_names: Vec<&str> = schema["properties"]["task"]["anyOf"][0]["enum"]
        .as_array()
        .expect("the task enum")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let ours: Vec<&str> = [
        Task::Detect,
        Task::Segment,
        Task::Pose,
        Task::Classify,
        Task::Obb,
    ]
    .iter()
    .map(|t| t.name())
    .collect();
    assert_eq!(ours, schema_names);
    for name in &ours {
        assert_eq!(Task::parse(name).expect("a task").name(), *name);
    }
    // What the converter wrote for the tiny detector.
    assert_eq!(fixture()["task"], json!("detect"));
}

#[test]
fn a_manifest_without_a_spec_is_refused() {
    let mut value = fixture();
    value.as_object_mut().expect("an object").remove("spec");
    assert!(matches!(
        Manifest::parse(&value.to_string()),
        Err(SpecError::Manifest(m)) if m.contains("spec")
    ));
}

#[test]
fn a_layer_class_the_crate_has_no_block_for_is_refused_by_name() {
    let error = build_with(|v| v["spec"]["layers"][3]["type"] = json!("Focus"))
        .expect_err("an unknown class");
    assert_eq!(
        error,
        SpecError::UnknownModule {
            layer: 3,
            module: "Focus".to_owned()
        }
    );
}

#[test]
fn a_live_graph_the_template_does_not_describe_is_refused() {
    // The SPPF of the template adds its input (shortcut and equal channels); a live module that
    // does not is a different graph.
    let error = build_with(|v| v["spec"]["layers"][9]["attrs"]["add"] = json!(false))
        .expect_err("a differing SPPF");
    assert!(
        matches!(error, SpecError::Disagrees { layer: Some(9), .. }),
        "{error:?}"
    );
    // A head with a DFL is not the one-to-one head of the template.
    let error = build_with(|v| v["spec"]["layers"][23]["attrs"]["reg_max"] = json!(16))
        .expect_err("a differing head");
    assert!(
        matches!(error, SpecError::Disagrees { layer: None, .. }),
        "{error:?}"
    );
}

#[test]
fn a_template_of_another_width_disagrees_where_the_widths_first_differ() {
    let (manifest, _) = tiny();
    let wider = Template::builtin("yolo26", Task::Detect)
        .expect("template")
        .with_scale("t", [0.5, 0.0625, 1024.0]);
    let error = Spec::from_manifest_with(&manifest, &wider).expect_err("another width");
    assert!(
        matches!(error, SpecError::Disagrees { layer: Some(2), .. }),
        "{error:?}"
    );
}

#[test]
fn attention_attributes_the_lowering_does_not_derive_are_refused() {
    let error =
        build_with(|v| {
            v["spec"]["layers"][10]["children"]["m"]["children"]["0"]["children"]["attn"]["attrs"]
                ["num_heads"] = json!(2);
        })
        .expect_err("two heads where the lowering derives one");
    assert!(
        matches!(&error, SpecError::BadArguments { layer: 10, reason, .. } if reason.contains("heads")),
        "{error:?}"
    );
}

#[test]
fn a_spec_that_names_another_model_than_the_manifest_is_refused() {
    for edit in [
        (|v: &mut Value| v["spec"]["scale"] = json!("s")) as fn(&mut Value),
        |v| v["spec"]["input"]["size"] = json!([96, 96]),
        |v| v["spec"]["postprocess"]["max_det"] = json!(100),
        |v| v["spec"]["postprocess"]["kind"] = json!("nms"),
        |v| v["spec"]["layers"][23]["attrs"]["nc"] = json!(80),
    ] {
        let error = build_with(edit).expect_err("a spec that disagrees with the manifest");
        assert!(
            matches!(error, SpecError::Live(_) | SpecError::BadArguments { .. }),
            "{error:?}"
        );
    }
}

#[test]
fn strides_the_layers_do_not_give_are_refused_when_lowering() {
    let spec = build_with(|v| v["spec"]["layers"][23]["attrs"]["strides"] = json!([8, 16, 16]))
        .expect("the strides are checked when the head is lowered");
    let error = lower(&spec, (64, 64)).expect_err("strides the layers do not give");
    assert!(
        matches!(error, SpecError::Live(ref m) if m.contains("strides")),
        "{error:?}"
    );
}
