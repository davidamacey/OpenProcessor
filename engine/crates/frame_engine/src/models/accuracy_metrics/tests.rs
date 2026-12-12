//! The accuracy series: shown when the model is loaded, removed when it unloads, a warning and a
//! "not measured" placement told apart.

use prometheus_client::registry::Registry;

use super::*;

fn reading(metric: &'static str, ratio: f64, warning: bool) -> Reading {
    Reading {
        executor: "rust",
        precision: "fp16",
        metric,
        ratio,
        delta_points: -1.5,
        warning,
        dataset: "d".to_owned(),
        measured_on: "2026-12-11".to_owned(),
    }
}

fn text(m: &AccuracyMetrics) -> String {
    let mut registry = Registry::default();
    m.register(&mut registry);
    let mut out = String::new();
    prometheus_client::encoding::text::encode(&mut out, &registry).expect("encodes");
    out
}

#[test]
fn a_series_shows_once_the_model_is_loaded_and_goes_when_it_unloads() {
    let m = AccuracyMetrics::default();
    m.chosen("det", &[reading("det_line_hmean", 0.98, true)]);
    assert!(!text(&m).contains("model=\"det\""), "hidden while loading");
    m.loaded("det", true);
    let shown = text(&m);
    assert!(shown.contains(
        "op_frame_engine_model_accuracy_ratio{model=\"det\",executor=\"rust\",precision=\"fp16\",metric=\"det_line_hmean\"} 0.98"
    ), "{shown}");
    assert!(shown.contains("op_frame_engine_model_accuracy_warning{model=\"det\",executor=\"rust\",precision=\"fp16\",metric=\"det_line_hmean\"} 1"));
    assert!(shown.contains("op_frame_engine_model_accuracy_info{"));
    m.loaded("det", false);
    assert!(!text(&m).contains("model=\"det\""));
}

#[test]
fn a_placement_with_no_measurement_reads_minus_one_and_no_warning() {
    let m = AccuracyMetrics::default();
    m.chosen("face", &[reading("none", -1.0, false)]);
    m.loaded("face", true);
    let shown = text(&m);
    assert!(shown.contains("metric=\"none\"} -1"), "{shown}");
    assert!(shown.contains("op_frame_engine_model_accuracy_warning{model=\"face\",executor=\"rust\",precision=\"fp16\",metric=\"none\"} 0"));
}
