//! The accuracy gauge of a loaded model, on the fake card.

use super::*;

/// The text exposition of the accuracy ratio gauge.
fn accuracy_gauge(metrics: &ModelMetrics) -> String {
    let mut registry = Registry::default();
    metrics.register(&mut registry);
    let mut text = String::new();
    prometheus_client::encoding::text::encode(&mut text, &registry).expect("encodes");
    text.lines()
        .filter(|l| l.starts_with("op_frame_engine_model_accuracy_ratio{"))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn a_loaded_model_with_no_measurement_reads_not_measured_in_the_accuracy_gauge() {
    let f = fixture_card();
    let (s, _trt) = sessions(&f, Ok(host()), every(ExecutorChoice::Auto));
    let (_current, at) = model(Some("NVIDIA RTX A6000"));
    load(&f, &s, &at).expect("loads");
    assert_eq!(
        accuracy_gauge(&f.metrics),
        "op_frame_engine_model_accuracy_ratio{model=\"det\",executor=\"tensorrt\",precision=\"fp32\",metric=\"none\",card=\"\",dataset=\"\"} -1.0"
    );
}

#[test]
fn a_rust_placement_names_its_card_without_the_tensorrt_library() {
    let f = fixture_card();
    let (s, _trt) = sessions(
        &f,
        Err("cannot load TensorRT".to_owned()),
        every(ExecutorChoice::Rust),
    );
    let (_current, at) = model(Some("NVIDIA RTX A6000"));
    let unknown = s.served(&at, Executor::Rust, Some(Precision::Fp16));
    assert_eq!(
        unknown.card_class, None,
        "no card is known until the sessions are told it"
    );
    let s = s.with_card((8, 6));
    let served = s.served(&at, Executor::Rust, Some(Precision::Fp16));
    assert_eq!(served.card_class.as_deref(), Some("sm86"));
    assert_eq!(served.precision, Some("fp16"));
}
