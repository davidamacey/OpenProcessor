//! Evidence documents for the tests: the full passing row set of one text network, and the document around it.
//! The figures are chosen here and their shares are plain divisions, so no reference value comes from the reader.

use serde_json::{Value, json};

use super::Evidence;

/// The card the row sets are measured on.
pub(crate) const CARD: &str = "NVIDIA RTX A6000";

const PIN: &str = "0000000000000000000000000000000000000000000000000000000000000000";

fn dataset(set: &str) -> Value {
    json!({"name": set, "unit": "photos", "items": 400, "files": [{"name": "list.txt", "sha256": PIN}]})
}

fn identity(network: &str, weights: &str, executor: &str) -> Value {
    json!({
        "network": network, "model": "m", "weights_sha256": weights, "executor": executor,
        "precision": "fp16", "card_class": "sm86", "card": CARD,
        "tool_commit": "abc", "measured_on": "2026-12-26"
    })
}

/// `row` with the fields of `more`.
fn with(mut row: Value, more: Value) -> Value {
    if let (Some(row), Value::Object(more)) = (row.as_object_mut(), more) {
        row.extend(more);
    }
    row
}

/// A full passing row set of `network` on the card [`CARD`]: the accuracy entries of its two scores on both sets
/// with true text, from the running engine, and the text reading rows of the four sets.
pub(crate) fn row_set(network: &str, weights: &str, executor: &str) -> (Vec<Value>, Vec<Value>) {
    let metrics = if network == "ocr_det" {
        ["det_line_hmean", "det_word_hmean"]
    } else {
        ["e2e_line_hmean", "e2e_word_accuracy"]
    };
    let mut entries = Vec::new();
    for metric in metrics {
        for set in ["cocotext400", "textocr400"] {
            entries.push(with(
                identity(network, weights, executor),
                json!({
                    "metric": metric, "source": "product_path", "fp32_value": 0.5, "served_value": 0.5,
                    "ratio": 1.0, "delta_points": 0.0, "dataset": dataset(set)
                }),
            ));
        }
    }
    let agreement = ["cocotext400", "textocr400", "coco200", "large"]
        .into_iter()
        .map(|set| {
            let floor = |bar: f64| (set == "large").then_some(bar);
            with(
                identity(network, weights, executor),
                json!({
                    "dataset": dataset(set),
                    "fp32_lines": 1000, "lines_found": 999, "lines_found_share": 999.0 / 1000.0,
                    "lines_found_floor": 0.985, "lines_found_pooled_floor": 0.99,
                    "identical_lines": 960, "identical_share": 960.0 / 999.0, "identical_floor": floor(0.9),
                    "sure_lines": 980, "sure_identical_lines": 970, "sure_identical_share": 970.0 / 980.0,
                    "sure_identical_floor": floor(0.95),
                    "photos_without_fp32_lines": 100, "false_lines": 0, "false_lines_per_100": 0.0,
                    "false_lines_per_100_ceiling": 1.0, "fp16_non_finite": 0, "fp16_non_finite_ceiling": 0
                }),
            )
        })
        .collect();
    (entries, agreement)
}

/// The evidence file's text with these rows.
pub(crate) fn document(entries: &[Value], agreement: &[Value]) -> String {
    json!({"schema": 2, "bar": 0.99, "entries": entries, "agreement": agreement}).to_string()
}

/// The evidence of `sets`, for the life of the test process (the sessions hold a `'static` one).
pub(crate) fn evidence(sets: &[(Vec<Value>, Vec<Value>)]) -> &'static Evidence {
    let entries: Vec<Value> = sets.iter().flat_map(|(e, _)| e.clone()).collect();
    let agreement: Vec<Value> = sets.iter().flat_map(|(_, a)| a.clone()).collect();
    let parsed = Evidence::parse(&document(&entries, &agreement)).expect("a valid evidence file");
    Box::leak(Box::new(parsed))
}
