//! The evidence file, its strict reader, the lookup by what was placed, the 99 % rule and the row sets.

use gpu_nn::net::fp16::Precision;
use serde_json::{Value, json};

use super::test_rows::{CARD, document, evidence, row_set};
use super::*;
use crate::models::config::RowsPrecisions;
use crate::models::rows_precision::{AutoRule, RowsNet};

/// The documents both readers must take or refuse alike; `tests/codegen/test_precision_evidence_parity.py` reads
/// the same file.
const CASES: &str = include_str!("../../../tests/golden/precision_evidence_cases.json");

const DET: &str = "eb13b44b25bb36f89528b68720af8a61d9cf381176107f465db1757b65d086e1";
const AMPERE: (u32, u32) = (8, 6);

/// One entry of `metric` with the scores `fp32` and `served` (percent), ratio and delta computed.
fn entry(metric: &str, fp32: f64, served: f64) -> Value {
    json!({
        "network": "ocr_det", "model": "m", "weights_sha256": DET, "executor": "rust", "precision": "fp16",
        "card_class": "sm86", "card": "c", "metric": metric, "source": "model_harness",
        "fp32_value": fp32, "served_value": served, "ratio": served / fp32,
        "delta_points": (served - fp32) * 100.0,
        "dataset": {"name": "d", "unit": "photos", "items": 1, "files": [{"name": "f", "sha256": DET}]},
        "tool_commit": "abc", "measured_on": "2026-12-11"
    })
}

fn doc(entries: &[Value]) -> String {
    document(entries, &[])
}

fn served(
    sha: Option<&str>,
    executor: &'static str,
    precision: Option<&'static str>,
    card: Option<&str>,
) -> Served {
    Served {
        weights_sha256: sha.map(str::to_owned),
        executor,
        precision,
        card_class: card.map(str::to_owned),
    }
}

#[test]
fn the_committed_file_is_valid() {
    let evidence = Evidence::builtin().expect("the compiled-in file parses");
    assert!(!evidence.entries().is_empty());
}

#[test]
fn an_unknown_field_a_wrong_schema_and_a_wrong_bar_are_refused() {
    let mut e = entry("det_line_hmean", 100.0, 100.0);
    e["extra"] = json!(1);
    assert!(Evidence::parse(&doc(&[e])).is_err());
    let text = doc(&[entry("det_line_hmean", 100.0, 100.0)]);
    assert!(Evidence::parse(&text.replace("\"schema\":2", "\"schema\":1")).is_err());
    assert!(Evidence::parse(&text.replace("\"bar\":0.99", "\"bar\":0.95")).is_err());
}

#[test]
fn a_metric_outside_the_bounded_set_is_refused() {
    let e = entry("something_new", 100.0, 100.0);
    assert!(Evidence::parse(&doc(&[e])).is_err());
}

#[test]
fn a_ratio_that_is_not_the_scores_ratio_is_refused() {
    let mut e = entry("det_line_hmean", 100.0, 98.0);
    e["ratio"] = json!(1.0);
    let why = Evidence::parse(&doc(&[e])).expect_err("refused");
    assert!(why.contains("ratio"), "{why}");
}

#[test]
fn an_error_rate_is_judged_by_fp32s_error_over_the_served_one() {
    let mut e = entry("rec_cer", 1.0, 1.02);
    e["network"] = json!("ocr_rec");
    e["ratio"] = json!(1.0 / 1.02);
    e["delta_points"] = json!((1.0 - 1.02) * 100.0);
    let evidence = Evidence::parse(&doc(&[e])).expect("valid");
    assert!(evidence.entries()[0].warns());
}

#[test]
fn a_key_listed_twice_is_refused() {
    let e = entry("det_line_hmean", 100.0, 100.0);
    assert!(Evidence::parse(&doc(&[e.clone(), e])).is_err());
}

#[test]
fn a_digest_that_is_not_64_lowercase_hex_digits_is_refused() {
    let mut e = entry("det_line_hmean", 100.0, 100.0);
    e["weights_sha256"] = json!("ABC");
    assert!(Evidence::parse(&doc(&[e])).is_err());
}

#[test]
fn exactly_99_percent_passes_and_a_hair_below_warns() {
    let at = |served: f64| {
        let evidence =
            Evidence::parse(&doc(&[entry("det_line_hmean", 100.0, served)])).expect("valid");
        evidence.entries()[0].warns()
    };
    assert!(!at(99.0), "0.99 exactly is not a loss");
    assert!(at(98.9), "0.989 is");
    assert!(!at(99.1));
    assert!(!at(100.0));
}

#[test]
fn a_placement_reads_the_entries_of_its_weights_executor_precision_and_card() {
    let evidence = Evidence::parse(&doc(&[
        entry("det_line_hmean", 100.0, 98.0),
        entry("det_word_hmean", 100.0, 99.5),
    ]))
    .expect("valid");
    let read = evidence.readings(&served(Some(DET), "rust", Some("fp16"), Some("sm86")));
    assert_eq!(read.len(), 2);
    assert_eq!(read[0].metric, "det_line_hmean");
    assert!(read[0].warning);
    assert!(!read[1].warning);
    let other = "0".repeat(64);
    for s in [
        served(Some(&other), "rust", Some("fp16"), Some("sm86")),
        served(Some(DET), "tensorrt", Some("fp16"), Some("sm86")),
        served(Some(DET), "rust", Some("fp32"), Some("sm86")),
        served(Some(DET), "rust", Some("fp16"), Some("sm75")),
        served(None, "rust", Some("fp16"), Some("sm86")),
        served(Some(DET), "rust", None, Some("sm86")),
        served(Some(DET), "rust", Some("fp16"), None),
    ] {
        let read = evidence.readings(&s);
        assert_eq!(read.len(), 1, "{s:?}");
        assert_eq!(read[0].metric, NOT_MEASURED);
        assert!((read[0].ratio + 1.0).abs() < f64::EPSILON);
        assert!(!read[0].warning, "not measured is not a warning");
    }
}

/// The container a JSON pointer's last segment is in, and that segment.
fn parent<'a>(doc: &'a mut Value, at: &str) -> (&'a mut Value, String) {
    let (way, last) = at.rsplit_once('/').expect("a pointer");
    (doc.pointer_mut(way).expect("a parent"), last.to_owned())
}

/// `base` with the `patch` of a case: `set`, `remove` and `copy` (append a copy to the list that holds it).
fn patched(base: &Value, patch: &Value) -> Value {
    let mut doc = base.clone();
    for op in patch.as_array().expect("a patch") {
        if let Some(at) = op["set"].as_str() {
            let (holder, last) = parent(&mut doc, at);
            match holder {
                Value::Array(list) => {
                    list[last.parse::<usize>().expect("an index")] = op["value"].clone();
                }
                holder => holder[last.as_str()] = op["value"].clone(),
            }
        } else if let Some(at) = op["remove"].as_str() {
            match parent(&mut doc, at) {
                (Value::Array(list), last) => {
                    list.remove(last.parse().expect("an index"));
                }
                (holder, last) => {
                    holder.as_object_mut().expect("an object").remove(&last);
                }
            }
        } else {
            let at = op["copy"].as_str().expect("set, remove or copy");
            let copy = doc.pointer(at).expect("a source").clone();
            let (holder, _) = parent(&mut doc, at);
            holder.as_array_mut().expect("a list").push(copy);
        }
    }
    doc
}

#[test]
fn a_document_is_taken_or_refused_as_the_shared_cases_say() {
    let cases: Value = serde_json::from_str(CASES).expect("the cases");
    let mut judged = 0;
    for case in cases["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("a name");
        let text = patched(&cases["base"], &case["patch"]).to_string();
        let read = Evidence::parse(&text);
        if case["accept"].as_bool().expect("accept") {
            assert!(read.is_ok(), "{name}: {:?}", read.err());
        } else {
            let why = read.expect_err(name);
            if let Some(says) = case["says"].as_str() {
                assert!(why.contains(says), "{name}: {why}");
            }
        }
        judged += 1;
    }
    assert!(judged > 40, "{judged}");
}

const OTHER: &str = "9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba";

#[test]
fn a_full_row_set_passes_for_its_network_weights_executor_and_card_class_only() {
    let read = evidence(&[row_set("ocr_det", DET, "tensorrt")]);
    let of =
        |network, weights: &str, executor, class| read.row_set(network, weights, executor, class);
    assert_eq!(
        of(Network::OcrDet, DET, "tensorrt", "sm86"),
        RowSet::Passing
    );
    for (network, weights, executor, class) in [
        (Network::OcrRec, DET, "tensorrt", "sm86"),
        (Network::OcrDet, OTHER, "tensorrt", "sm86"),
        (Network::OcrDet, DET, "rust", "sm86"),
        (Network::OcrDet, DET, "tensorrt", "sm75"),
    ] {
        assert_eq!(
            of(network, weights, executor, class),
            RowSet::Missing,
            "{network:?} {weights} {executor} {class}"
        );
    }
}

#[test]
fn one_score_below_the_bar_misses_the_case_and_a_score_left_out_leaves_no_row_set() {
    let (entries, agreement) = row_set("ocr_rec", DET, "rust");
    let of = |entries: &[Value], agreement: &[Value]| {
        Evidence::parse(&document(entries, agreement))
            .expect("valid")
            .row_set(Network::OcrRec, DET, "rust", "sm86")
    };
    assert_eq!(of(&entries, &agreement), RowSet::Passing);
    let mut missed = entries.clone();
    missed[3]["served_value"] = json!(0.4945);
    missed[3]["ratio"] = json!(0.989);
    missed[3]["delta_points"] = json!((0.4945 - 0.5) * 100.0);
    assert_eq!(of(&missed, &agreement), RowSet::Missed);
    // a row of another card of the class below the bar misses the case too
    let mut other_card = entries.clone();
    other_card.push(missed[3].clone());
    other_card[4]["card"] = json!("another card");
    assert_eq!(of(&other_card, &agreement), RowSet::Missed);
    assert_eq!(of(&entries[1..], &agreement), RowSet::Missing);
    assert_eq!(of(&entries, &[]), RowSet::Missing);
    let mut harness = entries;
    for entry in &mut harness {
        entry["source"] = json!("model_harness");
    }
    assert_eq!(of(&harness, &agreement), RowSet::Missing);
}

#[test]
fn the_committed_harness_rows_are_no_row_set_for_any_network_or_executor() {
    let builtin = Evidence::builtin().expect("valid");
    assert!(
        builtin
            .entries()
            .iter()
            .all(|e| e.source == Source::ModelHarness)
    );
    for entry in builtin.entries() {
        for executor in ["rust", "tensorrt"] {
            assert_eq!(
                builtin.row_set(entry.network, &entry.weights_sha256, executor, "sm86"),
                RowSet::Missing,
                "{} {executor}",
                entry.network.name()
            );
        }
    }
}

#[test]
fn a_placement_reads_one_entry_per_card_and_set_each_naming_both() {
    let read = evidence(&[row_set("ocr_det", DET, "rust")]);
    let readings = read.readings(&served(Some(DET), "rust", Some("fp16"), Some("sm86")));
    let mut named: Vec<(&str, &str, &str)> = readings
        .iter()
        .map(|r| (r.metric, r.card.as_str(), r.dataset.as_str()))
        .collect();
    named.sort_unstable();
    assert_eq!(
        named,
        [
            ("det_line_hmean", CARD, "cocotext400"),
            ("det_line_hmean", CARD, "textocr400"),
            ("det_word_hmean", CARD, "cocotext400"),
            ("det_word_hmean", CARD, "textocr400"),
        ]
    );
}

#[test]
fn a_card_class_is_the_compute_capability_without_its_dot() {
    assert_eq!(card_class_of((8, 6)), "sm86");
    assert_eq!(card_class_of((12, 0)), "sm120");
}

/// The networks `auto` serves at FP16 on a card with the FP16 kernels that have no measurement yet, each with
/// the reason. A network FP16 `auto` serves must be in the committed evidence or named here; the list is
/// checked both ways, so it cannot go stale.
const NOT_MEASURED_YET: [(&str, &str); 5] = [
    (
        "pe",
        "the PE image encoder: no retrieval-quality measurement of FP16 against FP32 has been run for this feature",
    ),
    (
        "clip_image",
        "the MobileCLIP image tower: as the PE encoder",
    ),
    (
        "plate",
        "the plate reader: its own accuracy set is private, so no committed measurement",
    ),
    (
        "yolo",
        "the box detectors: the detector's accuracy at FP16 is tracked by the detection bake-off, not by this file",
    ),
    (
        "faces",
        "SCRFD and ArcFace: no face-accuracy measurement of FP16 against FP32 has been run for this feature",
    ),
];

fn role_of(net: RowsNet) -> &'static str {
    match net {
        RowsNet::Pe => "pe",
        RowsNet::ClipImage => "clip_image",
        RowsNet::Plate => "plate",
        RowsNet::OcrDet => "ocr_det",
        RowsNet::OcrRec => "ocr_rec",
    }
}

#[test]
fn every_network_auto_serves_at_fp16_has_an_entry_or_is_named_as_not_measured() {
    let evidence = Evidence::builtin().expect("valid");
    let roles = |role: &str| {
        evidence
            .entries()
            .iter()
            .filter(|e| e.network.name() == role)
            .collect::<Vec<_>>()
    };
    for net in [
        RowsNet::Pe,
        RowsNet::ClipImage,
        RowsNet::Plate,
        RowsNet::OcrDet,
        RowsNet::OcrRec,
    ] {
        let role = role_of(net);
        let fp16 = RowsPrecisions::default()
            .on_rust(net, AMPERE, None, AutoRule::committed())
            .expect("auto never refuses")
            .precision
            == Precision::Fp16;
        let listed = NOT_MEASURED_YET.iter().any(|(name, _)| *name == role);
        let entries = roles(role);
        if fp16 {
            for executor in ["rust", "tensorrt"] {
                let has = entries.iter().any(|e| {
                    e.executor == executor && e.precision == "fp16" && e.card_class == "sm86"
                });
                assert!(
                    has != listed,
                    "{role} on {executor}: measured {has}, listed unmeasured {listed}"
                );
            }
        } else {
            assert!(
                !listed,
                "{role} is FP32 under auto, it does not belong in the list"
            );
        }
    }
    for (name, why) in NOT_MEASURED_YET {
        assert!(!why.is_empty());
        assert!(
            roles(name).is_empty(),
            "{name} has entries, drop it from the list"
        );
    }
}

#[test]
fn the_committed_ocr_rows_pass_the_bar_as_measured() {
    let evidence = Evidence::builtin().expect("valid");
    assert_eq!(evidence.entries().len(), 8);
    assert!(evidence.entries().iter().all(|e| !e.warns()));
    assert!(
        evidence
            .entries()
            .iter()
            .any(|e| e.metric == Metric::RecCer)
    );
}
