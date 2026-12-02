//! The hint queue: what the shell may put in, what the core refuses, and the order it keeps.

use op_phone_core::hints::{check_hint, enqueue};
use op_phone_core::store::{Store, hints};
use op_phone_core::wire_hints::{
    HintItem, HintKind, HintPayload, LabelHint, LabelsHintPayload, ScoreHintPayload, TextHintLine,
    TextHintPayload,
};

fn labels(image: &str, model: &str) -> HintItem {
    HintItem {
        image_id: image.into(),
        kind: HintKind::Labels,
        model: model.into(),
        payload: HintPayload::Labels(LabelsHintPayload {
            labels: vec![LabelHint {
                label: "beach".into(),
                confidence: 0.9,
            }],
        }),
    }
}

fn score(kind: HintKind, value: f64) -> HintItem {
    HintItem {
        image_id: "p1".into(),
        kind,
        model: "Vision, iOS 26.1".into(),
        payload: HintPayload::Score(ScoreHintPayload {
            name: "overallScore".into(),
            value,
        }),
    }
}

fn text(lines: usize) -> HintItem {
    HintItem {
        image_id: "p1".into(),
        kind: HintKind::Text,
        model: "Vision, iOS 26.1".into(),
        payload: HintPayload::Text(TextHintPayload {
            lines: (0..lines)
                .map(|_| TextHintLine {
                    text: "Rua Augusta".into(),
                    bounds: [0.1, 0.1, 0.4, 0.2],
                    confidence: 0.9,
                })
                .collect(),
        }),
    }
}

#[test]
fn a_reading_of_the_right_shape_and_range_passes() {
    for item in [
        labels("p1", "m"),
        score(HintKind::Quality, 0.0),
        score(HintKind::Quality, 1.0),
        score(HintKind::Aesthetics, -1.0),
        text(200),
    ] {
        check_hint(&item).unwrap();
    }
}

#[test]
fn what_the_server_would_refuse_is_refused_before_it_is_queued() {
    let mut wrong_shape = labels("p1", "m");
    wrong_shape.kind = HintKind::Text;
    let mut no_model = labels("p1", "m");
    no_model.model = String::new();
    let mut long_model = labels("p1", "m");
    long_model.model = "x".repeat(101);
    let mut no_photo = labels("p1", "m");
    no_photo.image_id = String::new();
    let mut backwards = text(1);
    if let HintPayload::Text(payload) = &mut backwards.payload {
        payload.lines[0].bounds = [0.4, 0.1, 0.1, 0.2];
    }
    let mut outside = text(1);
    if let HintPayload::Text(payload) = &mut outside.payload {
        payload.lines[0].bounds = [0.1, 0.1, 0.4, 1.2];
    }
    let mut too_many_labels = labels("p1", "m");
    if let HintPayload::Labels(payload) = &mut too_many_labels.payload {
        payload.labels = (0..31)
            .map(|i| LabelHint {
                label: format!("l{i}"),
                confidence: 0.5,
            })
            .collect();
    }
    let mut bad_confidence = labels("p1", "m");
    if let HintPayload::Labels(payload) = &mut bad_confidence.payload {
        payload.labels[0].confidence = 1.5;
    }
    for (what, item) in [
        ("a score with the labels' kind", wrong_shape),
        ("no model", no_model),
        ("a model of 101 characters", long_model),
        ("no photo", no_photo),
        ("quality above 1", score(HintKind::Quality, 1.01)),
        ("aesthetics below -1", score(HintKind::Aesthetics, -1.5)),
        (
            "a score that is not a number",
            score(HintKind::Quality, f64::NAN),
        ),
        ("201 text lines", text(201)),
        ("a box with x1 above x2", backwards),
        ("a box outside the picture", outside),
        ("31 labels", too_many_labels),
        ("a confidence above 1", bad_confidence),
    ] {
        assert!(check_hint(&item).is_err(), "{what} is refused");
    }
}

#[test]
fn a_payload_above_thirty_two_kilobytes_is_refused() {
    let mut big = text(1);
    if let HintPayload::Text(payload) = &mut big.payload {
        payload.lines = (0..200)
            .map(|_| TextHintLine {
                text: "x".repeat(200),
                bounds: [0.1, 0.1, 0.4, 0.2],
                confidence: 0.9,
            })
            .collect();
    }
    assert!(check_hint(&big).is_err());
}

#[test]
fn nothing_is_queued_when_one_reading_of_the_call_is_refused() {
    let mut store = Store::open_in_memory().unwrap();
    let result = enqueue(
        &mut store,
        &[labels("p1", "m"), score(HintKind::Quality, 7.0)],
        1,
    );
    assert!(result.is_err());
    assert_eq!(hints::pending(store.conn()).unwrap(), 0);
}

#[test]
fn readings_leave_in_the_order_they_came_and_a_newer_reading_replaces_the_waiting_one() {
    let mut store = Store::open_in_memory().unwrap();
    enqueue(
        &mut store,
        &[labels("p1", "m"), labels("p2", "m"), labels("p3", "m")],
        1,
    )
    .unwrap();
    let mut newer = labels("p1", "m");
    if let HintPayload::Labels(payload) = &mut newer.payload {
        payload.labels[0].label = "sunset".into();
    }
    enqueue(&mut store, &[newer.clone()], 2).unwrap();
    // The same photo and kind from another model is a second reading.
    enqueue(&mut store, &[labels("p1", "other")], 3).unwrap();

    assert_eq!(hints::pending(store.conn()).unwrap(), 4);
    let batch = hints::next_batch(store.conn(), 10).unwrap();
    let order: Vec<(&str, &str)> = batch
        .iter()
        .map(|queued| (queued.item.image_id.as_str(), queued.item.model.as_str()))
        .collect();
    assert_eq!(
        order,
        [("p2", "m"), ("p3", "m"), ("p1", "m"), ("p1", "other")]
    );
    assert_eq!(batch[2].item, newer);
}

#[test]
fn a_batch_is_at_most_the_limit_and_removed_rows_do_not_come_back() {
    let mut store = Store::open_in_memory().unwrap();
    let items: Vec<HintItem> = (0..5).map(|i| labels(&format!("p{i}"), "m")).collect();
    enqueue(&mut store, &items, 1).unwrap();
    let first = hints::next_batch(store.conn(), 2).unwrap();
    assert_eq!(first.len(), 2);
    hints::remove(
        store.conn(),
        &first.iter().map(|q| q.seq).collect::<Vec<_>>(),
    )
    .unwrap();
    let rest = hints::next_batch(store.conn(), 10).unwrap();
    assert_eq!(rest.len(), 3);
    assert_eq!(rest[0].item.image_id, "p2");
}
