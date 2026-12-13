//! The answers of an upload that is kept at once and analysed as job work (`phone_async_ingest_plan`
//! section 4): verify says `processing`, with the held-up reason and when to ask again, and the
//! device row counts what the server still works on and what it could not store.

use op_phone_core::wire::{PhoneDevice, VerifyAnswer, VerifyResult};
use serde_json::{Value, json};

#[test]
fn verify_reads_processing_with_its_reason_and_when_to_ask_again() {
    let answer: VerifyAnswer = serde_json::from_value(json!({
        "items": [
            {"ref": "photo:a", "result": "processing", "reason": "The photo engine is not running."},
            {"ref": "photo:b", "result": "kept", "reason": null},
            {"ref": "photo:c", "result": "not_stored", "reason": "The server could not read this file."},
            {"ref": "photo:d", "result": "missing"}
        ],
        "recheck_after_s": 60
    }))
    .expect("an answer with a processing item reads");
    let results: Vec<VerifyResult> = answer.items.iter().map(|item| item.result).collect();
    assert_eq!(
        results,
        [
            VerifyResult::Processing,
            VerifyResult::Kept,
            VerifyResult::NotStored,
            VerifyResult::Missing
        ]
    );
    assert_eq!(
        answer.items[0].reason.as_deref(),
        Some("The photo engine is not running.")
    );
    assert_eq!(answer.items[1].reason, None);
    assert_eq!(answer.items[3].reason, None);
    assert_eq!(answer.recheck_after_s, Some(60));
}

#[test]
fn an_answer_with_nothing_processing_has_no_recheck_time() {
    let answer: VerifyAnswer = serde_json::from_value(json!({
        "items": [{"ref": "photo:a", "result": "kept", "reason": null}],
        "recheck_after_s": null
    }))
    .unwrap();
    assert_eq!(answer.recheck_after_s, None);
}

#[test]
fn a_state_the_phone_does_not_know_still_refuses_the_whole_answer() {
    let unknown = json!({"items": [{"ref": "photo:a", "result": "queued"}]});
    assert!(serde_json::from_value::<VerifyAnswer>(unknown).is_err());
}

fn device(extra: &Value) -> Value {
    let mut base = json!({
        "device_id": "d", "name": "n", "platform": "ios", "os_version": "18", "app_version": "1",
        "created_at": "c", "last_seen_at": "s", "last_backup_at": null, "backed_up": 12,
        "waiting": 0, "failed": 0, "last_error": null, "settings": {}, "state": "processing",
        "state_label": "Processing on the server", "pass_state": "idle", "in_flight": 0,
        "pass_total": 0, "pass_started_at": null
    });
    base.as_object_mut()
        .expect("the row is an object")
        .extend(extra.as_object().expect("the extra is an object").clone());
    base
}

#[test]
fn a_device_row_carries_what_the_server_processes_and_could_not_store() {
    let row = device(&json!({
        "processing": 3, "processing_note": "The photo engine is not running.",
        "not_stored": 1, "not_stored_note": "The server could not read this file."
    }));
    let parsed: PhoneDevice = serde_json::from_value(row).expect("the new fields read");
    let again = serde_json::to_value(&parsed).unwrap();
    assert_eq!(again["processing"], 3);
    assert_eq!(again["processing_note"], "The photo engine is not running.");
    assert_eq!(again["not_stored"], 1);
    assert_eq!(
        again["not_stored_note"],
        "The server could not read this file."
    );
    assert_eq!(again["state"], "processing");
}

#[test]
fn the_notes_of_a_device_row_may_be_null() {
    let row = device(&json!({
        "processing": 0, "processing_note": null, "not_stored": 0, "not_stored_note": null
    }));
    let parsed: PhoneDevice = serde_json::from_value(row).unwrap();
    let again = serde_json::to_value(&parsed).unwrap();
    assert_eq!(again["processing_note"], Value::Null);
    assert_eq!(again["not_stored_note"], Value::Null);
}
