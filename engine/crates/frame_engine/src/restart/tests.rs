//! The delay arithmetic and the record file.

use super::*;

fn secs(n: u64) -> Duration {
    Duration::from_secs(n)
}

#[test]
fn the_delay_starts_at_ten_seconds_doubles_and_stops_at_five_minutes() {
    let delays: Vec<Duration> = (1..=8).map(delay_after).collect();
    assert_eq!(
        delays,
        [10, 20, 40, 80, 160, 300, 300, 300].map(secs),
        "the Kubernetes crash-loop sequence"
    );
    assert_eq!(
        delay_after(0),
        secs(10),
        "no failure is not a failure, and never panics"
    );
    assert_eq!(delay_after(u32::MAX), CAP);
}

#[test]
fn the_wait_is_what_is_left_of_the_delay_after_what_docker_already_waited() {
    let failure = Failure {
        count: 2,
        reason: "refused".into(),
        at_unix: 1_000,
    };
    assert_eq!(failure.remaining(1_000), secs(20));
    assert_eq!(failure.remaining(1_005), secs(15));
    assert_eq!(failure.remaining(1_020), Duration::ZERO);
    assert_eq!(failure.remaining(5_000), Duration::ZERO);
    assert_eq!(
        failure.remaining(10),
        secs(20),
        "a clock that went back waits at most the delay"
    );
}

#[test]
fn failures_in_a_row_are_counted_with_the_last_reason_until_the_record_is_cleared() {
    let dir = tempfile::tempdir().expect("a folder");
    let ledger = Ledger::at(dir.path().join("restart.json"));
    assert_eq!(ledger.last(), None, "a first start has no record");
    ledger.record("model pe_image_encoder refused: no engine", 100);
    ledger.record("the CUDA context was lost", 200);
    let last = ledger.last().expect("a record");
    assert_eq!(
        (last.count, last.reason.as_str(), last.at_unix),
        (2, "the CUDA context was lost", 200)
    );
    ledger.clear();
    assert_eq!(ledger.last(), None);
    ledger.clear();
    ledger.record("again", 300);
    assert_eq!(
        ledger.last().map(|f| f.count),
        Some(1),
        "after a healthy run the next failure is the first"
    );
}

#[test]
fn a_record_that_cannot_be_read_is_a_first_start() {
    let dir = tempfile::tempdir().expect("a folder");
    let path = dir.path().join("restart.json");
    fs::write(&path, "not json").expect("a file");
    let ledger = Ledger::at(&path);
    assert_eq!(ledger.last(), None);
    ledger.record("why", 5);
    assert_eq!(ledger.last().map(|f| f.count), Some(1));
}
