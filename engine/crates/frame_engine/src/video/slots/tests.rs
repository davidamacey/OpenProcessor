use std::pin::pin;
use std::time::Duration;

use super::{Admission, AdmissionRequest, Admit, CancelWhere, SlotConfigError, SlotGuard};
use crate::video::proto::Priority;

fn req(video_ref: &str, priority: Priority, solo: bool) -> AdmissionRequest {
    AdmissionRequest {
        video_ref: video_ref.to_owned(),
        priority,
        solo,
    }
}

fn backlog(video_ref: &str) -> AdmissionRequest {
    req(video_ref, Priority::Backlog, false)
}

fn fresh(video_ref: &str) -> AdmissionRequest {
    req(video_ref, Priority::Fresh, false)
}

fn slot(admit: Admit) -> SlotGuard {
    match admit {
        Admit::Admitted(g) => g,
        other => panic!("expected a slot, got {other:?}"),
    }
}

/// Polls the future once and a little more: `Some` when it finished, `None` when it still waits.
macro_rules! settled {
    ($fut:expr) => {
        tokio::select! {
            biased;
            r = &mut $fut => Some(r),
            () = tokio::time::sleep(Duration::from_millis(20)) => None,
        }
    };
}

#[test]
fn the_slot_counts_are_checked() {
    assert_eq!(Admission::new(0, 0).unwrap_err(), SlotConfigError::NoSlots);
    assert_eq!(
        Admission::new(2, 3).unwrap_err(),
        SlotConfigError::TooManyFresh { fresh: 3, slots: 2 }
    );
    assert!(Admission::new(2, 2).is_ok());
}

#[tokio::test]
async fn k_requests_run_and_the_next_waits_for_a_release() {
    let adm = Admission::new(2, 0).unwrap();
    let a = slot(adm.acquire(backlog("a")).await);
    let _b = slot(adm.acquire(backlog("b")).await);
    let mut c = pin!(adm.acquire(backlog("c")));
    assert!(settled!(c).is_none(), "the engine is full: c waits");
    assert_eq!(adm.snapshot().waiting, 1);
    drop(a);
    let got = settled!(c).expect("a release admits the waiter");
    let c = slot(got);
    assert_eq!(c.video_ref(), "c");
    let snap = adm.snapshot();
    assert_eq!((snap.running, snap.waiting), (2, 0));
}

#[tokio::test]
async fn fresh_slots_are_held_for_fresh_videos() {
    let adm = Admission::new(3, 1).unwrap();
    let _a = slot(adm.acquire(backlog("a")).await);
    let _b = slot(adm.acquire(backlog("b")).await);
    // two backlog videos run: a third waits although a slot is free
    let mut c = pin!(adm.acquire(backlog("c")));
    assert!(
        settled!(c).is_none(),
        "the third slot is held for a fresh video"
    );
    let d = slot(adm.acquire(fresh("d")).await);
    assert_eq!(d.video_ref(), "d");
    assert_eq!(adm.snapshot().running, 3);
}

#[tokio::test]
async fn fresh_goes_before_backlog_in_the_line() {
    // K = 2 lets two requests wait (a third finds the line full)
    let adm = Admission::new(2, 0).unwrap();
    let first = slot(adm.acquire(backlog("first")).await);
    let _second = slot(adm.acquire(backlog("second")).await);
    let mut older = pin!(adm.acquire(backlog("older-backlog")));
    assert!(settled!(older).is_none());
    let mut newer = pin!(adm.acquire(fresh("newer-fresh")));
    assert!(settled!(newer).is_none());
    drop(first);
    let winner = slot(settled!(newer).expect("the fresh request is served first"));
    assert_eq!(winner.video_ref(), "newer-fresh");
    assert!(settled!(older).is_none(), "the backlog request still waits");
}

#[tokio::test]
async fn a_solo_request_waits_for_an_empty_engine_and_holds_the_line() {
    let adm = Admission::new(4, 0).unwrap();
    let a = slot(adm.acquire(backlog("a")).await);
    let mut solo = pin!(adm.acquire(req("solo", Priority::Backlog, true)));
    assert!(settled!(solo).is_none(), "a runs: the solo request waits");
    let mut later = pin!(adm.acquire(backlog("later")));
    assert!(
        settled!(later).is_none(),
        "slots are free but the waiting solo request holds the line"
    );
    drop(a);
    let solo_guard = slot(settled!(solo).expect("the empty engine starts the solo request"));
    assert!(
        settled!(later).is_none(),
        "nothing starts while a solo request runs"
    );
    drop(solo_guard);
    assert!(settled!(later).is_some(), "the engine is open again");
}

#[tokio::test]
async fn more_waiting_than_slots_is_full() {
    let adm = Admission::new(1, 0).unwrap();
    let _running = slot(adm.acquire(backlog("r")).await);
    let mut w1 = pin!(adm.acquire(backlog("w1")));
    assert!(settled!(w1).is_none());
    // the line holds K = 1 waiting request: the next one is refused
    assert!(matches!(adm.acquire(backlog("w2")).await, Admit::Full));
    assert_eq!(adm.snapshot().waiting, 1);
}

#[tokio::test]
async fn a_reference_in_use_is_a_duplicate() {
    let adm = Admission::new(2, 0).unwrap();
    let _a = slot(adm.acquire(backlog("a")).await);
    assert!(matches!(adm.acquire(backlog("a")).await, Admit::Duplicate));
}

#[tokio::test]
async fn cancel_reaches_a_waiting_and_a_running_request() {
    let adm = Admission::new(1, 0).unwrap();
    let running = slot(adm.acquire(backlog("run")).await);
    let mut waiting = pin!(adm.acquire(backlog("wait")));
    assert!(settled!(waiting).is_none());
    assert_eq!(adm.cancel("wait"), CancelWhere::Waiting);
    assert!(matches!(settled!(waiting), Some(Admit::Gone)));
    assert_eq!(adm.cancel("nobody"), CancelWhere::Unknown);
    assert!(!running.cancelled());
    assert_eq!(adm.cancel("run"), CancelWhere::Running);
    assert!(running.cancelled());
}

#[tokio::test]
async fn drain_refuses_new_requests_and_empties_the_line_but_lets_running_ones_finish() {
    let adm = Admission::new(1, 0).unwrap();
    let running = slot(adm.acquire(backlog("run")).await);
    let mut waiting = pin!(adm.acquire(backlog("wait")));
    assert!(settled!(waiting).is_none());
    adm.begin_drain();
    assert!(matches!(settled!(waiting), Some(Admit::Draining)));
    assert!(matches!(adm.acquire(backlog("new")).await, Admit::Draining));
    assert!(!adm.wait_idle(Duration::from_millis(20)).await);
    drop(running);
    assert!(adm.wait_idle(Duration::from_millis(200)).await);
}

#[tokio::test]
async fn a_dropped_waiting_future_leaves_the_line() {
    let adm = Admission::new(1, 0).unwrap();
    let _running = slot(adm.acquire(backlog("run")).await);
    {
        let mut waiting = pin!(adm.acquire(backlog("gone")));
        assert!(settled!(waiting).is_none());
        assert_eq!(adm.snapshot().waiting, 1);
    }
    assert_eq!(adm.snapshot().waiting, 0, "the client went away");
    assert!(matches!(adm.cancel("gone"), CancelWhere::Unknown));
}
