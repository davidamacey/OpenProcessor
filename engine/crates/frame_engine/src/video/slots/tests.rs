use std::pin::pin;
use std::time::Duration;

use super::{Admission, AdmissionRequest, Admit, CancelWhere, SlotConfigError, SlotGuard};
use crate::video::proto::Priority;

fn req(video_ref: &str, priority: Priority, solo: bool) -> AdmissionRequest {
    AdmissionRequest {
        video_ref: video_ref.to_owned(),
        priority,
        solo,
        client: String::new(),
    }
}

fn clip(client: &str, n: u32) -> AdmissionRequest {
    AdmissionRequest {
        client: client.to_owned(),
        ..backlog(&n.to_string())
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

#[tokio::test(start_paused = true)]
async fn clips_and_videos_share_the_slots_and_a_video_does_not_wait_behind_clips() {
    let videos = Admission::new(4, 0).unwrap();
    let clips = videos.clips();
    let one = slot(clips.acquire(clip("a", 1)).await);
    let _two = slot(clips.acquire(clip("b", 2)).await);
    // the half of the slots clips may hold is taken: the third waits beside two free ones
    let mut third = pin!(clips.acquire(clip("c", 3)));
    assert!(settled!(third).is_none(), "more clips than their share run");
    let _v1 = slot(videos.acquire(backlog("v1")).await);
    let _v2 = slot(videos.acquire(backlog("v2")).await);
    assert_eq!(videos.snapshot().running, 4, "clips add no slot");
    // full: the video that comes last starts first
    let mut v3 = pin!(videos.acquire(backlog("v3")));
    assert!(settled!(v3).is_none());
    drop(one);
    let _v3 = slot(settled!(v3).expect("before the clip that waited longer"));
    assert!(settled!(third).is_none());
    assert_eq!(
        (videos.snapshot().waiting, clips.snapshot().waiting),
        (0, 1)
    );
}

#[tokio::test(start_paused = true)]
async fn one_app_leaves_a_slot_to_another() {
    let clips = Admission::new(8, 0).unwrap().clips();
    let _held = [
        slot(clips.acquire(clip("a", 1)).await),
        slot(clips.acquire(clip("a", 2)).await),
    ];
    let mut third = pin!(clips.acquire(clip("a", 3)));
    assert!(
        settled!(third).is_none(),
        "half of the clips' four is the most"
    );
    let other = slot(clips.acquire(clip("b", 4)).await);
    drop(other);
    assert!(settled!(third).is_none(), "the slot was not its own");
}

#[tokio::test(start_paused = true)]
async fn a_line_of_clips_is_no_full_line_for_a_video() {
    let videos = Admission::new(1, 0).unwrap();
    let clips = videos.clips();
    let running = slot(clips.acquire(clip("a", 1)).await);
    let mut waits = pin!(clips.acquire(clip("a", 2)));
    assert!(settled!(waits).is_none());
    assert_eq!(clips.clip_places(), 2);
    let mut last = pin!(clips.acquire(clip("b", 3)));
    assert!(settled!(last).is_none());
    assert!(matches!(clips.acquire(clip("b", 4)).await, Admit::Full));
    let mut video = pin!(videos.acquire(backlog("v")));
    assert!(settled!(video).is_none(), "it waits, it is not refused");
    drop(running);
    assert!(matches!(settled!(video), Some(Admit::Admitted(_))));
}

#[tokio::test(start_paused = true)]
async fn clips_leave_the_slots_held_for_fresh_videos_and_run_where_all_are() {
    let videos = Admission::new(4, 1).unwrap();
    let clips = videos.clips();
    let _backlog = [
        slot(videos.acquire(backlog("v1")).await),
        slot(videos.acquire(backlog("v2")).await),
        slot(videos.acquire(backlog("v3")).await),
    ];
    let mut live = pin!(clips.acquire(AdmissionRequest {
        priority: Priority::Fresh,
        ..clip("a", 1)
    }));
    assert!(
        settled!(live).is_none(),
        "the last slot is for a fresh video"
    );
    let _fresh = slot(videos.acquire(fresh("v4")).await);
    let all_held = Admission::new(2, 2).unwrap().clips();
    let _one = slot(all_held.acquire(clip("a", 1)).await);
    let mut second = pin!(all_held.acquire(clip("b", 2)));
    assert!(settled!(second).is_none());
}

#[tokio::test(start_paused = true)]
async fn a_clip_and_a_video_of_one_name_are_two_and_end_apart() {
    let videos = Admission::new(4, 0).unwrap();
    let clips = videos.clips();
    let video = slot(videos.acquire(backlog("1")).await);
    let running = slot(clips.acquire(clip("a", 1)).await);
    assert_eq!(videos.cancel("1"), CancelWhere::Running);
    assert!(video.cancelled() && !running.cancelled());
    clips.begin_drain();
    assert!(clips.draining() && !videos.draining());
    assert!(matches!(clips.acquire(clip("a", 2)).await, Admit::Draining));
    let _other = slot(videos.acquire(backlog("2")).await);
    assert!(!clips.wait_idle(Duration::from_secs(1)).await);
    drop(running);
    assert!(clips.wait_idle(Duration::from_secs(1)).await);
    assert!(!videos.wait_idle(Duration::from_secs(1)).await);
}

#[tokio::test(start_paused = true)]
async fn an_engine_of_clips_alone_gives_them_every_slot() {
    assert_eq!(
        Admission::of_clips(0).unwrap_err(),
        SlotConfigError::NoSlots
    );
    let clips = Admission::of_clips(3).unwrap();
    let mut held = Vec::new();
    for (n, client) in ["a", "a", "b"].into_iter().enumerate() {
        held.push(slot(clips.acquire(clip(client, n as u32)).await));
    }
    assert_eq!(clips.snapshot().running, 3);
}
