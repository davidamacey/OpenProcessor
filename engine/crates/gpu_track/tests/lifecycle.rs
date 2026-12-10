//! Target lifecycle (probation, active, shadow tracking, termination) and the safety-net expiry
//! rule ported from `engine/video_engine/src/core/track_state.cpp` and its tests.
//!
//! Rules under test are the Gst-nvtracker documentation's (Target Management): a tentative
//! target ends early when its shadow age reaches `earlyTerminationAge`; an unmatched target is
//! tracked in shadow mode and ends when the shadow age exceeds `maxShadowTrackingAge`.

use gpu_track::lifecycle::{
    ExpiryNet, Lifecycle, LifecycleError, LifecycleParams, Observation, TRACK_EXPIRY_FRAMES,
    TargetState, expiry_exceeds_shadow_age,
};

const P: LifecycleParams = LifecycleParams {
    probation_age: 2,
    early_termination_age: 2,
    max_shadow_tracking_age: 3,
    min_tracker_confidence: 0.4,
    age_skipped_frames: false,
};

use Observation::{Matched, Missed};

fn active() -> Lifecycle {
    let mut l = Lifecycle::new(P);
    l.step(Matched, None);
    l.step(Matched, None);
    assert_eq!(l.state(), TargetState::Active);
    l
}

#[test]
fn a_new_target_is_tentative_with_age_one() {
    let l = Lifecycle::new(P);
    assert_eq!(
        (l.state(), l.age(), l.shadow_age()),
        (TargetState::Tentative, 1, 0)
    );
}

#[test]
fn probation_ends_when_the_age_exceeds_probation_age_on_a_match() {
    let mut l = Lifecycle::new(P);
    assert_eq!(l.step(Matched, None), TargetState::Tentative); // age 2, not above 2
    assert_eq!(l.step(Matched, None), TargetState::Active); // age 3
    assert_eq!(l.age(), 3);
}

#[test]
fn zero_probation_creates_an_active_target() {
    let l = Lifecycle::new(LifecycleParams {
        probation_age: 0,
        ..P
    });
    assert_eq!(l.state(), TargetState::Active);
}

#[test]
fn a_tentative_target_ends_early_when_its_shadow_age_reaches_the_early_age() {
    let mut l = Lifecycle::new(P);
    assert_eq!(l.step(Missed, None), TargetState::Tentative);
    assert_eq!(l.step(Missed, None), TargetState::Terminated);
}

#[test]
fn a_match_resets_the_shadow_age_of_a_tentative_target() {
    let mut l = Lifecycle::new(LifecycleParams {
        probation_age: 5,
        ..P
    });
    l.step(Missed, None);
    assert_eq!(l.shadow_age(), 1);
    l.step(Matched, None);
    assert_eq!(l.shadow_age(), 0);
    // One miss again is under earlyTerminationAge 2: the target is still on probation.
    assert_eq!(l.step(Missed, None), TargetState::Tentative);
}

#[test]
fn a_match_after_the_probation_age_activates_even_a_target_that_missed_once() {
    let mut l = Lifecycle::new(P);
    l.step(Missed, None); // age 2, shadow 1
    assert_eq!(l.step(Matched, None), TargetState::Active); // age 3 is above probationAge 2
}

#[test]
fn an_active_target_goes_inactive_then_terminated_past_the_shadow_age() {
    let mut l = active();
    assert_eq!(l.step(Missed, None), TargetState::Inactive);
    assert_eq!(l.step(Missed, None), TargetState::Inactive);
    assert_eq!(l.step(Missed, None), TargetState::Inactive); // shadow age 3, not above 3
    assert_eq!(l.step(Missed, None), TargetState::Terminated); // 4
    assert_eq!(l.shadow_age(), 4);
}

#[test]
fn a_match_brings_an_inactive_target_back_with_a_zero_shadow_age() {
    let mut l = active();
    l.step(Missed, None);
    l.step(Missed, None);
    assert_eq!(l.step(Matched, None), TargetState::Active);
    assert_eq!(l.shadow_age(), 0);
}

#[test]
fn a_terminated_target_stays_terminated() {
    let mut l = Lifecycle::new(P);
    l.step(Missed, None);
    l.step(Missed, None);
    assert_eq!(l.step(Matched, None), TargetState::Terminated);
}

#[test]
fn tracker_confidence_keeps_a_missed_target_active_until_it_falls_below_the_minimum() {
    let mut l = active();
    assert_eq!(l.step(Missed, Some(0.5)), TargetState::Active);
    assert_eq!(l.shadow_age(), 1); // shadow age counts every frame without a detection
    assert_eq!(l.step(Missed, Some(0.3)), TargetState::Inactive);
    assert_eq!(l.step(Missed, Some(0.4)), TargetState::Active); // at the minimum counts as confident
    assert_eq!(l.step(Missed, Some(0.9)), TargetState::Terminated); // shadow age 4 above 3
}

#[test]
fn the_expiry_must_exceed_the_shadow_age() {
    assert!(!expiry_exceeds_shadow_age(30, 30));
    assert!(!expiry_exceeds_shadow_age(20, 30));
    assert!(expiry_exceeds_shadow_age(31, 30));
    assert_eq!(
        ExpiryNet::new(30, 30).unwrap_err(),
        LifecycleError::ExpiryNotAboveShadowAge {
            expiry: 30,
            max_shadow: 30
        }
    );
    assert!(ExpiryNet::new(31, 30).is_ok());
    // The engine's expiry against the shadow age of the shipped tracker config (51).
    assert!(expiry_exceeds_shadow_age(TRACK_EXPIRY_FRAMES, 51));
    assert!(!expiry_exceeds_shadow_age(TRACK_EXPIRY_FRAMES, 150));
}

#[test]
fn the_safety_net_ends_a_target_after_the_expiry() {
    let mut net = ExpiryNet::new(31, 30).unwrap();
    net.observe(7, 1);
    assert!(net.reap(32).is_empty());
    assert_eq!(net.reap(33), vec![7]);
    assert_eq!(net.live(), 0);
}

#[test]
fn a_target_ends_once() {
    let mut net = ExpiryNet::new(31, 30).unwrap();
    net.observe(5000, 1);
    net.observe(42, 1);
    net.observe(5000, 2);
    assert!(net.end(42));
    assert!(!net.end(42));
    assert!(!net.end(999));
    assert_eq!(net.live(), 1);
}

#[test]
fn reaped_and_final_targets_come_out_in_order_of_first_sight() {
    let mut net = ExpiryNet::new(31, 30).unwrap();
    net.observe(900, 1);
    net.observe(5, 1);
    net.observe(77, 2);
    assert_eq!(net.reap(33), vec![900, 5]);
    assert_eq!(net.end_all(), vec![77]);
    assert_eq!(net.live(), 0);
}

#[test]
fn a_target_that_shows_again_after_the_safety_net_is_a_new_entry() {
    let mut net = ExpiryNet::new(31, 30).unwrap();
    net.observe(7, 1);
    net.observe(8, 2);
    assert_eq!(net.reap(40), vec![7, 8]);
    net.observe(8, 41);
    net.observe(7, 42);
    assert_eq!(net.end_all(), vec![8, 7]);
}

// A frame the detector skipped: nothing is associated and nothing ages, but the visual tracker's
// doubt still decides whether the target is reported (Gst-nvtracker: a target whose tracker
// confidence is under `minTrackerConfidence` on the fly is tracked in shadow mode).

#[test]
fn a_skipped_frame_with_a_doubtful_visual_tracker_makes_an_active_target_inactive_without_ageing() {
    let mut l = active();
    let (age, shadow) = (l.age(), l.shadow_age());
    assert_eq!(l.step_skipped(Some(0.2)), TargetState::Inactive);
    assert_eq!((l.age(), l.shadow_age()), (age, shadow));
}

#[test]
fn a_skipped_frame_with_a_confident_visual_tracker_keeps_or_returns_the_target_active() {
    let mut l = active();
    assert_eq!(l.step_skipped(Some(0.9)), TargetState::Active);
    assert_eq!(l.step_skipped(Some(0.1)), TargetState::Inactive);
    assert_eq!(l.step_skipped(Some(0.4)), TargetState::Active); // at minTrackerConfidence
}

#[test]
fn a_skipped_frame_without_a_localization_changes_nothing() {
    let mut l = active();
    assert_eq!(l.step_skipped(None), TargetState::Active);
    let mut t = Lifecycle::new(P);
    assert_eq!(t.step_skipped(Some(0.0)), TargetState::Tentative);
    assert_eq!((t.age(), t.shadow_age()), (1, 0));
}

#[test]
fn a_skipped_frame_never_revives_a_terminated_target() {
    let mut l = Lifecycle::new(P);
    l.step(Missed, None);
    l.step(Missed, None);
    assert_eq!(l.state(), TargetState::Terminated);
    assert_eq!(l.step_skipped(Some(0.9)), TargetState::Terminated);
}

#[test]
fn a_skipped_frame_counts_toward_probation_only_when_asked() {
    let mut plain = Lifecycle::new(P);
    plain.step_skipped(None);
    assert_eq!(plain.age(), 1);
    assert_eq!(plain.step(Matched, None), TargetState::Tentative); // age 2, not above 2

    let mut counted = Lifecycle::new(LifecycleParams {
        age_skipped_frames: true,
        ..P
    });
    assert_eq!(counted.step_skipped(None), TargetState::Tentative);
    assert_eq!(counted.age(), 2);
    assert_eq!(counted.step(Matched, None), TargetState::Active); // age 3, above 2
}

#[test]
fn a_counted_skipped_frame_never_ages_a_terminated_target() {
    let mut l = Lifecycle::new(LifecycleParams {
        age_skipped_frames: true,
        ..P
    });
    l.step(Missed, None);
    l.step(Missed, None);
    let age = l.age();
    l.step_skipped(None);
    assert_eq!(l.age(), age);
}
