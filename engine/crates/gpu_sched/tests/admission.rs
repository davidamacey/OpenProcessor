//! Admission: budget, device bytes, retry hint, correction, deferred release.

use std::sync::Arc;
use std::time::Duration;

use gpu_sched::admission::{MAX_RETRY, MIN_RETRY};
use gpu_sched::{
    Admission, AdmissionLimits, DeviceCapacity, ManualClock, NoDeviceArena, RejectReason, WorkUnits,
};

fn admission_with(max: f64, device: Arc<dyn DeviceCapacity>) -> (Admission, Arc<ManualClock>) {
    let clock = Arc::new(ManualClock::default());
    let adm = Admission::new(
        AdmissionLimits {
            max_units_in_flight: max,
        },
        device,
        clock.clone(),
    );
    (adm, clock)
}

fn admission(max: f64) -> (Admission, Arc<ManualClock>) {
    admission_with(max, Arc::new(NoDeviceArena))
}

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-6
}

#[test]
fn admits_within_budget_and_refuses_over_it() {
    let (adm, _) = admission(100.0);
    let _a = adm.try_admit(WorkUnits(60.0), 0).unwrap();
    let rej = adm.try_admit(WorkUnits(50.0), 0).unwrap_err();
    assert_eq!(rej.reason, RejectReason::Budget);
    assert_eq!(rej.retry_after, Duration::from_secs(1), "no history: 1 s");
    let _b = adm.try_admit(WorkUnits(40.0), 0).unwrap();
    assert!(approx(adm.snapshot().inflight_units, 100.0));
    assert!(approx(adm.snapshot().free_units, 0.0));
}

#[test]
fn a_nan_or_negative_cost_is_free() {
    let (adm, _) = admission(10.0);
    let a = adm.try_admit(WorkUnits(f64::NAN), 0).unwrap();
    let b = adm.try_admit(WorkUnits(-5.0), 0).unwrap();
    assert!(approx(adm.snapshot().inflight_units, 0.0));
    drop((a, b));
}

#[test]
fn a_call_larger_than_the_budget_runs_alone() {
    let (adm, _) = admission(100.0);
    let big = adm.try_admit(WorkUnits(500.0), 0).unwrap();
    assert_eq!(
        adm.try_admit(WorkUnits(1.0), 0).unwrap_err().reason,
        RejectReason::Budget
    );
    drop(big);
    assert!(approx(adm.snapshot().inflight_units, 0.0));
}

struct Free(u64);
impl DeviceCapacity for Free {
    fn available_bytes(&self) -> Option<u64> {
        Some(self.0)
    }
}

#[test]
fn device_bytes_are_checked_against_the_capacity() {
    let (adm, _) = admission_with(100.0, Arc::new(Free(1000)));
    let rej = adm.try_admit(WorkUnits(1.0), 2000).unwrap_err();
    assert_eq!(rej.reason, RejectReason::DeviceBytes);
    assert!(adm.try_admit(WorkUnits(1.0), 500).is_ok());
    assert!(
        adm.try_admit(WorkUnits(1.0), 0).is_ok(),
        "no bytes asked, none checked"
    );
}

#[test]
fn no_device_arena_never_limits_bytes() {
    let (adm, _) = admission(100.0);
    assert!(adm.try_admit(WorkUnits(1.0), u64::MAX).is_ok());
}

#[test]
fn cost_correction_updates_the_budget() {
    let (adm, _) = admission(100.0);
    let p = adm.try_admit(WorkUnits(90.0), 0).unwrap();
    assert_eq!(
        adm.try_admit(WorkUnits(50.0), 0).unwrap_err().reason,
        RejectReason::Budget
    );
    p.defer_release().correct(WorkUnits(30.0));
    assert!(approx(adm.snapshot().inflight_units, 30.0));
    let _q = adm.try_admit(WorkUnits(70.0), 0).unwrap();
    drop(p);
    assert!(approx(adm.snapshot().inflight_units, 70.0));
}

#[test]
fn a_hold_defers_the_release_until_it_is_dropped() {
    let (adm, _) = admission(100.0);
    let permit = adm.try_admit(WorkUnits(40.0), 0).unwrap();
    let unit = permit.defer_release();
    drop(permit);
    let snap = adm.snapshot();
    assert!(
        approx(snap.inflight_units, 40.0),
        "still charged while the unit runs"
    );
    assert!(approx(snap.deferred_units, 40.0));
    assert!(approx(unit.charged().0, 40.0));
    drop(unit);
    let snap = adm.snapshot();
    assert!(approx(snap.inflight_units, 0.0));
    assert!(approx(snap.deferred_units, 0.0));
}

#[test]
fn a_correction_after_the_permit_ended_moves_the_deferred_part_too() {
    let (adm, _) = admission(100.0);
    let permit = adm.try_admit(WorkUnits(40.0), 0).unwrap();
    let unit = permit.defer_release();
    drop(permit);
    unit.correct(WorkUnits(10.0));
    let snap = adm.snapshot();
    assert!(approx(snap.inflight_units, 10.0));
    assert!(approx(snap.deferred_units, 10.0));
    drop(unit);
    assert!(approx(adm.snapshot().deferred_units, 0.0));
}

#[test]
fn a_permit_without_holds_is_not_reported_as_deferred() {
    let (adm, _) = admission(100.0);
    drop(adm.try_admit(WorkUnits(40.0), 0).unwrap());
    assert!(approx(adm.snapshot().deferred_units, 0.0));
}

#[test]
fn retry_hint_tracks_throughput() {
    let (adm, clock) = admission(100.0);
    // 100 units completed in 10 wall seconds: 10 units per second.
    let p = adm.try_admit(WorkUnits(100.0), 0).unwrap();
    clock.advance(Duration::from_secs(10));
    p.mark_completed();
    drop(p);
    let rate1 = adm.snapshot().completion_rate.unwrap();
    assert!(approx(rate1, 10.0), "rate {rate1}");
    let hold = adm.try_admit(WorkUnits(100.0), 0).unwrap();
    let slow = adm.try_admit(WorkUnits(50.0), 0).unwrap_err().retry_after;
    assert_eq!(slow, Duration::from_secs(5), "50 over at 10 per second");
    drop(hold);

    // Faster completions raise the EWMA and shrink the hint.
    for _ in 0..5 {
        let p = adm.try_admit(WorkUnits(100.0), 0).unwrap();
        clock.advance(Duration::from_secs(1));
        p.mark_completed();
    }
    let rate2 = adm.snapshot().completion_rate.unwrap();
    assert!(rate2 > rate1 * 5.0, "rate {rate2}");
    let _hold = adm.try_admit(WorkUnits(100.0), 0).unwrap();
    let fast = adm.try_admit(WorkUnits(50.0), 0).unwrap_err().retry_after;
    assert!(fast < slow, "{fast:?} < {slow:?}");
    assert!(fast >= MIN_RETRY);

    // Clamps.
    assert_eq!(
        adm.rejection(RejectReason::Budget, 0.001).retry_after,
        MIN_RETRY
    );
    assert_eq!(
        adm.rejection(RejectReason::QueueFull, 1e9).retry_after,
        MAX_RETRY
    );
}

#[test]
fn a_cancelled_call_does_not_count_as_throughput() {
    let (adm, clock) = admission(100.0);
    let p = adm.try_admit(WorkUnits(100.0), 0).unwrap();
    clock.advance(Duration::from_secs(1));
    drop(p);
    assert_eq!(adm.snapshot().completion_rate, None);
}
