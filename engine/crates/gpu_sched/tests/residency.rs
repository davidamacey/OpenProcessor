//! The residency state machine: transitions, leases as a refcount, and a bounded drain.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers and property bodies panic on a broken fixture"
)]

use std::time::{Duration, Instant};

use gpu_sched::{Clock, DrainStatus, ManualClock, Residency, ResidencyError, ResidencyState as S};
use proptest::prelude::*;

const GRACE: Duration = Duration::from_secs(5);

fn ready() -> Residency {
    let r = Residency::new();
    r.begin_load().unwrap();
    r.finish_load().unwrap();
    r
}

#[test]
fn the_life_of_a_model() {
    let r = Residency::new();
    assert_eq!(r.state(), S::Absent);
    r.begin_load().unwrap();
    assert_eq!(r.state(), S::Loading);
    r.finish_load().unwrap();
    assert_eq!(r.state(), S::Ready);
    let now = ManualClock::default().now();
    r.begin_unload(now, GRACE).unwrap();
    assert_eq!(r.state(), S::Draining);
    assert_eq!(r.drain_status(now), DrainStatus::Drained);
    r.finish_unload().unwrap();
    assert_eq!(r.state(), S::Unloaded);
    // An unloaded model loads again.
    r.begin_load().unwrap();
    r.finish_load().unwrap();
    assert_eq!(r.state(), S::Ready);
}

#[test]
fn a_failed_load_returns_to_where_it_started() {
    let r = Residency::new();
    r.begin_load().unwrap();
    r.fail_load().unwrap();
    assert_eq!(r.state(), S::Absent);

    let r = ready();
    let now = ManualClock::default().now();
    r.begin_unload(now, GRACE).unwrap();
    r.finish_unload().unwrap();
    r.begin_load().unwrap();
    r.fail_load().unwrap();
    assert_eq!(r.state(), S::Unloaded);
}

#[test]
fn a_lease_is_granted_only_while_ready() {
    let r = Residency::new();
    let refused = |r: &Residency, from| {
        assert_eq!(
            r.acquire().unwrap_err(),
            ResidencyError::InvalidTransition {
                action: "call",
                from
            }
        );
    };
    refused(&r, S::Absent);
    r.begin_load().unwrap();
    refused(&r, S::Loading);
    r.finish_load().unwrap();
    let lease = r.acquire().unwrap();
    assert_eq!(r.leases(), 1);
    r.begin_unload(ManualClock::default().now(), GRACE).unwrap();
    refused(&r, S::Draining);
    drop(lease);
    r.finish_unload().unwrap();
    refused(&r, S::Unloaded);
}

#[test]
fn unload_waits_for_leases_and_is_bounded_by_the_grace() {
    let clock = ManualClock::default();
    let r = ready();
    let a = r.acquire().unwrap();
    let b = r.acquire().unwrap();
    let t0 = clock.now();
    r.begin_unload(t0, GRACE).unwrap();
    assert_eq!(
        r.finish_unload().unwrap_err(),
        ResidencyError::StillLeased { leases: 2 }
    );
    assert_eq!(
        r.drain_status(t0),
        DrainStatus::Waiting {
            leases: 2,
            until: t0 + GRACE
        }
    );
    drop(a);
    clock.advance(GRACE.checked_sub(Duration::from_millis(1)).unwrap());
    assert_eq!(
        r.drain_status(clock.now()),
        DrainStatus::Waiting {
            leases: 1,
            until: t0 + GRACE
        }
    );
    clock.advance(Duration::from_millis(1));
    assert_eq!(
        r.drain_status(clock.now()),
        DrainStatus::TimedOut { leases: 1 }
    );
    assert_eq!(r.state(), S::Draining, "a timed-out drain is not forced");
    drop(b);
    assert_eq!(r.drain_status(clock.now()), DrainStatus::Drained);
    r.finish_unload().unwrap();
}

#[test]
fn a_drain_past_its_grace_is_given_up_and_the_model_is_ready_again() {
    let now = ManualClock::default().now();
    let r = ready();
    let held = r.acquire().unwrap();
    r.begin_unload(now, GRACE).unwrap();
    assert!(matches!(
        r.advance_unload(now),
        Ok(DrainStatus::Waiting { leases: 1, .. })
    ));
    assert_eq!(r.state(), S::Draining);
    assert_eq!(
        r.advance_unload(now + GRACE),
        Ok(DrainStatus::TimedOut { leases: 1 })
    );
    assert_eq!(r.state(), S::Ready);
    // it serves again, and there is no unload left to drive
    drop(r.acquire().unwrap());
    drop(held);
    assert!(r.advance_unload(now + GRACE).is_err());
    assert!(r.finish_unload().is_err());
}

#[test]
fn transitions_out_of_order_are_refused() {
    let now = ManualClock::default().now();
    let r = Residency::new();
    assert!(r.finish_load().is_err());
    assert!(r.fail_load().is_err());
    assert!(r.begin_unload(now, GRACE).is_err());
    assert!(r.finish_unload().is_err());
    let r = ready();
    assert!(r.begin_load().is_err(), "a ready model is not loaded again");
    assert!(r.finish_load().is_err());
    r.begin_unload(now, GRACE).unwrap();
    assert!(r.begin_unload(now, GRACE).is_err());
    assert!(r.begin_load().is_err());
}

#[test]
fn clones_share_one_state_and_leases_cross_threads() {
    let r = ready();
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let r = r.clone();
            std::thread::spawn(move || {
                for _ in 0..200 {
                    drop(r.acquire().unwrap());
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(r.leases(), 0);
}

#[derive(Debug, Clone, Copy)]
enum Op {
    BeginLoad,
    FinishLoad,
    FailLoad,
    Acquire,
    DropLease,
    BeginUnload,
    FinishUnload,
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        1 => Just(Op::BeginLoad),
        1 => Just(Op::FinishLoad),
        1 => Just(Op::FailLoad),
        3 => Just(Op::Acquire),
        2 => Just(Op::DropLease),
        1 => Just(Op::BeginUnload),
        1 => Just(Op::FinishUnload),
    ]
}

proptest! {
    /// Against a plain model of the rules: a lease exists only while `Ready` at the time it was
    /// taken, the refcount equals the leases alive, and `Unloaded` is reached only with none out.
    #[test]
    fn the_machine_follows_its_rules(ops in proptest::collection::vec(op(), 1..120)) {
        let now = Instant::now();
        let r = Residency::new();
        let mut leases = Vec::new();
        let mut expect = S::Absent;
        let mut resting = S::Absent;
        for op in ops {
            match op {
                Op::BeginLoad => {
                    let ok = matches!(expect, S::Absent | S::Unloaded);
                    prop_assert_eq!(r.begin_load().is_ok(), ok);
                    if ok { resting = expect; expect = S::Loading; }
                }
                Op::FinishLoad => {
                    let ok = expect == S::Loading;
                    prop_assert_eq!(r.finish_load().is_ok(), ok);
                    if ok { expect = S::Ready; }
                }
                Op::FailLoad => {
                    let ok = expect == S::Loading;
                    prop_assert_eq!(r.fail_load().is_ok(), ok);
                    if ok { expect = resting; }
                }
                Op::Acquire => {
                    let got = r.acquire();
                    prop_assert_eq!(got.is_ok(), expect == S::Ready);
                    leases.extend(got.ok());
                }
                Op::DropLease => { leases.pop(); }
                Op::BeginUnload => {
                    let ok = expect == S::Ready;
                    prop_assert_eq!(r.begin_unload(now, GRACE).is_ok(), ok);
                    if ok { expect = S::Draining; }
                }
                Op::FinishUnload => {
                    let ok = expect == S::Draining && leases.is_empty();
                    prop_assert_eq!(r.finish_unload().is_ok(), ok);
                    if ok { expect = S::Unloaded; }
                }
            }
            prop_assert_eq!(r.state(), expect);
            prop_assert_eq!(r.leases(), leases.len());
            if expect == S::Unloaded { prop_assert!(leases.is_empty()); }
        }
    }
}
