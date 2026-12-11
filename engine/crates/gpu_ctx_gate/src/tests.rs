//! The gate's rules, on threads with no card.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Barrier, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use super::{capture, context_wide, state};

/// The gate is the process's, so the tests that look at it take turns.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn alone() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Sections held and captures waiting, read under one lock.
fn held() -> usize {
    let state = state();
    state.captures + state.context_wide + state.captures_waiting
}

const BOUND: Duration = Duration::from_secs(10);

fn wait_until(what: &str, mut ready: impl FnMut() -> bool) {
    let start = Instant::now();
    while !ready() {
        assert!(start.elapsed() < BOUND, "gave up waiting for {what}");
        thread::yield_now();
    }
}

#[test]
fn captures_run_together() {
    let _alone = alone();
    let both_in = Barrier::new(2);
    thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| capture(|| both_in.wait()));
        }
    });
}

#[test]
fn context_wide_calls_run_together() {
    let _alone = alone();
    let both_in = Barrier::new(2);
    thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| context_wide(|| both_in.wait()));
        }
    });
}

#[test]
fn a_capture_and_a_context_wide_call_never_overlap() {
    let _alone = alone();
    let (captures, wide) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let rounds = 300;
    thread::scope(|s| {
        for n in 0..6 {
            let (captures, wide) = (&captures, &wide);
            s.spawn(move || {
                for _ in 0..rounds {
                    if n % 2 == 0 {
                        capture(|| {
                            captures.fetch_add(1, Ordering::SeqCst);
                            assert_eq!(
                                wide.load(Ordering::SeqCst),
                                0,
                                "a synchronize ran in a capture"
                            );
                            thread::yield_now();
                            captures.fetch_sub(1, Ordering::SeqCst);
                        });
                    } else {
                        context_wide(|| {
                            wide.fetch_add(1, Ordering::SeqCst);
                            assert_eq!(
                                captures.load(Ordering::SeqCst),
                                0,
                                "a capture ran in a synchronize"
                            );
                            thread::yield_now();
                            wide.fetch_sub(1, Ordering::SeqCst);
                        });
                    }
                }
            });
        }
    });
}

#[test]
fn a_waiting_capture_goes_before_context_wide_calls_that_arrive_after_it() {
    let _alone = alone();
    let (release_first, first_may_end) = channel::<()>();
    let (first_in, first_is_in) = channel::<()>();
    let order = Mutex::new(Vec::new());
    thread::scope(|s| {
        s.spawn(move || {
            context_wide(|| {
                first_in.send(()).unwrap();
                first_may_end.recv_timeout(BOUND).unwrap();
            });
        });
        first_is_in.recv_timeout(BOUND).unwrap();
        s.spawn(|| {
            capture(|| order.lock().unwrap().push("capture"));
        });
        wait_until("the capture to queue", || state().captures_waiting == 1);
        s.spawn(|| {
            context_wide(|| order.lock().unwrap().push("later call"));
        });
        // the later call is held behind the waiting capture, not let through beside the first call
        thread::sleep(Duration::from_millis(50));
        assert!(order.lock().unwrap().is_empty());
        release_first.send(()).unwrap();
    });
    assert_eq!(*order.lock().unwrap(), ["capture", "later call"]);
}

#[test]
fn a_thread_never_waits_for_itself() {
    let _alone = alone();
    capture(|| {
        capture(|| context_wide(|| ()));
        context_wide(|| capture(|| ()));
    });
    context_wide(|| {
        context_wide(|| ());
        capture(|| context_wide(|| ()));
    });
    assert_eq!(held(), 0);
}

#[test]
fn a_nested_call_passes_a_waiting_capture() {
    let _alone = alone();
    let (in_first, first_is_in) = channel::<()>();
    let (go, may_nest) = channel::<()>();
    thread::scope(|s| {
        s.spawn(move || {
            context_wide(|| {
                in_first.send(()).unwrap();
                may_nest.recv_timeout(BOUND).unwrap();
                // a capture is queued behind this section; the nested call must not queue behind it
                context_wide(|| ());
            });
        });
        first_is_in.recv_timeout(BOUND).unwrap();
        s.spawn(|| capture(|| ()));
        wait_until("the capture to queue", || state().captures_waiting == 1);
        go.send(()).unwrap();
    });
}

#[test]
fn a_panic_in_a_section_releases_the_gate() {
    let _alone = alone();
    let _ = catch_unwind(AssertUnwindSafe(|| capture(|| panic!("a failed capture"))));
    let _ = catch_unwind(AssertUnwindSafe(|| {
        context_wide(|| panic!("a failed synchronize"))
    }));
    thread::scope(|s| {
        s.spawn(|| context_wide(|| ()));
        s.spawn(|| capture(|| ()));
    });
    assert_eq!(held(), 0);
}
