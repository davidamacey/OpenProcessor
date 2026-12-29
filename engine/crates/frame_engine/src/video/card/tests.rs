use std::cell::Cell;
use std::time::Duration;

use gpu_frame::{CallTurn, TurnClass};

use super::{Shelf, VIDEO_CALL_DELAY, queued};
use crate::video::stage::{Halt, StopCause};

fn shelf(limit: usize) -> Shelf<u32> {
    Shelf::new(limit, Duration::from_millis(20))
}

/// A run that never halts.
fn go() -> Halt {
    Halt::new(Box::new(|| None))
}

#[test]
fn a_value_is_made_once_and_lent_again_to_later_callers() {
    let shelf = shelf(2);
    let made = Cell::new(0);
    let make = || {
        made.set(made.get() + 1);
        Ok::<_, ()>(made.get())
    };
    for _ in 0..5 {
        assert_eq!(shelf.with(make, |v| Ok(*v), || (), &go()), Ok(1));
    }
    assert_eq!((made.get(), shelf.made()), (1, 1));
}

#[test]
fn callers_at_once_each_get_their_own_value_up_to_the_limit() {
    let shelf = shelf(2);
    let inner = shelf.with(
        || Ok::<_, &str>(1),
        |outer| shelf.with(|| Ok(2), |inner| Ok((*outer, *inner)), || "busy", &go()),
        || "busy",
        &go(),
    );
    assert_eq!(inner, Ok((1, 2)));
    assert_eq!(shelf.made(), 2);
}

#[test]
fn a_caller_past_the_limit_waits_and_is_told_busy_when_none_comes_back() {
    let shelf = shelf(1);
    let inner = shelf.with(
        || Ok::<_, &str>(1),
        |_| shelf.with(|| Ok(2), |v| Ok(*v), || "busy", &go()),
        || "busy",
        &go(),
    );
    assert_eq!(inner, Err("busy"));
    assert_eq!(shelf.made(), 1);
}

#[test]
fn a_waiting_caller_takes_the_value_another_thread_gives_back() {
    let shelf = Shelf::new(1, Duration::from_secs(10));
    let (lent, give_back) = std::sync::mpsc::channel::<()>();
    std::thread::scope(|scope| {
        let holder = scope.spawn(|| {
            shelf.with(
                || Ok::<_, ()>(7),
                |v| {
                    lent.send(()).expect("send");
                    std::thread::sleep(Duration::from_millis(50));
                    Ok(*v)
                },
                || (),
                &go(),
            )
        });
        give_back.recv().expect("lent");
        assert_eq!(shelf.with(|| Ok(8), |v| Ok(*v), || (), &go()), Ok(7));
        assert_eq!(holder.join().expect("holder"), Ok(7));
    });
    assert_eq!(shelf.made(), 1);
}

#[test]
fn a_failed_use_keeps_the_value_and_a_failed_make_frees_its_place() {
    let shelf = shelf(1);
    assert_eq!(
        shelf.with(|| Err("no card"), |_| Ok(()), || "busy", &go()),
        Err("no card")
    );
    assert_eq!(shelf.made(), 0);
    assert_eq!(
        shelf.with(|| Ok(7), |_| Err::<(), _>("encode"), || "busy", &go()),
        Err("encode")
    );
    assert_eq!(shelf.with(|| Ok(8), |v| Ok(*v), || "busy", &go()), Ok(7));
}

#[test]
fn a_use_that_panics_gives_its_place_back_and_the_next_caller_is_served_at_once() {
    let shelf = Shelf::new(1, Duration::from_secs(10));
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        shelf.with(
            || Ok::<_, ()>(1),
            |_| -> Result<(), ()> { panic!("the encoder's bug") },
            || (),
            &go(),
        )
    }));
    assert!(panicked.is_err());
    assert_eq!(shelf.made(), 0, "the value that panicked is dropped");
    let start = std::time::Instant::now();
    assert_eq!(shelf.with(|| Ok(2), |v| Ok(*v), || (), &go()), Ok(2));
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "{:?}",
        start.elapsed()
    );
}

#[test]
fn a_caller_waiting_for_a_value_leaves_within_a_poll_of_a_halt() {
    let shelf = Shelf::new(1, Duration::from_secs(10));
    let halt = Halt::new(Box::new(|| None));
    std::thread::scope(|scope| {
        let waiter = scope.spawn(|| {
            shelf.with(
                || Ok::<_, &str>(1),
                |_| {
                    let inner = scope.spawn(|| {
                        let start = std::time::Instant::now();
                        let r = shelf.with(|| Ok(2), |v| Ok(*v), || "busy", &halt);
                        (r, start.elapsed())
                    });
                    std::thread::sleep(Duration::from_millis(50));
                    halt.stop(StopCause::Cancelled);
                    let (r, waited) = inner.join().expect("inner");
                    assert_eq!(r, Err("busy"));
                    // Far below the shelf's 10 s wait, and no tighter: a loaded host can take
                    // several POLLs to run the woken thread.
                    assert!(waited < Duration::from_secs(1), "{waited:?}");
                    Ok(())
                },
                || "busy",
                &go(),
            )
        });
        assert_eq!(waiter.join().expect("waiter"), Ok(()));
    });
}

#[test]
fn the_calls_of_a_clip_are_its_callers_and_those_of_a_product_video_its_own() {
    let caller = CallTurn {
        owner: Some([7; 16]),
        class: TurnClass::Backfill,
        delay: None,
    };
    let unasked = || panic!("a clip takes no key of the product's videos");
    let clip = queued(Some(caller), unasked);
    assert_eq!((clip.owner, clip.class), (caller.owner, caller.class));
    assert_eq!(clip.delay, Some(VIDEO_CALL_DELAY));
    let product = queued(None, || [3; 16]);
    let own = CallTurn {
        owner: Some([3; 16]),
        class: TurnClass::Bulk,
        delay: Some(VIDEO_CALL_DELAY),
    };
    assert_eq!(product, own);
}
