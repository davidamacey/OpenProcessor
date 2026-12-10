use std::cell::Cell;
use std::time::Duration;

use super::Shelf;

fn shelf(limit: usize) -> Shelf<u32> {
    Shelf::new(limit, Duration::from_millis(20))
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
        assert_eq!(shelf.with(make, |v| Ok(*v), || ()), Ok(1));
    }
    assert_eq!((made.get(), shelf.made()), (1, 1));
}

#[test]
fn callers_at_once_each_get_their_own_value_up_to_the_limit() {
    let shelf = shelf(2);
    let inner = shelf.with(
        || Ok::<_, &str>(1),
        |outer| shelf.with(|| Ok(2), |inner| Ok((*outer, *inner)), || "busy"),
        || "busy",
    );
    assert_eq!(inner, Ok((1, 2)));
    assert_eq!(shelf.made(), 2);
}

#[test]
fn a_caller_past_the_limit_waits_and_is_told_busy_when_none_comes_back() {
    let shelf = shelf(1);
    let inner = shelf.with(
        || Ok::<_, &str>(1),
        |_| shelf.with(|| Ok(2), |v| Ok(*v), || "busy"),
        || "busy",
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
            )
        });
        give_back.recv().expect("lent");
        assert_eq!(shelf.with(|| Ok(8), |v| Ok(*v), || ()), Ok(7));
        assert_eq!(holder.join().expect("holder"), Ok(7));
    });
    assert_eq!(shelf.made(), 1);
}

#[test]
fn a_failed_use_keeps_the_value_and_a_failed_make_frees_its_place() {
    let shelf = shelf(1);
    assert_eq!(
        shelf.with(|| Err("no card"), |_| Ok(()), || "busy"),
        Err("no card")
    );
    assert_eq!(shelf.made(), 0);
    assert_eq!(
        shelf.with(|| Ok(7), |_| Err::<(), _>("encode"), || "busy"),
        Err("encode")
    );
    assert_eq!(shelf.with(|| Ok(8), |v| Ok(*v), || "busy"), Ok(7));
}
