use std::cell::Cell;

use super::Shelf;

#[test]
fn a_value_is_made_once_and_lent_again_to_later_callers() {
    let shelf = Shelf::<u32>::default();
    let made = Cell::new(0);
    let make = || {
        made.set(made.get() + 1);
        Ok::<_, ()>(made.get())
    };
    for _ in 0..5 {
        assert_eq!(shelf.with(make, |v| Ok(*v)), Ok(1));
    }
    assert_eq!((made.get(), shelf.len()), (1, 1));
}

#[test]
fn callers_at_once_each_get_their_own_value_and_both_are_kept() {
    let shelf = Shelf::<u32>::default();
    let inner = shelf.with(
        || Ok::<_, ()>(1),
        |outer| shelf.with(|| Ok(2), |inner| Ok((*outer, *inner))),
    );
    assert_eq!(inner, Ok((1, 2)));
    assert_eq!(shelf.len(), 2);
}

#[test]
fn a_failed_use_keeps_the_value_and_a_failed_make_keeps_nothing() {
    let shelf = Shelf::<u32>::default();
    assert_eq!(shelf.with(|| Err("no card"), |_| Ok(())), Err("no card"));
    assert!(shelf.is_empty());
    assert_eq!(
        shelf.with(|| Ok(7), |_| Err::<(), _>("encode")),
        Err("encode")
    );
    assert_eq!(shelf.with(|| Ok::<_, ()>(8), |v| Ok(*v)), Ok(7));
}
