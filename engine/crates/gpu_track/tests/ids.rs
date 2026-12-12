//! The shared id counter: monotonic from 1, never repeated.

use std::collections::BTreeSet;
use std::thread;

use gpu_track::ids::IdSource;

#[test]
fn ids_start_at_one_and_increase() {
    let source = IdSource::new();
    assert_eq!(
        [source.next_id(), source.next_id(), source.next_id()],
        [1, 2, 3]
    );
}

#[test]
fn two_holders_of_one_source_never_get_the_same_id() {
    let source = IdSource::new();
    let (a, b) = thread::scope(|scope| {
        let draw = || (0..1000).map(|_| source.next_id()).collect::<Vec<_>>();
        let first = scope.spawn(draw);
        let second = scope.spawn(draw);
        (first.join().unwrap(), second.join().unwrap())
    });
    let all: BTreeSet<u64> = a.iter().chain(&b).copied().collect();
    assert_eq!(all.len(), 2000);
    assert_eq!(all.first(), Some(&1));
    assert_eq!(all.last(), Some(&2000));
    assert_eq!(source.next_id(), 2001);
}

#[test]
fn separate_sources_count_independently() {
    let (x, y) = (IdSource::default(), IdSource::default());
    assert_eq!((x.next_id(), x.next_id(), y.next_id()), (1, 2, 1));
}
