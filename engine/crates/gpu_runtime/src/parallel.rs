//! Host work of a model load, spread over threads.
//!
//! A load hashes, converts and hashes again every weight on the host before the card gets the first
//! byte. The two PE towers are 1.3 GB each: on one thread of a CPU without SHA instructions that was
//! 23 to 28 s of a 40 s load, and the engine loads one model at a time. The tensors do not depend on
//! each other. Scoped threads of the standard library do it
//! (<https://doc.rust-lang.org/std/thread/fn.scope.html>): a load is rare, so no pool is kept.

use std::panic::resume_unwind;
use std::sync::{Mutex, PoisonError};
use std::thread::{available_parallelism, scope};

/// Most threads of one call: the hash is bound by the cores, and the photos' own decode and encode
/// threads run beside a load.
const MAX_THREADS: usize = 8;

/// `f` of every item, in the order of `items`.
///
/// # Panics
///
/// As `f` does.
pub fn map<T: Send, R: Send>(items: Vec<T>, f: impl Fn(T) -> R + Sync) -> Vec<R> {
    let threads = available_parallelism()
        .map_or(1, usize::from)
        .min(MAX_THREADS)
        .min(items.len());
    let queue = Mutex::new(items.into_iter().enumerate());
    let next = || queue.lock().unwrap_or_else(PoisonError::into_inner).next();
    let work = || {
        let mut done = Vec::new();
        while let Some((index, item)) = next() {
            done.push((index, f(item)));
        }
        done
    };
    let mut done: Vec<(usize, R)> = scope(|s| {
        // all are started before the first is joined
        let mut running = Vec::with_capacity(threads);
        for _ in 0..threads {
            running.push(s.spawn(work));
        }
        running
            .into_iter()
            .flat_map(|t| t.join().unwrap_or_else(|panic| resume_unwind(panic)))
            .collect()
    });
    done.sort_unstable_by_key(|(index, _)| *index);
    done.into_iter().map(|(_, result)| result).collect()
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::channel;
    use std::time::Duration;

    use super::*;

    #[test]
    fn the_results_are_in_the_order_of_the_items() {
        let items: Vec<u32> = (0..100).collect();
        assert_eq!(
            map(items, |i| i * 2),
            (0..200).step_by(2).collect::<Vec<_>>()
        );
        assert_eq!(map(Vec::<u32>::new(), |i| i), Vec::<u32>::new());
    }

    #[test]
    fn two_items_are_worked_on_at_the_same_time() {
        if available_parallelism().map_or(1, usize::from) < 2 {
            return;
        }
        let ((a_out, a_in), (b_out, b_in)) = (channel(), channel());
        let met = map(vec![(a_out, b_in), (b_out, a_in)], |(mine, other)| {
            mine.send(()).is_ok() && other.recv_timeout(Duration::from_secs(10)).is_ok()
        });
        assert_eq!(met, [true, true]);
    }
}
