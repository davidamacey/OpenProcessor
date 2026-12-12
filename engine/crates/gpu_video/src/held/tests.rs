//! The held pictures against a fake event that completes on command: a picture is given back only
//! after its event, never more than `limit` are held, and everything comes back on a drain or a
//! drop.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use super::{Held, ReadsDone};
use crate::error::VideoError;

type Log = Arc<Mutex<Vec<String>>>;

/// An event of picture `n` that is over when `done` is set; a wait completes it and is logged.
#[derive(Debug)]
struct Fake {
    n: u32,
    done: Arc<AtomicBool>,
    log: Log,
    fails: bool,
}

impl ReadsDone for Fake {
    fn is_done(&self) -> Result<bool, VideoError> {
        Ok(self.done.load(Ordering::SeqCst))
    }

    fn wait(&self) -> Result<(), VideoError> {
        self.log
            .lock()
            .expect("log")
            .push(format!("wait {}", self.n));
        self.done.store(true, Ordering::SeqCst);
        if self.fails {
            return Err(VideoError::Sink("the wait failed".into()));
        }
        Ok(())
    }
}

/// A queue of limit `limit`, its log, and a way to make picture `n` with its completion flag.
struct Rig {
    held: Held<u32>,
    log: Log,
    flags: Vec<Arc<AtomicBool>>,
    /// Pictures unmapped before their event was over.
    early: Arc<Mutex<Vec<u32>>>,
}

impl Rig {
    fn new(limit: usize) -> Self {
        Self {
            held: Held::new(limit),
            log: Log::default(),
            flags: Vec::new(),
            early: Arc::default(),
        }
    }

    fn unmapper(&self) -> impl FnMut(u32) + use<> {
        let (log, early) = (Arc::clone(&self.log), Arc::clone(&self.early));
        let flags = self.flags.clone();
        move |n| {
            if !flags[n as usize].load(Ordering::SeqCst) {
                early.lock().expect("early").push(n);
            }
            log.lock().expect("log").push(format!("unmap {n}"));
        }
    }

    /// The decode loop's step for picture `n`: room first, then hold it with an event that is not
    /// over yet (`fails` makes its wait an error).
    fn show(&mut self, n: u32, fails: bool) -> Result<(), VideoError> {
        assert_eq!(n as usize, self.flags.len(), "pictures come in order");
        self.flags.push(Arc::new(AtomicBool::new(false)));
        let unmap = self.unmapper();
        self.held.make_room(unmap)?;
        let reads = Fake {
            n,
            done: Arc::clone(&self.flags[n as usize]),
            log: Arc::clone(&self.log),
            fails,
        };
        self.held.push(n, Box::new(reads));
        Ok(())
    }

    fn log(&self) -> Vec<String> {
        self.log.lock().expect("log").clone()
    }
}

#[test]
fn pictures_up_to_the_limit_are_held_with_no_wait() {
    let mut rig = Rig::new(2);
    rig.show(0, false).expect("room");
    rig.show(1, false).expect("room");
    assert_eq!(rig.held.len(), 2);
    assert!(rig.log().is_empty(), "nothing waited for, nothing unmapped");
}

#[test]
fn a_full_queue_waits_for_the_oldest_and_unmaps_it_after_its_event() {
    let mut rig = Rig::new(2);
    rig.show(0, false).expect("room");
    rig.show(1, false).expect("room");
    rig.show(2, false).expect("room");
    assert_eq!(rig.log(), ["wait 0", "unmap 0"]);
    assert_eq!(rig.held.len(), 2);
    assert!(rig.early.lock().expect("early").is_empty());
}

#[test]
fn a_picture_whose_event_is_over_is_unmapped_without_a_wait() {
    let mut rig = Rig::new(2);
    rig.show(0, false).expect("room");
    rig.show(1, false).expect("room");
    rig.flags[0].store(true, Ordering::SeqCst);
    rig.flags.push(Arc::new(AtomicBool::new(false)));
    let unmap = rig.unmapper();
    rig.held.make_room(unmap).expect("room");
    assert_eq!(
        rig.log(),
        ["unmap 0"],
        "no host wait for a finished picture"
    );
    assert_eq!(rig.held.len(), 1);
}

#[test]
fn a_run_of_pictures_never_holds_more_than_the_limit_or_unmaps_early() {
    let mut rig = Rig::new(3);
    for n in 0..40 {
        rig.show(n, false).expect("room");
        assert!(
            rig.held.len() <= 3,
            "{} held after picture {n}",
            rig.held.len()
        );
        if n % 5 == 0 {
            // the card finishes the oldest reads now and then
            let oldest = n.saturating_sub(2) as usize;
            rig.flags[oldest].store(true, Ordering::SeqCst);
        }
    }
    assert!(rig.early.lock().expect("early").is_empty());
    let unmap = rig.unmapper();
    rig.held.drain(unmap).expect("drain");
    assert!(rig.held.is_empty());
    let log = rig.log();
    let unmapped: Vec<u32> = log
        .iter()
        .filter_map(|l| l.strip_prefix("unmap ").and_then(|n| n.parse().ok()))
        .collect();
    assert_eq!(
        unmapped,
        (0..40).collect::<Vec<_>>(),
        "every picture, in order"
    );
    assert!(rig.early.lock().expect("early").is_empty());
}

#[test]
fn a_drain_waits_for_every_event_before_its_unmap() {
    let mut rig = Rig::new(3);
    for n in 0..3 {
        rig.show(n, false).expect("room");
    }
    let unmap = rig.unmapper();
    rig.held.drain(unmap).expect("drain");
    assert_eq!(
        rig.log(),
        [
            "wait 0", "unmap 0", "wait 1", "unmap 1", "wait 2", "unmap 2"
        ]
    );
    assert!(rig.early.lock().expect("early").is_empty());
}

#[test]
fn a_queue_dropped_with_pictures_waits_for_their_reads() {
    let mut rig = Rig::new(2);
    rig.show(0, false).expect("room");
    rig.show(1, false).expect("room");
    let (log, flags) = (Arc::clone(&rig.log), rig.flags.clone());
    drop(rig);
    assert_eq!(*log.lock().expect("log"), ["wait 0", "wait 1"]);
    assert!(flags.iter().all(|f| f.load(Ordering::SeqCst)));
}

#[test]
fn a_failed_wait_is_an_error_and_the_picture_is_unmapped_all_the_same() {
    let mut rig = Rig::new(1);
    rig.show(0, true).expect("room");
    let err = rig.show(1, false).expect_err("the wait fails");
    assert!(matches!(err, VideoError::Sink(_)), "{err:?}");
    assert_eq!(rig.log(), ["wait 0", "unmap 0"]);
    assert!(rig.held.is_empty());
}
