//! The change counter and the observer slot.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the recorder helper panics on a poisoned fixture"
)]

use std::sync::{Arc, Mutex};

use op_phone_core::changes::{Changes, Observer, StoreChange};

fn recorder() -> (Observer, Arc<Mutex<Vec<StoreChange>>>) {
    let seen: Arc<Mutex<Vec<StoreChange>>> = Arc::default();
    let sink = Arc::clone(&seen);
    let observer: Observer = Arc::new(move |change: &StoreChange| {
        sink.lock().unwrap().push(change.clone());
    });
    (observer, seen)
}

#[test]
fn every_change_counts_and_tells_the_observer_what_it_touched() {
    let changes = Changes::new();
    assert_eq!(changes.version(), 0);
    let (observer, seen) = recorder();
    changes.set_observer(Some(observer));
    changes.publish(true, false, false, vec!["p1".into()]);
    changes.publish(false, true, true, Vec::new());
    assert_eq!(changes.version(), 2);
    let seen = seen.lock().unwrap();
    assert_eq!(
        *seen,
        [
            StoreChange {
                version: 1,
                photos: true,
                albums: false,
                reset: false,
                withdrawn: vec!["p1".into()],
            },
            StoreChange {
                version: 2,
                photos: false,
                albums: true,
                reset: true,
                withdrawn: Vec::new(),
            },
        ]
    );
}

#[test]
fn a_change_without_an_observer_still_counts_and_a_removed_observer_hears_nothing() {
    let changes = Changes::new();
    changes.publish(true, false, false, Vec::new());
    assert_eq!(changes.version(), 1);
    let (observer, seen) = recorder();
    changes.set_observer(Some(observer));
    changes.set_observer(None);
    changes.publish(true, false, false, Vec::new());
    assert_eq!(changes.version(), 2);
    assert!(seen.lock().unwrap().is_empty());
}

#[test]
fn a_new_observer_replaces_the_old_one() {
    let changes = Changes::new();
    let (first, first_seen) = recorder();
    let (second, second_seen) = recorder();
    changes.set_observer(Some(first));
    changes.set_observer(Some(second));
    changes.publish(true, false, false, Vec::new());
    assert!(first_seen.lock().unwrap().is_empty());
    assert_eq!(second_seen.lock().unwrap().len(), 1);
}

#[test]
fn an_observer_may_read_the_version_and_replace_itself_inside_the_callback() {
    let changes = Changes::new();
    let inner = Arc::clone(&changes);
    let versions: Arc<Mutex<Vec<u64>>> = Arc::default();
    let sink = Arc::clone(&versions);
    changes.set_observer(Some(Arc::new(move |change: &StoreChange| {
        sink.lock().unwrap().push(inner.version());
        // The slot's lock is not held while the observer runs.
        inner.set_observer(None);
        assert_eq!(change.version, 1);
    })));
    let (done, receive) = std::sync::mpsc::channel();
    let runner = Arc::clone(&changes);
    std::thread::spawn(move || {
        runner.publish(true, false, false, Vec::new());
        done.send(()).unwrap();
    });
    receive
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("publish returned: the observer ran without a lock held");
    assert_eq!(*versions.lock().unwrap(), [1]);
}
