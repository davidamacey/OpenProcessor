//! The visual tracker's reads of a shown frame end in a fence, and the frame's next writer is
//! ordered after it (plan 14 section 4.9): the host track side numbers the fences it issues, so a
//! release that is lost between the step and the ring shows.

use super::*;
use crate::video::test_support::FenceLog;

#[test]
fn the_next_write_of_a_slot_is_ordered_after_the_fence_of_the_tracker_step_that_read_it() {
    let log = FenceLog::default();
    let slots = HostSlots::observed(&log);
    let loads = Arc::default();
    let pixels = Moving {
        step: -1,
        last_seen: 100,
        loads,
        slots: slots.clone(),
    };
    let mut a = Driver::with_track(
        pixels,
        HostTrack::observed(&log),
        visual_config(1),
        &faces(false),
    )
    .expect("an analyser");
    for _ in 0..12 {
        a.observe(&frame()).expect("observes");
    }
    let (issued, ordered) = (log.issued(), log.ordered());
    let peak = slots.peak.load(std::sync::atomic::Ordering::SeqCst);
    assert!(
        issued.len() > peak,
        "{} steps over {peak} slots: slots were written again",
        issued.len()
    );
    // a fence is ordered when its slot is written again; the slots still free hold the rest
    let waiting = issued.iter().filter(|f| !ordered.contains(f)).count();
    assert!(
        !ordered.is_empty() && waiting <= peak,
        "{} of {} fences ordered, {waiting} waiting in {peak} slots",
        ordered.len(),
        issued.len()
    );
    drop(a);
    assert_eq!(
        log.ordered().len(),
        issued.len(),
        "the teardown orders what is left"
    );
}
