//! The visual tracker's reads of a shown frame end in a fence, and the frame's next writer is
//! ordered after it (plan 14 section 4.9): the host track side numbers the fences it issues, so a
//! release that is lost between the step and the ring shows.

use super::*;
use crate::video::ring::Release;
use crate::video::stage::{Answer, Halt, StageError};
use crate::video::test_support::{FenceLog, HostFence, held, profile_of, shipped_group_with};
use gpu_track::dcf::{DcfParams, Raw, Request, RgbFrame, Update, VisualBackend};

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

/// A visual backend that finds nothing, or fails every call it is asked to.
struct Backend {
    params: DcfParams,
    fails: bool,
    /// Its place among the backends of its video.
    number: usize,
}

impl VisualBackend for Backend {
    type Frame = RgbFrame;
    type Error = String;

    fn params(&self) -> &DcfParams {
        &self.params
    }

    fn localize(
        &mut self,
        _frame: &RgbFrame,
        requests: &[Request],
    ) -> Result<Vec<Option<Raw>>, String> {
        if self.fails {
            return Err("the backend failed".into());
        }
        Ok(vec![None; requests.len()])
    }

    fn learn(&mut self, _frame: &RgbFrame, _updates: &[Update]) -> Result<(), String> {
        if self.fails {
            return Err("the backend failed".into());
        }
        Ok(())
    }

    fn forget(&mut self, _ids: &[u64]) {}
}

/// What the track side asked of its card for a step, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Asked {
    /// A backend, by number, ordered after the slot's convert.
    Order(usize),
    /// The step on the slot.
    Step,
    /// The fence of a backend's reads.
    Release(usize),
}

/// A track side that notes what it was asked and whose backend and release fail as asked.
#[derive(Default)]
struct Refusing {
    step_fails: bool,
    release_fails: bool,
    backends: usize,
    asked: Arc<Mutex<Vec<Asked>>>,
}

impl Refusing {
    fn note(&self, asked: Asked) {
        self.asked.lock().expect("log").push(asked);
    }
}

impl TrackCard for Refusing {
    type Memory = HostSlots;
    type Backend = Backend;

    fn backend(&mut self, params: DcfParams) -> Result<Backend, AnalyseError> {
        let number = self.backends;
        self.backends += 1;
        Ok(Backend {
            params,
            fails: self.step_fails,
            number,
        })
    }

    fn embed(
        &mut self,
        _from: &mut Lease<HostSlots>,
        _calls: &[EmbedCall<'_>],
        _halt: &Halt,
    ) -> Result<Vec<Answer>, StageError> {
        Err(StageError::Fault("this track side embeds nothing".into()))
    }

    fn await_convert(
        &self,
        _slot: &Lease<HostSlots>,
        backend: &Backend,
    ) -> Result<(), AnalyseError> {
        self.note(Asked::Order(backend.number));
        Ok(())
    }

    fn step_with<R>(&self, slot: &Lease<HostSlots>, step: impl FnOnce(&RgbFrame) -> R) -> R {
        self.note(Asked::Step);
        step(held(slot))
    }

    fn release_of_step(&self, backend: &Backend) -> Result<Release<HostFence>, AnalyseError> {
        self.note(Asked::Release(backend.number));
        if self.release_fails {
            return Err(AnalyseError("the release failed".into()));
        }
        Ok(Release::After(FenceLog::default().issue()))
    }
}

/// The first error a video with the visual tracker reports.
fn first_error(step_fails: bool, release_fails: bool) -> String {
    let pixels = Moving {
        step: -1,
        last_seen: 100,
        loads: Arc::default(),
        slots: HostSlots::default(),
    };
    let track = Refusing {
        step_fails,
        release_fails,
        ..Refusing::default()
    };
    let mut a =
        Driver::with_track(pixels, track, visual_config(1), &faces(false)).expect("an analyser");
    (0..8)
        .find_map(|_| a.observe(&frame()).err())
        .expect("a call fails")
        .to_string()
}

#[test]
fn a_release_that_fails_after_a_step_that_failed_does_not_hide_the_steps_error() {
    let both = first_error(true, true);
    assert!(both.contains("the backend failed"), "{both}");
    let release_only = first_error(false, true);
    assert!(
        release_only.contains("the release failed"),
        "{release_only}"
    );
    let step_only = first_error(true, false);
    assert!(step_only.contains("the backend failed"), "{step_only}");
}

#[test]
fn every_visual_tracker_is_ordered_after_the_convert_before_the_step_reads_the_slot() {
    let group = shipped_group_with(&[]);
    let mut cfg = (*visual_config(1)).clone();
    cfg.profile = profile_of(
        "[[group]]\nname = \"person\"\nclasses = [\"person\"]\nmode = \"cascade\"\ntracker = \"person.yml\"\n\
         [[group]]\nname = \"default\"\nmode = \"cascade\"\ntracker = \"default.yml\"\n",
        &[("person.yml", &group), ("default.yml", &group)],
    );
    let pixels = Moving {
        step: -1,
        last_seen: 100,
        loads: Arc::default(),
        slots: HostSlots::default(),
    };
    let track = Refusing::default();
    let asked = Arc::clone(&track.asked);
    let mut a =
        Driver::with_track(pixels, track, Arc::new(cfg), &faces(false)).expect("an analyser");
    // a detector frame and the plain frame after it: both read the slot
    for _ in 0..2 {
        a.observe(&frame()).expect("observes");
    }
    let of_a_step = [
        Asked::Order(0),
        Asked::Order(1),
        Asked::Step,
        Asked::Release(0),
        Asked::Release(1),
    ];
    assert_eq!(*asked.lock().expect("log"), of_a_step.repeat(2));
}
