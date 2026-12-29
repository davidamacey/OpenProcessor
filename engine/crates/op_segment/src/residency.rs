//! When a model that is loaded on demand is loaded and given back (plan 39 section D3): the rules, over a
//! clock the caller states.
//!
//! A job that waits loads the model. While a caller that books the card's memory (the engine) has asked
//! within [`LEASE_SILENCE`], nothing is loaded before it says so; after that silence the guard here decides
//! alone. The guard reads the free memory of the card and is asked before every load, whoever wanted
//! it. A model nobody has used for the set time is given back, never during a job or with one waiting.

use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::oneshot;

use crate::queue::Decision;

/// The card memory a load leaves free.
pub const KEEP_FREE_BYTES: u64 = 1024 << 20;
/// A booking caller that has not asked for this long is gone.
pub const LEASE_SILENCE: Duration = Duration::from_secs(10);

/// The card the model is loaded on.
pub trait Card: Send + Sync + 'static {
    /// Its free memory now. Called on the model thread only: it may block.
    ///
    /// # Errors
    ///
    /// Why it cannot be read.
    fn free_bytes(&self) -> Result<u64, String>;
}

/// The time now.
pub type Clock = Arc<dyn Fn() -> Instant + Send + Sync>;

/// What a model says of its card.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CardFacts {
    /// The card as NVML names it; empty where it cannot be read.
    pub uuid: String,
    /// The card memory a load is booked with.
    pub need_bytes: u64,
}

/// How a model that is loaded on demand is loaded and given back.
#[derive(Clone)]
pub struct OnDemand {
    /// The card it is loaded on.
    pub card: Arc<dyn Card>,
    /// Why it will never load, where that is known before the first try.
    pub fault: Option<String>,
    /// The card memory one load takes.
    pub need_bytes: u64,
    /// How long it stays loaded with no job; `None` for ever.
    pub idle_unload: Option<Duration>,
    /// The clock of the idle time and of the silence of a booking caller.
    pub clock: Clock,
}

/// Why a load did not give a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadError {
    /// The card has no room for it now: asked again by the next job.
    Memory(String),
    /// It will not load without an operator: the reason.
    Broken(String),
}

/// Whether the card has room for a load of `need` bytes.
pub(crate) fn room(card: &dyn Card, need: u64) -> Result<(), String> {
    let free = card.free_bytes()?;
    if free >= need.saturating_add(KEEP_FREE_BYTES) {
        Ok(())
    } else {
        Err(format!(
            "the card has {} MiB free, and a load of {} MiB must leave {} MiB",
            free >> 20,
            need >> 20,
            KEEP_FREE_BYTES >> 20
        ))
    }
}

/// What the model thread does next, apart from running a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Step {
    Load,
    Unload,
    /// The waiting jobs get no model: the booking caller has no room for it.
    Refuse,
}

/// What has been asked of the model's place on the card, and when it was last used.
pub(crate) struct Residency {
    clock: Clock,
    idle_unload: Option<Duration>,
    asked: bool,
    refused: bool,
    leased: Option<Instant>,
    used: Instant,
    unloads: Vec<oneshot::Sender<bool>>,
}

impl Residency {
    pub(crate) fn new(clock: Clock, idle_unload: Option<Duration>) -> Self {
        let used = clock();
        Self {
            clock,
            idle_unload,
            asked: false,
            refused: false,
            leased: None,
            used,
            unloads: Vec::new(),
        }
    }

    /// The step of a model that is `loaded` or not, while a job is `waiting` or none.
    pub(crate) fn next(&mut self, loaded: bool, waiting: bool) -> Decision<Step> {
        let now = (self.clock)();
        if loaded {
            if waiting {
                return Decision::Run;
            }
            if !self.unloads.is_empty() {
                return Decision::Act(Step::Unload);
            }
            let Some(after) = self.idle_unload else {
                return Decision::Wait(None);
            };
            return match after.checked_sub(now.saturating_duration_since(self.used)) {
                Some(left) if !left.is_zero() => Decision::Wait(Some(left)),
                _ => Decision::Act(Step::Unload),
            };
        }
        if !self.unloads.is_empty() {
            return Decision::Act(Step::Unload);
        }
        // a refusal is of the jobs that waited for it, not of the next one
        self.refused &= waiting;
        if self.refused {
            return Decision::Act(Step::Refuse);
        }
        if self.asked {
            return Decision::Act(Step::Load);
        }
        if !waiting {
            return Decision::Wait(None);
        }
        let silent = self.leased.map(|at| now.saturating_duration_since(at));
        match silent.and_then(|silent| LEASE_SILENCE.checked_sub(silent)) {
            Some(left) if !left.is_zero() => Decision::Wait(Some(left)),
            _ => Decision::Act(Step::Load),
        }
    }

    /// A booking caller asked for the state.
    pub(crate) fn leased(&mut self) {
        self.leased = Some((self.clock)());
    }

    /// The booking caller has no room for the load.
    pub(crate) fn refuse(&mut self) {
        self.refused = true;
    }

    /// A load was asked for.
    pub(crate) fn ask(&mut self) {
        self.asked = true;
    }

    /// What was asked about a load has been answered, one way or the other.
    pub(crate) fn settle(&mut self) {
        self.asked = false;
        self.refused = false;
    }

    /// The model was loaded or ran a job: its idle time starts again.
    pub(crate) fn used(&mut self) {
        self.used = (self.clock)();
    }

    /// Somebody waits for the model to be given back.
    pub(crate) fn unload_wanted(&mut self, reply: oneshot::Sender<bool>) {
        self.unloads.push(reply);
    }

    /// Answer everybody who waits for the model to be given back.
    pub(crate) fn answer_unloads(&mut self, unloaded: bool) {
        for reply in self.unloads.drain(..) {
            // a caller that has left needs no answer
            let _ = reply.send(unloaded);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    /// A clock that moves when the test says so.
    fn held() -> (Clock, Arc<Mutex<Duration>>) {
        let start = Instant::now();
        let passed = Arc::new(Mutex::new(Duration::ZERO));
        let read = Arc::clone(&passed);
        let clock: Clock = Arc::new(move || start + *read.lock().unwrap());
        (clock, passed)
    }

    fn pass(clock: &Mutex<Duration>, seconds: u64) {
        *clock.lock().unwrap() += Duration::from_secs(seconds);
    }

    fn wait(seconds: u64) -> Decision<Step> {
        Decision::Wait(Some(Duration::from_secs(seconds)))
    }

    #[test]
    fn a_loaded_model_is_given_back_after_its_idle_time_and_not_before() {
        let (clock, passed) = held();
        let mut residency = Residency::new(clock, Some(Duration::from_secs(300)));
        assert_eq!(residency.next(true, false), wait(300));
        pass(&passed, 299);
        assert_eq!(residency.next(true, false), wait(1));
        pass(&passed, 1);
        assert_eq!(residency.next(true, false), Decision::Act(Step::Unload));
        // never with a job waiting, however long it was idle
        assert_eq!(residency.next(true, true), Decision::Run);
        // and a job starts the time again
        residency.used();
        assert_eq!(residency.next(true, false), wait(300));
    }

    #[test]
    fn a_model_with_no_idle_time_stays() {
        let (clock, passed) = held();
        let mut residency = Residency::new(clock, None);
        pass(&passed, 1_000_000);
        assert_eq!(residency.next(true, false), Decision::Wait(None));
    }

    #[test]
    fn a_waiting_job_loads_the_model_where_nobody_books_the_card() {
        let (clock, _) = held();
        let mut residency = Residency::new(clock, None);
        assert_eq!(residency.next(false, false), Decision::Wait(None));
        assert_eq!(residency.next(false, true), Decision::Act(Step::Load));
    }

    #[test]
    fn a_booking_caller_is_waited_for_until_it_has_been_silent_for_ten_seconds() {
        let (clock, passed) = held();
        let mut residency = Residency::new(clock, None);
        residency.leased();
        assert_eq!(residency.next(false, true), wait(10));
        pass(&passed, 9);
        assert_eq!(residency.next(false, true), wait(1));
        pass(&passed, 1);
        assert_eq!(residency.next(false, true), Decision::Act(Step::Load));
        residency.leased();
        assert_eq!(residency.next(false, true), wait(10));
        residency.ask();
        assert_eq!(residency.next(false, true), Decision::Act(Step::Load));
        // asked for with no job: the booking caller decided
        assert_eq!(residency.next(false, false), Decision::Act(Step::Load));
        residency.settle();
        assert_eq!(residency.next(false, false), Decision::Wait(None));
    }

    #[test]
    fn a_refusal_is_of_the_jobs_that_wait_and_not_of_the_next() {
        let (clock, _) = held();
        let mut residency = Residency::new(clock, None);
        residency.leased();
        residency.refuse();
        assert_eq!(residency.next(false, true), Decision::Act(Step::Refuse));
        // the jobs left before the refusal was acted on
        assert_eq!(residency.next(false, false), Decision::Wait(None));
        assert_eq!(residency.next(false, true), wait(10));
    }

    struct Free(Result<u64, String>);

    impl Card for Free {
        fn free_bytes(&self) -> Result<u64, String> {
            self.0.clone()
        }
    }

    #[test]
    fn a_load_must_leave_a_gibibyte_of_the_card_free() {
        let need = 3096 << 20;
        assert_eq!(room(&Free(Ok(need + KEEP_FREE_BYTES)), need), Ok(()));
        let short = room(&Free(Ok(need + KEEP_FREE_BYTES - 1)), need).unwrap_err();
        assert!(short.contains("MiB free"), "{short}");
        assert_eq!(
            room(&Free(Err("NVML: gone".into())), need).unwrap_err(),
            "NVML: gone"
        );
    }
}
