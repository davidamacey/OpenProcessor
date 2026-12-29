//! The card memory of a model that another process holds (plan 39 section D3): SAM 3 in the segmenter,
//! booked on the engine's one ledger under the name [`SEGMENTER`].
//!
//! The segmenter's `State` is the truth about the model; the lease here is what the ledger counts for it,
//! once in every state:
//!
//! | The segmenter's model | The lease |
//! |---|---|
//! | asked to load, or loading | promised: later leases leave these bytes free on the card |
//! | loaded, asked for or not | settled: the card's free memory shows the bytes, and the books keep them |
//! | idle, failed, or unheard for [`SILENCE`] | given back |
//!
//! A model on another card than the engine's is not booked: the segmenter's own guard decides there.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use gpu_runtime::{EvictingGovernor, Lease, ModelId};
use op_segment_proto::v1::Residency;
use op_vision_proto::reason::Reason;
use op_vision_server::refusal::Refusal;

use crate::repository::GiveBack;

/// The segmenter's name on the ledger.
pub const SEGMENTER: &str = "segmenter";
/// A segmenter that has not answered for this long holds nothing on the books.
pub const SILENCE: Duration = Duration::from_secs(10);
/// The retry hint of a load the ledger has no room for.
const ROOM_RETRY: Duration = Duration::from_secs(30);

/// Why a call that needs the segmenter's model has none: the card has no room for it.
#[must_use]
pub fn no_room() -> Refusal {
    Refusal::new(Reason::MemoryBudget).retry_after(ROOM_RETRY)
}

/// What holds card memory beside the engine: it books that memory on the ledger it is handed, and gives
/// it back when a load of the engine's own has no room.
pub trait SideCar: GiveBack {
    /// Books on `lease` from now on. Called once, before the engine loads its first model.
    fn book(&self, lease: SideCarLease);
}

/// Taken before the state is asked, and said with the answer: an answer to a question that is older than
/// the last `Load` or `Unload` says what was, not what is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mark(u64);

/// What the segmenter said of itself.
#[derive(Debug, Clone, Copy)]
pub struct SideCarState<'a> {
    /// Where its model is.
    pub residency: Residency,
    /// The card it loads on, as NVML names it; empty where it cannot read it.
    pub gpu_uuid: &'a str,
    /// The card memory one load is booked with.
    pub need_bytes: u64,
    /// [`SideCarLease::mark`] as it was before the question was sent.
    pub asked: Mark,
}

#[derive(Debug, Default)]
struct Books {
    lease: Option<Lease>,
    /// The `Load`s that are on their way: while there is one, "idle" may be older than it.
    loads: u32,
    /// The `Load`s and `Unload`s that have been answered.
    answered: u64,
    heard: Option<Instant>,
    /// Whether the segmenter last said the engine's own card.
    ours: bool,
    /// The bytes of one load, while the model was last said to be idle on this card.
    idle_need: Option<u64>,
}

/// The lease of the segmenter's model. No method waits for the segmenter.
#[derive(Debug)]
pub struct SideCarLease {
    governor: Arc<EvictingGovernor>,
    model: ModelId,
    card_uuid: String,
    books: Mutex<Books>,
}

impl SideCarLease {
    /// The books of the segmenter on `governor`, the ledger of the card `card_uuid`.
    #[must_use]
    pub fn new(governor: Arc<EvictingGovernor>, card_uuid: String) -> Self {
        let model = ModelId::new(SEGMENTER);
        // another process allocates it, also while a model of the engine's own loads
        governor.count_beside(&model);
        Self {
            governor,
            model,
            card_uuid,
            books: Mutex::default(),
        }
    }

    fn books(&self) -> MutexGuard<'_, Books> {
        // every write is of one field, so a poisoned lock is still whole
        self.books.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// To be taken before the state is asked ([`SideCarState::asked`]).
    #[must_use]
    pub fn mark(&self) -> Mark {
        Mark(self.books().answered)
    }

    /// Books what `state`, heard at `now`, says the model holds or no longer holds.
    pub fn on_state(&self, state: &SideCarState<'_>, now: Instant) {
        let mut books = self.books();
        books.heard = Some(now);
        books.ours =
            !self.card_uuid.is_empty() && state.gpu_uuid.eq_ignore_ascii_case(&self.card_uuid);
        if !books.ours {
            books.idle_need = None;
            books.lease = None;
            return;
        }
        if state.asked != Mark(books.answered) {
            return;
        }
        books.idle_need = (state.residency == Residency::Idle).then_some(state.need_bytes);
        let bytes = state.need_bytes;
        match state.residency {
            // not asked for by this engine: it loads by its own guard, whatever the ledger says
            Residency::Loading => {
                if books.lease.is_none() {
                    let promised = self.governor.lease_workspace(&self.model, bytes);
                    books.lease =
                        Some(promised.unwrap_or_else(|_| self.governor.adopt(&self.model, bytes)));
                }
            }
            Residency::Ready => {
                if books.lease.is_none() {
                    books.lease = Some(self.governor.adopt(&self.model, bytes));
                }
                self.governor.settle(&self.model);
            }
            Residency::Idle | Residency::Failed => {
                if books.loads == 0 {
                    books.lease = None;
                }
            }
            Residency::Unspecified => {}
        }
    }

    /// A question of the state had no answer by `now`. After [`SILENCE`] the lease is given back.
    pub fn unanswered(&self, now: Instant) {
        let mut books = self.books();
        let silent = books
            .heard
            .is_some_and(|heard| now.saturating_duration_since(heard) >= SILENCE);
        if silent {
            books.idle_need = None;
            books.lease = None;
        }
    }

    /// Whether the segmenter last said that it loads on the engine's card.
    #[must_use]
    pub fn is_ours(&self) -> bool {
        self.books().ours
    }

    /// The bytes to ask for before a load: `None` unless the model was last said to be idle on this card.
    #[must_use]
    pub fn load_needed(&self) -> Option<u64> {
        self.books().idle_need
    }

    /// Books one load of `bytes`, once however many ask. Every `Ok` is followed by one `Load` and then
    /// [`SideCarLease::load_answered`].
    ///
    /// # Errors
    ///
    /// The ledger has no room: nothing is booked, and no `Load` is to be sent.
    pub fn ask(&self, bytes: u64) -> Result<(), Refusal> {
        let mut books = self.books();
        if books.lease.is_none() {
            let lease = self.governor.lease_workspace(&self.model, bytes);
            books.lease = Some(lease.map_err(|why| {
                tracing::info!("no room on the card for the segmenter: {why}");
                no_room()
            })?);
        }
        books.loads = books.loads.saturating_add(1);
        Ok(())
    }

    /// A `Load` was answered, or failed: the next state says what became of it.
    pub fn load_answered(&self) {
        let mut books = self.books();
        books.loads = books.loads.saturating_sub(1);
        books.answered = books.answered.wrapping_add(1);
    }

    /// The segmenter answered that its model holds no memory of the card.
    pub fn given_back(&self) {
        let mut books = self.books();
        books.answered = books.answered.wrapping_add(1);
        books.idle_need = None;
        books.lease = None;
    }
}

#[cfg(test)]
mod tests {
    use gpu_frame::ByteCount;
    use gpu_runtime::fake::{FakeMemoryProbe, FakeProbe};
    use gpu_runtime::{VramBudget, VramError};

    use super::*;
    use crate::models::ledger::{FramePool, PoolHeld, lease_frame_pool};

    const MIB: u64 = 1 << 20;
    const CARD: u64 = 100 * MIB;
    const NEED: u64 = 40 * MIB;
    const UUID: &str = "GPU-11111111-2222-3333-4444-555555555555";

    struct Rig {
        lease: SideCarLease,
        governor: Arc<EvictingGovernor>,
        card: Arc<FakeProbe>,
        start: Instant,
    }

    fn rig() -> Rig {
        let card = Arc::new(FakeProbe::new(CARD, CARD));
        let budget = VramBudget {
            budget_bytes: CARD,
            headroom_bytes: 0,
            reserved_external_bytes: 0,
        };
        let governor = Arc::new(EvictingGovernor::new(budget, card.clone()).expect("a budget"));
        Rig {
            lease: SideCarLease::new(Arc::clone(&governor), UUID.to_owned()),
            governor,
            card,
            start: Instant::now(),
        }
    }

    impl Rig {
        fn held(&self) -> u64 {
            self.governor.leased_to(&ModelId::new(SEGMENTER))
        }

        fn says(&self, residency: Residency) {
            self.says_since(residency, self.lease.mark());
        }

        fn says_since(&self, residency: Residency, asked: Mark) {
            let state = SideCarState {
                residency,
                gpu_uuid: UUID,
                need_bytes: NEED,
                asked,
            };
            self.lease.on_state(&state, self.start);
        }

        /// Whether a model of the engine's own of `bytes` would be granted now.
        fn room_for(&self, bytes: u64) -> Result<(), VramError> {
            self.governor
                .lease_weights(&ModelId::new("own"), bytes)
                .map(drop)
        }

        fn granted(&self) {
            self.lease.ask(NEED).expect("room");
        }
    }

    #[test]
    fn a_pool_leased_and_not_filled_refuses_a_load_that_free_memory_would_take() {
        let rig = rig();
        let pool = FakeMemoryProbe::new(0);
        let _pool: FramePool =
            lease_frame_pool(&rig.governor, 70 * MIB, Arc::new(pool)).expect("fits");
        // the card shows all of itself free: nothing of the pool is filled
        let refused = rig.lease.ask(NEED).expect_err("promised to the pool");
        assert_eq!(refused.reason(), Reason::MemoryBudget);
        assert_eq!(refused.item(), no_room().item());
        assert_eq!(rig.held(), 0);
    }

    #[test]
    fn sam3_is_not_lent_the_room_of_a_pool_that_has_not_filled_it_yet() {
        // the measured case: a card shared with other programs leaves the engine 6000 MiB, and the
        // pool of 4096 MiB holds 32 MiB. The budget of the whole card sees none of the others.
        let card = Arc::new(FakeProbe::new(12288 * MIB, 12288 * MIB));
        let budget = VramBudget {
            budget_bytes: 12288 * MIB,
            headroom_bytes: 1024 * MIB,
            reserved_external_bytes: 0,
        };
        let governor = Arc::new(EvictingGovernor::new(budget, card.clone()).expect("a budget"));
        let held = Arc::new(PoolHeld::default());
        let _pool: FramePool = lease_frame_pool(&governor, 4096 * MIB, held.clone()).expect("fits");
        card.set_free(5968 * MIB);
        let lanes = Arc::new(ByteCount::default());
        held.attach(|| Ok(32 * MIB), lanes);
        let lease = SideCarLease::new(Arc::clone(&governor), UUID.to_owned());
        let refused = lease.ask(3096 * MIB).expect_err("the pool's room");
        assert_eq!(refused.reason(), Reason::MemoryBudget);
        assert_eq!(governor.leased_to(&ModelId::new(SEGMENTER)), 0);
    }

    #[test]
    fn the_models_bytes_are_counted_once_while_asked_loading_ready_and_given_back() {
        let rig = rig();
        rig.says(Residency::Idle);
        assert_eq!(rig.lease.load_needed(), Some(NEED));
        rig.granted();
        // a second caller books nothing more
        rig.granted();
        assert_eq!(rig.held(), NEED);
        // promised: the card still shows them free, and a load of the engine's own leaves them
        assert!(rig.room_for(CARD - NEED + 1).is_err());
        assert!(rig.room_for(CARD - NEED).is_ok());
        rig.lease.load_answered();
        rig.lease.load_answered();
        rig.says(Residency::Loading);
        assert_eq!(rig.held(), NEED);
        // loaded: the card shows them taken now, and the books must not take them a second time
        rig.card.set_free(CARD - NEED);
        rig.says(Residency::Ready);
        assert_eq!(rig.held(), NEED);
        assert_eq!(rig.lease.load_needed(), None);
        rig.room_for(CARD - NEED).expect("counted once");
        rig.says(Residency::Idle);
        assert_eq!(rig.held(), 0);
    }

    #[test]
    fn a_model_found_loaded_or_loading_is_booked_without_having_been_asked_for() {
        for residency in [Residency::Ready, Residency::Loading] {
            let rig = rig();
            rig.says(residency);
            assert_eq!(rig.held(), NEED, "{residency:?}");
        }
    }

    #[test]
    fn a_model_that_loads_by_itself_is_booked_though_the_ledger_has_no_room() {
        let rig = rig();
        let _own = rig
            .governor
            .lease_weights(&ModelId::new("own"), 80 * MIB)
            .expect("fits");
        rig.says(Residency::Loading);
        assert_eq!(rig.held(), NEED);
    }

    #[test]
    fn idle_does_not_give_back_what_a_load_on_its_way_holds() {
        let rig = rig();
        let before = rig.lease.mark();
        rig.granted();
        rig.says(Residency::Idle);
        assert_eq!(rig.held(), NEED, "the load is not answered yet");
        rig.lease.load_answered();
        // asked before the answer: it may be older than the load
        rig.says_since(Residency::Idle, before);
        assert_eq!(rig.held(), NEED);
        // asked after it: the segmenter's own guard sent the model back
        rig.says(Residency::Idle);
        assert_eq!(rig.held(), 0);
    }

    #[test]
    fn an_old_ready_does_not_book_again_what_was_given_back() {
        let rig = rig();
        rig.says(Residency::Ready);
        let before = rig.lease.mark();
        rig.lease.given_back();
        rig.says_since(Residency::Ready, before);
        assert_eq!(rig.held(), 0);
    }

    #[test]
    fn a_silent_segmenter_gives_the_lease_back_after_ten_seconds_and_not_before() {
        let rig = rig();
        rig.says(Residency::Ready);
        rig.lease.unanswered(rig.start + Duration::from_secs(9));
        assert_eq!(rig.held(), NEED);
        rig.lease.unanswered(rig.start + SILENCE);
        assert_eq!(rig.held(), 0);
    }

    #[test]
    fn a_model_on_another_card_or_on_one_not_named_is_not_booked() {
        for uuid in ["GPU-99999999-2222-3333-4444-555555555555", ""] {
            let rig = rig();
            let state = SideCarState {
                residency: Residency::Ready,
                gpu_uuid: uuid,
                need_bytes: NEED,
                asked: rig.lease.mark(),
            };
            rig.lease.on_state(&state, rig.start);
            assert_eq!(rig.held(), 0, "{uuid:?}");
            assert!(!rig.lease.is_ours());
            assert_eq!(rig.lease.load_needed(), None);
        }
        // nor where the engine does not know its own card
        let rig = rig();
        let unnamed = SideCarLease::new(Arc::clone(&rig.governor), String::new());
        let state = SideCarState {
            residency: Residency::Ready,
            gpu_uuid: "",
            need_bytes: NEED,
            asked: unnamed.mark(),
        };
        unnamed.on_state(&state, rig.start);
        assert_eq!(rig.held(), 0);
    }
}
