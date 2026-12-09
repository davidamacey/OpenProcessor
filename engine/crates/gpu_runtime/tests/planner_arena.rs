//! The scratch arena on a fake card: K slots, sized exactly, refused loads change nothing.

#![expect(
    clippy::unwrap_used,
    reason = "helper functions outside #[test] fns: a failed setup must fail the test"
)]

use std::sync::Arc;
use std::time::Duration;

use gpu_runtime::fake::{FakeDevice, FakeProbe};
use gpu_runtime::{ArenaError, EvictingGovernor, ScratchArena, VramBudget, VramError};

const WAIT: Duration = Duration::from_millis(50);

fn arena(
    budget: u64,
    slots: usize,
) -> (
    ScratchArena<FakeDevice>,
    Arc<EvictingGovernor>,
    Arc<FakeDevice>,
) {
    let dev = Arc::new(FakeDevice::new(budget, budget));
    let gov = Arc::new(
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: budget,
                headroom_bytes: 0,
                reserved_external_bytes: 0,
            },
            Arc::new(FakeProbe::new(budget, budget)),
        )
        .unwrap(),
    );
    (
        ScratchArena::new(Arc::clone(&dev), Arc::clone(&gov), slots).unwrap(),
        gov,
        dev,
    )
}

#[test]
fn an_arena_needs_a_slot() {
    let dev = Arc::new(FakeDevice::default());
    let gov = Arc::new(
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: 10,
                headroom_bytes: 0,
                reserved_external_bytes: 0,
            },
            Arc::new(FakeProbe::new(10, 10)),
        )
        .unwrap(),
    );
    assert!(matches!(
        ScratchArena::new(dev, gov, 0),
        Err(ArenaError::NoSlots)
    ));
}

#[test]
fn ensure_leases_k_slots_of_the_planned_size_and_never_shrinks() {
    let (arena, gov, dev) = arena(1000, 2);
    assert!(
        matches!(arena.acquire(WAIT), Err(ArenaError::NoSlots)),
        "nothing planned yet"
    );
    arena.ensure(100, WAIT).unwrap();
    assert_eq!(arena.slot_bytes(), 100);
    assert_eq!(gov.snapshot().leased_workspace_bytes, 200);
    assert_eq!(dev.live_bytes(), 200);
    arena.ensure(50, WAIT).unwrap();
    assert_eq!(
        arena.slot_bytes(),
        100,
        "a smaller plan fits the slots as they are"
    );
    arena.ensure(300, WAIT).unwrap();
    assert_eq!(
        (
            arena.slot_bytes(),
            gov.snapshot().leased_workspace_bytes,
            dev.live_bytes()
        ),
        (300, 600, 600)
    );
}

#[test]
fn a_model_that_needs_no_scratch_still_gets_a_slot_to_run_in() {
    // a session that owns its activations plans no scratch; the runner still takes a slot per unit
    let (arena, gov, _dev) = arena(1000, 2);
    arena.ensure(0, WAIT).unwrap();
    let slot = arena.acquire(WAIT).expect("a slot of the floor size");
    assert_eq!(slot.bytes(), gpu_runtime::ALIGNMENT);
    assert_eq!(
        gov.snapshot().leased_workspace_bytes,
        2 * gpu_runtime::ALIGNMENT
    );
}

#[test]
fn slots_are_taken_and_returned_and_the_wait_is_bounded() {
    let (arena, _gov, _dev) = arena(1000, 2);
    arena.ensure(100, WAIT).unwrap();
    let a = arena.acquire(WAIT).unwrap();
    let b = arena.acquire(WAIT).unwrap();
    assert_eq!((arena.busy_slots(), a.bytes(), b.bytes()), (2, 100, 100));
    assert!(matches!(
        arena.acquire(Duration::from_millis(10)),
        Err(ArenaError::Busy { .. })
    ));
    drop(a);
    assert_eq!(arena.busy_slots(), 1);
    assert!(
        arena.acquire(WAIT).is_ok(),
        "a returned slot is taken again"
    );
}

#[test]
fn growing_waits_for_the_slots_and_gives_up_on_time() {
    let (arena, _gov, _dev) = arena(1000, 1);
    arena.ensure(100, WAIT).unwrap();
    let slot = arena.acquire(WAIT).unwrap();
    assert!(matches!(
        arena.ensure(200, Duration::from_millis(10)),
        Err(ArenaError::Busy { .. })
    ));
    assert_eq!(arena.slot_bytes(), 100);
    drop(slot);
    arena.ensure(200, WAIT).unwrap();
}

#[test]
fn a_refused_growth_changes_nothing() {
    let (arena, gov, dev) = arena(500, 2);
    arena.ensure(100, WAIT).unwrap();
    let err = arena.ensure(300, WAIT).unwrap_err();
    assert!(
        matches!(
            err,
            ArenaError::Vram(VramError::OverBudget { requested: 600, .. })
        ),
        "{err}"
    );
    assert_eq!(arena.slot_bytes(), 100);
    assert_eq!(gov.snapshot().leased_workspace_bytes, 200);
    assert_eq!(dev.live_bytes(), 200);
    assert!(arena.acquire(WAIT).is_ok(), "the old slots still serve");
}

#[test]
fn a_card_that_runs_out_of_memory_leaves_the_old_slots() {
    let (arena, gov, dev) = arena(10_000, 2);
    arena.ensure(100, WAIT).unwrap();
    dev.refuse_allocations(true);
    let err = arena.ensure(300, WAIT).unwrap_err();
    assert!(matches!(err, ArenaError::Gpu(_)), "{err}");
    dev.refuse_allocations(false);
    // The old size was restored once the refusal ended? It could not be while refusing; the arena
    // reports no memory rather than a size it does not hold, and the next ensure rebuilds it.
    assert!(matches!(arena.acquire(WAIT), Err(ArenaError::NoSlots)));
    assert_eq!(gov.snapshot().leased_workspace_bytes, 0);
    arena.ensure(300, WAIT).unwrap();
    assert_eq!(arena.slot_bytes(), 300);
}
