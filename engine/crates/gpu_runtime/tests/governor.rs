//! The VRAM governor on a fake card: leases against a budget that NVML can shrink.

#![expect(
    clippy::unwrap_used,
    reason = "helper functions outside #[test] fns: a failed setup must fail the test"
)]

use std::sync::Arc;

use gpu_runtime::fake::{FakeMemoryProbe, FakeProbe, ModelEvent, RecordingEvents};
use gpu_runtime::{
    EvictingGovernor, ExternalLease, GpuError, LeaseKind, MemoryProbe, ModelId, VramBudget,
    VramError,
};

const MIB: u64 = 1 << 20;

fn governor(budget: u64, headroom: u64, reserved: u64, free: u64) -> EvictingGovernor {
    EvictingGovernor::new(
        VramBudget {
            budget_bytes: budget,
            headroom_bytes: headroom,
            reserved_external_bytes: reserved,
        },
        Arc::new(FakeProbe::new(free, budget)),
    )
    .unwrap()
}

#[test]
fn a_lease_beyond_the_budget_is_refused_with_the_arithmetic() {
    let gov = governor(100 * MIB, 10 * MIB, 0, 100 * MIB);
    let model = ModelId::new("det");
    let held = gov.lease_weights(&model, 60 * MIB).unwrap();
    let Err(VramError::OverBudget {
        requested,
        leased,
        usable,
        kind,
        ..
    }) = gov.lease_workspace(&model, 40 * MIB)
    else {
        panic!("a lease over the budget must be refused");
    };
    assert_eq!(
        (requested, leased, usable, kind),
        (40 * MIB, 60 * MIB, 90 * MIB, LeaseKind::Workspace)
    );
    // The refusal says how much: the message carries all three figures.
    let text = gov
        .lease_workspace(&model, 40 * MIB)
        .unwrap_err()
        .to_string();
    assert!(text.contains(&(40 * MIB).to_string()) && text.contains(&(90 * MIB).to_string()));
    drop(held);
    assert!(
        gov.lease_workspace(&model, 40 * MIB).is_ok(),
        "a dropped lease frees its bytes"
    );
}

#[test]
fn the_device_is_asked_even_when_the_books_say_yes() {
    let gov = governor(100 * MIB, 0, 0, 10 * MIB);
    let err = gov.lease_weights(&ModelId::new("m"), 20 * MIB).unwrap_err();
    assert!(matches!(err, VramError::DeviceFull { free, .. } if free == 10 * MIB));
}

#[test]
fn memory_no_lease_names_past_the_headroom_refuses_a_lease_the_budget_admits() {
    // RR12: the books said 1.6 GB was left, but the CUDA context, the library pools and the execution
    // contexts no lease named held more than the headroom, and the driver refused the load.
    // Here a 100 MiB card holds 70 MiB nobody leased; the headroom is 10 MiB.
    let gov = governor(100 * MIB, 10 * MIB, 0, 30 * MIB);
    let model = ModelId::new("pe_crop_encoder");
    let err = gov.lease_weights(&model, 25 * MIB).unwrap_err();
    assert!(
        matches!(
            err,
            VramError::DeviceFull { requested, free, pending: 0, keep_free, unfilled: 0, .. }
                if (requested, free, keep_free) == (25 * MIB, 30 * MIB, 10 * MIB)
        ),
        "{err}"
    );
    assert!(err.to_string().contains("must stay free"), "{err}");
    assert!(
        gov.lease_weights(&model, 20 * MIB).is_ok(),
        "what leaves the headroom free is granted"
    );
}

#[test]
fn a_loads_workspace_counts_against_the_device_until_the_load_settles() {
    let probe = Arc::new(FakeProbe::new(100 * MIB, 200 * MIB));
    let gov = EvictingGovernor::new(
        VramBudget {
            budget_bytes: 200 * MIB,
            headroom_bytes: 0,
            reserved_external_bytes: 0,
        },
        probe.clone(),
    )
    .unwrap();
    let model = ModelId::new("pe_crop_encoder");
    // the arena is leased before it is allocated: the device still reports 100 MiB free
    let arena = gov.lease_workspace(&model, 60 * MIB).unwrap();
    let err = gov.lease_weights(&model, 50 * MIB).unwrap_err();
    assert!(
        matches!(err, VramError::DeviceFull { pending, .. } if pending == 60 * MIB),
        "{err}"
    );
    let weights = gov.lease_weights(&model, 40 * MIB).unwrap();
    // weights are allocated as they are leased, the arena when the session opens; the load ends
    probe.set_free(0);
    gov.settle(&model);
    drop((arena, weights));
    probe.set_free(100 * MIB);
    assert!(
        gov.lease_weights(&ModelId::new("next"), 100 * MIB).is_ok(),
        "nothing is pending once the leases are gone"
    );
}

#[test]
fn allocated_weights_and_settled_workspaces_are_not_counted_twice() {
    let probe = Arc::new(FakeProbe::new(100 * MIB, 100 * MIB));
    let gov = EvictingGovernor::new(
        VramBudget {
            budget_bytes: 100 * MIB,
            headroom_bytes: 0,
            reserved_external_bytes: 0,
        },
        probe.clone(),
    )
    .unwrap();
    let (a, b) = (ModelId::new("a"), ModelId::new("b"));
    let _w = gov.lease_weights(&a, 30 * MIB).unwrap();
    probe.set_free(70 * MIB);
    let _s = gov.lease_workspace(&a, 30 * MIB).unwrap();
    probe.set_free(40 * MIB);
    // another model's load does not settle this one
    gov.settle(&b);
    assert!(
        gov.lease_weights(&b, 40 * MIB).is_err(),
        "a's arena is still pending"
    );
    gov.settle(&a);
    assert!(
        gov.lease_weights(&b, 40 * MIB).is_ok(),
        "only the device's own figure counts"
    );
}

#[test]
fn nvml_shrinks_the_budget_by_what_others_hold_beyond_the_reservation() {
    let gov = governor(100 * MIB, 0, 20 * MIB, 100 * MIB);
    assert_eq!(gov.effective_budget(), 80 * MIB);
    // Another process holds 50 MiB, 30 MiB more than was declared.
    gov.observe_external(50 * MIB);
    assert_eq!(gov.effective_budget(), 50 * MIB);
    let model = ModelId::new("m");
    assert!(gov.lease_weights(&model, 60 * MIB).is_err());
    let lease = gov.lease_weights(&model, 50 * MIB).unwrap();
    assert_eq!(gov.available_bytes(), 0);
    // It leaves: the budget comes back, the lease stays.
    gov.observe_external(0);
    assert_eq!(gov.effective_budget(), 80 * MIB);
    assert_eq!(gov.available_bytes(), 30 * MIB);
    drop(lease);
}

#[test]
fn a_reservation_not_exceeded_costs_nothing_twice() {
    let gov = governor(100 * MIB, 0, 20 * MIB, 100 * MIB);
    gov.observe_external(20 * MIB);
    assert_eq!(
        gov.effective_budget(),
        80 * MIB,
        "the reservation is deducted once"
    );
}

#[test]
fn deductions_larger_than_the_budget_refuse_to_build() {
    let result = EvictingGovernor::new(
        VramBudget {
            budget_bytes: 10,
            headroom_bytes: 8,
            reserved_external_bytes: 8,
        },
        Arc::new(FakeProbe::new(10, 10)),
    );
    assert!(matches!(
        result,
        Err(VramError::BudgetTooSmall {
            budget: 10,
            deducted: 16
        })
    ));
}

#[test]
fn the_snapshot_separates_weights_workspaces_and_what_nobody_leased() {
    let gov = governor(100 * MIB, 0, 0, 70 * MIB);
    let a = ModelId::new("a");
    let _w = gov.lease_weights(&a, 10 * MIB).unwrap();
    let _s = gov.lease_workspace(&a, 5 * MIB).unwrap();
    let snap = gov.snapshot();
    assert_eq!(
        (
            snap.leased_weights_bytes,
            snap.leased_workspace_bytes,
            snap.leased_bytes()
        ),
        (10 * MIB, 5 * MIB, 15 * MIB)
    );
    assert_eq!(snap.leases.len(), 2);
    // The device is 30 MiB used, 15 MiB of it leased: 15 MiB is somebody else's.
    assert_eq!(snap.held_by_others_bytes(), Some(15 * MIB));
}

#[test]
fn an_external_allocator_over_its_declaration_shrinks_the_cap_and_is_counted() {
    let events = Arc::new(RecordingEvents::default());
    let gov = governor(100 * MIB, 0, 0, 100 * MIB).with_events(events.clone());
    let owner = ModelId::new("nvjpeg");
    let probe = Arc::new(FakeMemoryProbe::new(10 * MIB));
    let lease = gov
        .register_external(&owner, 10 * MIB, probe.clone())
        .unwrap();
    assert_eq!(lease.declared_bytes(), 10 * MIB);
    assert_eq!(gov.available_bytes(), 90 * MIB);
    // Within 10 percent: nothing.
    probe.set(11 * MIB);
    assert_eq!(lease.check(8).unwrap(), None);
    // Beyond it: counted, and the owner's cap goes below the batch that caused it.
    probe.set(12 * MIB);
    let overrun = lease.check(8).unwrap().unwrap();
    assert_eq!(
        (overrun.measured, overrun.declared, overrun.class_cap),
        (12 * MIB, 10 * MIB, 4)
    );
    assert_eq!(gov.class_cap(&owner).get(), 4);
    assert_eq!(
        events.events(),
        vec![ModelEvent::Overrun("nvjpeg".to_owned())]
    );
}

/// A ledger over a card of `total` with `headroom`, whose free memory the test sets.
fn ledger(total: u64, headroom: u64) -> (EvictingGovernor, Arc<FakeProbe>) {
    let probe = Arc::new(FakeProbe::new(total, total));
    let budget = VramBudget {
        budget_bytes: total,
        headroom_bytes: headroom,
        reserved_external_bytes: 0,
    };
    (EvictingGovernor::new(budget, probe.clone()).unwrap(), probe)
}

/// The frame pool of `declared` bytes, leased with the card all free, holding `filled` of them.
fn pool(
    gov: &EvictingGovernor,
    declared: u64,
    filled: u64,
) -> (ExternalLease, Arc<FakeMemoryProbe>) {
    let held = Arc::new(FakeMemoryProbe::new(filled));
    let lease = gov
        .register_external(&ModelId::new("frame_pool"), declared, held.clone())
        .unwrap();
    (lease, held)
}

fn sam3() -> ModelId {
    ModelId::new("segmenter")
}

#[test]
fn what_the_pool_has_not_filled_stays_free_of_every_later_lease() {
    // Measured on a card shared with other programs: 6000 MiB were left to the engine, the pool of
    // 4096 MiB held 32 MiB, and 3096 MiB were lent to SAM 3. The pool then filled: out of memory.
    let (gov, card) = ledger(12288 * MIB, 1024 * MIB);
    let (_lease, _held) = pool(&gov, 4096 * MIB, 32 * MIB);
    card.set_free((6000 - 32) * MIB);
    let err = gov.lease_workspace(&sam3(), 3096 * MIB).unwrap_err();
    assert!(
        matches!(
            err,
            VramError::DeviceFull { keep_free, unfilled, .. }
                if (keep_free, unfilled) == (4064 * MIB, 4064 * MIB)
        ),
        "{err}"
    );
    assert!(err.to_string().contains("must stay free"), "{err}");
    assert_eq!(gov.leased_to(&sam3()), 0);
}

#[test]
fn a_pool_does_not_keep_room_free_for_itself() {
    let (gov, _card) = ledger(100 * MIB, 0);
    let (lease, _held) = pool(&gov, 60 * MIB, 0);
    assert_eq!(lease.declared_bytes(), 60 * MIB);
}

#[test]
fn a_filled_pool_leaves_the_card_to_what_fits_beside_the_headroom() {
    let (gov, card) = ledger(12288 * MIB, 1024 * MIB);
    let (_lease, held) = pool(&gov, 4096 * MIB, 32 * MIB);
    card.set_free((3096 + 1024) * MIB);
    assert!(gov.lease_workspace(&sam3(), 3096 * MIB).is_err());
    held.set(4096 * MIB);
    assert!(gov.lease_workspace(&sam3(), 3096 * MIB).is_ok());
}

#[test]
fn an_unfilled_part_under_the_headroom_changes_nothing() {
    let (gov, card) = ledger(12288 * MIB, 1024 * MIB);
    let (_lease, _held) = pool(&gov, 727 * MIB, 0);
    card.set_free(2024 * MIB - 1);
    let err = gov.lease_weights(&sam3(), 1000 * MIB).unwrap_err();
    assert!(
        matches!(
            err,
            VramError::DeviceFull { keep_free, unfilled, .. }
                if (keep_free, unfilled) == (1024 * MIB, 727 * MIB)
        ),
        "{err}"
    );
    card.set_free(2024 * MIB);
    assert!(gov.lease_weights(&sam3(), 1000 * MIB).is_ok());
}

#[test]
fn a_dropped_external_lease_keeps_nothing_free() {
    let (gov, card) = ledger(12288 * MIB, 1024 * MIB);
    let (lease, _held) = pool(&gov, 4096 * MIB, 0);
    card.set_free(2024 * MIB);
    assert!(gov.lease_weights(&sam3(), 1000 * MIB).is_err());
    drop(lease);
    assert!(gov.lease_weights(&sam3(), 1000 * MIB).is_ok());
}

struct Unreadable;

impl MemoryProbe for Unreadable {
    fn bytes(&self) -> Result<u64, GpuError> {
        Err(GpuError::Driver {
            call: "cuMemPoolGetAttribute",
            message: "no answer".to_owned(),
        })
    }
}

#[test]
fn an_allocator_that_cannot_be_read_is_taken_as_unfilled() {
    let (gov, card) = ledger(12288 * MIB, 1024 * MIB);
    let _lease = gov
        .register_external(
            &ModelId::new("frame_pool"),
            4096 * MIB,
            Arc::new(Unreadable),
        )
        .unwrap();
    card.set_free(5096 * MIB - 1);
    let err = gov.lease_weights(&sam3(), 1000 * MIB).unwrap_err();
    assert!(
        matches!(err, VramError::DeviceFull { unfilled, .. } if unfilled == 4096 * MIB),
        "{err}"
    );
}

/// One state of an engine that has a 12 GB card for itself, in MiB.
#[derive(Debug, Clone, Copy)]
struct Alone {
    pool: u64,
    filled: u64,
    /// Card memory no lease names, at most the headroom.
    unnamed: u64,
    models: u64,
    pending: u64,
}

const TOTAL_12GB: u64 = 12288;
const HEADROOM: u64 = 1024;

/// What the ledger answers for `request` MiB in `state`, and what the budget and the headroom
/// alone would answer.
fn answers(state: Alone, request: u64) -> (bool, bool, bool) {
    let (gov, card) = ledger(TOTAL_12GB * MIB, HEADROOM * MIB);
    let (_pool, _held) = pool(&gov, state.pool * MIB, state.filled * MIB);
    let _models = gov
        .lease_weights(&ModelId::new("models"), state.models * MIB)
        .unwrap();
    let _loading = gov
        .lease_workspace(&ModelId::new("loading"), state.pending * MIB)
        .unwrap();
    let free = TOTAL_12GB - state.unnamed - state.filled - state.models;
    card.set_free(free * MIB);
    let budget = state.pool + state.models + state.pending + request <= TOTAL_12GB - HEADROOM;
    let headroom = request + state.pending + HEADROOM <= free;
    let granted = gov.lease_weights(&sam3(), request * MIB).is_ok();
    (granted, budget, headroom)
}

#[test]
fn on_a_card_of_its_own_the_unfilled_part_refuses_nothing() {
    let mut states = Vec::new();
    for pool in [64, 727, 1024, 1536, 4096, 8192] {
        for filled in [0, 32, pool / 2, pool] {
            for unnamed in [0, 350, HEADROOM] {
                for (models, pending) in [(0, 0), (6168, 0), (468, 1014), (0, 2000)] {
                    states.push(Alone {
                        pool,
                        filled,
                        unnamed,
                        models,
                        pending,
                    });
                }
            }
        }
    }
    let mut compared = 0;
    for state in states {
        let taken = state.pool + state.models + state.pending + HEADROOM;
        // the leases of the state itself must fit
        let Some(left) = TOTAL_12GB.checked_sub(taken) else {
            continue;
        };
        for request in [1, left / 2, left.saturating_sub(1), left, left + 1, 3096] {
            let (granted, budget, headroom) = answers(state, request);
            assert_eq!(
                granted,
                budget && headroom,
                "{state:?}, {request} MiB asked"
            );
            if state.pool - state.filled >= HEADROOM {
                assert_eq!(granted, budget, "{state:?}, {request} MiB asked");
            }
            compared += 1;
        }
    }
    assert!(compared > 500, "{compared} figures compared");
}
