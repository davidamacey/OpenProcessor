//! The VRAM governor on a fake card: leases against a budget that NVML can shrink.

#![expect(
    clippy::unwrap_used,
    reason = "helper functions outside #[test] fns: a failed setup must fail the test"
)]

use std::sync::Arc;

use gpu_runtime::fake::{FakeMemoryProbe, FakeProbe, ModelEvent, RecordingEvents};
use gpu_runtime::{EvictingGovernor, LeaseKind, ModelId, VramBudget, VramError};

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
            VramError::DeviceFull { requested, free, pending: 0, headroom, .. }
                if (requested, free, headroom) == (25 * MIB, 30 * MIB, 10 * MIB)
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
