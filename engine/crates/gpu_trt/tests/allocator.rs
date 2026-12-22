//! The weights allocator TensorRT gets (plan 09 section 3.3, "Weights"): a governor lease per
//! allocation, released with it; a refused lease fails the deserialization, or the context that
//! asked for it, as `LoadError::Vram`.

mod common;

use common::{MIB, Mode, PLAN, fake, runtime};
use gpu_runtime::{LeaseKind, LoadError};
use gpu_trt::fake::{FakeEvent, FakePlan, FakeTrt};
use gpu_trt::{AllocError, Context, Engine, MAX_ALIGNMENT, TrtError};

#[test]
fn each_weight_allocation_is_a_lease_released_with_the_engine() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Aligned);
    let (rt, governor) = runtime(&fake, &memory, 64 * MIB);
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    let snapshot = governor.snapshot();
    assert_eq!(snapshot.leased_weights_bytes, 5 * MIB);
    assert_eq!(snapshot.leases.len(), 2);
    assert!(
        snapshot
            .leases
            .iter()
            .all(|l| l.kind == LeaseKind::Weights && l.model.as_str() == "detector")
    );
    assert_eq!(rt.allocator().live_bytes(), 5 * MIB);
    assert_eq!(rt.allocator().live_allocations(), 2);
    assert_eq!(memory.live_bytes(), 5 * MIB);
    drop(engine);
    assert_eq!(governor.snapshot().leased_bytes(), 0);
    assert_eq!(memory.live_bytes(), 0);
}

#[test]
fn a_refused_lease_fails_deserialization_as_the_governors_vram_error() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Aligned);
    // Room for the first weight block (4 MiB) but not the second.
    let (rt, governor) = runtime(&fake, &memory, 4 * MIB + MIB / 2);
    let err = Engine::deserialize(&rt, PLAN).unwrap_err();
    assert!(
        matches!(
            err,
            TrtError::Allocation {
                call: "deserializeCudaEngine",
                source: AllocError::Vram(_)
            }
        ),
        "{err:?}"
    );
    let text = err.to_string();
    assert!(
        text.contains("detector") && text.contains("bytes requested"),
        "{text}"
    );
    assert!(matches!(LoadError::from(err), LoadError::Vram(_)));
    // What was granted before the refusal is given back.
    assert_eq!(governor.snapshot().leased_bytes(), 0);
    assert_eq!(memory.live_bytes(), 0);
}

#[test]
fn a_contexts_persistent_memory_is_a_lease_released_with_the_context() {
    let fake = fake();
    fake.context_memory(2048);
    let memory = common::Memory::new(Mode::Aligned);
    let (rt, governor) = runtime(&fake, &memory, 64 * MIB);
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    let context = Context::new_user_managed(&engine).unwrap();
    assert_eq!(governor.snapshot().leased_weights_bytes, 5 * MIB + 2048);
    drop(context);
    assert_eq!(governor.snapshot().leased_weights_bytes, 5 * MIB);
}

#[test]
fn a_refused_context_allocation_is_the_governors_vram_error_not_a_call_error() {
    let fake = fake();
    fake.context_memory(2048);
    let memory = common::Memory::new(Mode::Aligned);
    // Room for the engine's 5 MiB of weights and not for a context's persistent memory.
    let (rt, governor) = runtime(&fake, &memory, 5 * MIB);
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    let err = Context::new_user_managed(&engine).unwrap_err();
    assert!(
        matches!(
            err,
            TrtError::Allocation {
                call: "createExecutionContext(kUSER_MANAGED)",
                source: AllocError::Vram(_)
            }
        ),
        "{err:?}"
    );
    assert!(matches!(LoadError::from(err), LoadError::Vram(_)));
    // The refused context leased nothing.
    assert_eq!(governor.snapshot().leased_bytes(), 5 * MIB);
    drop(engine);
    assert_eq!(governor.snapshot().leased_bytes(), 0);
    assert!(
        !fake
            .events()
            .iter()
            .any(|e| matches!(e, FakeEvent::Violation(_)))
    );
}

#[test]
fn a_full_device_fails_deserialization_and_returns_the_lease() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Full);
    let (rt, governor) = runtime(&fake, &memory, 64 * MIB);
    let err = Engine::deserialize(&rt, PLAN).unwrap_err();
    assert!(
        matches!(
            err,
            TrtError::Allocation {
                source: AllocError::Device { .. },
                ..
            }
        ),
        "{err:?}"
    );
    assert!(matches!(LoadError::from(err), LoadError::Failed(_)));
    assert_eq!(governor.snapshot().leased_bytes(), 0);
}

/// A fake whose plan's weights ask for `alignment`.
fn fake_aligned(alignment: u64) -> FakeTrt {
    let fake = FakeTrt::new();
    fake.add_plan(
        PLAN,
        FakePlan {
            weight_alignment: alignment,
            ..common::detector_plan()
        },
    );
    fake
}

fn no_violations(fake: &FakeTrt) {
    let events = fake.events();
    assert!(
        !events.iter().any(|e| matches!(e, FakeEvent::Violation(_))),
        "{events:?}"
    );
}

#[test]
fn a_block_that_misses_the_alignment_is_taken_again_padded() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Misaligned);
    let (rt, governor) = runtime(&fake, &memory, 64 * MIB);
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    no_violations(&fake);
    // Each block is padded by the alignment less one byte, and the lease covers the padding.
    assert_eq!(governor.snapshot().leased_weights_bytes, 5 * MIB + 2 * 255);
    drop(engine);
    no_violations(&fake);
    assert_eq!(governor.snapshot().leased_bytes(), 0);
    assert_eq!(memory.live_bytes(), 0);
}

/// TensorRT 11.5.0.63 asked 512 bytes for the weights of `tests/fixtures/tiny.onnx`'s engine on an
/// RTX 3080 Ti, beyond the 256 the header's comment implies.
#[test]
fn tensorrts_512_byte_alignment_is_served() {
    let fake = fake_aligned(512);
    let memory = common::Memory::new(Mode::Aligned);
    let (rt, governor) = runtime(&fake, &memory, 64 * MIB);
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    no_violations(&fake);
    assert!(governor.snapshot().leased_weights_bytes >= 5 * MIB);
    drop(engine);
    assert_eq!(governor.snapshot().leased_bytes(), 0);
}

#[test]
fn an_alignment_not_a_power_of_two_or_beyond_the_maximum_is_refused() {
    for alignment in [3, 768, 2 * MAX_ALIGNMENT] {
        let fake = fake_aligned(alignment);
        let memory = common::Memory::new(Mode::Aligned);
        let (rt, governor) = runtime(&fake, &memory, 64 * MIB);
        let err = Engine::deserialize(&rt, PLAN).unwrap_err();
        assert!(
            matches!(
                err,
                TrtError::Allocation {
                    source: AllocError::Alignment { alignment: a },
                    ..
                } if a == alignment
            ),
            "{alignment}: {err:?}"
        );
        assert_eq!(governor.snapshot().leased_bytes(), 0);
    }
}

#[test]
fn a_failed_load_leaves_the_runtime_usable() {
    let fake = fake();
    let memory = common::Memory::new(Mode::Full);
    let (rt, governor) = runtime(&fake, &memory, 64 * MIB);
    assert!(Engine::deserialize(&rt, PLAN).is_err());
    memory.set_mode(Mode::Aligned);
    let engine = Engine::deserialize(&rt, PLAN).unwrap();
    assert_eq!(governor.snapshot().leased_weights_bytes, 5 * MIB);
    drop(engine);
}
