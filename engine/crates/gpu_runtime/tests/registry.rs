//! The registry on a fake card: refused loads, the out-of-memory rule, shared tensors across two
//! models, drained unloads and graceful shutdown.

#![expect(
    clippy::unwrap_used,
    reason = "helper functions outside #[test] fns: a failed setup must fail the test"
)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use gpu_runtime::fake::FakeDevice;
use gpu_runtime::{
    EvictingGovernor, JobError, Lease, LoadContext, LoadError, ModelBuilder, ModelHandle, ModelId,
    RegistryError, Sha256Digest, SubmitError, Unload, VramError, WeightError,
};
use gpu_sched::ResidencyState;

#[expect(dead_code, reason = "each test binary uses part of the fixtures")]
mod common;
use common::{
    Behaviour, MIB, Stack, TestBuilder, TestJob, batcher, hold, job, recv, stack, submission,
    tensor, write_file,
};

fn builder(
    s: &Stack,
    dir: &std::path::Path,
    file: &str,
    tensors: &[(String, Vec<u8>)],
) -> (TestBuilder, Arc<Behaviour>) {
    let _ = s;
    let (path, manifest) = write_file(dir, file, tensors);
    let behaviour = Behaviour::new();
    (
        TestBuilder {
            path,
            manifest,
            behaviour: Arc::clone(&behaviour),
        },
        behaviour,
    )
}

fn id(name: &str) -> ModelId {
    ModelId::new(name)
}

fn submit_all(
    s: &Stack,
    model: &ModelId,
    values: &[u32],
) -> Vec<std::sync::mpsc::Receiver<Result<u32, JobError>>> {
    let handle = s.registry.acquire::<TestJob, u32>(model).unwrap();
    let rxs = values
        .iter()
        .map(|&v| {
            let (j, rx) = job(v);
            handle.submit(submission(j)).unwrap();
            rx
        })
        .collect();
    drop(handle);
    rxs
}

/// Keeps the model's runner inside one call until the returned sender releases it, so what the
/// test sends meanwhile waits in its queue, as it does while the card works. The held call is not
/// among `behaviour.batches`.
fn keep_busy(handle: &ModelHandle<TestJob, u32>, behaviour: &Behaviour) -> Sender<()> {
    let (held, entered, release) = hold();
    *behaviour.hold.lock().unwrap() = Some(held);
    let (ahead, _reply) = job(0);
    handle.submit(submission(ahead)).unwrap();
    entered.recv_timeout(Duration::from_secs(5)).unwrap();
    release
}

#[test]
fn a_loaded_model_answers_and_warms_up_once_per_batch_size() {
    let s = stack(MIB);
    let dir = tempfile::tempdir().unwrap();
    let (b, behaviour) = builder(&s, dir.path(), "m.safetensors", &[tensor("w", 100, 1)]);
    s.registry.load(&id("m"), b, batcher(8, &[4])).unwrap();
    assert_eq!(s.registry.state(&id("m")), Some(ResidencyState::Ready));
    assert_eq!(
        *behaviour.warmups.lock().unwrap(),
        vec![4, 8],
        "one warm-up per preferred size and the maximum"
    );
    let rxs = submit_all(&s, &id("m"), &[1, 2, 3]);
    let got: Vec<u32> = rxs.iter().map(|r| recv(r).unwrap()).collect();
    assert_eq!(got, vec![2, 4, 6]);
}

#[test]
fn a_load_beyond_the_budget_is_refused_with_a_reason_and_leaves_nothing_behind() {
    let s = stack(10_000);
    let dir = tempfile::tempdir().unwrap();
    let (b, _) = builder(&s, dir.path(), "big.safetensors", &[tensor("w", 12_000, 1)]);
    // 12000 bytes of weights on a 10000-byte card.
    let err = s.registry.load(&id("big"), b, batcher(8, &[])).unwrap_err();
    let RegistryError::Load { source, .. } = &err else {
        panic!("expected a refused load, got {err}");
    };
    let LoadError::Weights(WeightError::Vram { source, .. }) = &**source else {
        panic!("expected a refused weights lease, got {err}");
    };
    assert!(
        matches!(
            source,
            VramError::OverBudget {
                requested: 12_000,
                leased: 0,
                usable: 10_000,
                ..
            }
        ),
        "{source}"
    );
    assert_eq!(
        s.registry.state(&id("big")),
        Some(ResidencyState::Absent),
        "as it was"
    );
    assert_eq!(s.gov.snapshot().leased_bytes(), 0);
    assert_eq!(s.dev.live_bytes(), 0);
    assert!(
        matches!(
            s.registry.acquire::<TestJob, u32>(&id("big")),
            Err(RegistryError::State { .. })
        ),
        "a call on a model that did not load fails closed"
    );
}

#[test]
fn a_hash_mismatch_refuses_the_load_naming_both_hashes() {
    let s = stack(MIB);
    let dir = tempfile::tempdir().unwrap();
    let (mut b, _) = builder(&s, dir.path(), "m.safetensors", &[tensor("w", 100, 1)]);
    let wrong = Sha256Digest::of(b"not the file");
    let actual = b.manifest[0].1;
    b.manifest[0].1 = wrong;
    let err = s.registry.load(&id("m"), b, batcher(4, &[])).unwrap_err();
    let text = err.to_string();
    assert!(
        text.contains(&wrong.to_string()) && text.contains(&actual.to_string()),
        "{text}"
    );
    assert_eq!(s.registry.state(&id("m")), Some(ResidencyState::Absent));
}

#[test]
fn a_load_that_fails_can_be_retried() {
    let s = stack(MIB);
    let dir = tempfile::tempdir().unwrap();
    let (mut b, _) = builder(&s, dir.path(), "m.safetensors", &[tensor("w", 100, 1)]);
    let right = b.manifest[0].1;
    b.manifest[0].1 = Sha256Digest::of(b"x");
    let (path, manifest) = (b.path.clone(), b.manifest.clone());
    assert!(s.registry.load(&id("m"), b, batcher(4, &[])).is_err());
    let good = TestBuilder {
        path,
        manifest: vec![("w".to_owned(), right)],
        behaviour: Behaviour::new(),
    };
    s.registry.load(&id("m"), good, batcher(4, &[])).unwrap();
    assert_eq!(s.registry.state(&id("m")), Some(ResidencyState::Ready));
    let _ = manifest;
}

#[test]
fn two_models_share_one_copy_of_a_tensor_and_the_last_unload_frees_it() {
    let s = stack(MIB);
    let dir = tempfile::tempdir().unwrap();
    let shared = tensor("backbone", 1000, 9);
    let (a, _) = builder(
        &s,
        dir.path(),
        "a.safetensors",
        &[shared.clone(), tensor("head_a", 50, 1)],
    );
    let (b, _) = builder(
        &s,
        dir.path(),
        "b.safetensors",
        &[shared, tensor("head_b", 70, 2)],
    );
    s.registry.load(&id("a"), a, batcher(2, &[])).unwrap();
    s.registry.load(&id("b"), b, batcher(2, &[])).unwrap();
    assert_eq!(
        s.gov.snapshot().leased_weights_bytes,
        1000 + 50 + 70,
        "the backbone is leased once"
    );
    s.registry.unload(&id("a"), Duration::from_secs(1)).unwrap();
    assert_eq!(
        s.gov.snapshot().leased_weights_bytes,
        1000 + 70,
        "b still holds the backbone"
    );
    s.registry.unload(&id("b"), Duration::from_secs(1)).unwrap();
    assert_eq!(s.gov.snapshot().leased_weights_bytes, 0);
    assert_eq!(s.store.resident_tensors(), 0);
    assert_eq!(s.registry.state(&id("a")), Some(ResidencyState::Unloaded));
}

#[test]
fn an_unload_drains_the_calls_in_flight_and_refuses_new_ones() {
    let s = stack(MIB);
    let dir = tempfile::tempdir().unwrap();
    let (b, _) = builder(&s, dir.path(), "m.safetensors", &[tensor("w", 100, 1)]);
    s.registry.load(&id("m"), b, batcher(4, &[])).unwrap();
    let held = s.registry.acquire::<TestJob, u32>(&id("m")).unwrap();
    let (j, rx) = job(21);
    held.submit(submission(j)).unwrap();

    s.registry
        .begin_unload(&id("m"), Duration::from_secs(30))
        .unwrap();
    assert_eq!(s.registry.state(&id("m")), Some(ResidencyState::Draining));
    assert!(
        matches!(
            s.registry.acquire::<TestJob, u32>(&id("m")),
            Err(RegistryError::State { .. })
        ),
        "a draining model takes no new call"
    );
    assert_eq!(
        s.registry.complete_unload(&id("m")).unwrap(),
        Unload::Waiting { leases: 1 }
    );
    assert_eq!(recv(&rx).unwrap(), 42, "the call in flight still finishes");
    drop(held);
    assert_eq!(s.registry.complete_unload(&id("m")).unwrap(), Unload::Done);
    assert_eq!(s.registry.state(&id("m")), Some(ResidencyState::Unloaded));
    assert_eq!(s.gov.snapshot().leased_weights_bytes, 0);
}

#[test]
fn a_drain_that_outlasts_its_grace_is_given_up_and_the_model_serves_again() {
    let s = stack(MIB);
    let dir = tempfile::tempdir().unwrap();
    let (b, _) = builder(&s, dir.path(), "m.safetensors", &[tensor("w", 100, 1)]);
    s.registry.load(&id("m"), b, batcher(4, &[])).unwrap();
    let held = s.registry.acquire::<TestJob, u32>(&id("m")).unwrap();
    s.registry
        .begin_unload(&id("m"), Duration::from_millis(1))
        .unwrap();
    std::thread::sleep(Duration::from_millis(10));
    assert!(matches!(
        s.registry.complete_unload(&id("m")),
        Err(RegistryError::StillLeased { leases: 1, .. })
    ));
    assert_eq!(
        s.registry.state(&id("m")),
        Some(ResidencyState::Ready),
        "never forced, and not left half unloaded"
    );
    assert_eq!(s.gov.snapshot().leased_weights_bytes, 100);
    // it takes calls again, and the next unload drains it
    let again = s.registry.acquire::<TestJob, u32>(&id("m")).unwrap();
    drop((held, again));
    s.registry
        .begin_unload(&id("m"), Duration::from_secs(30))
        .unwrap();
    assert_eq!(s.registry.complete_unload(&id("m")).unwrap(), Unload::Done);
}

/// A second caller of an unload that was given up, or that never began, must not tear down a model
/// that is serving.
#[test]
fn completing_an_unload_of_a_model_that_is_not_draining_is_refused_and_leaves_it_serving() {
    let s = stack(MIB);
    let dir = tempfile::tempdir().unwrap();
    let (b, _) = builder(&s, dir.path(), "m.safetensors", &[tensor("w", 100, 1)]);
    s.registry.load(&id("m"), b, batcher(4, &[])).unwrap();
    assert!(matches!(
        s.registry.complete_unload(&id("m")),
        Err(RegistryError::State { .. })
    ));
    assert_eq!(s.registry.state(&id("m")), Some(ResidencyState::Ready));
    drop(s.registry.acquire::<TestJob, u32>(&id("m")).unwrap());
}

#[test]
fn a_model_loads_again_after_an_unload() {
    let s = stack(MIB);
    let dir = tempfile::tempdir().unwrap();
    let (b, _) = builder(&s, dir.path(), "m.safetensors", &[tensor("w", 100, 1)]);
    s.registry.load(&id("m"), b, batcher(4, &[])).unwrap();
    s.registry.unload(&id("m"), Duration::from_secs(1)).unwrap();
    let (b2, _) = builder(&s, dir.path(), "m2.safetensors", &[tensor("w", 100, 1)]);
    s.registry.load(&id("m"), b2, batcher(4, &[])).unwrap();
    let rx = submit_all(&s, &id("m"), &[5]);
    assert_eq!(recv(&rx[0]).unwrap(), 10);
    assert!(
        matches!(
            s.registry.load(
                &id("m"),
                builder(&s, dir.path(), "m3.safetensors", &[tensor("w", 1, 1)]).0,
                batcher(4, &[])
            ),
            Err(RegistryError::State { .. })
        ),
        "a ready model is not loaded twice"
    );
}

/// Stands for a load that makes memory no lease names (TensorRT's execution contexts and the CUDA
/// graphs captured from them): the card's free memory falls by the weights and by `unnamed` more.
struct Unnamed {
    inner: TestBuilder,
    probe: Arc<gpu_runtime::fake::FakeProbe>,
    free_after: u64,
}

impl ModelBuilder<FakeDevice> for Unnamed {
    type Model = common::TestModel;

    fn build(&self, ctx: &LoadContext<'_, FakeDevice>) -> Result<Self::Model, LoadError> {
        let model = self.inner.build(ctx)?;
        self.probe.set_free(self.free_after);
        Ok(model)
    }
}

#[test]
fn what_a_load_holds_beyond_its_leases_is_measured_onto_the_ledger_until_it_unloads() {
    let s = stack(100 * MIB);
    let dir = tempfile::tempdir().unwrap();
    let (inner, _) = builder(&s, dir.path(), "m.safetensors", &[tensor("w", 1000, 1)]);
    let unnamed = 10 * MIB;
    let b = Unnamed {
        inner,
        probe: Arc::clone(&s.probe),
        free_after: 100 * MIB - 1000 - unnamed,
    };
    s.registry.load(&id("m"), b, batcher(4, &[])).unwrap();
    assert_eq!(
        s.gov.leased_to(&id("m")),
        1000 + unnamed,
        "the weights' lease and the memory the load made beside it"
    );
    // a later load is admitted against the card as it really is
    let refused = s
        .gov
        .lease_weights(&id("next"), 100 * MIB - 1000 - unnamed + 1);
    assert!(
        matches!(refused, Err(VramError::OverBudget { .. })),
        "{refused:?}"
    );
    s.registry.unload(&id("m"), Duration::from_secs(1)).unwrap();
    assert_eq!(s.gov.leased_to(&id("m")), 0, "the unload hands it all back");
}

/// [`Unnamed`], while another process's memory, booked during the load, takes the card's too.
struct BesideAnother {
    inner: Unnamed,
    gov: Arc<EvictingGovernor>,
    held: Arc<Mutex<Option<Lease>>>,
}

impl ModelBuilder<FakeDevice> for BesideAnother {
    type Model = common::TestModel;

    fn build(&self, ctx: &LoadContext<'_, FakeDevice>) -> Result<Self::Model, LoadError> {
        let lease = self.gov.lease_workspace(&id("other"), 20 * MIB)?;
        *self.held.lock().unwrap() = Some(lease);
        self.inner.build(ctx)
    }
}

#[test]
fn memory_another_process_takes_during_a_load_is_booked_once() {
    let s = stack(100 * MIB);
    s.gov.count_beside(&id("other"));
    let dir = tempfile::tempdir().unwrap();
    let (inner, _) = builder(&s, dir.path(), "m.safetensors", &[tensor("w", 1000, 1)]);
    let unnamed = 10 * MIB;
    let held = Arc::new(Mutex::new(None));
    let b = BesideAnother {
        inner: Unnamed {
            inner,
            probe: Arc::clone(&s.probe),
            free_after: 100 * MIB - 1000 - unnamed - 20 * MIB,
        },
        gov: Arc::clone(&s.gov),
        held: Arc::clone(&held),
    };
    s.registry.load(&id("m"), b, batcher(4, &[])).unwrap();
    assert_eq!(s.gov.leased_to(&id("m")), 1000 + unnamed);
    assert_eq!(s.gov.leased_to(&id("other")), 20 * MIB);
}

#[test]
fn a_call_with_the_wrong_types_or_for_an_unknown_model_is_refused() {
    let s = stack(MIB);
    let dir = tempfile::tempdir().unwrap();
    let (b, _) = builder(&s, dir.path(), "m.safetensors", &[tensor("w", 100, 1)]);
    s.registry.load(&id("m"), b, batcher(4, &[])).unwrap();
    assert!(matches!(
        s.registry.acquire::<TestJob, u32>(&id("nope")),
        Err(RegistryError::Unknown(_))
    ));
    assert!(matches!(
        s.registry.acquire::<TestJob, String>(&id("m")),
        Err(RegistryError::WrongTypes(_))
    ));
}

#[test]
fn a_batch_that_runs_out_of_memory_shrinks_the_cap_once_and_is_retried_in_pieces() {
    let s = stack(MIB);
    let dir = tempfile::tempdir().unwrap();
    let (b, behaviour) = builder(&s, dir.path(), "m.safetensors", &[tensor("w", 100, 1)]);
    behaviour.oom_above.store(4, Ordering::SeqCst);
    s.registry.load(&id("m"), b, batcher(8, &[8])).unwrap();
    behaviour.batches.lock().unwrap().clear();
    let handle = s.registry.acquire::<TestJob, u32>(&id("m")).unwrap();
    // all eight are queued before the runner looks, so they are one batch
    let release = keep_busy(&handle, &behaviour);
    let rxs: Vec<_> = (1..=8)
        .map(|v| {
            let (j, rx) = job(v);
            handle.submit(submission(j)).unwrap();
            rx
        })
        .collect();
    release.send(()).unwrap();
    let got: Vec<_> = rxs.iter().map(|r| recv(r).unwrap()).collect();
    assert_eq!(
        got,
        (1..=8).map(|v| v * 2).collect::<Vec<_>>(),
        "every job answered after the retry"
    );
    assert_eq!(s.gov.class_cap(&id("m")).get(), 4, "the cap halved once");
    // One batch of 8 that ran out of memory, then two pieces of 4.
    assert_eq!(*behaviour.batches.lock().unwrap(), vec![8, 4, 4]);
    drop(handle);
}

#[test]
fn a_unit_that_runs_out_of_memory_twice_fails_only_its_own_jobs() {
    let s = stack(MIB);
    let dir = tempfile::tempdir().unwrap();
    let (b, behaviour) = builder(&s, dir.path(), "m.safetensors", &[tensor("w", 100, 1)]);
    s.registry.load(&id("m"), b, batcher(4, &[])).unwrap();
    behaviour.always_oom.store(true, Ordering::SeqCst);
    let rxs = submit_all(&s, &id("m"), &[1, 2]);
    for rx in &rxs {
        assert_eq!(recv(rx), Err(JobError::OutOfMemory));
    }
    // The model and its runner are fine: the next unit runs once the card has room again.
    behaviour.always_oom.store(false, Ordering::SeqCst);
    let rx = submit_all(&s, &id("m"), &[7]);
    assert_eq!(recv(&rx[0]).unwrap(), 14);
    assert!(s.gov.class_cap(&id("m")).get() >= 1);
}

#[test]
fn a_model_that_panics_fails_its_unit_and_the_runner_goes_on() {
    let s = stack(MIB);
    let dir = tempfile::tempdir().unwrap();
    let (b, behaviour) = builder(&s, dir.path(), "m.safetensors", &[tensor("w", 100, 1)]);
    behaviour.panic_value.store(13, Ordering::SeqCst);
    s.registry.load(&id("m"), b, batcher(4, &[])).unwrap();
    let bad = submit_all(&s, &id("m"), &[13]);
    assert_eq!(recv(&bad[0]), Err(JobError::Panicked));
    let good = submit_all(&s, &id("m"), &[4]);
    assert_eq!(recv(&good[0]).unwrap(), 8);
}

#[test]
fn a_full_queue_hands_the_job_back_with_a_retry_hint() {
    let s = stack(MIB);
    let dir = tempfile::tempdir().unwrap();
    let (b, behaviour) = builder(&s, dir.path(), "m.safetensors", &[tensor("w", 100, 1)]);
    let mut cfg = batcher(4, &[]);
    cfg.max_queue_size = 1;
    s.registry.load(&id("m"), b, cfg).unwrap();
    let handle = s.registry.acquire::<TestJob, u32>(&id("m")).unwrap();
    let release = keep_busy(&handle, &behaviour);
    let (first, _rx1) = job(1);
    handle.submit(submission(first)).unwrap();
    let (second, _rx2) = job(2);
    let Err(SubmitError::Busy(busy)) = handle.submit(submission(second)) else {
        panic!("the second job must be refused");
    };
    assert_eq!(busy.item.value, 2);
    assert!(busy.retry_after > Duration::ZERO);
    // Cancelling the queued one frees the room.
    assert_eq!(handle.cancel_where(|j| j.value == 1).len(), 1);
    let (third, _rx3) = job(3);
    assert!(handle.submit(submission(third)).is_ok());
    release.send(()).unwrap();
}

#[test]
fn a_job_whose_deadline_passes_while_queued_is_answered_expired() {
    let s = stack(MIB);
    let dir = tempfile::tempdir().unwrap();
    let (b, behaviour) = builder(&s, dir.path(), "m.safetensors", &[tensor("w", 100, 1)]);
    s.registry.load(&id("m"), b, batcher(4, &[])).unwrap();
    behaviour.batches.lock().unwrap().clear();
    let handle = s.registry.acquire::<TestJob, u32>(&id("m")).unwrap();
    let release = keep_busy(&handle, &behaviour);
    let (j, rx) = job(1);
    let mut sub = submission(j);
    // passed by the time the runner looks at the queue, which it does after the held call
    sub.deadline = Some(std::time::Instant::now());
    handle.submit(sub).unwrap();
    release.send(()).unwrap();
    assert_eq!(recv(&rx), Err(JobError::Expired));
    assert!(
        behaviour.batches.lock().unwrap().is_empty(),
        "never dispatched"
    );
}

#[test]
fn after_a_shrink_later_batches_are_cut_to_the_cap_before_they_run() {
    let s = stack(MIB);
    let dir = tempfile::tempdir().unwrap();
    let (b, behaviour) = builder(&s, dir.path(), "m.safetensors", &[tensor("w", 100, 1)]);
    s.registry.load(&id("m"), b, batcher(8, &[8])).unwrap();
    let _ = s.gov.class_cap(&id("m")).shrink_below(8);
    behaviour.batches.lock().unwrap().clear();
    let handle = s.registry.acquire::<TestJob, u32>(&id("m")).unwrap();
    // all eight are queued before the runner looks, so they are one batch for the cap to cut
    let release = keep_busy(&handle, &behaviour);
    let rxs = submit_all(&s, &id("m"), &[1, 2, 3, 4, 5, 6, 7, 8]);
    release.send(()).unwrap();
    for rx in &rxs {
        recv(rx).unwrap();
    }
    assert_eq!(
        *behaviour.batches.lock().unwrap(),
        vec![4, 4],
        "no attempt at 8 that is known not to fit"
    );
}

#[test]
fn the_status_of_a_model_names_its_state_its_calls_and_why_a_load_failed() {
    let s = stack(10_000);
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(s.registry.status(&id("m")), None, "never seen");

    let (big, _) = builder(&s, dir.path(), "big.safetensors", &[tensor("w", 12_000, 1)]);
    s.registry.load(&id("m"), big, batcher(8, &[])).unwrap_err();
    let failed = s.registry.status(&id("m")).unwrap();
    assert_eq!(failed.state, ResidencyState::Absent);
    assert!(
        failed
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("12000")),
        "the reason carries the budget arithmetic: {failed:?}"
    );

    let (small, _) = builder(&s, dir.path(), "small.safetensors", &[tensor("w", 100, 1)]);
    s.registry.load(&id("m"), small, batcher(4, &[])).unwrap();
    let held = s.registry.acquire::<TestJob, u32>(&id("m")).unwrap();
    assert_eq!(
        s.registry.status(&id("m")).unwrap(),
        gpu_runtime::ModelStatus {
            state: ResidencyState::Ready,
            reason: None,
            leases: 1
        },
        "a load that succeeds clears the reason"
    );
    drop(held);
    s.registry.unload(&id("m"), Duration::from_secs(1)).unwrap();
    assert_eq!(
        s.registry.status(&id("m")).unwrap().state,
        ResidencyState::Unloaded
    );
    let all = s.registry.statuses();
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].0, id("m"));
}

/// A builder that counts how many builds are inside `build` at once.
struct Counting {
    inner: TestBuilder,
    inside: Arc<AtomicUsize>,
    most: Arc<AtomicUsize>,
}

impl ModelBuilder<FakeDevice> for Counting {
    type Model = <TestBuilder as ModelBuilder<FakeDevice>>::Model;

    fn build(&self, ctx: &LoadContext<'_, FakeDevice>) -> Result<Self::Model, LoadError> {
        let now = self.inside.fetch_add(1, Ordering::SeqCst) + 1;
        self.most.fetch_max(now, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(150));
        let built = self.inner.build(ctx);
        self.inside.fetch_sub(1, Ordering::SeqCst);
        built
    }
}

#[test]
fn two_models_loaded_at_once_are_built_one_after_the_other() {
    // Gate 2 (9 Dec 2026): four models loaded at once through the engine's gRPC front ended the process
    // with a segmentation fault, and two overlapping loads failed with CUDA stream-capture errors:
    // a build captures CUDA graphs and loads kernels, which other threads of the process must not do
    // meanwhile.
    let s = stack(MIB);
    let dir = tempfile::tempdir().unwrap();
    let (inside, most) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let loads: Vec<_> = ["a", "b", "c"]
        .into_iter()
        .map(|name| {
            let (inner, _) = builder(
                &s,
                dir.path(),
                &format!("{name}.safetensors"),
                &[tensor(name, 100, 1)],
            );
            let builder = Counting {
                inner,
                inside: Arc::clone(&inside),
                most: Arc::clone(&most),
            };
            let registry = s.registry.clone();
            std::thread::spawn(move || registry.load(&id(name), builder, batcher(4, &[])))
        })
        .collect();
    for load in loads {
        load.join().unwrap().unwrap();
    }
    assert_eq!(most.load(Ordering::SeqCst), 1, "no two builds overlapped");
}
