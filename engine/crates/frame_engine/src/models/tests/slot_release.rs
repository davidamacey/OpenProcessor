//! A model call's input slot goes back to the arena only once the card is done with it, however the
//! call ended: the writer's memset and resample may still run on the prep stream after a failed,
//! panicked or abandoned call, and a slot leased again meanwhile would be overwritten under them.
//! The writer is a pending event the test completes by hand; the arena side is the real slab.

use gpu_frame::input_arena::free_list::Slab;

use super::*;

/// How a [`ScriptedSession`] ends its unit.
#[derive(Clone, Copy)]
enum Ending {
    Fails,
    Panics,
}

/// A session that ends its unit before it ever queues its read of the slot.
struct ScriptedSession(Ending);

impl Forward for ScriptedSession {
    fn forward(&mut self, _jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
        match self.0 {
            Ending::Fails => Err(Fault::Failed("the model failed".into())),
            Ending::Panics => panic!("the model panicked"),
        }
    }
}

fn load_scripted(c: &Card, ending: Ending) {
    let wiring = Wiring {
        governor: Arc::clone(&c.governor),
        max_batch: 4,
        open: Arc::new(move |_| Ok(Box::new(ScriptedSession(ending)) as Box<dyn Forward>)),
    };
    c.registry
        .load(
            &ModelId::new("det"),
            WiredBuilder::with_plan(SmallArena, wiring),
            batcher(8),
        )
        .expect("the session loads");
}

/// A one-slot arena region, and the slot taken: what a writer filled while its event was pending.
fn taken_slot() -> (Slab, usize) {
    let slab = Slab::new(512).expect("a slab");
    let off = slab.take_now(512).expect("the slot");
    (slab, off)
}

/// What `Input`'s drop does with its slot: gives it back behind the hand-off's gate.
fn give_back(slab: &Slab, off: usize, handoff: &Arc<Handoff>) {
    slab.give_after(off, 512, handoff.slot_gate());
}

/// The slot may be leased again.
fn is_leasable(slab: &Slab) -> bool {
    slab.take_now(512).is_ok()
}

/// The slot is leasable again within a bound: a call dropped over a hand-off returns at once, and
/// the job's last claim on the gate is let go by the batching thread a moment later, so "free once
/// the card is done" is a state reached, not one that holds the instant the caller has its answer.
async fn becomes_leasable(slab: &Slab) -> bool {
    let until = std::time::Instant::now() + Duration::from_secs(5);
    while !is_leasable(slab) {
        if std::time::Instant::now() >= until {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    true
}

#[tokio::test]
async fn a_failed_call_does_not_free_the_slot_while_the_writers_kernels_still_run() {
    let c = card();
    load_scripted(&c, Ending::Fails);
    let writer = Writer::pending(7);
    let handoff = Handoff::of(Arc::clone(&writer));
    let (slab, off) = taken_slot();
    let failed = c
        .process
        .call(
            "det",
            CallBody::of(
                vec![image_input()],
                vec!["out".into()],
                Some(Arc::clone(&handoff)),
            ),
            deadline(),
            Queueing::default(),
        )
        .await
        .expect_err("the model failed before it read the slot");
    assert!(matches!(failed, CallError::Model { .. }), "{failed:?}");
    give_back(&slab, off, &handoff);
    assert!(
        !is_leasable(&slab),
        "another request would lease the slot under the writer's memset and resample"
    );
    writer.complete();
    assert!(
        becomes_leasable(&slab).await,
        "free once the writer's event completed"
    );
}

#[tokio::test]
async fn a_call_whose_unit_panicked_does_not_free_the_slot_while_the_writers_kernels_still_run() {
    let c = card();
    load_scripted(&c, Ending::Panics);
    let writer = Writer::pending(8);
    let handoff = Handoff::of(Arc::clone(&writer));
    let (slab, off) = taken_slot();
    c.process
        .call(
            "det",
            CallBody::of(
                vec![image_input()],
                vec!["out".into()],
                Some(Arc::clone(&handoff)),
            ),
            deadline(),
            Queueing::default(),
        )
        .await
        .expect_err("the unit panicked");
    give_back(&slab, off, &handoff);
    assert!(!is_leasable(&slab));
    writer.complete();
    assert!(becomes_leasable(&slab).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_call_dropped_in_the_queue_does_not_free_its_slot_while_the_writers_kernels_still_run() {
    let c = card();
    let held = load_gated(&c, "gate", 4);
    let running = spawn_call(&c, "gate");
    held.entered
        .recv_timeout(Duration::from_secs(5))
        .expect("the first unit runs");
    let writer = Writer::pending(9);
    let handoff = Handoff::of(Arc::clone(&writer));
    let (slab, off) = taken_slot();
    let queued = {
        let process = Arc::clone(&c.process);
        let handoff = Arc::clone(&handoff);
        tokio::spawn(async move {
            process
                .call(
                    "gate",
                    CallBody::of(vec![image_input()], vec!["output0".into()], Some(handoff)),
                    deadline(),
                    Queueing::default(),
                )
                .await
        })
    };
    tokio::time::sleep(Duration::from_millis(50)).await;
    queued.abort();
    let _ = queued.await;
    give_back(&slab, off, &handoff);
    assert!(
        !is_leasable(&slab),
        "the call never ran and never read the slot, the writer is not done"
    );
    writer.complete();
    assert!(becomes_leasable(&slab).await);
    held.open();
    assert!(running.await.expect("joined").is_ok());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_slot_is_not_free_while_the_unit_that_may_still_read_it_runs() {
    let c = card();
    let held = load_gated(&c, "gate", 4);
    let writer = Writer::pending(10);
    let handoff = Handoff::of(Arc::clone(&writer));
    let (slab, off) = taken_slot();
    let call = {
        let process = Arc::clone(&c.process);
        let handoff = Arc::clone(&handoff);
        tokio::spawn(async move {
            process
                .call(
                    "gate",
                    CallBody::of(vec![image_input()], vec!["output0".into()], Some(handoff)),
                    deadline(),
                    Queueing::default(),
                )
                .await
        })
    };
    held.entered
        .recv_timeout(Duration::from_secs(5))
        .expect("the unit runs");
    writer.complete();
    // a caller that stopped waiting after the drain bound lets go of the slot with the unit running
    give_back(&slab, off, &handoff);
    assert!(
        !is_leasable(&slab),
        "the writer is done, but the running unit has not queued its read yet"
    );
    held.open();
    assert!(call.await.expect("joined").is_ok());
    assert!(
        becomes_leasable(&slab).await,
        "the unit is over and read nothing"
    );
}
