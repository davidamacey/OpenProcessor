use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use gpu_frame::Gate;
use gpu_frame::input_arena::free_list::Slab;

use super::*;

/// The device's two uses of a slot: the writer's kernels and the model's read.
#[derive(Default)]
struct Device {
    writer: AtomicBool,
    read: AtomicBool,
}

struct DeviceGate(Arc<Device>);

impl Gate for DeviceGate {
    fn is_complete(&self) -> bool {
        self.0.writer.load(Ordering::SeqCst) && self.0.read.load(Ordering::SeqCst)
    }
}

/// An arena slot given back behind the device's gate when dropped, as `InputSlot` is.
struct Slot {
    slab: Arc<Slab>,
    off: usize,
    device: Arc<Device>,
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.slab.give_after(
            self.off,
            256,
            Arc::new(DeviceGate(Arc::clone(&self.device))),
        );
    }
}

/// A call's unit that still runs: dropping the call waits for it, as `Pending::drop` does.
struct Running(Duration);

impl Drop for Running {
    fn drop(&mut self) {
        std::thread::sleep(self.0);
    }
}

/// How long a task spawned 20 ms after the answer `spawn` gives is dropped waits to run, on the
/// one thread of a current-thread runtime that also ran the answer's task.
fn latency_after_dropping(spawn: impl FnOnce(&Handle) -> Answer) -> Duration {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("runtime");
    let handle = rt.handle().clone();
    let (stop, stopped) = oneshot::channel::<()>();
    let driver = std::thread::spawn(move || {
        rt.block_on(async move {
            let _ = stopped.await;
        });
    });
    let answer = spawn(&handle);
    std::thread::sleep(Duration::from_millis(20));
    drop(answer);
    std::thread::sleep(Duration::from_millis(20));
    let (tx, rx) = std::sync::mpsc::channel();
    let asked = Instant::now();
    handle.spawn(async move {
        let _ = tx.send(Instant::now());
    });
    let ran = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the task ran");
    std::thread::sleep(Duration::from_millis(400));
    stop.send(()).expect("stop");
    driver.join().expect("driver");
    ran - asked
}

#[test]
fn a_dropped_answer_never_blocks_a_runtime_worker_and_its_slot_waits_for_the_device() {
    let slab = Arc::new(Slab::new(256).expect("slab"));
    let device = Arc::new(Device::default());
    let off = slab.take_now(256).expect("the one slot");
    let slot = Slot {
        slab: Arc::clone(&slab),
        off,
        device: Arc::clone(&device),
    };
    let waited = latency_after_dropping(|handle| {
        spawn_answer(handle, async move {
            // the running unit is dropped before the slot, as in `OwnedCall`'s task
            let _slot = slot;
            let _unit = Running(Duration::from_millis(300));
            std::future::pending::<CallResult>().await
        })
    });
    assert!(
        waited < Duration::from_millis(100),
        "a task waited {waited:?} for the runtime's thread while a cancelled call's unit finished"
    );
    assert!(
        slab.take_now(256).is_err(),
        "the slot is not issued while the writer and the read are pending"
    );
    device.writer.store(true, Ordering::SeqCst);
    assert!(
        slab.take_now(256).is_err(),
        "the model's read is still queued"
    );
    device.read.store(true, Ordering::SeqCst);
    assert_eq!(slab.take_now(256).map_err(|r| r.error), Ok(off));
}

#[test]
fn an_answer_comes_back_once_and_a_lost_task_is_unavailable_not_a_hang() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_time()
        .build()
        .expect("runtime");
    let ok = spawn_answer(rt.handle(), async { Ok(Vec::new()) });
    assert_eq!(
        ok.wait_until(Instant::now() + Duration::from_secs(5)),
        Ok(Vec::new())
    );
    let (lost, responder) = Answer::channel();
    drop(responder);
    assert!(matches!(
        lost.wait_until(Instant::now() + Duration::from_secs(5)),
        Err(CallError::Unavailable(_))
    ));
    let (late, _responder) = Answer::channel();
    assert_eq!(
        late.wait_until(Instant::now() + Duration::from_millis(10)),
        Err(CallError::Deadline)
    );
}

#[test]
fn a_fault_the_stop_caused_never_hides_the_stop() {
    // plan 06b section 5: a model the drain shuts down fails its call, and the track side may
    // record that fault before anyone records the stop
    let stopped = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&stopped);
    let halt = Halt::new(Box::new(move || {
        flag.load(Ordering::SeqCst).then_some(StopCause::Stopped)
    }));
    stopped.store(true, Ordering::SeqCst);
    assert!(halt.stop(StopCause::Fault("yolo is shutting down".into())));
    assert_eq!(halt.cause(), Some(StopCause::Stopped));
    assert!(!halt.stop(StopCause::Cancelled), "the first cause stays");
}

#[test]
fn an_overloaded_call_is_tried_again_after_its_hint_until_the_bound() {
    let overload = |ms| -> CallResult {
        Err(CallError::Overload {
            retry_after: Duration::from_millis(ms),
            detail: "the yolo queue is full".into(),
        })
    };
    let busy = Duration::from_secs(1);
    let now = Instant::now();
    assert_eq!(
        overload_pause(&overload(200), now, busy),
        Some(Duration::from_millis(200))
    );
    assert_eq!(
        overload_pause(&overload(0), now, busy),
        Some(POLL),
        "never a spin"
    );
    assert_eq!(
        overload_pause(&overload(2000), now, busy),
        None,
        "past the bound"
    );
    let long_ago = Instant::now()
        .checked_sub(Duration::from_millis(900))
        .expect("a past instant");
    assert_eq!(overload_pause(&overload(200), long_ago, busy), None);
    assert_eq!(overload_pause(&Ok(Vec::new()), now, busy), None);
    assert_eq!(
        overload_pause(&Err(CallError::Unavailable("gone".into())), now, busy),
        None
    );
}

#[test]
fn an_overload_that_stands_is_a_busy_card_and_any_other_failure_a_fault() {
    let halt = Halt::new(Box::new(|| None));
    let answers = |e: CallError| Answers {
        objects: Some((
            Answer::given(Err(e)),
            detect::canvas(640, 114, 64, 48).expect("canvas"),
        )),
        faces: None,
    };
    let busy = answers(CallError::Overload {
        retry_after: Duration::ZERO,
        detail: "the yolo queue is full".into(),
    })
    .wait_all(Duration::from_secs(1), &halt);
    assert!(
        matches!(busy, Err(StageError::Busy(ref d)) if d == "the yolo queue is full"),
        "{busy:?}"
    );
    let fault = answers(CallError::Unavailable("yolo is gone".into()))
        .wait_all(Duration::from_secs(1), &halt);
    assert!(matches!(fault, Err(StageError::Fault(_))), "{fault:?}");
}
