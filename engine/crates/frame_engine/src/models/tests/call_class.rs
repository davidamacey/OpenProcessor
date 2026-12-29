//! A call's own class: whose calls go first in a model's queue.

use super::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_persons_call_passes_the_bulk_calls_that_wait_in_a_models_queue() {
    let c = card();
    let held = load_gated(&c, "gate", 16);
    let call_as = |class: TurnClass, output: &'static str| {
        let process = Arc::clone(&c.process);
        tokio::spawn(async move {
            process
                .infer(InferCall {
                    model: "gate",
                    inputs: &[],
                    outputs: &[output],
                    deadline: deadline(),
                    turn: CallTurn {
                        class,
                        ..CallTurn::default()
                    },
                    suppression: CallSuppression::NONE,
                })
                .await
        })
    };
    let first = call_as(TurnClass::Bulk, "output0");
    held.entered
        .recv_timeout(Duration::from_secs(5))
        .expect("the first unit runs");
    let mut rest = Vec::new();
    for (class, output) in [
        (TurnClass::Bulk, "output0"),
        (TurnClass::Bulk, "output0"),
        (TurnClass::Interactive, "mask"),
    ] {
        rest.push(call_as(class, output));
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    held.open();
    first.await.expect("joined").expect("answers");
    for call in rest {
        call.await.expect("joined").expect("answers");
    }
    let order = held.order.lock().expect("lock").clone();
    assert_eq!(order[1..], ["mask", "output0", "output0"]);
}
