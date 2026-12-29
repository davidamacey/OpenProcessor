# gpu_sched

CUDA-free scheduling for GPU model runners. Generic: it knows nothing of the product, and its tree has
no `cudarc`, `cudakit`, `tonic` or `axum` crate (the layering check enforces this).

| Module | What it is |
|---|---|
| `class`, `queue` | Four request classes (`Live > Interactive > Bulk > Backfill`), strict priority with a turn for a starved class, round-robin over fairness keys inside a class, FIFO inside a key, a bound per class that refuses with the item returned. |
| `batcher` | `BatcherCore`: the dynamic batcher over that queue. A poll of an idle model (nothing in flight) sends what is queued at once; behind a batch in flight, preferred sizes go at once, the delay timer belongs to the oldest queued item and is never extended, a batch forms only among items with an equal compatibility key (the input shape), an expired deadline is dropped before dispatch. A pure state machine over the time its caller passes in. |
| `admission` | A work-unit budget plus device bytes; over it the caller gets a `Rejection` (the engine answers `RESOURCE_EXHAUSTED`) with a retry hint from the completion-rate EWMA. A deferred release keeps units charged until an uninterruptible GPU unit returns. |
| `residency` | `Absent -> Loading -> Ready -> Draining -> Unloaded`, leases as a refcount, a bounded drain. |
| `clock` | `Clock`, `SystemClock`, `ManualClock` for tests on a fake clock. |

## Batcher semantics taken, and not taken

Taken from the [dynamic batcher page](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/batcher.md) and `model_config.proto` (`ModelDynamicBatching`,
`ModelQueuePolicy`): `max_batch_size`, `preferred_batch_size`, `max_queue_delay_microseconds`,
priority levels (strict across classes, in order inside one), `max_queue_size` (rejected at once) and
`timeout_action = REJECT`. Not built: `DELAY`, `preserve_ordering`, ragged batches, ensembles, the
sequence batcher. Unlike there, a queue is always bounded (`max_queue_size` of 0 is refused).

## Origin

`class`, `queue`, `admission` and `batcher` start from the sibling transcription project's
`ot-engine-core` and `ot-engine-gpu` crates (release/v0.8.0 at 748d2d78e, same owner, AGPL-3.0-or-later);
each file's header lists what changed. `residency` is new.

## Tests

`cargo test -p gpu_sched --locked`: unit-level tests of every module on a manual clock, and `proptest`
property sets for the queue, the batcher and the residency machine.
