# 03. Model runtime, scheduler and TensorRT executor

Read-only review of `int/v080` at `83582a63d1`. Paths are relative to the worktree; `FE` = `engine/crates/frame_engine/src`,
`RT` = `engine/crates/gpu_runtime/src`, `NN` = `engine/crates/gpu_nn/src/net/cuda`. Nothing was built or run.
"Evidence" = `00_evidence_example_ingest.md` (one uncontrolled ingest). [I] marks my inference or arithmetic.

## Map

1. A photo task sends one call per model input (`FE/photo/calls.rs`). `FE/models/in_process.rs` takes the registry handle,
   builds an `InferJob` and submits it to that model's batcher, keyed by input shape; it waits on a oneshot (15 s limit).
2. Each model has one OS thread, one batcher, one CUDA stream. `gpu_sched/src/batcher.rs` decides when a batch is due.
3. `RT/runner.rs` `run` polls, calls `launch`, and calls `complete_oldest` when two batches are in flight or nothing is due.
4. `RT/unit.rs` calls the model's `launch`: `Queued` (split) or `Done` (already finished). Answers go out only in
   `complete_oldest`.
5. TensorRT path: `NN/trunk/session.rs` copies each call's slice into the session input (device to device), replays one
   CUDA graph (`enqueueV3` + non-finite guard + our decode/NMS/norm kernels), queues an async copy to pinned memory and
   blocks in `cuStreamSynchronize` (`NN/run/readback.rs:149-150`). There is no split here.
6. Graphs and execution contexts: one per (shape, batch size), every size `1..=max_batch`, all made at load
   (`session.rs:395-436`). They share one scratch range (`kUSER_MANAGED`, `setDeviceMemoryV2`).
7. OCR engines: one range profile each; warm shapes at load, any other `(shape, batch)` made on its first call
   (`FE/models/trt/range.rs:594-620`), 32 lazy keys (recogniser) or 64 (detector), least recently used dropped.
8. `rust` executor: the same runner; YOLO and SCRFD are split into launch and finish (`FE/models/device.rs:325, 428, 460`), so two
   batches really overlap. Everything else there is blocking too.
9. Loads are serialised by the registry. The engine never evicts; Python does (idle timer, and make-room on a refused load
   with a 30 s idle floor).

## What the bulk-ingest counters show, explained from the code

### E1. Batches of about 1.2 rows: the models are short of calls, not badly batched

1,034 calls in 153 s is 6.8 calls per second per model, one every 148 ms. The batcher holds a call at most 5 ms
(detector, faces) or 2 ms (encoder), then sends what it has (`gpu_sched/src/batcher.rs:426-444`). Only calls that arrive in that
window or while the previous batch runs can join. Upper estimate `1 + rate x (delay + batch time)` [I]:

| Model | delay + batch time | upper estimate, rows | measured |
|---|---|---|---|
| yolo26_small | 5 + 38.3 ms | 1.29 | 1.24 |
| scrfd | 5 + 32.5 ms | 1.25 | 1.20 |
| pe_image | 2 + 50.4 ms | 1.35 | 1.26 |

So no batcher setting makes these batches large at this supply. "128 in flight" is admission to the engine, not calls at a
model. From the stage table [I]:

- 4,456 s / 153 s = about 29 photos were waiting for the frame budget.
- 2,671 s / 153 s = about 17.5 photos were waiting for the recogniser. They no longer hold the frame
  (`FE/photo/phases.rs:128` drops it before the finish), but they do count towards in-flight 128.
- Everything else, about 1,500 s / 153 s = about 10 photos, held or were getting a frame. Those are the only ones that feed
  the models. Of that time decode is 783 s (52 %) and the text detector 401 s (27 %).

The frame is held while the text detector's answer is awaited (`phases.rs:97-128`: settle, then round 2, then `drop(frame)`),
so its 387 ms per photo is a direct tax on photo supply. Larger batches need shorter frame holds or more frames admitted.

One real batcher fault does show: `pe_crop_encoder` had 829 calls in 816 batches and ArcFace 499 in 483, almost no merging.
See R4.

### E2. 30 to 50 ms per batch of about one row: a shared floor, not the networks

`facemesh_v2` (a tiny network, on the **rust** executor) takes 39 ms per batch, the same as YOLO26 (38), SCRFD (33) and
ArcFace (39) on TensorRT. A cost that does not follow network size or executor is time spent waiting for something shared.

What "compute seconds" contains: `FE/models/metrics.rs:404-418` times the whole `launch`: input copy, replay, pinned copy,
`cuStreamSynchronize`, host decode of rows. So it includes GPU queueing behind other streams and the thread's wake-up.

Ruled out by the code:
- Waiting for the writer of the input: calls go out after the decode or launch job was waited for (`FE/photo/rounds.rs:213-229`).
- A shape change, a profile switch or a reallocation per call: fixed-shape models replay a graph with bound addresses.
- A context-wide lock in our code: replays do not take `gpu_ctx_gate`; captures and context-wide calls do.
- Profile choice: all of these use a 1..max profile tuned at the largest batch (R11). That is a cost on the network's own time and
  cannot give a tiny rust-executor network the same 39 ms.

Left, and not separable by reading:
- a) The card is shared by ten model streams, 16 decode lanes, the resamplers and the JPEG encoder, with long FP32 OCR
  kernels among them.
- b) The OCR models build contexts and graphs during the run (R1). Driver calls from other threads may stall behind
  them (from memory, not verified).
- c) Host scheduling. The primary context keeps the default flags (`RT/cuda.rs:133`; no `SetFlags` call exists in the tree), so
  `cuStreamSynchronize` spins (R6), on a host that was also loaded by another project.

**Needs measuring:** `nsys profile --trace=cuda,osrt --cuda-graph-trace=node` for 20 s of the same ingest. For one model's stream compare
(1) replay start to end, (2) the summed kernel time inside it, (3) end of replay to return of the synchronise. (1) much larger
than (2) is sharing; (3) large is the host. Then repeat with OCR off: if the floor drops, it is (b) or OCR's kernels.

### E3. The recogniser: 2.5 s of wait per call, yet its runner was busy 74 of 153 s

- **Why calls do not merge.** The batcher key is the exact input shape. The width is `int(48 x widest ratio)`, any integer from 320 to 2048
  (`FE/branches/ocr/lines.rs:242-258`). Two calls share a key only by coincidence, in practice only at 320. A call carries up to 16
  lines of one photo; the mean was 6.1 rows per call, so 7.7 rows per batch is 1.27 calls per batch.
- **No waiting rule helps.** `max_queue_delay` is 0 and there are no preferred sizes (`models/paddleocr_rec_trt_uint8/config.pbtxt`), so
  a call is due at once and simply queues behind the others, one key at a time.
- **Why a batch costs 95 ms.** A width other than 320 needs a session for exactly `(width, batch)`. With up to 1,729 widths x 16 sizes and 32
  slots, most are misses. A miss rebinds a pooled context, runs one eager pass, blocks, captures, then replays the same input
  (R1). The first 32 also create contexts, 170 to 330 ms each (plan 29 section 3.5). The hit rate is not known: the counter that would tell is not
  wired on this path (Correctness note 2).
- **Why 2.5 s at 48 % busy.** The mean queue over the run is 2,485 / 153 = 16 calls; within the busy time it is about 34 [I]. Text-heavy
  photos send many calls at once, so work arrives in bursts. The 56 deadline errors mean some calls passed the 15 s call limit
  (`FE/settings.rs:158`).
- **The 56 failures probably cost a full repeat.** A deadline fails the whole photo (`FE/photo/calls.rs` `settle`, the `_ => ModelServerUnavailable`
  arm). 1,034 photo-level calls minus 978 photos is 56, exactly the number of recogniser deadline errors, which fits every
  such photo being sent and computed again. [I], not proven.

### E4. The text detector: always batch 1, 75 ms

`max_batch_size: 1` in its config, and the engine is built for batch 1, so the batcher can never combine. It runs FP32
(`FE/models/trt/needed.rs:101-108`). Per call it also copies the whole FP32 map through several host passes on the runner thread (R7),
and any size outside the warm set (8 photo sizes, both orientations, `FE/engine/native.rs:331`) is a miss as in E3. It has the E2 floor too.
Mean wait 325 ms per call at 51 % busy: bursts again.

### E5. The in-flight limit did nothing here

`MAX_IN_FLIGHT = 2` (`RT/runner.rs:51`) only helps models that split launch and finish. No TensorRT model does (R3). For OCR,
whose queue was not empty, it made things worse (R2).

## Findings

Class "answer change" means it can break bit-for-bit tests. Gains are estimates unless a source is named.

| ID | Title | Where | Class | Expected gain, load shape | Confidence | Risk | Touches |
|---|---|---|---|---|---|---|---|
| R1 | OCR: every new (width, batch) pays an eager pass, a block, a capture and a second pass | `FE/models/trt/range.rs:594-620`, `NN/trunk/session.rs:415-432` | sync, launch | Largest here for text-heavy bulk. On a miss at least one of two full passes goes, plus the capture | high on mechanism, medium on size | low | Rust only; no answer change if the eager pass is the same enqueue |
| R2 | A finished batch is answered only after the next batch has also run | `RT/unit.rs:79-94, 215-221`, `RT/runner.rs:384-396` | sync, host | One batch time off each call when the queue is not empty: about 95 ms per recogniser call, 75 ms per detector call in that run | high | low | Rust only |
| R3 | No TensorRT model splits launch from finish; the stream idles between batches | `NN/trunk/session.rs:565-640`, `FE/models/trt/detect.rs:211-290`, `FE/models/rows.rs:339-437` | sync | Useful when a model's queue is deep; little at 7 calls/s | high on mechanism | medium | Rust only |
| R4 | The batcher sends the largest *preferred* size and leaves the rest | `gpu_sched/src/batcher.rs:426-505` | batch | Fewer batches for crops and faces (1.02 calls per batch now); more when supply rises | high | low | Rust only; TensorRT may pick other tactics per size, see section |
| R5 | One context and one graph for every batch size 1..=max | `NN/trunk/session.rs:393-436` | memory, launch | By difference about 0.8 GB over five models; much shorter loads and swaps on 12 GB | medium | medium | Rust only |
| R6 | Runner threads spin while waiting for the card | `RT/cuda.rs:133`, `NN/run/readback.rs:150` | host | Up to one core per busy model; up to 340 of 1,800 CPU s in that run | medium | low | Rust only |
| R7 | Text detector: full FP32 map to the host and 4 to 5 passes over it on the runner thread | `FE/models/rows.rs:353-366`, `FE/branches/mod.rs:97-106` | copy, host | A few ms per photo of runner and finish-thread time | medium | low | Rust only for the copies; a kernel for an on-card threshold |
| R8 | Recogniser read: arg-max outside the graph, 2 allocations, 3 blocking pageable copies | `NN/run/best_read.rs:62-94` | sync, copy | Under 1 ms per batch quiet; more when each wait costs a reschedule | medium | low | Rust only |
| R9 | Recogniser reserves about 306 MB for probabilities only an arg-max reads | `range.rs` layout at 2048 x 16; plan 29 section 3.5 | memory | about 290 MiB | medium | medium | **TensorRT engine rebuild**; parity |
| R10 | PE image and PE crop hold the same weights twice | plan 09 section 3.3 | memory | about 605 MiB FP16 | high | medium | **TensorRT engine rebuild** |
| R11 | Engines are tuned at the largest batch; real batches are 1 to 2 | `FE/models/trt/needed.rs:214-221` | config | Unknown | low | medium | **TensorRT engine rebuild**; answer change |
| R12 | Text tower has no TensorRT engine and is FP32 | `FE/models/trt/embed.rs`, `_ => None` | memory | about 0.68 GB | medium | medium | **New engine**; accuracy bar |
| R13 | The plan file is read and hashed twice per load | `FE/models/trt/engine_dir.rs:281`, `FE/models/trt/device.rs:139-151` | host | Up to a few seconds per PE load (1.2 GB FP32, 0.6 GB FP16) | high | low | Rust only |
| R14 | Auxiliary streams are neither limited, checked nor supplied | `export/trt/backend.py:365-410`; no `aux` in `gpu_trt` | config | Unknown; may be nothing | low | low | Log only at first; a limit needs an **engine rebuild** |

**Suggested order:** R2 (small and certain), R1, R4, then R6 and R5. R3 pays once supply is fixed. Of the
engine-build findings only R10 has a gain I would call certain today.

**On 5 to 10 times.** Nothing in this slice shows that by itself. If the text detector's wait fell from 387 to about
80 ms, the frame-holding time falls from about 1,500 to 1,180 s: about 1.3 times the photo supply at the same number of frames
held [I]. Decode (52 % of that time) is then the limit.

### R1

`RangeRows::session` calls `maker.make(hw, Some(batch))` on a miss, then the caller runs the new session. Inside `TrunkSession::load`:

```rust
pass.queue(trunk.as_mut(), &mut bound, (guard.as_mut(), false))?;   // eager pass, result unused
stream.synchronize()...;
gated::capture_nonempty(...)                                        // then capture; the caller replays
```

The capture takes the process-wide gate: it waits for every context-wide call in progress, and new ones wait for it
(`engine/crates/gpu_ctx_gate/src/lib.rs`). nvJPEG's free callbacks are such calls (`gpu_frame/src/nvjpeg/alloc.rs:135, 183`,
`cuCtxSynchronize`), and each waits for all work on the card. So an OCR miss and photo decoding hold each other up.

**Better pattern.** TensorRT "Optimizing TensorRT Performance", CUDA graph sections: a graph pays off when launch overhead is the bottleneck; after a shape
change call `enqueueV3()` once before capturing; a capture "can increase model execution time". A key used once gains nothing from a graph.

**Change.** Give `TrunkSession` a second form of context: bound but not captured. First use of a key: copy the input,
`enqueueV3`, guard, read, and return *that* result. Capture on the second or third use. Keep the warm shapes as they are.
Same enqueue, same addresses, same answer. This also makes the 32-key cap matter less.

**Not proposed as a free win:** rounding widths up to a bucket would let photos share batches, but it changes the padding, so
the text. Plan 29 cites 2.41 to 3.09 % character error for buckets of 128. It would be an owner decision with a measured row.

**Measure.** First wire the shape-load counter (note 2), then per batch: hit or miss, seconds. Then recogniser ms per batch
and ingest photos/s on a text-heavy public set, before and after.
**Proof.** `trt_ocr_range_device.rs`: same input through first use (eager) and later use (graph) gives identical bytes. `ocr_accuracy_device.rs` unchanged.

### R2

`launch_unit` stores a finished batch as `Stage::Settled`. The loop then polls. If another batch is due, that one runs to its end
before `in_flight() >= MAX_IN_FLIGHT` lets the first be answered. If nothing is due, the first is answered at once, so the
fault appears only under load. It hits all TensorRT models, and all `rust` ones except YOLO and SCRFD.
The compute metric stops before the parking (`FE/models/metrics.rs:415-418`), so no counter shows it.

**Change.** In `UnitRunner::launch`, after each `launch_unit`: while the front of `flying` is `Settled`, resolve it. Order of
answers is kept because only the front is taken. `run` already handles `in_flight() <= before`.
**Proof (red first).** `unit.rs` tests: a model answering `Done`, two batches queued; the first job's answer must arrive before the second
`launch` starts. **Measure.** Call latency seen by the photo minus (queue wait + batch time).

### R3

The `rust` executor already has the needed parts in `NN/graph/launch.rs`: two pinned blocks, each with an event made with `CU_EVENT_BLOCKING_SYNC`, `launch_from_device`, `wait_read`, `land`.
`TrunkRun` offers only `run`, `run_compact`, `run_best`.

**Change.** Move `Blocks` and `Launched` behind both session kinds; add launch and finish to `TrunkRun`, then `TrtDetect`, `TrtFaces`,
`TrtRows`, then to `EmbedForward`, `PlateForward`, `OcrDetForward`, `OcrRecForward`. The input buffer stays single: stream order already protects it (plan 16, V4).
Related: when nothing is due the runner blocks in `complete_oldest` (`RT/runner.rs:399-404`), so a batch that becomes due meanwhile is
not launched until the wait ends. Waiting on the condition variable with a short event poll would fix it.
**Measure.** Idle share of a model's stream between replays at 32 and 128 photos in flight. Skip if under about 10 %.
**Proof.** Plan 16 V4's tests (order, failure in batch n, drain) run on the TensorRT session; device bytes equal to the blocking path.

### R4

`preferred_or_cap` returns the largest preferred size that fits. Two effects:
- 15 rows queued with `[4, 8, 16]`: sends 8, then 4, then 3 wait up to 5 ms. Three batches where one of 15 has a graph ready.
- Calls of several rows do not merge. Two crop calls of 5 rows: 10 queued, size 8, the head takes 5, room 3, the second does
  not fit (`try_pop_where(... rows <= room)`). Sent as 5 and 5. This fits the measured 1.02 crop calls per batch.

**Change.** Keep preferred sizes as the *trigger* and, once a group is ready, take up to `max_batch`. Graphs exist for each size.
Triton's rule (send exactly a preferred size) is what the code copies on purpose; it suits engines that are fast only at
certain sizes. If R5 restricts the sizes, take up to the largest bucket instead.
**Caution.** TensorRT outputs may differ slightly between batch sizes (plan 09 section 3.4 item 4). That is already so today, as batch
sizes follow arrival times.
**Tests that pin today's rule:** `gpu_sched/tests/batcher.rs` `sends_at_the_largest_preferred_size_immediately`,
`a_between_size_takes_the_largest_preferred_that_fits`, `the_timer_after_a_preferred_batch_belongs_to_the_oldest_item_left`.
**Measure.** `op_frame_engine_model_batch_rows` and calls per batch.

### R5

Device bytes in the evidence minus (weights + scratch) in plan 32 section 4.3.1 [I; assumes these batch limits were installed]:

| Model | measured MiB | weights + scratch | rest | sizes | rest per size |
|---|---|---|---|---|---|
| pe_image | 1,364 | 1,003 | 361 | 32 | 11 |
| pe_crop | 1,011 | 785 | 226 | 32 | 7 |
| yolo26_small | 467 | 309 | 158 | 16 | 10 |
| scrfd | 391 | 343 | 48 | 16 | 3 |
| arcface | 267 | 232 | 35 | 32 | 1 |

The rest is mostly contexts and graphs, with some input and output buffers. Batches of 1 to 5 rows were what ran. Loading also
runs each size eagerly, blocks and captures it: `02_sources.md` records 498 s for a model of batch 128 on a loaded host.

**Change.** Make only batch 1 and the preferred sizes at load; make others on first use as `RangeRows` does (with R1's eager first use).
Or bind a fixed set 1, 2, 4, 8, 16, 32 and pad, which wastes work on padded rows. The first is simpler to prove.
**Measure.** `scripts/bench/model_vram_table.sh`, and seconds per load in `load_seconds`.
**Proof.** A device test that a lazily made size answers the same bytes as one made at load.

**Swapping on a 12 GB card.** Two alternating jobs whose models do not fit together reload at every switch. The 30 s idle floor
(`src/services/models/idle_unload.py`, `EVICT_IDLE_FLOOR_S`) turns faster alternation into refusals rather than thrashing. The library ingest set is planned to fit
resident (plan 32, 7.0 to 8.5 of 10.9 GiB). So the likely cost is the first photo after an idle unload and task switches: load
time is the lever, hence R5 and R13. Loads are serialised, so one slow load delays all behind it; a client waits 120 s
(`LOAD_TIMEOUT_S`).

### R6

CUDA Driver API, `cuDevicePrimaryCtxSetFlags`: with flags zero the default is `CU_CTX_SCHED_AUTO`, which spins unless there are more contexts than logical
processors. There is one context, so it spins. The split path of the `rust` executor avoids this with a blocking event; the TensorRT path does not.
**Change.** Wait on a `CU_EVENT_BLOCKING_SYNC` event in `download`, or set `CU_CTX_SCHED_BLOCKING_SYNC` on the primary context before it is retained.
A blocking wait adds wake-up latency (tens of microseconds, from memory), so compare both on small batches. The context flag also affects the decode
lanes, which other reviewers cover.
**Measure.** Process CPU seconds and photos/s, quiet and loaded host.

### R7, R8

R7: at 736 x 992 the map is 2.9 MB, at 1920 x 1920 14.7 MB. Passes: pinned bytes to `Vec<f32>`, `rows.to_vec()` (`rows.rs:364`), to
bytes in `fp32`, back to `Vec<f32>` in `fp32_output`. Hand the bytes over once and drop the middle passes: no answer change. An
on-card threshold would cut the copy too, but box scores need the probabilities. Batching this model needs an **engine
rebuild** and one 1.1 GB scratch per extra row at the 1920 ceiling, so I do not suggest it.

R8: the allocations come from CUDA's stream-ordered allocator (cudarc uses `cuMemAllocAsync` where supported), so they do not stall other
streams. The three `clone_dtoh` calls each block. Put the arg-max in the captured tail with fixed buffers and read
indices, values and flags in one pinned copy, as the other reads do.

### R9 to R14: engine building

**R9 to R12 and a limit under R14 cost every install a rebuild of all or some engines (about 30 minutes or more).** What would justify one:

- **R9, R10, R12:** memory only. Worth it if a 12 GB card fails to hold the ingest set (plan 32, measurement M0), or bundled into a rebuild that
  happens anyway. R10 (one engine, two profiles) is already listed there for after 0.8.0. Together about 1.5 GB.
- **R11:** TensorRT picks kernels that work over the range and are fastest at `opt`. Here `opt` is 16 or 32 and real batches are 1 to 2.
  Test on one model first: build YOLO26 and PE image with `opt` 1 and 4, time batch 1, 2, 4, 16. I would ask for at least 10 % on total photo time.
  If E2 shows that most batch time is waiting, this cannot pay.
- **R14:** add `getNbAuxStreams` to the shim and log it at load. If it is 0 for all engines, drop the item. TensorRT's guide says auxiliary streams can raise
  memory use, and that a captured context which uses them should be given its own streams through `setAuxStreams`.
- `auto` also builds both an FP16 and an FP32 engine for most models (`needed.rs:101-108`). That doubles build time and disk, not card memory.

### Builder and runtime settings against the documentation

| Setting | Here | Note |
|---|---|---|
| Optimization level | 3, fixed (`export/trt/build_engines.py:132`) | TensorRT's default |
| Precision | strongly typed; FP16 baked by ModelOpt; OCR FP32 | OCR FP16 missed its bar (97.98 % of lines against 99 %) |
| Profiles | one per shape; one range for OCR | fits the docs; `opt` is R11 |
| Timing cache | used | shortens builds only |
| Runtime memory | user-managed scratch, one range shared by a model's contexts | the documented pattern |
| Weight streaming | off | right: weights fit, and it slows each batch |
| Scratch shared across models | no | right: those models could then not run at the same time |
| Aux streams, tactic limits | unset | R14 |
| `IOutputAllocator` | unused | right: output shapes are known before enqueue |

## Already good

- Input and output addresses are bound once; the whole pass, our decode kernels included, is one graph on the model's own stream.
- No host round trip between image preparation and model input; hand-off is by device event.
- Pinned read-back blocks are pooled. The compact SCRFD read avoids copying every anchor.
- TensorRT's own weight allocations go through the memory governor, so a load is refused cleanly.
- OCR execution contexts are pooled, which removed the 170 to 330 ms creation from most misses.
- One stream per model lets networks overlap. A single shared stream or shared scratch would lose that.
- Per-call host overhead (registry mutex, one event per input part, one copy per call) is microseconds [I]; not worth work now.

### Where the `rust` executor differs

It splits YOLO and SCRFD (real overlap), shares PE weights between image and crop, and needs about 0.7 s for a new OCR shape. Its YOLO26 kernels are slower than TensorRT at every batch
size measured (plan 09, line 42). R2, R4 and R6 apply to it as well, R6 except for the split models.

## Correctness notes

1. A recogniser call that passes 15 s fails the whole photo as retryable, although a *rejected* call only fails the text branch. In a bulk run
   this repeats decode and all models for that photo, at the moment the engine is most loaded (E3).
2. `op_frame_engine_model_shape_loads` and its seconds are documented as counting the OCR networks' lazy shapes, but only the `rust` sessions record them
   (`FE/models/device.rs:793-796`). On the default executor they stay 0. Wire them first: R1 is judged by them.
3. After an out-of-memory fault the runner halves the model's batch cap for as long as it stays loaded (`RT/unit.rs`). One short memory peak
   leaves it slower until a reload, and I saw no gauge that shows it.

## Not read

- The kernels themselves, nvJPEG and the decode path (only the calls that touch the gate), the video path.
- In detail: `gpu_trt` `engine.rs`, `runtime.rs`, `allocator.rs`; `governor.rs`; the rest of `export/trt/build_engines.py`, `engine_cache.py`, `engine_key.py`.
- Plans 09, 29 and 32: the parts on this slice only. No engine record of the example install was opened.
- Documentation read: TensorRT "Optimizing TensorRT Performance", "How TensorRT Works", and search extracts of the dynamic shapes page; CUDA Driver API
  "Primary Context Management"; CUDA Programming Guide "Stream-Ordered Memory Allocator". All were read through a summarising fetch tool, so check the
  wording before quoting it elsewhere.
