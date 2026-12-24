# 02. Branches, per-photo pipeline and front

Paths are relative to W (`.claude/worktrees/int-v080`). `FE` = `engine/crates/frame_engine/src`, `GF` =
`engine/crates/gpu_frame/src`. Read only: nothing was built or run. "Counters" means
`00_evidence_example_ingest.md` (978 photos, 153 s, one A6000, host under load, no controlled baseline).
Arithmetic on those counters is mine and is marked as such.

**Short answer.** In that run the engine was bound by admission and by two queues (host decode, OCR), not by GPU
arithmetic, as far as counters and code show. Photos waited 4,456 s in total for a frame permit while, by my sum, about
9 of the 16 permits were held on average. The permit is oversized (it keeps resample scratch for the photo's whole
life), is taken too early (before a CPU decode that uses no device memory) and is kept while the photo queues for the
batch-1 text detector. The first three findings are Rust only and change no answer.

## Map

1. **Caller.** The Rust `op_ingest` never calls the engine; it receives uploads and hands them on. `op_engine_client` is used
   only by `frame_engine_loadgen` today. The load is Python: `K = min(16, photos)` stage workers per request
   (`src/services/curation/ingest_helpers.py:16`, `ingest_finish.py:268`), one unary request per photo, up to
   2048 / 8 = 256 calls per API process (`src/config/api_pools.py:57`).
2. **Front** (`FE/front/mod.rs:312-393`): parse, then `cap.try_admit()` (128, refuses at once, line 345), then the photo
   runs as one async task with a 60 s deadline. The runtime has 4 threads (`FE/main.rs:39`). A photo holds no OS thread.
3. **Load** (`FE/photo/mod.rs:452-482`, called at 545): file read and imohash on the finish pool, clocked as `decode`.
4. **Admit** (383-429, called at 546): header route on the runtime, host decode budget (non-JPEG), then the device permit:
   1 of 16 counts and `reserve` bytes of 2048 MiB, waiting at most 4 s, FIFO.
5. **Decode job on a lane** (`FE/engine/gpu.rs:361-437`): nvJPEG or CPU decode plus upload, orient, ICC, all round-1
   resamples (detector 640, SCRFD 640, encoder square, OCR up to 1920) on one stream, then `lane.synchronize()`.
6. **Round-1 calls** go out together, one spawned task per call: detect, faces, embed_frame, ocr det.
7. **`after_round1`** (`FE/photo/phases.rs:80-139`): one serial chain of awaits, listed under F5.
8. `drop(frame)` (128). The permit lives in `Frame._hold` (`FE/engine/slots.rs:25`) and returns when the last job holding
   the frame `Arc` ends, crop JPEG copies included.
9. **`finish`** (`phases.rs:251-272`), with no permit: ArcFace answers, landmarks then blendshapes, OCR rec answers and CTC,
   renditions and their writes, cuts, vectors, crop JPEGs and their writes.
10. **Threads.** Lanes (16 in the run), launch threads = cores / 6 = 4 (`FE/engine/mod.rs:52-54`, no setting), finish pool 8,
    one runner thread per model with at most 2 batches in flight (`gpu_runtime/src/runner.rs:51`).
11. **Buffers.** Input arena 1024 MiB with a 64 MiB window per photo, frame pool 4096 MiB (frames, scratch, weights,
    pictures), pinned staging per launch and finish thread.

**Real data dependencies:** crops, crop vectors and box blur need `detect`; face warp needs `faces`; blendshapes need the
landmarks; OCR line warps need the OCR map **and the full-resolution frame**; renditions, signals and full-frame blur
need only the frame. Every other wait in step 7 is a false dependency.

## What the counters are, from the code

**The run contained 56 full repeats.** The counts reconcile exactly: 1,034 detector calls = 978 photos + 56; 1,458
admissions = 1,402 routed answers + 56; 1,941 = 1,458 + 483 timeouts; 56 = the recogniser's deadline errors. This is an
inference from matching counts plus the code path in F3, not a trace.

**A "worker" is not a thread.** `OP_FRAME_ENGINE_WORKERS` is a semaphore count inside the frame permit. The photo is an async
task, so a queued model call blocks no thread.

| counter | who waits, where | what is held meanwhile |
|---|---|---|
| `budget` 2.3 s/image | The photo's task in `admit` (`photo/mod.rs:413-415`; host budget at 439 is clocked here too). All 483 timeouts are the device permit: a host refusal returns before that counter, and both counts are 483. The timeouts alone are 483 x 4 s = 1,932 s; the other 1,458 waited about 1.7 s each | An in-flight slot and the whole encoded file in RAM; on the host route also host decode memory. No permit, no thread |
| `in_flight` 3,239 | Nobody waits in the engine: `try_admit` refuses at once (`front/mod.rs:345-351`), before the file is read. The client sleeps a jittered backoff up to 2 s (`src/clients/frame_engine.py:112`) and retries | Nothing in the engine. More than 128 offered calls is 9 or more concurrent ingest requests of 16 |
| `decode` 0.40 s | File read, header walk, lane queue, CPU or nvJPEG decode, and the lane's final stream wait (`photo/mod.rs:503-524`, `settle_job_time` 648-653) | The permit for all but read and header; the lane thread for the job |
| `ocr_detect` 0.39 s | The task in `settle_ocr` (`photo/text.rs:78`), what is left after `detect` and `faces`. About 336 of 401 s is batcher queue: batch 1, at most 2 in flight | **The permit.** The frame is really needed: lines are warped from it |
| `ocr_rec` 3.1 s | The task in `finish_ocr` (`text.rs:203-204`), **after `drop(frame)`** | An in-flight slot and the call's input slices. **No permit and no thread** (exception: a photo over its 64 MiB window collects its oldest call while staging) |
| `crop_jpeg` 58 ms | Finish-pool CPU time, summed over all of a photo's crops: TurboJPEG (`gpu.rs:644-651`), after `crop_copy` (D2H and stream wait, 630-640) | A finish thread. The frame `Arc` (so the permit) only until that crop's copy is done |

**Do 16 workers blocked on model calls cap batches at 1.2 rows? Mostly no.**
- Calls merge only if they meet in the queue. 1,034 calls in 153 s is one every 148 ms, against waits of 5 ms (detector,
  SCRFD) and 2 ms (PE) in `models/*/config.pbtxt`. Random arrivals would give about 1.03 rows; bursts and the two
  batches in flight explain 1.2 to 1.3.
- By Little's law (stage seconds / 153 s) about 0.5 photos were waiting on `detect` at any time, 2.6 on `ocr_detect`, 5 in
  `decode`, **17 on `ocr_rec` without a permit and 29 waiting for a permit**.
- Admission matters indirectly: it sets how fast photos reach round 1. Filling 8 rows in 5 ms would need 1,600 photos/s,
  so no realistic feed rate fills these batches by itself. Larger batches would need a longer bulk delay, and that is
  only worth it once the card is saturated.
- The text detector is `max_batch_size: 1`. Recogniser calls merge only at the same exact width (`ShapeKey`,
  `FE/models/job.rs:82`), and widths are unrounded (`ocr/lines.rs:254`).

**The 30 to 50 ms per batch is not pure card time.** `compute_seconds` runs from launch to answer, "so two batches in flight
both count the time they overlapped" (`FE/models/metrics.rs:399-401`). It includes the wait behind the previous batch, the
other models' streams and the resample kernels, so 340 s is not 340 s of GPU work. Whether the card was busy needs
measuring (DCGM `PROF_SM_ACTIVE`, or Nsight Systems).

**Rough ceilings (my arithmetic, this mix, this loaded host).**

| resource | per ingest photo | ceiling |
|---|---|---|
| device permit | about 1.0 s x 106 to 164 MB | 13 to 20 photos/s, less FIFO and burst losses |
| process CPU | 1,800 s / 978 = 1.8 CPU-s | about 13/s on 24 physical cores (more with SMT) |
| OCR detector | 75 ms, 1 to 2 overlapping | 13 to 26/s |
| OCR recogniser | about 71 ms, very bursty | 14 to 28/s on average, far less in a run of documents |
| launch threads | about 75 ms of 4 threads | about 50/s |
| finish threads | about 95 ms of 8 threads | about 80/s |

The run did 6.4 photos/s. So the admission fixes can plausibly give **up to about 2x on this mix**, after which CPU decode
and OCR bind. I see no 5 to 10x in this slice alone. That would need CPU decode and OCR fixed as well.

## Findings

| ID | Title | Where | Class | Expected gain and load shape | Conf. | Risk | Touches |
|---|---|---|---|---|---|---|---|
| F1 | The permit keeps 70 to 92 MB of resample scratch for the photo's whole life | `FE/photo/budget.rs:31-53`, `FE/engine/slots.rs:25` | memory | Held bytes fall about 2.3 to 2.9x after decode for 12 to 24 MP. Large under bulk load, nothing for one photo | high (mechanism), medium (size) | medium: pool cap must cover transient scratch | Rust only |
| F2 | Host-route photos hold a device permit through the whole CPU decode | `FE/photo/mod.rs:408-428`, `FE/engine/gpu.rs:349-354` | memory, host | Up to about half of all permit time where many photos are HEIC or RAW (51% of routes here); nothing for all-JPEG | high (mechanism), medium (size) | medium: a new wait point; keep the lock order | Rust only |
| F3 | A recogniser queue over 15 s fails the photo and the client repeats all of it | `FE/photo/calls.rs:435`, `FE/settings.rs:158`, `src/clients/frame_engine.py:379` | config, host | 56 of 1,034 runs repeated (5.4%), at the worst moment. Gets worse as F1 and F2 raise the feed | high | low | Rust only |
| F4 | Overloads are refused instead of queued; a timed-out photo loses its place and is read again | `FE/front/mod.rs:345`, `FE/settings.rs:167`, `FE/photo/mod.rs:545-546` | config | Removes 3,722 refusals per 978 photos, 483 repeat reads and up to 2 s of idle sleep per refusal. Tens of percent at the tail; needs measuring | high (mechanism), low (size) | low | Rust and Python client |
| F5 | Independent branches run in one serial chain while the permit is held | `FE/photo/phases.rs:91-128` | sync | About 60 to 80 ms of about 1 s here (5 to 8%). A much larger share once F1 to F3 land, or with no OCR | high | medium: overload and cancel paths | Rust only |
| F6 | The text path: detector batch 1 at up to 1920 px, recogniser keyed by exact width | `models/paddleocr_det_trt_uint8/config.pbtxt:14`, `FE/branches/ocr/lines.rs:21-35,254` | batch | OCR is the longest model wait. Width buckets merge calls; a smaller map costs in proportion to its area | medium | **accuracy**: needs the OCR bar | Rust only (buckets); answer change: `golden_ocr`, `ocr_accuracy_device` |
| F7 | CUDA scheduling flag never set, so waiting threads may spin | `GF/cuda.rs:63-75` | config, host | CPU only. Could be a large part of 1.8 CPU-s per photo, or little | medium (flag), low (size) | low: some wake-up latency | Rust only |
| F8 | Full-frame blur and exposure: two passes, 64 blocks per rectangle, 64-bit `%` and `/` per pixel | `engine/crates/frame_engine/kernels/prep.cu:169-187`, `signals.cu:41-57`, `FE/kernels/rect_sums.rs:75-91` | kernel | 9.4 ms/image wall today; several times less kernel time. Matters above about 30 photos/s | high (pattern), low (size) | low: integers stay exact | CUDA C kernel |
| F9 | Each rendition, the placeholder and the signals picture resample the full frame again, with one stream wait each | `FE/branches/derivatives.rs:443-480`, `GF/nvjpeg/encoder.rs:286-379` | kernel, sync | Up to 5 full-frame Lanczos passes where one plus small ones would do. About 47 ms of launch thread per photo; matters above about 40 photos/s | high (pattern), medium (size) | medium | CUDA C kernel; answer change for a cascade: `golden_renditions`, `golden_linear_renditions`, `golden_signals` |
| F10 | The lane thread waits for the card before it can start its next CPU decode | `FE/engine/gpu.rs:428` | sync | Lane time only. Useful if lanes become the limit; not shown here | high (mechanism), low (size) | medium | Rust only |
| F11 | Crop resamples: 2 launches and 2 waited weight uploads per crop | `GF/frame_pool.rs:160-165`, `FE/kernels.rs:195-207` | sync, launch | `embed_crops` is 5.7 ms/image for about 5 crops: small now. Grows with 30 or more boxes per photo | high | low (drop the wait) | Rust only; CUDA C for one batched launch |
| F12 | The whole FP32 text map goes to the host, pageable | `FE/branches/ocr/db.rs:38-51` | copy | 11 MB for a 4:3 photo at 1920 x 1440. A few ms per photo | medium | low | Rust only, or CUDA C for a device threshold |
| F13 | Crop JPEGs: native resolution, one copy and wait each, CPU encode | `FE/engine/gpu.rs:609-657` | host | About 5% of process CPU. No GPU effect | high | answer change if moved to nvJPEG | Rust only |

### F1: size the permit to what is held

`reserve_bytes` is `need.max(frame + rows * widest * 12)`. The library's OCR plan is `det_limit='min', det_side=736`,
capped at 1920 (`src/services/engine_inference.py:219-221`), and `det_size` never shrinks except to that cap
(`ocr/lines.rs:21-35`), so the widest output is up to 1920 for ordinary photos.

| photo (landscape) | frame | OCR scratch | reserved | fit in 2048 MiB |
|---|---|---|---|---|
| 12 MP, 4032 x 3024 | 37 MB | 70 MB | 106 MB | 20 (the count of 16 binds) |
| 20 MP, 5472 x 3648 | 60 MB | 84 MB | 144 MB | 14 |
| 24 MP, 6000 x 4000 | 72 MB | 92 MB | 164 MB | 13 |

The scratch exists only inside one resample: `ResamplePair::launch` allocates it and drops it (`FE/kernels.rs:681`).

**Change.** Give `gpu_frame::budget::Permit` a `shrink_to(bytes)` on tokio's `OwnedSemaphorePermit::split`, which "splits `n`
permits from `self` and returns a new" permit (docs.rs/tokio, `OwnedSemaphorePermit`); dropping the split part returns it.
Update `bytes`, `units` and `held` in the same step. In `decode_on_lane`, after `lane.synchronize()`, shrink to the frame
size. Later scratch is bounded by the launch threads (4 x about 92 MB) and stays charged to the 4096 MiB pool cap. Peak
bytes do not rise in the lane phase; they rise by at most those 370 MB later. A 12 GB card needs its own check. The count
of 16 becomes the next limit, so sweep `OP_FRAME_ENGINE_WORKERS` (24, 32) in the same measurement.

**Measure.** The budget-in-use gauge and `budget` seconds at 64 in flight on 20 MP JPEGs, before and after, and the pool peak.
**Test.** Unit tests on `Admission` (shrink returns exactly the difference, FIFO kept, no double credit on drop), plus
`large_photo.rs` on a 12 GB budget. No answer changes.

### F2: take the device permit after the CPU decode

`admit` takes host budget and then device permit before the job is queued, and the permit travels in `DecodeJob.hold`. But
`host_frame` allocates device memory only after `decode_checked` returns:

```rust
let host = match crate::host::decode_checked(image, size, scale) { ... };
let buf = shared.frames.alloc(host.rgb.len(), stream)?;
```

So a HEIC or RAW photo keeps 100 to 160 MB of budget and one of 16 slots through lane queueing and a CPU decode that needs
no card memory. `decode` is about 783 of the roughly 1,340 s of permit-holding stages; its split by route is not in the
counters.

**Change.** Two jobs for host-route photos: (1) CPU decode, holding only the host budget, on a pool of its own so it does not
occupy an nvJPEG lane; (2) take the device permit, then a lane job that uploads and runs round 1. The order stays host then
device, as the comment at `photo/mod.rs:378-382` requires, so no deadlock is added. Host RGB now waits in RAM for the
permit, which the host budget already bounds. Upload from pinned memory while there: the current copy is pageable
(`gpu.rs:353-354`), 37 to 72 MB per photo, and the CUDA driver API page "API synchronization behavior" says that for pageable
sources "a stream sync is performed before the copy is initiated".

**Measure.** `decode` seconds by route first (a label is missing), then photos/s on a HEIC-only and a JPEG-only set.
**Test.** The existing host goldens (`golden_heic`, `golden_raw`, `golden_host`) unchanged, plus a stub-device test that a host
photo holds no device permit during its decode.

### F3: a slow recogniser queue must not repeat the photo

`call_timeout_seconds` is 15 and covers queue plus run. A `CallError::Deadline` falls in the `_` arm and becomes
`ModelServerUnavailable` (`calls.rs:435`), so gRPC `UNAVAILABLE`, which the client retries up to 3 times
(`frame_engine.py:379`). Every repeat decodes again, runs every network again, and joins the queue that was too long.
Fifteen seconds at about 95 ms per batch is a backlog of roughly 150 to 300 recogniser batches: a run of text-heavy photos.

**Change, in order of cost.** (a) For the ingest class, let queue time run to the request deadline and keep the 15 s bound for
execution only. (b) Report a call that expired in the queue as an overload of that model, not as a dead server. (c) Bound
the backlog: gate admission on recogniser rows queued, so documents slow the feed instead of failing. Raising the setting
alone is only a stopgap (60 s is the request deadline).

**Measure.** `model_call_errors{reason="deadline"}` and detector calls minus photos: both must be 0 on a document-heavy set.
**Test.** A stub model whose queue wait exceeds 15 s: one photo run and one answer.

### F4: queue, do not refuse

A permit wait ends after 4 s and the photo goes to the back of the line. `load` runs before `admit`, so each of the 483
timeouts read and hashed the file again. The client already treats an overload as "waits its turn" until its 120 s budget
ends. For ingest, wait for the permit until the request deadline less a margin (a longer `OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS`
is the config-only form; keep it short for interactive calls). In the client, cap engine calls across all API processes
below `MAX_IN_FLIGHT` (for example 96 / 8 = 12 per process) instead of 256 each. Finally, read only the header before
`admit` and the rest after it, so waiting photos do not hold whole files.

**Measure.** Overloads per photo, `decode` image count against photos, p95 arrival to answer, photos/s with 1, 8 and 16
concurrent ingest requests.

### F5: run the branches as concurrent chains

Today, in order: settle pose, detect, faces (SCRFD, then NMS on the finish pool), **ocr (detector, then contours)**, late
calls, crops plus blur (awaited), region (awaits its model), face warps plus face blur (awaited), expression warps, line
warps, renditions (started), cuts (started), signals (awaited), drop. Crops therefore wait for the text detector, and
signals and renditions, which need only the frame, start last. The header of `quality.rs` says the signals seconds
"overlap" the model calls, but `phases.rs:125-127` awaits the job after those waits and before `drop(frame)`.

**Change.** After round 1: start renditions and signals at once; then join three chains (detect to crops; faces to warp,
recogniser and expressions; OCR map to line warps). `Work` is `&mut self` throughout, so split `PhotoCalls` and `StageClock` into
per-branch handles first. Start signals and renditions early as a separate small step: it needs none of that. With OCR on,
the permit still cannot return before the text detector answers, so expect the 60 to 80 ms above, not a multiple.

**Test.** `parity_metrics` and `parity_settings`; a stub test that one slow model delays only its own branch; a cancel test. Answer
order is already fixed by `ordered` (`photo/mod.rs:658`).

### F6: the text path

Two independent options, neither free:
- **Recogniser width buckets.** Round the batch width up to a step (for example 64) so calls of different photos share a
  `ShapeKey`, and set a small delay (it is 0 today). Lines are already padded to the widest of their batch, so padding is not
  new, but outputs shift. Judge it on text accuracy, not bits.
- **Detector input size.** 1920 x 1440 is 4 times the pixels of 960 x 720. A smaller cap for photos cuts detector time, the
  F1 scratch and the F12 map together, but loses small text. Measure recall on a labelled set first.
`29_ocr_range_profiles_plan.md` rules out padding for the detector (its squeeze-excite blocks average the whole map).

### F7: CUDA wait mode

`Context::new` retains the primary context, and no crate sets a scheduling flag (`rg` for `SCHED_` and `set_blocking` finds
none). The CUDA driver API page "Primary Context Management" calls `CU_CTX_SCHED_AUTO` "the default value if the `flags`
parameter is zero, uses a heuristic based on the number of active CUDA contexts"; that this heuristic spins with fewer contexts
than cores is from memory, not verified. Every `cuStreamSynchronize` (16 lanes, 4 launch, 8 finish, up to 10 runners) could
then burn a core while waiting. cudarc 0.19.10 has `set_blocking_synchronize()`.

**Measure first.** `perf top` or `pidstat -t` by thread name during ingest: CPU in runner threads that only wait proves it.
**Then.** Blocking mode against today on photos/s, CPU-seconds and single-photo latency.

### F8: rectangle sums

Rectangle 0 is the whole frame (`branches/detect.rs:200`). A 20 MP pass runs 64 x 256 = 16,384 threads, each about 1,220
iterations with `i % w` and `i / w` on `long long` and five grey reads of three bytes. A 40-pixel box gets the same 64
blocks. `exposure_rects` then reads the same pixels again. The frame's exposure row has no reader in ingest
(`ingest_gpu_decode.py:208-211` reads only `1 + row`), and the frame's blur is stored only on items
(`ingest_objects.py:223-224`), so a photo with no box needs neither.

**Change.** One kernel for both sums; blocks in proportion to area; iterate by row with 32-bit indices; one read-back in place
of two (`rect_sums.rs:87,91`); skip rectangle 0 when there are no boxes (contract check first: `blur_sums` row 0). The first
four steps keep integers bit for bit, and `box_exposure_device` and `golden_signals` prove it.

### F9: renditions and signals

`render` loops: Lanczos from the full frame, a separate interleave launch into a second buffer, `nvjpegEncodeImage`, retrieve,
stream wait; then the placeholder, then the signals picture in its own job. In order of risk:
1. Pass the planar buffer to nvJPEG as `NVJPEG_INPUT_RGB` ("Pixel format is planar RGB", nvJPEG documentation, "JPEG
   Encoding") and drop the interleave. Confirm identical bytes.
2. Queue all encodes and wait once. This needs one encoder state per encode: "no encoding should be performed on multiple
   images with the same encode state at the same time" (same page). Each state holds device buffers.
3. Make the small pictures from the largest. This removes most full-frame reads but **changes answers**, and signals must
   keep encoded light while renditions use linear light.

## Already good

- One decode per photo; every branch reads that frame on the device. No pixel makes a round trip for model inputs.
- Round-1 calls go out together. Crops travel as rows of one call (chunks of 32), and face and line warps are one launch per
  batch.
- Launch jobs without sums hand off by event with no host wait (`gpu.rs:500-504`); frames are freed behind reader fences.
- The runner launches batch n+1 before it waits for batch n (`runner.rs:384-396`).
- The front costs little for ingest: a key goes in, and names, boxes and vectors come out (tens of KB). BYTES inputs are
  slices of the message, not copies. The per-element `to_le_bytes` packing (`response.rs`) is noise.
- HTTP/2 windows are 1 and 2 MiB on both sides, above tonic's documented default of 65,535. They matter only when a photo
  travels as bytes. No compression, which is right for JPEG and vectors.
- `box_score` masks only the box, not the map (`ocr/fill.rs:301-322`). The JPEG end walk uses `memchr`.
- Derived files are written up to 16 at a time after the permit has gone back.
- The admission semaphore is fair, so large photos are not starved.

## Correctness notes

- **Repeated photos (F3).** A busy recogniser is reported as `UNAVAILABLE`, a dead server, and causes repeated work.
- **Stale comment.** `photo/quality.rs:3-5` claims an overlap that `phases.rs:125-127` does not give.
- **Docs mismatch.** `docs/design/v080_rust/29_ocr_range_profiles_plan.md:76` says a 4032 x 3024 photo becomes 736 x 992 under
  `det_size`. With the library's plan (`min`, 736, cap 1920) the code gives 1440 x 1920. If the TensorRT range engine was tuned
  with `opt` = [736, 992], its optimum is about 3.8 times below the usual area. Whoever owns that slice should check.
- **nvJPEG order.** NVIDIA's encode example waits on the stream between the size query and the data retrieval; ours waits once
  after both (`encoder.rs:307-379`). It evidently works, and the pages I read do not state that it must.
- **Missing metric labels.** `decode` has no split by route and mixes file read, lane queue and card wait. Add both before
  judging F2 and F10.

## Not read

- Batch timing inside the TensorRT and Rust executors, and the effect of a shape change on a session (other slices).
- `FE/health.rs`, `FE/pipeline.rs` and `FE/front/repository.rs` beyond what is cited; `branches/pose.rs`,
  `branches/colour_names.rs`; the video path.
- Why the recogniser queued so long while it ran only about half of the time on average. Bursts fit the code; a queue-depth
  time series would settle it.
- HEIC decode on the card (NVDEC reads HEVC) could remove most of the CPU decode. It belongs to the decode slice, and I have
  not verified it.
- Nothing here was measured by me. All sizes marked medium or low need the stated measurement.
