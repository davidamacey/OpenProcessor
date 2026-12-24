# 05 Model families: each model's processing from input to answer

Read at `83582a63d1`. Paths are relative to the worktree; `FE` = `engine/crates/frame_engine/src`, `NN` = `engine/crates/gpu_nn/src/net/cuda`.
Nothing was run. "Evidence" means `00_evidence_example_ingest.md` (978 photos, 153 s, one A6000, loaded host). Its `compute s` is wall time on
a model's runner thread (`FE/models/metrics.rs:357-363`), not card time.

## Map

One photo: decode on a lane, all round-1 inputs resampled from the full-resolution frame on that lane, full lane wait, calls sent; then settles and
round 2 one after another; frame dropped; answers collected (`FE/photo/phases.rs:80-139, 251-272`).
Each model has one runner thread, one batcher, one stream. Calls merge only if datatype and trailing shape match (`FE/models/job.rs:85-103`).
TensorRT path: each input slice copied into the session's input, CUDA graph `[engine][finite guard][tail]` replayed, answer read, all waited for
inside `launch` (`NN/trunk/session.rs:716-746`).

| Family | Input (who makes it, launches) | Batch limit, preferred, delay | Network | Postprocess | To host |
|---|---|---|---|---|---|
| YOLO detectors | 640x640 letterbox, antialiased, 2 launches each; **no tiles**, one whole-frame pass per 20 MP photo | 16 (yolo26), 8 (plates); 4/8/16; 5 ms | TRT FP16 | decode, top-k, NMS on device | 300x6 FP32 = 7.2 KB/image |
| Pose | own 640 letterbox | 8 | `rust` only | device | 300x57 FP32 = 68 KB/image |
| SCRFD | 640x640 bilinear, whole frame. Tiles and the coarse pass exist but are off: `face_spec` leaves them at 0 (`src/services/engine_faces.py:41-53`) | 16; 4/8/16; 5 ms | TRT FP16 | cells above floor 0.3 gathered on device, decode and NMS on host | compact: at most 256 cells per score column; full: 1.0 MB/pass |
| ArcFace | 112 warp on device, one launch per call of up to 32 faces | 32; 8/16/32; 5 ms | TRT FP16 | L2 on host | 2 KB/face |
| Face mesh, blendshapes | 256 warp on device; 4,864 bytes per face built on the host and uploaded | 32 and 64; none; 2 ms | `rust` only | host projection of 146 points | 5.7 KB/face down, 4.9 KB up |
| PE frame | 336 (577 tokens), 2 launches | 32; 4/8/16/32; 2 ms | TRT FP16 | pooling and L2 on device | 4 KB, pooled vector only |
| PE crops | 224 (257 tokens), 2 launches **per crop**, from the full-resolution frame | as above | TRT FP16 | device | 4 KB/crop |
| OCR detector | sides multiples of 32; short side at least 736, long side at most 1920; not antialiased | **1**; none; 0 | TRT **FP32**, one range profile tuned for 736x992 | DB boxes on host | whole FP32 map: 9.8 MB at 1280x1920, 11.1 MB at 1440x1920 |
| OCR recogniser | 48 x W line warps, one launch per call | **16**; none; 0 | TRT **FP32**, range profile tuned for W=320 | argmax on device, CTC on host | 8 bytes per time step |

Token counts are (side/14)^2 + 1. The 112 and 168 crop encoders are optional models; the default plan uses 224.
The default crop size is `src/config/crop_encoder.py:12`.

### What the evidence says, explained from the code

**Why the recogniser's calls do not merge.** Four causes, all in the code:
1. *Key.* The width is `int(48 x widest ratio)`, clamped to 320..2048, with **no rounding** (`FE/branches/ocr/lines.rs:242-258`). Above 320 a
   call has one of 1,728 widths, and only an equal width shares a batch.
2. *Limit.* `max_batch_size: 16` equals the plan's `batch` of 16 (`src/services/engine_inference.py:217`). A photo's full chunk already fills a batch.
3. *Room.* The batcher never splits a call (`engine/crates/gpu_sched/src/batcher.rs:471-503`): a 10-row call accepts only calls of 6 rows or fewer.
4. *Delay 0*, no preferred sizes. This matters least, because a queue exists anyway.

Only the calls at the 320 floor meet each other: 987 calls became 777 batches. Then each new `(width, batch size)` pair is a **new session**
(`FE/models/trt/range.rs:594-620`), and 32 are kept. The changelog's own A6000 figures are 150 to 280 ms for a first call while contexts are still
being created and 8 to 30 ms afterwards (`CHANGELOG.md:227`). Thirty-two creations are 5 to 9 s of serial work on the one runner thread, at the
moment up to 128 photos arrive. The per-call timeout is 15 s (`FE/settings.rs:158`). That accounts for the 56 deadline errors; the timing of the
errors within the run is not in the counters, so it is an inference.

**A missed deadline re-runs the whole photo.** `CallError::Deadline` becomes `ModelServerUnavailable` (`FE/photo/calls.rs:407, 435`). Every
round-1 model shows 1,034 calls for 978 photos: 1,034 - 978 = 56, exactly the deadline count.

**Why the detector, SCRFD and PE frame run about 1.2 rows per batch.** Not a batching fault: work arrives too slowly. At 1,034 calls in 153 s
(6.8/s), a runner busy for `s` seconds finds about `1 + 6.8 s` calls next time.

| Model | ms/batch | Predicted calls/batch | Measured |
|---|---|---|---|
| yolo26_small | 38.3 | 1.26 | 1.24 |
| pe_image | 50.4 | 1.34 | 1.26 |
| scrfd | 32.5 | 1.22 | 1.20 |

Longer queue delays would only add latency. Rows per batch will grow when admission lets more photos through.

**PE crops are different**: 829 calls became 816 batches (1.02 calls per batch, 1.28 predicted). That is a batcher rule, see F8.

**What each family costs per photo** (runner seconds / 978) and the ceiling its one runner thread sets at these times:

| Model | ms per photo | Ceiling, photos/s |
|---|---|---|
| OCR detector | 79 | 13.3 per attempt |
| OCR recogniser | 75 | 13.3 |
| PE crops | 43 | 23 |
| PE frame | 42 | 24 |
| yolo26_small | 33 | 31 |
| SCRFD | 29 | 35 |
| ArcFace | 19 | 52 |
| Face mesh | 19 | 53 |
| Blendshapes | 6 | 160 |

The two OCR networks are 45 % of all runner seconds. Both runners were busy only about half of the run on average, so OCR explains the queues and
the 13/s ceiling, **not the whole of 6.4 photos/s**; admission and HEIC decode (other reviewers) own the rest.

**What the counters cannot say.** A batch near one row costs 30 to 50 ms, while PE alone was about 4.4 ms per image on 0.7.0
(`docs-site/docs/reference/performance.mdx`). Runner seconds sum to 2.2 times the run, so even sharing does not obviously explain a factor near ten.
Candidates: a card shared by ten streams plus decode, crop and JPEG work; a loaded host waking threads late; coupling through whole-context waits (F12).
A trace separates them (see "First measurements").

## Findings

| ID | Title | Where | Class | Expected gain, load shape | Confidence | Risk | Touches |
|---|---|---|---|---|---|---|---|
| F1 | OCR recogniser: unrounded widths and a 16-row cap give a new session per call and no merging across photos | `FE/branches/ocr/lines.rs:242-258`; `FE/models/trt/range.rs:594-620`; `models/paddleocr_rec_trt_uint8/config.pbtxt` | batch | 5,985 rows in 777 batches; full batches of 16 need 375 (2.1x fewer), of 64 need 94 (8x fewer). Removes most of the 2.5 s wait. Bulk photos with text | high on cause; low on the final factor | text of some lines can change with padding | Rust; engine rebuild for batches over 16; **answer change** |
| F2 | First 32 recogniser keys create contexts on the runner thread | `FE/models/trt/range.rs:361-375, 565-578` | config | 5 to 9 s stall at start gone, and with it the likely cause of 56 photos processed twice (5.7 % of the run) | high on cause | about 60 MiB, already leased; longer load | Rust only |
| F3 | Every new OCR key runs the network twice and captures a graph, even if never used again | `NN/trunk/session.rs:397-434` | launch | 8 to 30 ms (measured, idle card) down to about one pass per one-off key | high | low: same engine, same shape | Rust only |
| F4 | OCR detector: 2.5 to 2.8 MP input, batch 1, FP32, engine tuned for a shape camera photos never have | `FE/models/trt/ocr.rs:35-37`; `FE/branches/ocr/lines.rs:21-35`; `models/paddleocr_det_trt_uint8/config.pbtxt` | config, batch | the largest model by runner time. Tens of percent hoped for from the right tuning shape and batching; unmeasured | high on the mismatch; low on the gain | weight memory per profile | TRT engine rebuild; precision needs its bar |
| F5 | OCR detector map copied four times on the host, three of them on the runner thread | `FE/models/rows.rs:354-366`; `FE/models/wired.rs:483-490`; `FE/branches/mod.rs:97` | copy, host | estimated 5 to 20 ms of the 75 ms per photo | high on copies; low on ms | low, bit-identical | Rust only |
| F6 | Crops: 2 stream waits, 2 uploads and 2 launches **per crop** | `FE/kernels.rs:732-741, 665-688`; `engine/crates/gpu_frame/src/frame_pool.rs:160-165`; `FE/branches/embed.rs:192-196` | sync, launch | 32 crops: up to 64 waits and 64 launches become 0 waits and 2 launches. Milliseconds per photo; large only on crop-heavy photos | high | low if weights are unchanged | Rust for the waits; kernel change for one launch |
| F7 | On the default executor no batch overlaps the next | `FE/models/trt/detect.rs:405-431`; `FE/models/trt/faces.rs:248-290`; `FE/models/rows.rs:83-122`; `NN/trunk/session.rs:727-746` | sync | removes read-back and host time from each runner's cycle: tens of percent for a saturated runner, noise at 6.8 calls/s | high on code; low on gain | medium: shared input and arena order | Rust only |
| F8 | Batcher rounds down to a preferred size, so multi-row calls do not merge | `engine/crates/gpu_sched/src/batcher.rs:458-467, 476-478` | batch | PE crops and ArcFace: up to about 2x fewer batches once calls queue | high | low; batch size can move vectors in the last bits | Rust only |
| F9 | A photo's branches settle and launch one after another while the frame is held | `FE/photo/phases.rs:91-128, 197-220`; `FE/photo/rounds.rs:384-406` | sync | shortens the time a photo holds its permit; the detector's boxes do not wait for text, but text, crops and blur wait on each other. Needs measuring | high on order | medium: failure order and answer order | Rust only |
| F10 | OCR input more than doubles a photo's card reservation | `FE/photo/mod.rs:260-264`; `FE/photo/budget.rs:31-34, 50-54` | memory | 20 MP: 144 MB reserved against 88 MB without it, so 14 photos fit in 2048 MiB instead of 24 | high | low | Rust, or kernel |
| F11 | Bilinear shrink computes source rows nobody reads | `FE/kernels.rs:366-393` | kernel | SCRFD input: 3,648 rows computed, about 854 read (4.3x). OCR input: 2,560 of 3,648 (1.4x). Fractions of a ms | high on arithmetic | low | Rust plus kernel |
| F12 | A new OCR key and every whole-context wait hold each other up | `engine/crates/gpu_ctx_gate/src/lib.rs:12-22, 98-140`; `engine/crates/gpu_frame/src/nvjpeg/alloc.rs:127-135` | sync | could be a large part of the 30 to 50 ms batches, or noise | medium on coupling; low on size | covered by F1 to F3 | none beyond F1 to F3 |
| F13 | Expressions: network, host, upload with wait, network; both on the `rust` executor | `FE/photo/expressions.rs:112-186` | host | 25 ms runner time per photo; two host round trips | high | medium: bit parity of the projection | kernel for the projection; engines for TRT |
| F14 | Recogniser best-class read makes 2 device allocations and 2 to 3 waited pageable copies | `NN/run/best_read.rs:62-73, 91-95` | sync | under 1 ms per batch | high | low | Rust only |
| F15 | Same-size letterboxes made once per detector and pose model | `FE/photo/rounds.rs:112-144` | launch | 2 launches and 1.2 MB per extra detector; plans with several detectors only | high | low | Rust only |
| F16 | Engines tuned for the largest preferred batch, served at 1 to 5 | `FE/models/trt/needed.rs:214-221` | config | unknown. An earlier PE sweep found no setting that beat the shipped build (`docs/design/v080_rust/02_sources.md`, "PE engine pass") | high on config; low on gain | memory | TRT engine rebuild |

### F1

```rust
width: ((REC_HEIGHT as f64 * widest) as i64).min(max_width),   // lines.rs:255, one width per photo chunk
```

Better pattern: the unit of batching is a **line**, not a photo's chunk. PaddleOCR sorts by ratio only inside one image because it has one image.

Change sketch:
1. `plan_batches` rounds the width up to a step. The network makes about one time step per 8 pixels (`engine/crates/ppocr_rs/src/graph/rec.rs:111-118`),
   so a step of 8 adds at most one padded time step; 32 leaves 55 widths. Try 8, 16 and 32 by accuracy.
2. Send smaller calls (one per line, or one per width group) so the batcher can fill batches across photos.
3. Pad batch sizes up to 1, 2, 4, 8, 16 so keys repeat. With 32-pixel widths that is 275 possible keys instead of about 27,000.
4. Second profile for short lines: batch up to 64 at widths up to 512. Its largest input area equals 16 x 2048, so the output buffer does not grow.

The authors rejected bucketing because a step of **128** moved CER from 2.41 % to 3.09 % (`range.rs:44-53`). That does not decide steps of 8 to 32.
The padding is grey 128, near zero after normalisation, but attention still sees the extra steps, so outputs are **not** guaranteed identical.
Lines already depend on their batch's widest line today.

- Measure: batches, rows per batch, queue wait, distinct keys, with steps 1, 8, 16, 32 on one ingest.
- Proof: the existing reading bar (99 % of lines the same) and COCO-Text F1; bit-for-bit OCR parity rows must be re-recorded.

### F2

`ContextPool::take` creates a context when the pool is empty, and the pool starts empty (`range.rs:361-375`). At load, after the warm shapes, create
`MAX_LAZY` contexts and `give` them to the pool. The lease already covers them (`CONTEXT_BYTES`). The detector has the same pool with a cap of 64;
pre-create a smaller number there.
Also consider not failing the whole photo when only the text call timed out: today the retry repeats decode and every network.

- Measure: first 30 s of an ingest, recogniser wait and deadline errors, before and after.
- Proof: a `RangeRows` test with the fake maker that counts contexts made after load (expected 0).

### F3

A miss does a shape probe, binding, one eager pass, a wait, a capture, and then the replay. The eager pass and the capture follow NVIDIA's advice
("call `enqueueV3()` once to flush deferred updates before capturing the graph"), but capturing is optional: a context can run without a graph
(TensorRT docs, "Optimizing TensorRT Performance", "Inference with CUDA Graphs", read through a page summary).

Sketch: a third state in `ShapeSlots`, "seen once". On first use bind, `enqueue`, guard and read, with no capture. Capture on the second or third
use. The eager run then **is** the answer.

- Measure: `trt_ocr_range_device` already prints first and repeat call times.
- Proof: output of the eager run equals the replay, bit for bit, over the shapes in that test.

### F4

`det_size` never shrinks a short side above 736 and only caps the long side at 1920. So a 4032x3024 photo runs at **1440x1920** and a 5472x3648 one at
**1280x1920**. `DET_OPT` is `(736, 992)`, and its comment says that is "a 4032 x 3024 photo after `det_size`". It is not: 736x992 is what a 640x480
photo gives. The engine is tuned for a quarter to a third of the pixels bulk camera photos have.
NVIDIA describes `opt` as "the dimensions the auto-tuner will use for optimization" and notes "Some operations have tactics that only work for
`MIN=OPT=MAX`" ("Dynamic Shapes: Core Concepts", read through a page summary).

Options, cheapest first:
1. Set the tuning shape to 1440x1920, or use two ranges split by area (plan 29 section 5 already allows this). Fixed profiles for the four camera
   shapes may be faster still, but 15 fixed profiles once cost 6.1 GB of weights on a 3080 Ti (plan 29 section 2).
2. `max_batch_size` 2 to 4. Camera photos repeat a few shapes and calls waited 325 ms each. The arena grows with the batch; not for the 12 GB profile.
3. Mixed precision. Full FP16 misses the mask bar (0.889 against 0.95); keeping the sensitive layers FP32 is untested.
4. A smaller input. **Not free**: `docs/OCR.md:275-277` measured 960 finding 44 % of 16-pixel text against 98 % at 1920.

- Measure: `permodel_timing_device` at 736x992, 1280x1920 and 1440x1920 with each tuning shape, on an idle card.
- Proof: existing detector mask bar at the camera shapes.

### F5

Pinned block to `Vec<f32>`; `rows.to_vec()`; `values.iter().flat_map(|v| v.to_le_bytes()).collect()`, value by value; then bytes to `Vec<f32>` again in
`settle`. At 1440x1920 that is four times 11 MB. The card's OCR stream is idle during the first three.

Sketch, bit-identical: let `OutputTensor.data` own an `Arc<[f32]>` or build `Bytes` from the vector with a safe cast; skip `to_vec` for a one-call batch.
Later: threshold on the device and send a bit mask (346 KB). `box_score` needs the FP32 map inside boxes, so the map would then be read only when a
contour exists, which leaves photos without text at 346 KB.

- Measure: time from replay end to `Forward` return, idle host.
- Proof: `tests/ocr_*` golden boxes.

### F6

```rust
stream.copy_from_host(&buf, 0, data)?;
stream.synchronize()?;                 // frame_pool.rs:162-163, once per missing weight set
```

The cache key contains the source size, and detected boxes nearly all differ, so most crops miss twice. The wait exists so that *other* streams may read
a shared set. A set used only on this thread's stream needs no wait, because work on one stream is ordered.

1. Rust only: upload on the launch thread's stream without the wait, and keep the set private to that thread. Pack all sets of a chunk into one buffer.
2. Kernel: one horizontal and one vertical launch over a table of crops, as `ocr_warp.cu` and `faces_warp.cu` already do for lines and faces.

Vendor form of the pattern: CV-CUDA `HQResize` and `ResizeCropConvertReformat` take batches of images of different sizes in one call (seen in search
results; antialias and per-image region support not verified, and neither would be bit-identical to our filter).

- Measure: `embed_crops` stage and launch count at 1, 4, 16 and 32 crops.
- Proof: golden crop squares stay byte-identical.

### F7

`rust` sessions implement `launch` and `finish` with two pinned blocks (`NN/graph/launch.rs`). `TrtDetect`, `TrtFaces`, `TrtRows` and `RangeRows` do
not, so the trait default runs to the answer and returns `Done`. `MAX_IN_FLIGHT = 2` (`engine/crates/gpu_runtime/src/runner.rs:51`) therefore has no effect
on the default executor. PE, plate and OCR forwards lack the split on **both** executors.

Sketch: give `TrunkSession` the `launch_from_device`, `wait` and `land` of `CapturedSession`, a second read-back block and per-batch guard flags (the
flags buffer is overwritten by the next replay, so its copy must be queued before it). Start with detector, SCRFD and PE.

- Measure: `gpu_nn` two-batch benchmark; ingest only after F1 to F5, since it cannot show while runners idle.
- Proof: the `rust` executor's launch tests, run over a fake trunk.

### F8

With sizes 4, 8, 16, 32 and one queued 5-row call, `preferred_or_cap` returns 4 and the room is 0. With two 5-row calls (10 rows) it returns 8; the first
takes 5 and the second does not fit in 3. Two crop calls of five rows never share a batch although 32 rows are allowed.

Sketch: use the preferred size only to decide **when** to send; fill up to `max_batch` in `take`. Every size from 1 to the maximum already has a graph.

- Proof: a `BatcherCore` test, two 5-row items, one batch of 10. It fails today.

### F9

Order of awaits: pose, detector, faces, text boxes; then crops with blur and exposure (waited before the crop calls go out, `rounds.rs:384-406`); then face
warps, expression warps, line warps. Face embedding waits for text boxes (`ocr_detect` 388 ms per photo); line warps wait for the crop launch.

Sketch: run each branch as its own chain in one `tokio` `JoinSet`, or at least settle whichever detector answers first. Put the blur and exposure sums in
their own launch job after the crop squares, so the crop job hands off by event (`FE/engine/gpu.rs:500-507` allows this only without sums).

- Measure: time from decode end to frame drop per photo.
- Proof: the `photo/tests*` fakes, with answers released in different orders.

### F10

The reservation is `frame + rows x widest output x 12`. At 5472x3648: 60 MB + 3,648 x 1,920 x 12 = 84 MB. With 640 as the widest output the scratch is 28 MB.
A wider rendition in the plan would raise the "without" figure too. Fixes: hold only the rows the filter reads (F11), run the vertical pass first, or
process the OCR input in bands.

### F12

A capture waits until no whole-context call runs, and whole-context calls wait for a waiting capture. nvJPEG's free callback waits for the **whole context**, and
the gate's own notes say this happens on every decode. So a decode can wait for all model streams, a new OCR key waits for that decode, and later decodes wait
for the capture. F1 to F3 remove most captures. The decode side belongs to the decode reviewer.

## First measurements (they decide the order)

1. **Nsight Systems trace of 30 s of steady ingest on a quiet host.** Card time against wait time per model, `cuCtxSynchronize`, graph captures. It explains the
   30 to 50 ms batches, which no reading can.
2. The same 978 files with the text branch off. The difference is the real price of OCR.
3. `permodel_timing_device` per family at batch 1, 8, 16, idle card: the floor for each row above.
4. Add counters: `RangeRows` never records shape loads. `op_frame_engine_model_shape_loads` is fed only by the `rust` executor
   (`FE/models/device.rs:245-265`), so the default executor's costliest event is invisible.

Suggested order: F2, F3, F5, F8 (Rust only, no intended answer change); then F1 and F4 with their accuracy bars; then F6, F7, F9, F10.

On 5 to 10x: F1 can plausibly give that for the **recogniser**. No finding here gives it for a whole photo: PE alone costs about 4.2 ms per frame and 2.1 to 2.3 ms per
crop of card time (`docs/design/v080_rust/02_sources.md`, section A). From 6.4 photos/s, 0.7.0's 27 to 48 photos/s on 20 MP photos is a realistic target for
engine and admission work together.

## Already good

- One decode; every crop, face and line is cut from the full-resolution frame on the card.
- YOLO decode and NMS run on the device; 7.2 KB per image comes back.
- Face and line warps are one launch per batch; launches without sums hand off by event.
- The recogniser's argmax is on the device: 18,712 classes per step never cross the bus.
- Encoders return the pooled, normalised vector only.
- SCRFD reads only cells above the floor when the manifest offers one (the converter writes 0.3 and ingest asks at 0.5).
- One arena per range engine; contexts are reused after eviction.

## Differences between the executors

- Overlap of batches: `rust` detectors and faces yes, TensorRT no (F7).
- A new recogniser width captures every batch size on `rust` (`engine/crates/ppocr_rs/src/exec/device/captured.rs:212-245`), one on TensorRT.
- Pose, face mesh, blendshapes and text towers run on `rust` only.

## Correctness notes

- `FE/models/trt/ocr.rs:35-37`: the comment on `DET_OPT` is wrong (F4).
- `docs/OCR.md:56, 73` still say the detector input is at most 960; line 275 and the code say 1920.
- `docs/OCR.md` says the recogniser's argmax is "in the graph"; on the current executor it is our kernel after the graph.
- `FE/models/config.rs:153-171` says an overflowing FP16 batch is rerun in FP32; the code fails it with `fp16_non_finite`.
- `FE/models/wired.rs:301-305` says the batcher counts calls, not rows; it counts rows.
- Not speed: with one 640 pass on a 5472-pixel frame, a face must be about 8.5 times larger than SCRFD's smallest to be found. Tiling exists but is off.

## Not read

- Kernel bodies of `gpu_nn` and `ppocr_rs`; `yolors` segmentation and OBB tails beyond their outputs (masks come back as full-size bit masks per kept row;
  no ingest plan uses them); `vit_rs` text towers, MobileCLIP and `cct` beyond their session wrappers.
- The video path; the Triton `optimization` fields still in some configs.
- The installed `model.json` files, so whether the example install's SCRFD manifest carries the floor is unconfirmed.
- No Paddle or NVIDIA page was read in full; quotes come from page summaries.
