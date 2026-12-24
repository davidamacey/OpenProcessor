# 08. Design: faster text reading (OCR)

Tree read: `int/v080` at `83582a63d1`. Read only: no build, test, GPU or docker run. All upstream pages read 24 Dec 2026.
Paths: `FE` = `engine/crates/frame_engine/src`, `NN` = `engine/crates/gpu_nn/src/net/cuda`, `RT` = `engine/crates/gpu_runtime/src`.
Findings such as R1, E4, F3 are those of files 02, 03, 04 and 05 in this folder; they are not argued again here.

**Short answer.** The network is not the slow part of the recogniser. On an idle A6000 the FP32 recogniser engine read 16 lines at
width 320 in **9.2 ms** (0.58 ms a line; `.claude/work/v8-permodel-results.md`, table "PP-OCR recogniser 48x320", 11 Dec). The example
ingest paid **94.9 ms a batch and 12.3 ms a line** (`00_evidence_example_ingest.md`), on a loaded host. The difference is new
shapes, small batches and waiting, and those can be removed in Rust. The detector is different: about 33 ms of its 75 ms is
expected to be real network time (estimate in D3), so Rust alone does not give it 5x.

| | Example run | Expected after the Rust-only steps | Basis |
|---|---|---|---|
| Recogniser runner time, 978 photos | 73.7 s | 4 to 20 s | about 420 batches (5,985 rows at 14.2) x 9.2 ms idle or x 40 ms with the loaded-host floor of 03 E2 |
| Detector runner time | 77.7 s | about 60 to 70 s | 56 repeated photos gone (5 %), host passes gone (D3); the rest **needs measuring** |
| Photos repeated for a deadline | 56 | 0 | D5 |

After this the **detector is the slowest text step**, and its remaining lever is FP16 (D3.1), an engine build and an owner decision.

## What happens to one photo's text today

1. The detector's input size is chosen: short side raised to 736, long side capped at 1920, both rounded to 32 (`FE/branches/ocr/lines.rs:21-35`, `FE/branches/ocr/mod.rs:69`). A 4032x3024 photo gives 1440x1920, a 6000x4000 or 5472x3648 photo 1280x1920. The decode job writes this input.
2. The detector runs at batch 1, FP32. The camera sizes above are in the warm list (`FE/engine/native.rs:322-365`), so they replay a prepared graph. **Correction to 03 E4(b) and 05:** a new-shape cost explains the detector's time only for region cuts, panoramas and odd sizes, not for normal camera photos.
3. The runner thread copies the whole map twice more: `rows.to_vec()` and floats to bytes (`FE/models/rows.rs:364-366`).
4. A job on the finish pool turns bytes back to floats (`FE/branches/mod.rs:97`), builds a mask (`FE/branches/ocr/db.rs:46-47`), copies the mask into a padded image and scans it pixel by pixel (`FE/branches/ocr/contours.rs:109`), scores, unclips and orders the boxes (`FE/branches/ocr/mod.rs:116`; called at `FE/photo/text.rs:99-108`). Stage `ocr_boxes`: 22 ms a photo, with the decoded frame still held.
5. The photo's lines are sorted by width/height and cut into calls of up to 16, each as wide as its widest line, at least 320, at most 2048, **not rounded** (`FE/branches/ocr/lines.rs:242-258`).
6. The crops are warped **on the card** from the full-size frame, one launch per call, straight into the call's input (`FE/branches/ocr/warp.rs:141-165`). Three small allocations and uploads per call. Stage `ocr_crops`: 2.7 ms.
7. The frame is released (`FE/photo/phases.rs:128`). The recogniser wait does not hold it.
8. The batcher joins calls whose input shape is **exactly equal** (`ShapeKey`, `FE/models/job.rs:85-103`). Two photos share a batch only when their widest lines agree to the pixel, or both are 320.
9. If (width, rows) is not prepared, the runner creates or takes a context, runs an eager pass, waits, captures a graph and runs again (`FE/models/trt/range.rs:594-620`, `NN/trunk/session.rs:415-432`). Only width 320 is prepared, at each batch 1 to 16.
10. The best class per step is computed outside the graph and read with two or three blocking copies (`NN/run/best_read.rs:62-94`).
11. The finished batch is answered only after the **next** batch has run (`RT/unit.rs:79-94`, `RT/runner.rs:384-396`).
12. The answers are decoded to text (`FE/photo/text.rs:197`). If queue plus run passed 15 s, the call fails (`FE/models/in_process.rs:231-232`) and the **whole photo is processed again** (`src/clients/frame_engine.py:364-379`).

**How often step 9 is hit.** The engine's own counter is not wired on TensorRT (D0). A simulation answers it for public text: COCO-Text v1.3
(65,581 lines on 18,646 photos; legible word boxes joined into lines by a simple gap rule), today's rule, runs of 1,000 photos, cap of 32 lazy keys:

| Photos waiting together | Batches | Batches not at width 320 | Of those, not prepared |
|---|---|---|---|
| 8 | 366 | 125 | 122 |
| 32 | 329 | 126 | 124 |
| 128 | 313 | 123 | 122 |

So **about 98 % of batches off width 320 are new shapes, and 34 to 39 % of all batches are**. The cache of 32 almost never helps, because
the key is a pixel-exact width times a row count. Limits of this number: joined word boxes are not detector boxes; dense documents have longer lines.

## Upstream behaviour

**Recogniser, PaddleOCR 2.x** ([predict_rec.py, release/2.7](https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/release/2.7/tools/infer/predict_rec.py)):
- `indices = np.argsort(np.array(width_list))` (:448): sorted by ratio, across all crops given.
- `batch_num = self.rec_batch_num` (:450); the default is 6, the shape default `3, 48, 320` ([utility.py](https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/release/2.7/tools/infer/utility.py)).
- `max_wh_ratio = imgW / imgH` then `max(max_wh_ratio, wh_ratio)` (:465-470); `imgW = int((imgH * max_wh_ratio))` (:196); zeros on the right (:218). No rounding of the width.

**Recogniser, PaddleOCR 3.x** ([PaddleX processors.py, release/3.3](https://raw.githubusercontent.com/PaddlePaddle/PaddleX/release/3.3/paddlex/inference/models/text_recognition/processors.py)):
- Each line is resized **alone**: its own `max(320/48, own ratio)` (:74-78), `resized_w = int(math.ceil(imgH * ratio))` capped at its own width (:53-55), `max_imgW = 3200` (:38).
- Only then are the lines of a batch padded with zeros to the widest (`__pad_imgs`, :308, :340). **A line's pixels no longer depend on its batch; only the padding on its right does.**
- [OCR.yaml](https://raw.githubusercontent.com/PaddlePaddle/PaddleX/release/3.3/paddlex/configs/pipelines/OCR.yaml): recogniser `batch_size: 6`; detector `limit_side_len: 64`, `limit_type: min`, `max_side_limit: 4000`.
- Sorting is per photo; the pipeline carries the comment "TODO: Process all sub-images in the batch together" ([pipeline.py](https://raw.githubusercontent.com/PaddlePaddle/PaddleX/develop/paddlex/inference/pipelines/ocr/pipeline.py)).

**The model's own file** ([PP-OCRv6_medium_rec_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx), `inference.yml`): TensorRT shapes min 1x3x48x160, opt 1x3x48x320, max 8x3x48x3200. Detector ([PP-OCRv6_medium_det_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_onnx)): 32 / 736 / 4000, batch 1; thresholds 0.2 / 0.45 / 1.4, which are ours.

**TensorRT** ([Optimizing TensorRT Performance](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html)):
- "After the IExecutionContext switches to a new optimization profile or the shapes of the input bindings change, TensorRT must recompute the tensor shapes throughout the network and recompute the resources needed by some tactics [...] the first enqueueV3() call after a shape/profile change can be longer".
- "run one representative warm-up inference for each shape off the request path before sending live traffic to that context".
- "Graphs captured with TensorRT are specific to the input size and the state of the execution context"; "Use one execution context per captured graph", sharing activation memory through `kUSER_MANAGED`. The engine already does the second.
- [Dynamic Shapes: Core Concepts](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/dynamic-shapes-basics.html): "Some operations have tactics that only work for MIN=OPT=MAX, so when these values differ, the tactic is disabled."

What this means: a small fixed set of shapes, each with its own context, prepared at load, is the documented pattern. A graph per one-off shape is not.

## Design

### D0. Make it measurable first (Rust only, no answer change)

- `CountedSessions` and the counters `op_frame_engine_model_shape_loads` and its seconds are fed only by the `rust` executor (`FE/models/device.rs:256`, `FE/models/device/counted.rs`). Give `RangeRows` the same two counters and add to them in the lazy branch of `session` (`FE/models/trt/range.rs:594`).
- Add a counter of recogniser batches by width bucket and by size class. Labels come from fixed lists, so there are at most 8 x 5 series.
- Test: `FE/models/trt/range/tests.rs`, extend `a_new_width_is_made_at_the_batch_asked_alone...` to assert the counter reads 2; the exposition test is the one at `FE/models/device.rs:856-864`.

### D1. Width buckets, with each line resized by its own width

**The rule, exactly.** For a line of ratio `r` (after the quarter turn of a tall box):

1. `own(r) = min(int(48 * max(320/48, r)), 2048)`: the width upstream would give the line if it were read alone.
2. `bucket(r)` = the smallest edge that is `>= own(r)`, edges **320, 384, 480, 608, 768, 1024, 1408, 2048**.
3. Group the photo's lines **by bucket first**. Inside a bucket keep the stable sort by ratio and cut into calls of at most `spec.batch` (16) lines.
4. The call's width is the bucket edge.
5. The width a line is resized to is `min(ceil(48 * r), own(r))`. **It is computed from the line's own width, never from the bucket edge and never from the widest line of the call.** The rest of the row, up to the edge, is padding.

Mistakes to avoid: cutting into 16s first and rounding afterwards (pads narrow lines to a wide neighbour); passing the bucket edge to `resized_width` (changes the pixels of lines near `own`); adding a bucket under 320 (upstream has the 320 floor; upstream's whole batching recipe, floor included, gained +0.018 character accuracy on word crops over one unpadded call per crop, `docs/OCR.md:273`).

**Code.** `FE/branches/ocr/lines.rs`:
```rust
pub const WIDTH_EDGES: [i64; 8] = [320, 384, 480, 608, 768, 1024, 1408, 2048];
/// The width the line has when read alone (PaddleX `OCRReisizeNormImg`).
pub fn own_width(ratio: f64) -> i64;
/// The smallest edge at or above `own`; `own` is never above the last edge.
pub fn bucket_width(own: i64) -> i64;
pub fn plan_batches(ratios: &[f64], batch: usize) -> Vec<Batch>;   // Batch.width is an edge
pub fn resized_width(ratio: f64) -> i64;                           // no batch width argument
```
`line_batches` (`FE/branches/ocr/mod.rs:200`) calls these; `REC_MAX_WIDTH` becomes the last edge. `ShapeKey` and the batcher do **not** change: equal edges now give equal keys across photos, and `take` (`engine/crates/gpu_sched/src/batcher.rs:471-503`) fills to 16. The other caller is `FE/models/executor.rs` (its served-shape test).

**Batch cap:** 16, the engine's maximum. No rebuild.

**Simulated effect** (same COCO-Text lines, 8,000 photos; "row area" is width x rows sent, in millions):

| Edges | Rows/batch, 32 waiting | Rows/batch, 128 waiting | Row area, 128 waiting | Mean extra padding |
|---|---|---|---|---|
| today's rule | 10.95 | 11.49 | 9.77 | n/a |
| 320 480 640 960 1408 2048 (6) | 12.44 | 14.58 | 9.43 | 1.7 % |
| **the 8 above** | 11.44 | 14.21 | 9.35 | 0.9 % |
| 320 400 480 576 704 864 1056 1280 1600 2048 (10) | 11.44 | 14.02 | 9.35 | 0.8 % |

- 94.9 % of these lines have `own = 320`; 1.4 % need more than 608.
- The gain in batch count is modest (1.2x here; from the 7.70 rows measured in the example to about 14, 1.8x). **The large gain is that the 34 to 39 % of batches that were new shapes become prepared ones (D2).**
- With few photos waiting (8), the 8-edge rule makes 10 % *more* batches than today (1.14 calls a photo against 1.02). They are all prepared batches, so this is still a win, but it is why 6 edges is the fallback to test.

**Do answers change?** Yes, by padding and by `resized_width`. The recogniser attends over the whole width, so padding can move an answer. Why it stays inside upstream's behaviour:
- A line gets at most 1.27x its own width up to 768 and 1.45x above. Every line narrower than about 250 px already gets more than that from upstream's own 320 floor.
- Upstream pads a line to any wider neighbour in its batch, with no limit on the difference. Grouping by bucket is tighter than that, and tighter than today's rule on photos of mixed lines.
- **Warning on record:** the engine's own docs cite an outside project where a 128 px width step raised the character error rate from 2.41 % to 3.09 % (trtutils PR 285, as cited in `FE/models/trt/range.rs:44-53`; I did not open the original). The edges here are as fine as 64 px at the narrow end, where most lines above 320 are, but wider at the top. That is why this must be judged on ground truth before it is the default.

**Tests and bars.** Unit: `lines_are_batched_narrowest_first_and_padded_to_the_widest` (`lines.rs`) is rewritten; new cases: a line at exactly an edge, one pixel above it, ratio above 2048/48, narrow and wide lines in one photo never sharing a call, `resized_width` equal for a line alone and in company. `FE/branches/ocr/tests.rs` `lines_are_warped_in_batches...`: its third line is 480 wide and stays 480. `frame_engine/tests/golden_ocr.rs`: the batch cases of `golden/ocr_lines.json` are written by `scripts/codegen/frame_engine_text_goldens.py`; change that spec in the same commit. `frame_engine/tests/ocr_served_shapes.rs` (356 and 1488 become 384 and 2048).
Accuracy: `scripts/bench/ocr_precision_accuracy.py` `prep-crops` / `score-crops` (SVT + ICDAR 2013) and `prep-lines` / `score-photos` (COCO-Text), new rule against today's; accept when word accuracy and character error rate keep 0.99 of today's score, the bar of `contracts/json/precision_accuracy.json`. SVT and ICDAR crops are mostly under 320 wide, so **the COCO-Text line run is the one that tests this change**, and lines with `own > 320` must be reported on their own.

### D2. A fixed set of prepared shapes, made at load

**The rule, exactly.**
1. Row counts are run in classes: a batch of `n` rows runs on the smallest class `c >= n`. Classes are **1, 2, 4, 8, 16** for edges up to 608 and **1, 4, 16** for wider ones: 4x5 + 4x3 = **32 prepared contexts**.
2. The `c - n` spare rows hold whatever the input buffer last held. They are never cleared and **their answers are never read**: only the first `n` rows go to the host. With the FP16 guard, a flag on row `>= n` is ignored; if it were not, an old bad row would fail a healthy call.
3. A key outside the set (another caller, a detector region cut) uses the lazy path of point 5.
4. All prepared contexts are bound, run once and captured before the model reports ready.
5. **Lazy path: answer first, capture later.** First use: bind, enqueue, guard, read, and **return that result**; no synchronize, no capture. Capture on the second use, replay from the third.

**Why not one context whose shape is changed per batch?** It is legal, but pays the documented shape recompute and a launch per kernel each time instead of one graph launch. **Why not keep all 16 batch sizes?** 8 x 16 = 128 contexts.

**Code.**
- `NN/trunk/session.rs`: `TrunkLoad.only_batch: Option<usize>` (:116) becomes `batches: BatchSizes { All, These(Vec<usize>) }`; `batch_sizes` (:760) returns the sorted list; the capture loop (:393-436) walks it. New entry `run_best_padded(key, rows, parts, columns)`. Today `expect_total(parts, input_bytes(key))` (:626) demands exactly the class's bytes; here it must demand exactly `rows` rows and `rows <= class`. Keep the strict check for every other caller.
- `FE/models/trt/range.rs`: `MakeShape::make(hw, &BatchSizes)` (:537); `RangeRows` picks the class before the slot lookup; `max_contexts` (:267) becomes the sum of the warm classes + lazy cap + 1. `RangeRows::rows` and `best_rows` cut the answer to `n`.
- `FE/models/trt/ocr.rs`: the recogniser's warm list = `lines::WIDTH_EDGES` with their classes, from the one constant. **Do not add the edges to `default_ocr_shapes()`** (`FE/engine/native.rs:351`): the `rust` executor lowers every shape on that list at about 0.7 s each.
- The "a call is never run at a near shape" docs in `range.rs` and `ppocr_rs/src/buckets.rs:76-131` stay true for the detector and must say why the recogniser differs.

**Memory.** Recogniser contexts leased today: 16 + 32 + 1 = 49 at 4 MiB = 196 MiB (`range.rs:81, 267`). With a lazy cap of 8: 32 + 8 + 1 = 41 = 164 MiB. No growth; scratch and weights unchanged.

**Load time.** One context costs 170 to 330 ms (plan 29 section 3.5): 32 make 5 to 11 s, against 3 to 5 s today for 16. In exchange the 5 to 11 s that the first 32 lazy keys cost **during** an ingest go away. TensorRT allows several threads to create contexts on one engine but does not lock allocator calls ([How TensorRT Works](https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html)); do it serially first.

**Do answers change?** Padding rows do not change a row's own computation in principle, but a kernel can round differently at another batch size; that is already so today, since batch size depends on load. Judge: `frame_engine/tests/trt_ocr_range_device.rs` with 3 rows alone and 3 rows in class 4 with stale data in row 4: same text.

**Tests without a card.** `FE/models/trt/range/tests.rs`: the fake maker records sizes. New: `the_recogniser_makes_its_edges_and_classes_at_load`; `eleven_rows_run_on_sixteen_and_answer_eleven`; `a_flag_on_a_spare_row_is_ignored`; `a_new_key_is_answered_by_its_first_pass_and_captured_on_its_second`. Rewrite `the_recognisers_lazy_cap...` and `the_recognisers_lease...`. `engine/crates/gpu_nn/tests/trunk.rs` (fake trunk): count enqueues and captures per key; one enqueue on first use.

**Effect.** For the recogniser, a miss (context work, eager pass, wait, capture, second pass) becomes one launch for more than a third of batches. For the detector, a one-off cut runs once instead of twice.

### D3. Text detector

Expected network time at 1440x1920, FP32: 11.05 ms at 960x960 on an idle A6000 (`v8-permodel-results.md`) x 3.0 for the area = **about 33 ms** (FP16: 6.90 x 3.0 = 21 ms). Measured in the example: 75.2 ms on a loaded host. The other 40 ms is host copies, waiting and possibly a range engine tuned at a quarter of the area. It **needs splitting by measurement** (Open question 3).

**D3.1 FP16: the best single lever, an owner decision.**
- Why FP32 today: `auto` follows an *agreement* bar, not an accuracy bar. The FP16 mask overlaps the FP32 mask by 0.889 at worst against 0.95 (`FE/models/rows_precision.rs`, `engine/kernels/precision_bars.toml:21-46`). That mask is cut at **0.3**, while the product cuts at **0.2** (`src/services/engine_inference.py:212-230`).
- Against ground truth FP16 loses nothing (`contracts/json/precision_accuracy.json`, 11 Dec, TensorRT engines):

| Network | Score | FP32 | FP16 | Kept |
|---|---|---|---|---|
| Detector | line score, 400 COCO-Text photos | 0.5426 | 0.5431 | 100.1 % |
| Recogniser | word accuracy, 1,742 SVT + ICDAR 2013 crops | 0.9564 | 0.9569 | 100.1 % |
| Recogniser | character error rate | 0.0112 | 0.0111 | better |

- Speed at FP16, idle A6000: 5.36 to 3.41 ms at 640x640 and 11.05 to 6.90 ms at 960x960, **1.6x**. The recogniser was never timed at FP16 on TensorRT.
- Gap in the evidence: COCO photos are small, so no map of 1440x1920 was judged. Before switching, run `score-photos` at both precisions on public high-resolution photos with text.
- **No export change is needed:** `OP_FRAME_ENGINE_OCR_PRECISION=fp16` already builds and serves FP16 range engines with the guard (`FE/models/config.rs:24, 168`; plan 29 line 223). It is an engine build per install. The same setting also covers the plate reader, already FP16.
- If the owner agrees: replace the `[ocr_det]` and `[ocr_rec]` agreement bars by the truth-based 0.99 bar, and `auto_fp32_reason` returns `None` for both. If full FP16 fails on large photos, keep the failing layers FP32 through the export's `AUTOCAST_EXCLUDE` (`export/trt/build_engines.py`, `autocast_for`).

**D3.2 Input size: keep it.** 1920 is already below upstream 3.x (cap 4000); upstream 2.x's 960 is the only smaller default. The cost of going down is measured: long side 960 finds 44 % of 16 px text and 10 % of 12 px text, against 98 % and 79 % at 1920 on 12 to 22 MP photos (`docs/OCR.md`). 960 would be about 4x less work, so it could be an *owner-chosen* "fast text" profile, never a silent default. Plan 32's 1536 option saves memory and has no accuracy number yet.

**D3.3 Batching equal photos: not now.** The engine allows batch 1. Batch 2 needs a rebuild and roughly doubles the 1,152 MB scratch at the maximum shape. At 2.8 megapixels one photo already fills the card's compute, so I expect little; it would mostly share the per-batch waiting. Revisit after Open question 3.

**D3.4 Tuned shape.** `DET_OPT` is 736x992 and its comment calls that a 4032x3024 photo after `det_size` (`FE/models/trt/ocr.rs:35-37`; plan 29 line 76 repeats it). Such a photo gives 1440x1920. Fix the comment now; change the value only with the next rebuild and only if Open question 4 shows a gain, because small region cuts use the same engine.

**D3.5 Host side (Rust only, boxes bit-identical).**
1. One owned map from the read to the boxes. `OcrDetForward` moves its `Vec<f32>` into the output instead of `to_vec()` + `fp32()` (`FE/models/rows.rs:353-366`): `OutputTensor.data` stays `Bytes` (`engine/crates/gpu_frame/src/model_calls.rs:91`), made with `Bytes::from_owner` over the owned `Vec<f32>`; the reader borrows it as `&[f32]` through a checked, aligned cast (`bytemuck::try_cast_slice`) and falls back to today's conversion when the bytes are not aligned. `from_owner` needs a small wrapper type with `AsRef<[u8]>`; `bytes` 1.12.2 and `bytemuck` 1.25.2 are already in `engine/Cargo.lock`, but `bytemuck` only through other crates, so it needs a line in `Cargo.toml`. Removes a copy and a conversion on the **runner thread**, and one conversion in the finish job (`FE/branches/mod.rs:97`).
2. Threshold straight into the scan's padded `i8` image: `find_contours_above(pred: &[f32], thresh: f32, w, h)` replaces mask, copy and pad. The compare stays `v > thresh as f32`; NaN gives 0, as now.
3. In the scan, skip runs of equal bytes 16 at a time. Most of a photo's map is empty. Contour order and points must not change.
4. Tests: `golden/ocr_db.json` through `golden_ocr.rs` (unchanged goldens are the proof), and a random-mask test of new scan against old in `contours.rs` before the old one is deleted.

Expected: a few ms a photo off the runner, and most of the 22 ms of `ocr_boxes`, during which the frame permit is held. Threshold on the card and a bit mask to the host (346 KB instead of 11 MB at 1440x1920) is a later kernel task; the full map is still needed to score boxes when there are any.

### D4. Line crops: already right, one small clean-up

They are made on the card, a whole call per launch, from the full-size frame; there is no host crop to remove. Three allocations and three uploads per call (`FE/branches/ocr/warp.rs:141-165`) can be one: lay maps, widths and taps of **all** calls of the launch job in one aligned block and pass offsets. 48 bytes a line, so 2 KB for a typical photo. No kernel change. Test: `FE/branches/ocr/warp_tests.rs`, offsets and alignment. Stage cost today is 2.7 ms of a 3.1 s wait: do it last. One launch for all widths needs a per-line destination offset in `ocr_warp.cu` (kernel builder) and is not worth it alone.

### D5. Deadlines: queueing must not repeat a photo

**What is wrong.** 15 s covers queue plus run (`FE/models/in_process.rs:231-232`, `FE/settings.rs:158`). With a mean wait of 2.5 s and a long tail, 56 calls passed it, and 56 photos were decoded, detected, embedded and read again, adding 6 % load exactly when the engine was behind. **Changing the error code does not help:** the client also retries an overload with the whole photo (`frame_engine.py:364-379`).

**The rule, exactly.**
1. Waiting in the queue is bounded only by the **request** deadline (60 s).
2. `call_timeout` (15 s) starts when the batch holding the call **starts to run**. It then catches a hung card, which is its real purpose.
3. **New photos wait at the door, not after the work.** While the recogniser's backlog (rows queued plus running) is above a limit, a photo whose plan has `ocr` waits in `PhotoFlow::admit` (`FE/photo/mod.rs:383`) **before** decode and before the memory budget. Photos already decoded always go on. A wait that reaches the budget wait limit (4 s) ends as today's overload: nothing was decoded, so the retry is cheap.
4. A photo is never answered without its text because of load: the project stores a photo whole or not at all.

**Code.** `Flight` (`FE/models/job.rs:218`) gets `started: OnceLock<Instant>`, set for each job at the top of `WiredModel::launch` and `run` (`FE/models/wired.rs`). The waiter in `in_process.rs`:
```rust
loop {
    let limit = match flight.started() {
        Some(at) => min(at + per_call, deadline),
        None => min(Instant::now() + per_call, deadline),
    };
    match timeout_at(limit, &mut answer).await {
        Ok(reply) => return reply,
        Err(_) if limit < deadline && flight.started().is_none_or(|at| at + per_call > Instant::now()) => continue,
        Err(_) => return Err(CallError::Deadline),
    }
}
```
A split batch marks each piece when that piece starts. The backlog is an atomic row count per model, up at submit and down when the job finishes **or is dropped** (the `Drop` of `InferJob`, or a cancelled call leaks and closes the gate for good).

**Limit:** start at 512 rows (32 full batches; 3 s at today's 95 ms, under 1.5 s after D1 and D2). Photos already past the gate can add up to `max_in_flight` x their lines on top. Make it a setting, documented in `src/config/env_catalog.toml`.

**Tests without a card.** With paused tokio time and the stub model: a call queued 20 s and run 1 s is answered, once; a call that runs 16 s fails with `Deadline`; a call queued 61 s fails with `Deadline`. `FE/photo/` tests: with the backlog above the limit a photo with `ocr` records no `Decode` event and one without `ocr` passes; the count returns to 0 after a cancelled call. Client: no change.

### D6. Recogniser read and runner (supports D1 and D2)

- **R2 first:** in `UnitRunner::launch` (`RT/unit.rs:208`), after each `launch_unit`, answer units from the front while the front stage is `Settled`. Order is kept, since only the front is answered. An `OutOfMemory` or `Refused` attempt goes through `resolve` as now, which settles what flies first. `runner.rs:384-396` then sees a smaller `in_flight`; check its `record_exec` accounting. Effect: about one batch time (95 ms recogniser, 75 ms detector) off every call that has another behind it. Test: `RT/unit.rs` tests, a `Done` unit is answered before the next launch begins; existing order and OOM tests stay as they are.
- **Best-class read** (`NN/run/best_read.rs:62-94`): allocate index and value buffers once per range engine at 16 x 256 rows; put the arg-max launch inside the captured graph after the guard; read index, value and flags as one pinned block with one wait. Same kernel, same bytes. Under 1 ms on a quiet card, more under load where each wait has a price (03 E2). Judge: `gpu_nn/tests/gpu/trunk.rs:543-605`.
- **Docs that are wrong today:** `docs/OCR.md:257` and the model's `config.pbtxt` say the arg-max is in the engine graph; the built engine returns `[16, 256, 18710]` probabilities (306 MB). Correct the text now; the graph change is in step C below.

## Order of work

**A. Rust only, safe to write now without a build** (compile and test when the host is free):

| # | Change | Unit tests to extend | Answers change |
|---|---|---|---|
| 1 | D6 R2, answer finished batches at once; D0 counters | `RT/unit.rs`, `FE/models/device.rs`, `range/tests.rs` | no |
| 2 | D1 buckets and own-width rule | `lines.rs`, `branches/ocr/tests.rs`, `golden_ocr.rs`, `ocr_served_shapes.rs`, `photo/text_tests.rs` | **yes: truth-based run before default** |
| 3 | D2 prepared set, size classes, answer-first lazy path | `range/tests.rs`, `gpu_nn/tests/trunk.rs` | no (same text; device check) |
| 4 | D5 deadline split and backlog gate | in-process tests, `photo/` tests, `settings.rs` tests | no |
| 5 | D3.5 one-copy map and one-pass scan; D3.4 comment | `golden_ocr.rs`, `contours.rs`, `rows.rs` | no |
| 6 | D6 best-class read in the graph; D4 one upload | `gpu_nn/tests/gpu/trunk.rs`, `warp_tests.rs` | no |

2 and 3 ship **together**: buckets without prepared shapes still miss at first; prepared shapes without buckets are never hit. 1 and 4 are independent. All of these can be judged with the engines already built.

**B. Needs the kernel builder:** none is required. Optional later: threshold and bit mask on the card (D3.5); one warp launch for all widths (D4).

**C. Needs an engine build:**
- *Setting only, no export change:* FP16 for both OCR networks (D3.1), after the owner decides and the large-photo score is in.
- *Batch with the other export changes, one rebuild for all:* arg-max in the recogniser graph (drops the 306 MB output; 03 R9); detector tuned at 1440x1920 if question 4 says so; a second recogniser profile of up to 64 rows at width 512 or less (64 x 512 is the same area as today's 16 x 2048, so scratch should not grow; **needs measuring**); fixed-width profiles for the 8 edges, which would allow the MIN=OPT=MAX tactics. The last two only if the recogniser is still a limit after A.

**What not to expect.** The two OCR networks are 45 % of all runner seconds in the example, and their runners were about half busy. Text reading can get several times faster; that alone does not make a whole photo 5x faster.

## Open questions that need a measurement

1. **Miss rate and miss cost on TensorRT.** With D0 wired: `shape_loads` and its seconds over the same 978-photo ingest. Prediction from the simulation: about 290 of 777 recogniser batches.
2. **Accuracy of D1.** COCO-Text lines and SVT + ICDAR crops, word accuracy and character error rate: today's rule, 6, 8 and 10 edges, with lines wider than 320 reported alone. Pick the coarsest set that keeps 0.99.
3. **Where the detector's 75 ms goes.** Idle card, one 4032x3024 photo repeated: time of graph launch to event, map read, `to_vec`, `fp32()`, each apart; then again under the ingest load. Expected graph time: about 33 ms.
4. **Detector tuned shape.** `permodel_timing_device`-style replay at 1440x1920, 1280x1920 and 736x992 on engines tuned at 736x992 and at 1440x1920.
5. **Recogniser replay per (edge, class)** on an idle card, FP32 and FP16. This also checks that class 16 with 9 rows is not slower than 8 + 1 (at width 320 it is 9.2 ms against 5.3 + 1.6 = 6.9 ms idle; under a 30 to 50 ms floor per batch one batch wins).
6. **Load time and memory with 32 contexts,** serial, then with four threads; against the 4 MiB lease per context.
7. **Real line widths.** `own_width` histogram from the detector on the public 12 to 24 MP photo set and on a document set. If more than about 10 % of lines need more than 1024, give the wide edges classes 2 and 8 too.
8. **D5 under pressure.** A dense-document run (128 lines a photo) at `max_in_flight` 128: deadline errors 0, repeated photos 0, and backlog peak against the 512-row limit.

The line-width simulation used throwaway scripts on the public COCO-Text annotations; they are not kept.
