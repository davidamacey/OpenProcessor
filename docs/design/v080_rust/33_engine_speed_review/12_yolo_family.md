# 12. The whole YOLO family (detect, pose, segment, oriented boxes, classify, plates)

Base: branch `int/engine-speed` at `c245dfa69c`. Read only. Nothing was built, run or measured for this file.
Times quoted here come from older files and are named as such. Everything else about size is arithmetic from the code.

Short paths: `FE/` = `engine/crates/frame_engine/src/`, `Y/` = `engine/crates/yolors/src/`, `GN/` = `engine/crates/gpu_nn/src/`,
`K/` = `engine/kernels/op-nn-kernels/src/`, `P12` = `docs/design/v080_rust/12_native_fusion_plan.md`.
Findings of the other reviews are cited as `05:F15`, `04:K1` and so on.

**Private figures.** P12 keeps every ratio of our kernels against TensorRT out of committed files until the licence record BL-1
is closed and the owner approves. This file follows that: it gives our own times and says who is ahead, and names the private file for the rest.
Keep it that way if this file is copied into `docs/`.

## Short version

**What a request can reach today**

| Task | Built in our crate | Reachable through the engine | Executor |
|---|---|---|---|
| Detect (YOLO26, YOLO11, v8, v5) | yes | yes: photos, regions, video | TensorRT when a current engine exists, else ours |
| Pose (YOLO26, YOLO11) | yes | yes: `pose` branch, off by default | ours only |
| Segment | yes | **no** | none |
| Oriented boxes | yes | **no** | none |
| Classify | yes | **no** | none |
| Plate detector | it is a one-class YOLO26 n | yes, but the example install has no weights for it | as detect |
| Plate reader | not a YOLO | yes: `ocr.line_reader` | TensorRT or ours |

Segment, oriented boxes and classify are waiting code, not dead code. The owner asked for all five tasks on 8 Dec, and left the
product routes to a later decision (`docs/design/v080_rust/00_plan.md:635`).

**The five findings worth most**

1. **Y1. Our own FP16 detectors look slower since 12 Dec at batch 8 and above.** YOLO26 s went from 10.84 to 13.11 ms at batch 8 and
   from 41.31 to 53.2 ms at batch 32, on the same card model. Batch 1 and FP32 did not move. The likely cause is the new 128-row convolution
   tiles, which are switched on from batch 8 by a rule the code itself marks as unmeasured. It is a one-constant test. It touches pose, which ships on this path.
2. **Y2. Pose has no TensorRT form.** The engine contract knows two maps, `box` and `cls`. A general "any number of maps" contract
   would open pose, oriented boxes and segment together.
3. **Y3. A segment answer is about 123 MB per image.** It must be redesigned before a route exists.
4. **Y4. FP16 is not proven for the four other tasks.** The card tests of segment, pose, oriented boxes and classify run FP32 on tiny
   networks. Pose already serves at FP16 with no accuracy bar.
5. **Y5. Pose and every extra detector get their own letterbox,** even when size and fill are the same. It is already planned (05:F15).

**What cannot be measured yet**

- Segment, oriented boxes and classify through the engine: no branch, and the load is refused.
- Pose on TensorRT: no engine can be built.
- The plate detector: the install has no weights.
- The `region` branch: the load client cannot send boxes.

## The map

| Task, family | Head in `yolors` | Engine load | Executor and precision | Asked for by | Product feature | Model an install ships |
|---|---|---|---|---|---|---|
| Detect, YOLO26 | `Y/heads/detect_e2e.rs`, one-to-one head, no NMS | accepted, `FE/models/yolo.rs:83-93` | TensorRT or ours, FP16 on `auto` (compute capability 8.0 and newer) | `detect`, `more_detectors`, `region`, video object model | ingest, region stage, video | `yolo26_small_trt`, batch 16 |
| Detect, YOLO11 | `Y/heads/detect_dfl.rs`, box distribution and NMS | accepted | same | same | selectable, older default | `yolov11_small_trt_end2end`, batch 64. The name says end2end, the head is one-to-many |
| Detect, v8, v5u, P6 forms | `detect_dfl.rs`, `Y/arch/templates/` | accepted | same | same | uploaded or promoted detectors | none |
| Detect, original v5 | `Y/heads/detect_anchors.rs` | accepted | ours only (`FE/models/trt/detect.rs:94-105`) | same | uploaded detectors | none |
| Pose, YOLO26 | `Y/heads/pose.rs` | accepted with 3 values a key point | ours only, reason `pose_head` (`FE/models/executor.rs:169-171`) | `pose` branch | ingest option (off in every preset), backfill, video stills | `yolo26_small_pose`, batch 8, loads on first use |
| Pose, YOLO11 | `pose.rs` with NMS | accepted | ours only | `pose` branch, if the model is named | none | none |
| Segment, YOLO26 and YOLO11 | `Y/heads/segment.rs`, `proto.rs` | **refused**, `YoloError::Task` | none | nothing | none | none |
| Oriented, YOLO26 and YOLO11 | `Y/heads/obb.rs` | **refused** | none | nothing | none | none |
| Classify, YOLO26 and YOLO11 | `Y/heads/classify.rs` | **refused** | none | nothing | none | none |
| Plate detector (YOLO26 n, one class) | as detect YOLO26 | accepted | as detect | `region`, `detect`, `more_detectors` | plate finding | config only. The user supplies the weights (`FE/models/trt/needed.rs:252-257`) |
| Plate reader (`cct`) | not YOLO, `vit_rs` | accepted | TensorRT or ours | `ocr.line_reader` (`FE/photo/text.rs`) | plate text | `plate_reader`, batch 32 |

- **Video** runs box detectors only, at most 8 (`FE/video/analysers.rs:26`). A model of another task is refused by name (`FE/video/models.rs:73-81`).
  Pose runs on video **stills** through the photo engine, not per frame (`13_video_stage_choice_plan.md` section 4.6).
- **SAM 3 is separate.** `op_segment` and `op_segmenter` hold the text-prompt segmenter. They are not YOLO segmentation.
- **Two newer YOLO26 tasks are outside our list.** Ultralytics now also publishes semantic segmentation (`-sem`) and depth (`-depth`)
  checkpoints. Our manifest knows five tasks (`export/weights/common.py:121`).

## From frame to answer

Launches after the network, from `GN/net/cuda/run_heads.rs`. A top-k is one launch (`GN/kernels/norm.rs:368-404`).

| Task | Input on the card | Network | Tail launches per batch | Read to host per image | Host work |
|---|---|---|---|---|---|
| Detect YOLO26 | 1 letterbox, 2 launches, 1.2 MB at 640 | 102 convolutions in the s model | 5: arg-max, top-k, gather, top-k, rows | 300 x 6 floats, 7.2 KB | overlap pass, zero-padded copy, undo letterbox |
| Detect YOLO11 | same | 87 convolutions | 5: distribution, boxes, arg-max, NMS, rows | 7.2 KB | same without the overlap pass |
| Pose YOLO26 | **its own** letterbox | 111 convolutions | 7: the 5 above, key points, extra columns | 300 x 57 floats, 68.4 KB | same, one vector per kept row |
| Segment YOLO26 | not wired | not counted (no model in the install) | 8: the 5, extra columns, mask logits, masks | **122.9 MB** | one byte per pixel per mask, 409,600 bytes a row (`Y/detections.rs:210-232`) |
| Oriented YOLO26 | not wired | not counted | 6: decode, arg-max, top-k, gather, top-k, rows | 300 x 7 floats, 8.4 KB | none written |
| Oriented YOLO11 | not wired | not counted | 6: distribution, decode, arg-max, rotated NMS, top-k, rows | 8.4 KB | none written |
| Classify | not wired | not counted | pool, linear, softmax | 4 bytes a class, 4 KB for 1,000 | top-k on the host (`Y/detections.rs:117-122`) |
| Region (plates) | **one letterbox and one call per box** (`FE/photo/region.rs`) | as detect | 5 | 7.2 KB a box | same |
| Plate reader | one stretch to 64 x 128 | `cct` | one read | 10 slots | best class per slot |

- **Synchronisation.** Our executor queues a batch and waits later, so two batches can be in flight (`FE/models/device.rs`, `launch` and `finish` of
  `YoloDevice`). TensorRT detectors run each batch to its end (04:K9 = 05:F7, planned in `speed-trt-inflight`).
- **Allocation.** The card arena is made at load, per model. The host makes one zero-padded 300-row vector per image and call.
- **Batching between tasks.** There is none. Each model has its own batcher, stream and arena. Pose is settled before the crop list is made
  (`FE/photo/phases.rs:91-93`), so a slow pose call holds back the box vectors.

## Findings

"Answers change" says if the numbers a person sees can move.

### Y1. The 128-row convolution tiles may make our detectors slower at batch 8 and above

- **What.** From batch 8 the FP16 convolution picks 128 x 64, 128 x 128 or 128 x 256 tiles when they give 160 blocks
  (`GN/net/tune.rs:131-155`). The comment says "unmeasured". The measured tile table that should override it is always empty in the product (04:R1).
- **Evidence.** Our own FP16 times from two private runs, both on an RTX A6000, same test:

  | Model | Batch | 11 Dec, before the tiles | 14 Dec, after | Change |
  |---|---|---|---|---|
  | YOLO26 s | 1 | 2.44 ms | 2.40 ms | none |
  | YOLO26 s | 8 | 10.84 ms | 13.11 ms | 21 % slower |
  | YOLO26 s | 32 | 41.31 ms | 53.2 ms | 29 % slower |
  | YOLO11 s | 8 | 10.36 ms | 12.9 ms | 25 % slower |
  | YOLO11 s | 32 | 39.84 ms | 51.9 ms | 30 % slower |
  | Plate detector | 8 | 5.42 ms | 6.09 ms | 12 % slower |
  | SCRFD | 32 | 47.95 ms | 53.7 ms | 12 % slower |
  | YOLO26 s FP32 | 8 | 64.8 ms | 64.1 ms | none |

  Sources: `.claude/work/v8-permodel-results.md` and `.claude/work/bench_prelim_2026-12-14/RESULTS.md`.
- **Why the tiles are the first suspect.** The tiles start at batch 8 and exist only for FP16, which is the shape of the change. By my count from the
  weight shapes and the rule, they carry 32 % of YOLO26 s multiply-adds at batch 8 and 79 % at batch 32.
- **Limits.** This is not proof. The host was loaded on 14 Dec and the card showed its power limit after the run. The same week also changed the
  tile rule for smaller tiles, the epilogue and the sibling fusion. Flat batch 1 and flat FP32 speak against load as the cause.
- **Who pays today.** Pose, always, at its batch of 8 (39 % of its multiply-adds by the same count). SCRFD and detectors when no TensorRT engine is current.
- **Change.** Set `WIDE_FROM_BATCH` out of reach in a scratch build and compare. Then fill the tile table from a sweep per layer shape, card and
  batch group, and load it in the engine. **Answers change:** no, the sum order is the same for every tile (`tune.rs` header).
- **Measure.** `yolors bench` on both builds, see plan M6.
- **Wave.** 2, Rust only, no kernel build. **Worth:** possibly 20 to 30 % of the network time on our executor. **Depends on:** a card.

### Y2. Pose cannot use TensorRT, because the contract holds two maps

- **What.** `roles_of` finds only `box` and `cls` and refuses any other count (`FE/models/trt/detect.rs:48-90`). The export cuts only a `Detect`
  head (`export/trt/sources/yolo.py:41,100,144`). `has_tensorrt_form` is false for pose (`FE/models/yolo.rs:72-74`).
- **What a TensorRT pose engine needs.** A third role `kpt`. A tail that accepts the pose task. A third entry in the export cut. The model's build
  request. The tail reads no weights, and the row width and answer shape are already general.
- **Do it once.** The same list opens the others: oriented boxes need `angle`, segment needs `coef` and `proto`, classify needs `logits` with
  the linear layer inside the engine (today `weightless` refuses it). So make the role list general, not pose special.
- **Cost today.** Pose runs at our executor's speed. How far that is behind is unknown for pose. For detectors TensorRT was ahead at batch 8 and 32.
  Ultralytics lists its small pose and detect models at the same TensorRT time (0.591 and 0.592 ms, RTX PRO 6000).
- **Answers change:** last digits. It needs a key-point accuracy bar first (Y4).
- **Wave.** 2 for the Rust side, 4 for the engine build. **Depends on:** the owner, since plan 13 chose not to build it.

### Y3. A segment answer is about 123 MB per image

- **What.** The answer holds 300 rows, each with a mask at full input size, one byte a pixel (`Y/heads/segment.rs:52-61,90-100`).
  At 640 a row is 409,752 bytes. Empty ranks are computed too (04:R7).
- **Cost.** 122.9 MB to the host per image, about 1 GB of arena at batch 8. The logits take 30.7 MB and 246 million multiply-adds per image. The product
  is one thread per output value (`K/yolo/masks.rs`).
- **Change.** Read the 7.2 KB of rows first, or let the card count them. Make masks only for kept rows, inside the box. Send bits:

  | Form of one mask | Bytes |
  |---|---|
  | today, a byte a pixel at 640 x 640 | 409,600 |
  | bits at 640 x 640 | 51,200 |
  | bits at 160 x 160 | 3,200 |

  Then make polygons on the host. `engine/crates/op_segment/src/polygon.rs` already turns a mask into a polygon and may be reusable.
- **Answers change:** no with bits at 640. Yes at 160 x 160, where edges get coarser.
- **Wave.** 3, kernels. **Worth:** nothing today, needed before any route. **Depends on:** the owner wanting segmentation as a feature.

### Y4. FP16 is not proven for pose, segment, oriented boxes and classify

- **What.** The card tests of the four tasks use tiny FP32 networks (`engine/crates/yolors/tests/device_gpu.rs:84,150`). The FP16 card test uses a tiny
  detector (`:212`). Real weights were compared at FP32 only (`docs/design/v080_rust/02_sources.md:284-303`). Oriented boxes and classify have no
  real-weight row (`scripts/native_parity/real_models.toml`).
- **Pose is served this way.** `auto` runs it at FP16, and plan 13 says there is "no bar yet" (`02_sources.md:656`).
- **Also missing.** `contracts/json/precision_accuracy.json` holds only the two text networks. No YOLO row exists, detect included.
- **What could go wrong.** Offsets of key points leave the network in FP16. For a value between 4 and 8 cells the step is 1/256 of a cell, which is
  0.125 pixel at stride 32. That is small, but it is arithmetic, not a test.
- **Change.** Add FP16 card tests for the eight tiny task models, real-weight rows for oriented boxes and classify, and COCO key-point accuracy at FP16
  against FP32. **Answers change:** no. **Wave.** 2, tests. **Worth:** correctness.

### Y5. The same letterbox is made again for pose and each extra detector

- **What.** `FE/photo/rounds.rs:112-144` makes one canvas for the detector, one for each later detector and one for pose.
  Same size and same fill give the same bytes. This is 05:F15 = 01:P12.
- **Cost.** 2 launches and 1.2 MB each. A photo with a detector and pose pays it twice, with nine models nine times.
- **Change.** One canvas per distinct (size, fill). **Answers change:** no. **Wave.** 2, `speed-small`. Name pose in that lane's brief and test.

### Y6. The class arg-max costs most where there is one class

- **What.** The arg-max uses a 256-thread block per anchor (04:K1). Pose and plates have one class, so 255 of 256 threads have nothing to do, 8,400 times an image.
- **Change.** For one class, skip the launch and read the score directly. In general do 04:K1. **Answers change:** no.
- **Wave.** 3. The one-class skip needs a tail that can read scores without the arg-max output, so it may also need a kernel.

### Y7. Key points are decoded for all 8,400 anchors, and 300 are kept

- **What.** `Step::Keypoints` runs before the selection (`Y/heads/pose.rs`). At 640 that is 428,400 values, one thread each, of which 15,300 are used.
- **Change.** Decode inside the extra-columns kernel, after the selection. One launch fewer. **Answers change:** no. **Wave.** 3. Small.

### Y8. Pose reads 300 rows for a photo with a few people

- **What.** 68.4 KB an image. SCRFD already reads only the rows above a floor (`FE/models/device.rs`, `compact_rows`).
- **Change.** The same compact read for pose. **Answers change:** no if the floor is at or under the call's own. **Wave.** 2 or 3. Small: about 20 microseconds of bus time
  a batch of 8 by arithmetic at 25 GB/s. Do it only with other work on that read.

### Y9. The YOLO11 and v8 tail

- 04:K2 covers it: every anchor's boxes are decoded, then the whole list is scanned three times per kept box. It serves uploaded and promoted v8 and YOLO11 models.
- YOLO11's batch limit of 64 also means more contexts and graphs than the load uses (03:R5, 03:R11). A limit of 16, as YOLO26 has, is a settings change.

### Y10. The rotated NMS compares every anchor with every other

- **What.** One thread per anchor scans all anchors, and computes both covariances with sine and cosine for each pair (`K/obb/suppress.rs`).
  8,400 anchors at 640. The published oriented models use 1,024, which is 21,504 anchors and 462 million pairs at worst.
- **Change.** Drop anchors under the score first, then compute each covariance once. **Answers change:** no if ties keep their order.
- **Who needs it.** Only YOLO11 oriented models. YOLO26 has no NMS here (`Y/heads/obb.rs`), so shipping YOLO26 avoids the problem. **Wave.** 3, only on demand.

### Y11. Plates: one call per box, and a wait for company

- **What.** `region` sends one letterbox and one call per box. The plate detector's batch prefers 8 and waits up to 5 ms (`models/plate_detector/config.pbtxt`).
- **Cost.** One or two vehicles in a photo wait the full delay unless other photos fill the batch. Pose has the same setting.
- **Change.** Send all boxes of a photo as one call, or lower the delay when the queue is empty (03:R4, 05:F8). **Answers change:** no. **Wave.** 0 for the delay, 2 for the grouping.

### Y12. Every YOLO engine is built for three shapes, and rectangles are off

- **What.** The build request always names the square and two rectangles (`FE/models/trt/needed.rs:144`), pose excepted. Serving uses rectangles only when a
  video setting asks (`FE/models/families.rs:487`), and that setting is off by default. When it is on, it applies to pose and plates too, which video never calls.
- **Cost.** Build time and engine size for unused shapes. Memory for them only if the setting is on.
- **Change.** Ask for rectangles per model that video can use. **Answers change:** no. **Wave.** 4, with the other engine changes.

### Y13. Small traps for whoever wires the next task

- `has_tensorrt_form` is true for segment, oriented and classify, because it only excludes pose. An installed segment model would request an engine that the export then refuses.
- `narrowed` ends in `_ => {}` (`FE/models/yolo.rs:357`). A segment or oriented answer would ignore the caller's `conf` and `max_det` without a word.
- The Python task list has no `pose` and no `obb` (`src/domain/model_families.py:51`).

### Shared backbone

Not possible with the published models: each task has its own trained weights, so nothing can be shared between them. The Ultralytics YOLO26 page describes
task-specific heads and says nothing about one set of weights that serves several tasks. One backbone with several heads would be a training project, not an engine change.

What can be shared is the letterbox (Y5) and the read, not the network. One saving at product level: pose finds people as well as key points, so a plan that only needs people
can run pose without the detector. The plan parser already allows it.

## A. What is missing for each YOLO26 task to work end to end

| Step | Detect | Pose | Segment | Oriented | Classify |
|---|---|---|---|---|---|
| Converter from the checkpoint | present | present | present, `export/weights/yolo.py` | present | present |
| Head in `yolors` | present | present | present | present | present |
| Our kernels | present | present | partly: mask form (Y3) | present | present |
| Our executor inside the engine | present | present | absent, refused at load | absent | absent |
| TensorRT engine build | present | absent | absent | absent | absent |
| TensorRT tail | present | absent: third map | absent: two more maps | absent: angle map | absent: linear layer in the tail |
| Model an install ships | present | present | absent, no recipe in `export/model_sources.py:228-240` | absent | absent |
| Plan branch | present | present | absent (`contracts/json/frame_engine_v1.json:83-94`) | absent | absent |
| Wire answer | present | present: boxes, `x y visibility`, scores, classes | absent: no mask field | absent: no angle field | absent: no class-score field |
| Rust client (`op_engine_client`) | present | present, `answer/outputs.rs:78-90` | absent | absent | absent |
| Python caller | present | present, `src/services/engine_inference.py:333` | absent | absent | absent |
| Place in the database | present | present, `detections.keypoints` | partly: polygon columns exist, `src/db/models/items.py:95`, `boxes.py:140` | absent | partly: labels exist, no crop-classifier result |
| Screen | present | present, `frontend/src/lib/pose/skeleton.ts` | partly: draws mask polygons already | absent | absent |
| Upload or train one's own | present | absent, `task_not_served` | absent | absent | absent |
| Tests against PyTorch, tiny models | present | present, `tests/segpose_heads.rs` | present, same file | present, `tests/task_heads.rs` | present, same file |
| Card test, FP32 | present | present | present | present | present |
| Card test, FP16 | present | absent | absent | absent | absent |
| Real weights, FP32 | present | present | present, with one open miss | absent | absent |
| Accuracy on a public set at FP16 | absent in the committed file | absent | absent | absent | absent |
| User docs | present | present | says "later release" | says "later release" | says "later release" |

The open miss for segment: at score 0.05 the boxes differ by 2.2e-3 pixel and scores by 1.18e-4 from PyTorch, just over the bars. The mask overlap was at least 0.998
(`02_sources.md:290,326-332`).

### The work, in order

Sizes: small is under a day of one lane, medium is a few days, large is more. These are my guesses for people planning lanes.

**Pure engine work (can go ahead on the side branch)**

1. Measure Y1 and set the tiles. Small.
2. FP16 card tests for the four tasks, real-weight rows for oriented boxes and classify. Small. Proves the correctness half.
3. General map roles in the TensorRT contract and the export cut, with pose as the first user (Y2). Medium. Needs an engine build and a key-point bar.
4. One canvas per distinct input (Y5). Small, already planned.
5. Accept classify at load: an answer form with class scores, a card test. Small to medium. It is the simplest of the three and the one the owner named a use for.
6. Accept oriented boxes at load: rows of 7, undo the letterbox for a rotated box, an angle rule. Medium.
7. New mask form and kernels, undo the letterbox for masks, then accept segment at load (Y3). Large.
8. TensorRT forms of classify, oriented boxes and segment on top of item 3. Small each once item 3 is done, except segment.

**New product work (the release scope is frozen, so this waits for the owner)**

9. A branch, plan fields and answer fields per task, with contract, Rust client and Python client. Medium per task.
10. Model recipes and serving configs, so an install ships them. Small per model.
11. Classify on crops: storage, screen, and training from the user's labels. No classify dataset export or promotion path was found (`01_lane_cards.md:455-459`). Large.
12. Segment: masks to polygons in the existing columns. Medium after item 7.
13. Oriented boxes: storage and drawing of a rotated box, label export. Large.

Items 5 to 7 without 9 would leave code that no request can reach. The plan tests would be their only user.

## B. Our kernels against TensorRT for this family

### What can run on both today

| Model | Ours | TensorRT |
|---|---|---|
| `yolo26_small_trt` | yes | yes. The example install has FP16 and FP32 engines, built 23 Dec for an RTX A6000 |
| `yolov11_small_trt_end2end` | yes | yes, both precisions |
| `plate_detector` | yes, with weights | yes, once built. No weights in the example install |
| `plate_reader` | yes | yes, both precisions |
| `yolo26_small_pose` | yes | no |
| segment, oriented, classify | only through the `yolors` tool | no |

### How the choice is made

- `OP_FRAME_ENGINE_EXECUTOR=auto|rust|tensorrt` sets the default. `OP_FRAME_ENGINE_EXECUTOR_FAMILIES=yolo=rust` sets one family (`FE/models/config.rs:28-29,336-369`).
- `auto` takes TensorRT when the family's verdict says so and a current engine exists (`FE/models/executor.rs:119-160`).
- **The verdicts are not measurements.** All seven families start at TensorRT, by an owner expectation of 10 Dec. The comment asks for a measured row to change one.
- `tensorrt` does not fail for pose. It runs on our executor and says `pose_head`.

### Numbers that exist

- **Committed: none.** P12 leaves them out on purpose. The table "Window WG and family decisions" in `02_sources.md` is empty.
- **Private:** `.claude/work/v8-permodel-results.md` (11 Dec, RTX A6000) and `.claude/work/bench_prelim_2026-12-14/RESULTS.md` (14 Dec, RTX 3080 Ti for both sides).
  In words: close at batch 1 at FP16, TensorRT clearly ahead at batch 8 and 32, and far ahead at FP32.
- **YOLO26 has never been compared.** Both files have our side only, because no YOLO26 engine existed then. One exists now.

### Where our path loses time

| Cause | State | What would close it |
|---|---|---|
| Fused activation, bias, residual, sibling convolutions | done. P12 says we have the vertical fusions, and joins without copies, which TensorRT does not have | nothing. Fusion is not the gap for YOLO |
| One launch per layer | about 100 launches in one captured graph, in order | little. It matters at batch 1, where we are already close |
| **Tile choice per layer** | one rule, unmeasured, table empty (Y1, 04:R1). TensorRT times its kernels when it builds an engine | a sweep per card and layer shape, stored beside the weights. **First thing to do** |
| Convolution algorithm | one method, a matrix product on tensor cores. The body looks sound: staged loads, shared-memory epilogue | compare the hot layers with CUTLASS's own profiler (P12 step S0, no result found) before writing more |
| Epilogue | its loops are rolled, so sums go through the stack (`04_kernel_lessons.md:84-87`, 04:R5) | unroll. Percent level by 04's estimate |
| Depthwise, pooling, upsample | one thread per value, scalar loads (04:R3). Depthwise is 0.2 % of YOLO26 s multiply-adds, so its time share is unknown | a block per tile. Trace first |
| First layer | runs from bytes, off the tensor cores, 0.9 % of multiply-adds | trace first |
| Attention block | one fused kernel over the batch (`GN/kernels/convmma.rs:650`) | nothing seen |
| FP32 | no tensor-core path. TensorRT uses TF32 by default | FP16 is the product setting on 8.0 cards and newer, so this matters only for older cards |
| Memory layout | channels last, padded to 8 | nothing. It is the layout NVIDIA asks for |
| Tail | the same kernels on both executors | 04:K1, 04:K2, 04:K4 help both |
| Two batches in flight | ours has it, TensorRT does not yet | an advantage of ours until `speed-trt-inflight` lands |

A size check: YOLO26 s at 640 is 10.3 billion multiply-adds an image. At 1.355 ms an image (11 Dec, batch 8) that is about 15 trillion operations a second, a small part of
what the card's FP16 tensor cores can do. So there is room in the convolutions themselves. Matching TensorRT at batch 8 is not shown to be possible, and no
evidence here says it cannot be.

**Where we can beat it:** batch 1, joins without copies, custom tails, two batches in flight, and models with no engine for the card yet. **Where we probably cannot soon:** large batches of plain convolutions.

### How to compare the executors

1. **Per model, no server:** the ignored card test `engine/crates/frame_engine/tests/permodel_timing_device.rs`. Same photos, both executors, and it compares the answers.
   Use `yolo_detector`, `plate_reader`, and for YOLO26 a changed `yolo26_detector_native_only`:
   - call `table` instead of `table_native`, since an engine exists now
   - use batches 1, 8 and 16. The model's limit is 16 and the test asks for 32, which the session refuses
   - pose cannot use this test. It stops at "no engines are needed"
2. **In the engine, with the kit:** start twice on one card, once as is and once with
   `engine_up.sh up --env OP_FRAME_ENGINE_EXECUTOR_FAMILIES=yolo=rust`. Run `only_detect`, `only_detect_yolo11` and `detect_pose` at 1, 8 and 32 in flight on `coco_0.3mp`.
   Read `op_frame_engine_model_executor` first, to be sure which executor ran.
3. **Order:** A, B, B, A in one sitting. The gain counts only if it is larger than the spread of the same arm.
4. Small photos at 32 in flight are limited by the host (baseline: detector alone 498 photos a second, all cores busy), so photo rates can hide a model difference.
   Compare milliseconds per batch as well.

## The plans to measure

All of these were checked by reading the parser, not by sending them. Every plan names a floor of 0.25. Without one the engine returns about 135 boxes a photo.

**M1 `only_pose`.** Preload must include `yolo26_small_pose`.

```json
{"version":1,"branches":["pose"],"crops":"none","pose":{"model":"yolo26_small_pose","input_size":640,"letterbox_fill":114,"suppression":{"conf":0.25}}}
```

**M2 `detect_pose`.** The cost of pose beside the detector, and the row that shows Y5.

```json
{"version":1,"branches":["detect","pose"],"crops":"none","detector":{"model":"yolo26_small_trt","input_size":640,"letterbox_fill":114,"suppression":{"conf":0.25}},"pose":{"model":"yolo26_small_pose","input_size":640,"letterbox_fill":114,"suppression":{"conf":0.25}}}
```

**M3 `only_detect_yolo11`.** The older head with NMS. Preload `yolov11_small_trt_end2end`.

```json
{"version":1,"branches":["detect"],"crops":"none","detector":{"model":"yolov11_small_trt_end2end","input_size":640,"letterbox_fill":114,"suppression":{"conf":0.25}}}
```

**M4 `two_detectors`.** Preload both detectors.

```json
{"version":1,"branches":["detect"],"crops":"none","detector":{"model":"yolo26_small_trt","input_size":640,"letterbox_fill":114,"suppression":{"conf":0.25}},"more_detectors":[{"model":"yolov11_small_trt_end2end","input_size":640,"letterbox_fill":114,"suppression":{"conf":0.25}}]}
```

**M5 `only_plate_reader`.** Preload `plate_reader`. It reads the whole photo as one plate, so it measures time, not reading.

```json
{"version":1,"branches":["ocr"],"crops":"none","ocr":{"detector":"paddleocr_det_trt_uint8","recogniser":"paddleocr_rec_trt_uint8","batch":16,"max_lines":1,"det_side":736,"line_reader":{"model":"plate_reader","height":64,"width":128,"alphabet":"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_","pad_char":"_"}}}
```

**M6, no plan: the tile test and the tasks without a route.** `yolors bench <model>/1 --precision fp16 --batches 1,8,16` (built with the `kernels` feature), with
`--inputs` from `scripts/research/detector_speed/input_pin.py`. Run it on YOLO26 s, YOLO11 s and YOLO26 s pose, before and after the tile change.
It opens any task by its manifest as far as I read. Segment, oriented and classify models would first need a conversion with `export/weights/yolo.py`, and for segment a small batch.

**How to run M1 to M5.** The preload setting replaces the kit's list, so repeat the models of the other rows:

```bash
scripts/bench/engine_speed/engine_up.sh up --env OP_FRAME_ENGINE_PRELOAD=yolo26_small_trt,yolov11_small_trt_end2end,yolo26_small_pose,paddleocr_det_trt_uint8,paddleocr_rec_trt_uint8,plate_reader
BIN engine --url 127.0.0.1:PORT --list coco_0.3mp.txt --plan-file only_pose.json --in-flight 32 --warmup-s 8 --window-s 20 --no-stats --label "coco_0.3mp|only_pose|32" --out ROWS.jsonl --gpu-bus-id BUS --cpu-stat CPU_STAT
```

`photo_rows.sh` runs a fixed list of plans, so new names need this direct call or an addition to its `singles` list. Its warm-up uses `library_full`, which needs the full preload.

**Cannot be measured through the engine**

| What | Why |
|---|---|
| Segment, oriented, classify | no branch, and `FE/models/yolo.rs:92` refuses the task |
| Pose on TensorRT | no engine recipe |
| Plate detector (`only_detect` with `"model":"plate_detector"`) | the install holds its config and no weights |
| `region` | the request needs `boxes`, and the load client has no option for them |
| v8 and v5 | the plan is M3 with another model name, but an install ships none. One must be uploaded first |

## Correctness notes (none was measured)

1. **Class identity.** The engine answers a class number (`FE/branches/detect.rs:126`, pose the same). The name is joined in Python from the model's labels. A
   wrong label file would give wrong names with no error. Any new task answer should follow the same rule: number on the wire, name joined from that model's own list, never compared across models.
2. **Masks are in letterbox pixels.** The kernel crops to the box in network input pixels. Nobody has written the step back to photo pixels, and half-pixel rules matter there.
3. **Angles.** We serve the angle as the head makes it. YOLO11 gives -45 to 135 degrees by formula. YOLO26 gives the raw number, with no limit. Ultralytics says a box and its 180-degree
   turn are the same, and that the 0 to 90 form is "not applied at training or inference". So comparing or storing angles needs our own rule. The letterbox
   scales both sides equally, so the angle itself survives it.
4. **Key-point visibility.** Ours is a probability from 0 to 1. Training label files use 0, 1 or 2. An export of our key points as labels must convert.
5. **Key points outside the photo** are moved to its edge (`FE/branches/pose.rs:110-159`). A hidden foot then looks like a point on the border. Only its visibility tells.
6. **Region answers guess their scale.** If no value passes 1.5, the boxes are read as 0 to 1 (`FE/branches/region.rs:29,137-147`). A box of a pixel or less in a corner would be misread. Very unlikely.
7. **Overlap pass on the host.** YOLO26 answers are thinned once more at overlap 0.7 in one class and 0.95 across classes (`FE/models/yolo.rs:344-390`). It costs up to rows squared, and it means our
   rows are not exactly Ultralytics' rows. This looks intended.
8. **Which YOLO26 head.** We convert the one-to-one head when the model has it (`export/weights/yolo_spec.py:297`). The Ultralytics page read today says prediction defaults to the one-to-many head "for accuracy".
   Our Ultralytics version is pinned at 8.4.220 and may differ. Compare accuracy with the head we serve, not with the headline figure.
9. **Oriented NMS is not greedy.** A box that is itself suppressed still suppresses others, as in Ultralytics. Keep that if Y10 is done.

## Plan items

| Finding | Wave of plan 33 | Worth | Depends on |
|---|---|---|---|
| Y1 tiles | 2, Rust only, plus a card sweep | possibly 20 to 30 % of network time on our executor, pose included | a card, M6 |
| Y2 general maps, pose engine | 2 (Rust) and 4 (engine) | unknown for pose, opens three tasks | owner, Y4 bar |
| Y3 mask form | 3 | none today, required for segment | owner |
| Y4 FP16 proof | 2, tests | correctness of a shipped option | a card |
| Y5 shared letterbox | 2, `speed-small` | 2 launches and 1.2 MB per extra model | none |
| Y6 one-class arg-max | 3, with 04:K1 | small | kernel builder |
| Y7 late key-point decode | 3 | small | kernel builder |
| Y8 compact pose read | 2 or 3 | very small | none |
| Y9 YOLO11 tail, batch limit | 3, and 0 for the limit | per 04:K2 | users of older models |
| Y10 rotated NMS | 3 | none if only YOLO26 ships | owner |
| Y11 plates per box | 0 and 2 | up to 5 ms wait per small batch | plate weights to test |
| Y12 shapes per model | 4 | build time and size | wave 4 batch |
| Y13 traps | 2 | correctness when a task is added | with Y2 |

## Pages read

- Ultralytics YOLO26: https://docs.ultralytics.com/models/yolo26/
- Ultralytics oriented boxes: https://docs.ultralytics.com/tasks/obb/
- NVIDIA TensorRT "Advanced": https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/advanced.html. It held nothing on dynamic shapes, so nothing is cited from it. Vendor facts on
  profiles are in `07_vendor_docs_research.md`.

These were read through a tool that summarises a page, so quotes should be checked before they are published.

## Not read

- The per-run logs behind the two private result files, and the older rows under `artifacts_local/`, which git ignores.
- Register and spill figures of the kernels, and any trace. There is no profile of a YOLO batch in what I found.
- `K/yolo/attn.rs`, `K/convmma/attn_flash.rs` and the pooling kernels beyond their headers.
- The network part of segment, oriented and classify models: no converted model was at hand, so their convolution counts are missing.
- The Python plate stage beyond its engine call, and the trainer image.
- Whether `yolors bench` handles a segment model in practice. I read its request form, not every step.
- Engine files were read as `engine.json` only. Weights and engines were not opened. The example install's engines for the plate reader and both detectors were listed. Others were not checked.
- My launch counts come from the code. A trace may show more, because the FP16 guard adds one launch per map on TensorRT.
- The multiply-add shares in Y1 and the total in section B come from my own script over weight shapes, which places layers by stride. They leave out the attention products.
