# Plan 33: engine speed (photo and video), from the review of 24 Dec 2026

> **Status:** plan and review, on the branch `int/engine-speed` (cut from `int/v080` at `83582a63d1`). Nothing here
> is in a release. No figure below is a product claim: the baseline rows are in section 2 and every gain is an
> estimate until the same rows are run again on the changed code.

## 1. Why, and what the product needs

The frame engine decodes each photo once on the card and runs every model branch from that frame; the video path
decodes with NVDEC, detects, tracks and cuts stills. The two loads that matter are bulk ingest of a large photo
library (many photos of about 20 MP, HEIC and RAW among them) and many videos at once. A 12 GB card must run the
whole feature set.

The owner asked for a full efficiency review of the engine and of every model's processing path, a baseline,
and then the changes. Six code reviewers (one per slice) and a documentation researcher read the branch; their
findings, with `path:line` evidence and a change sketch for each, are the files of
[`33_engine_speed_review/`](33_engine_speed_review/):

| File | Slice | Finding IDs here |
|---|---|---|
| [`00_evidence_example_ingest.md`](33_engine_speed_review/00_evidence_example_ingest.md) | The engine's own counters after one real 978-file ingest | |
| [`01_photo_decode_prep.md`](33_engine_speed_review/01_photo_decode_prep.md) | Decode, frame pool, budget, host decode, CUDA C kernels | 01:P1 to 01:P15 |
| [`02_branches_pipeline_front.md`](33_engine_speed_review/02_branches_pipeline_front.md) | Branches, per-photo pipeline, front, client | 02:F1 to 02:F13 |
| [`03_runtime_sched_tensorrt.md`](33_engine_speed_review/03_runtime_sched_tensorrt.md) | Batcher, runner, TensorRT executor | 03:R1 to 03:R14 |
| [`04_rust_kernels.md`](33_engine_speed_review/04_rust_kernels.md) | cuda-oxide kernels and their launchers | 04:K1 to 04:K9, 04:R1 to 04:R7 |
| [`05_model_families.md`](33_engine_speed_review/05_model_families.md) | Each model from input to answer | 05:F1 to 05:F16 |
| [`06_video_path.md`](33_engine_speed_review/06_video_path.md) | NVDEC, video service, tracker | 06:V1 to 06:V12 |
| [`07_vendor_docs_research.md`](33_engine_speed_review/07_vendor_docs_research.md) | What the vendors' documentation says (cuda-oxide, TensorRT, nvJPEG, NVDEC, CUDA) | |
| [`08_ocr_design.md`](33_engine_speed_review/08_ocr_design.md) | The text path: design of the changes | 08:* |
| [`10_fp16_ocr_accuracy.md`](33_engine_speed_review/10_fp16_ocr_accuracy.md) | FP16 against FP32 for the two text networks: the answers on 1,548 public photos | |
| [`11_lessons_from_a_sibling_engine.md`](33_engine_speed_review/11_lessons_from_a_sibling_engine.md) | What a second Rust GPU engine on the same stack measured, placed against this plan | |
| [`12_yolo_family.md`](33_engine_speed_review/12_yolo_family.md) | Detect, pose, segment, oriented boxes, classify and plates: what a request can reach, what is missing end to end | 12:Y1 to 12:Y13 |
| [`13_why_tensorrt_is_faster.md`](33_engine_speed_review/13_why_tensorrt_is_faster.md) | What TensorRT does and why it is fast, our kernels against that list after plan 12, what is left to close, and what carries over to any Rust kernel engine | 13:N0 to 13:N9 |

A finding is named `<file number>:<ID>` in this plan because two files use the letters F and R.

### What the review says in one page

1. **Under bulk load the engine is bound by admission and by two queues, not by GPU arithmetic.** In the evidence
   run the photos waited 4,456 s in total for a frame permit while about 9 of 16 permits were held. The permit is
   larger than what a photo holds (it keeps the resample scratch for the photo's whole life: 02:F1, 01:P6, 05:F10),
   it is taken before a CPU decode that needs no card memory (HEIC and RAW: 01:P1, 02:F2), and it is kept while
   the photo queues for the text detector (01:P2). A wait that runs out is refused and the photo starts again
   (02:F4).
2. **Text is the slowest model path.** The recogniser's calls merge only at equal integer widths, so batches stay
   small while calls wait seconds (05:F1); each new width and batch pays an eager pass that is thrown away, a
   blocking wait and a graph capture (03:R1, 05:F3); the first widths create TensorRT contexts on the runner
   thread (05:F2); a queue over 15 s is reported as a dead server and the whole photo is repeated (02:F3). The
   detector runs batch 1, FP32, at up to 1920 px on an engine tuned for another shape (05:F4). The design is
   `08_ocr_design.md`.
3. **The default (TensorRT) executor leaves the scheduler's work unused.** A finished batch is answered only
   after the next due batch has run (03:R2); no TensorRT session splits launch from finish, so two batches are
   never in flight (03:R3, 04:K9, 05:F7); the batcher sends the largest *preferred* size that fits, so calls of
   several rows rarely share a batch (03:R4, 05:F8).
4. **Threads that wait for the card probably spin.** The CUDA context is retained with the default scheduling
   flag (02:F7, 03:R6, 01:P4, 06:V4); the evidence run used 1.8 CPU-seconds per photo.
5. **Small synchronous steps repeat per item.** Each crop of a new size waits for the launch stream twice
   (01:P9, 05:F6, 02:F11); equal letterboxes are made once per detector (01:P12, 05:F15); the text detector's map
   is copied four times on the host (05:F5, 03:R7, 02:F12).
6. **Video.** Work follows decoded frames, not media time (06:V2); a video with no detector still decodes and
   maps every picture (06:V3); the tracker waits on the host twice per frame and reads back far more than it uses
   (06:V4, 06:V7); the detectors get square inputs with 44 % padding (06:V1, needs an engine rebuild).
7. **Kernels.** On the default path our kernels are the small part of a batch. The arg-max and the YOLO11/v8
   tail can be about 10x faster as kernels (04:K1, 04:K2), which is a few percent of a batch.

**On the 5 to 10x target.** No reviewer found one change that gives it, and each says so. What they do find is
that several limits multiply on the full library plan: admission (about 2x on a mix with HEIC and RAW, by their
arithmetic), then the text path, then CPU decode. Single-model plans (section 2) show where each model alone
stands. The honest statement today: about 2x on the full plan from Rust-only changes is supported by the
reading; more depends on the text path and is to be measured, not promised.

## 2. Baseline

Rows, method and files: [`33_engine_speed_baseline.md`](33_engine_speed_baseline.md). The same script and lists
run again after every wave; a wave is judged on these rows.

What the first pass (loaded host) changes in this plan:

- **The full library plan holds near one figure whatever was tried on the built image:** about 28 photos/s on
  small photos and 18 on 20 MP photos, with more stream connections, a larger admission, FP16 text networks and
  a second process on the card. Wave 1's admission and settings items therefore buy latency, CPU and the mixes
  this baseline does not hold (HEIC and RAW, many small requests), not photos per second on JPEGs.
- **What holds it is not settled.** The one-model rows add up to the full row (35.7 ms a photo predicted,
  28.0 photos/s; 28.3 measured), which says the card is full of model work. But the photos per second also equal
  1000 / the text detector's wall time per call in every row, and FP16 made that network 1.3x faster alone
  without changing its 57 ms call in the mix, which says its one thread is the pace and waits for something
  other than its own arithmetic. The first measurements after the compile wave are therefore: the detector's
  call split into graph time, read and host copies (`08`, open question 3), on a quiet host, before and after
  `speed-ocr` item 4; then two detector calls in flight (`speed-trt-inflight`, first in wave 2).
- **If the card is the limit, a multiple can only come from the model work itself**, which is the owner's ground
  because each item changes an answer or needs an engine build:
  1. *The text detector's input size*: 960 on the long side is about a quarter of the work of 1920 and finds
     less small text (`08` D3.2); it could be an owner-chosen fast profile. A cheap "is there text" pass at low
     resolution before the full one is another option. FP16 alone gave nothing on the full plan (measured).
  2. *Box vectors* are 41 % on small photos: 6.4 boxes a photo at 2.6 ms each. Fewer boxes (a size or class
     rule) or a smaller crop encoder is a product choice.
  3. *The frame encoder* (PE at 336 x 336) costs 5.8 ms a photo in full batches. Its served FP16 engine and the
     crop encoder's both have fused attention (25 `mha` nodes each in the engine inspector, 24 Dec), so the
     known TensorRT loss (`07`, item 2) is not there; what is left is the network's size.
  4. *A second card* doubles a full plan; the engine runs on one today.
- **At 20 MP the decode sets the pace of every cheap plan** (85 photos/s with no model at all, on a host with no
  free core). The quiet pass says how much of that is the loaded host.

## 3. Rules for every lane

- **Branch and worktrees.** Integration branch `int/engine-speed`, worktree
  `.claude/worktrees/engine-speed`. One lane is one agent in `.claude/worktrees/<lane>` on `lane/<lane>` cut from
  the integration branch. Lanes never push or merge.
- **No builds until the coordinator says so.** The host is shared with another project's compile wave. A lane
  runs no `cargo`, `rustc`, Docker, GPU or pre-commit command until its brief says builds are allowed; it writes
  code and tests, and lists them as "pending compile".
- **No commit in the coding pass.** The commit hooks for `engine/` compile the workspace (`cargo-clippy`,
  `cargo-doc`, `cargo-test`, `cargo-check-device-tests`), and a hook is never skipped. A lane leaves its work
  uncommitted in its own worktree with a hand-back that lists every file touched. When builds are allowed, each
  lane's worktree is compiled, fixed and committed one concern at a time with the hooks on (two lanes at a time,
  bounded jobs, the shared `sccache`), then the coordinator merges with `--no-ff` and runs the wave of section 6.
- **Because nothing compiles while a lane writes:** read every name with `rg` before using it, copy signatures
  from the definition, keep each change small and local, and prefer the existing helper to a new one. A change
  that needs a new dependency or a new `unsafe` block says so in the hand-back.
- **Rust rules of the workspace** (`engine/clippy.toml`, pedantic): no `unwrap` or `expect` outside tests, typed
  errors, `// SAFETY:` on every `unsafe` block, `#[expect(lint, reason = "...")]` never `#[allow]`, public items
  documented with `# Errors`. No dead code and no compatibility shim: a replaced path is deleted in the same
  commit.
- **Answers.** Wave 1 changes no answer, with one stated exception (`speed-runtime` item 3): every golden and parity test must pass unchanged. A lane that finds its
  change moves a byte stops and reports. Changes that may move an answer are wave 2 and carry their accuracy bar.
- **Model cache frozen.** Nothing under `export/` and no engine-build setting changes before wave 4; a change
  there costs every install a rebuild of all TensorRT engines.
- **Settings.** A new `OP_*` variable is read once in `settings.rs`, added to `src/config/env_catalog.toml` and to
  the docs the docs check reads, and has a unit test for a malformed value (startup refuses it).
- **Metrics.** A change whose effect cannot be seen in `/metrics` adds the series that shows it (named in the
  card).
- **Docs first.** The card names the documentation page the change follows; the hand-back says it was read.

## 4. Waves

### Wave 0: settings only, on the image already built (no code, no rebuild)

Each is an A/B of the baseline rows on the same image, one setting changed; a setting that wins becomes the
default of the compose file and the installer in wave 1's merge.

| Setting | Values | Why (source) |
|---|---|---|
| `CUDA_DEVICE_MAX_CONNECTIONS` (a CUDA environment variable, set nowhere today) | 8 (the default) against 32 | Streams that share one of the 8 work queues get false dependencies; the engine runs one stream per model, decode lane and video slot (`07_vendor_docs_research.md`, item 1) |
| `OP_FRAME_ENGINE_WORKERS`, `OP_FRAME_ENGINE_LANES`, with `OP_FRAME_ENGINE_INPUT_MIB` = 64 x workers | 16 against 24 and 32 | The count of 16 binds for photos up to 12 MP (02:F1). Without the input region the window per photo shrinks and the A/B measures that (B28) |
| `OP_FRAME_ENGINE_BUDGET_MIB`, with `OP_FRAME_ENGINE_POOL_MIB` raised by the same amount | 2048 against 4096 and 8192 on a 48 GB card | 13 to 14 photos of 20 to 24 MP fit today (02:F1). The pool must stay above the budget by the scratch of the launch threads (B3) |
| `OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS` | 4 against 20 | A refused photo is sent again and read again (02:F4, B8) |
| `OP_VIDEO_DECODE_AHEAD` | off against on | 06:V5 |

Checks that need no rebuild either: `trtexec --dumpLayerInfo` on the shipped PE, MobileCLIP and YOLO engines to
see whether attention is fused (`07`, item 2); the count of `trap` and 64-bit divide instructions inside the
inner loops of the committed PTX (`07`, item 4).

### Wave 1: Rust only, five lanes in parallel

The cards below are the plan after the independent review
([`33_engine_speed_review/09_plan_review.md`](33_engine_speed_review/09_plan_review.md), problems B1 to B31): of
the 16 items first written, 7 stayed with a stated change, 5 were split and 4 moved to wave 2 or were dropped.
A card names the review problem it answers; a lane reads that row before it codes.

Wave 1 adds **one** setting (`OP_FRAME_ENGINE_WAIT`) and **no** new metric family: `frame_engine/src/metrics.rs`
(976 lines) and `settings.rs` (953) sit under the 1000-line cap (B15) and are split by concern as the first commit
of wave 2, when the workspace can be compiled.

| Lane | Delivers | Owns (paths under `engine/crates/`; `FE` = `frame_engine/src`) |
|---|---|---|
| `speed-admit` | A photo's permit falls to what it still holds after its decode; one wait rule | `gpu_frame/src/budget.rs`; `FE/admission.rs`; `FE/photo/{mod,budget,device,fake,tests}.rs`; `FE/engine/{slots,gpu}.rs` |
| `speed-runtime` | Finished batches are answered at once; blocking waits as a setting; batches of any row count | `gpu_runtime/src/{unit,runner}.rs`; `gpu_sched/src/batcher.rs`, `gpu_sched/tests/batcher.rs`; `gpu_frame/src/cuda.rs` and a new file under `gpu_frame/src/cuda/`; `FE/engine/mod.rs`; `FE/settings.rs` |
| `speed-ocr` | The text path without thrown-away passes, repeated photos and host copies | `FE/models/trt/{range,ocr,device}.rs`, `FE/models/trt/range/tests.rs`; `FE/models/{rows,wired,job,in_process,metrics}.rs`; `FE/branches/ocr/`, `FE/branches/mod.rs`; `gpu_frame/src/model_calls.rs`; `gpu_nn/src/net/cuda/trunk/session.rs`, `gpu_nn/src/net/cuda/run/best_read.rs`; `docs/OCR.md` |
| `speed-crops` | No stream wait per resample weight set; a pool threshold that counts the lanes; signals start early | `FE/kernels.rs`; `gpu_frame/src/frame_pool.rs`; `FE/photo/{phases,quality,quality_tests}.rs`; the one constructor line at `FE/engine/mod.rs:228` |
| `speed-video` | Less work per video frame with the same answers | `FE/video/`; `gpu_video/src/`; `gpu_track/src/dcf/device.rs`; `gpu_nn/src/kernels/track.rs`; `gpu_frame/src/cuda/event.rs`; `frame_engine/tests/video_letterbox_device.rs` |

A file outside a lane's row belongs to another lane: report the need, do not edit. After the merge the
coordinator owns the generated and golden files a setting or series touches: `src/config/env_catalog.toml` and
its generated pages, `scripts/codegen/frame_engine_contract.py`, `contracts/`,
`frame_engine/tests/golden/{metrics_families,settings_cases}.json`, `frame_engine/tests/parity_{metrics,settings}.rs`
(B17, B18). A lane lists the rows it needs in its hand-back.

Files a lane edits that are near the 1000-line cap (`scripts/codegen/check_file_size.py`): `FE/video/analyser.rs`
977, `gpu_frame/src/cuda.rs` 963, `FE/engine/gpu.rs` 918, `FE/photo/tests.rs` 903, `FE/kernels.rs` 902,
`gpu_nn/src/net/cuda/trunk/session.rs` 897. A lane that would pass 1000 splits the file by concern first, as a
change of its own.

**`speed-admit`**
1. **Permit shrink, the safe form** (02:F1, 01:P6, 05:F10; B2, B3, B4). The permit is boxed as
   `dyn Send + Sync` inside the frame (`FE/photo/device.rs:66`); it becomes a small trait
   `FrameHold { fn shrink_to(&mut self, bytes: u64) }`, implemented by the real permit
   (`gpu_frame::budget::Permit`, on tokio's `OwnedSemaphorePermit::split`), by `FE/admission.rs` and by the fake
   device (`FE/photo/fake.rs`). It is called after `lane.synchronize()` (`FE/engine/gpu.rs:428`) and before
   `Arc::new(frame)`. The new size is **the frame bytes plus the resample scratch of the widest output written
   after the lane phase** (the same `rows x width x 12` rule of `FE/photo/budget.rs`, with the later outputs
   only: renditions, crops, late inputs, signals). A size that is not smaller is a no-op; both the byte gauge and
   the count stay true. **A photo whose reserve is above the budget is never shrunk**: it runs alone today, and
   its memory refusal is recorded as the permanent `over_budget` (`FE/photo/mod.rs:359-363,549`, pinned by
   `FE/photo/tests.rs:482-504`). Tests: on `Admission` (the shrink returns exactly the difference, FIFO order is
   kept, a drop credits once); a whole-budget photo keeps its whole permit.
   *Size, honestly:* with renditions in the plan the later scratch is close to the first one, so the library
   plan gains little from this alone; a workspace plan frees most of its scratch. The larger admission gains
   are the wave 0 settings and wave 2's `speed-host-decode`.
2. **One wait rule** (02:F4; B8). A photo waits for its permit `min(setting, request deadline - margin)`; the
   margin is one constant, the default of `OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS` stays 4 s, and the overload
   text prints the wait that was really used (`FE/photo/budget.rs:162,215`). A longer wait for ingest is a
   wave 0 measurement of the setting.
3. Dropped: "header before admit" (B7: routing, the hash claim and a bucket GET all use the whole file).

**`speed-runtime`**
1. **Answer a finished batch at once** (03:R2; B19). In `launch_unit`, after `push_back`: while the front unit
   is `Settled`, pop it and resolve it. Order is kept because only the front is answered; `complete_oldest`
   keeps its meaning. `runner.rs:384-396` then sees a smaller `in_flight`: check its `record_exec` accounting.
   Test inline in `unit.rs` (`UnitRunner` is `pub(crate)`): a done unit is answered before the next launch
   begins; the order and out-of-memory tests stay as they are.
2. **Blocking waits as a setting** (03:R6 = 02:F7; B10, B11, B18). `OP_FRAME_ENGINE_WAIT=auto|block|spin`,
   default `auto` (today's behaviour) until the A/B is measured. A **new** method on `gpu_frame::Context`
   (in a new file under `gpu_frame/src/cuda/`; `Context::new` keeps its signature, about 15 tests call it)
   sets the mode through cudarc's safe flag methods (cudarc 0.19.10, `src/driver/safe/core.rs:385,398`) and is
   called right after the context is first retained (`FE/engine/mod.rs:199`). No new `unsafe`. The mode is
   logged at start. Not covered, and said so in the doc comment: a wait on an event made without the blocking
   flag (`gpu_frame/src/cuda/event.rs:57-62`).
3. **Batches of any row count** (03:R4 = 05:F8; B9). The batcher fills a batch up to `max_batch` with whole
   calls in queue order; preferred sizes only decide when a batch leaves before its due time. Two tests pin
   today's rule and are rewritten: `gpu_sched/tests/batcher.rs:95-108` and `:160-173`. **This is the one
   stated exception to "no answer change" in wave 1**: a vector can move in its last bits when its batch size
   changes, as it already does with load. It touches only `gpu_sched`, is committed alone, merged last and
   benched with and without (B31), so a moved golden or a slower row points at it.
4. Dropped: one hash per plan file (B20: the second hash is deliberate).

**`speed-ocr`** (design, code sketches and test names: `08_ocr_design.md`; its section letters are used here)
1. D0: wire the two existing new-shape counters on the TensorRT range rows (constructor call in
   `FE/models/trt/device.rs:228`). No new family: the batches-by-width counter comes with the buckets in wave 2.
2. D2 point 5 only: a shape met for the first time is answered by its first pass; the capture happens on its
   second use. No pass is run and thrown away.
3. D5 points 1 and 2: the 15 s call limit starts when the batch holding the call starts to run; waiting in the
   queue is bounded by the request's deadline. A queue is then never reported as a dead model server and the
   photo is not run again.
4. D3.5: the detector's map is handed over once and thresholded in one pass; boxes bit-identical
   (`golden/ocr_db.json` unchanged, and a random-mask test of the new scan against the old before the old is
   deleted). D3.4: the wrong comment on the tuned shape.
5. D6: the best-class read with buffers allocated once and one wait; the wrong sentence in `docs/OCR.md`.
6. D4 (one upload per launch job) last, if time allows.
7. Not in this lane: D6 "R2" is `speed-runtime` item 1; the prepared set, the buckets and the gate are wave 2.

**`speed-crops`**
1. **Ordered weight upload** (01:P9 = 05:F6 = 02:F11; B23). `upload_ordered` beside `upload` in
   `gpu_frame/src/frame_pool.rs`, used only by `PrepKernels::weights` (`FE/kernels.rs:732-741`): every user of a
   weight set launches on the stream it was uploaded on (CUDA Programming Guide, "Streams": work in one stream
   runs in issue order). The colour table (`FE/engine/gpu.rs:290-296`) and any buffer handed to another stream
   keep the waiting `upload`. The module text at `FE/kernels.rs:15-18` is corrected. Proof: the crop goldens in
   the device wave and a measured row; no stub test can count stream waits (the fake device runs no kernels).
2. **Pool threshold** (01:P8; B24). The nvJPEG lanes allocate from the same pool, so the release threshold
   becomes cap plus lane budget, through a second constructor of `FramePool` (11 files call `new`, which stays),
   called at `FE/engine/mod.rs:228`.
3. **Signals start after round 1** (the first step of 02:F5; B14). `run_signals` (`FE/photo/quality.rs:29-75`)
   is split into a start and a finish; the job is started after round 1 and collected in `finish`
   (`FE/photo/phases.rs`), keeping "a failed job ends only its branch". Renditions stay where they are: moved
   earlier they would sit in the FIFO launch pool ahead of the launches that feed the models, and
   `FE/photo/text_tests.rs:271-287` pins their order.

**`speed-video`**
1. **Map on demand** (06:V3, first step; B1). A `FrameSink` method "is this picture wanted", default yes,
   asked in `Core::show` before `make_room`; a picture nobody wants is not mapped or converted. It is still
   counted in `frames`, and no picture is skipped before the decoder's charge has been made true once. Dropping
   pictures before decode is wave 2.
2. **One device-side order instead of a host wait; half the read-back** (06:V4, 06:V7; B12, B13).
   `Event::order(&self, ctx, &CudaStream)` beside `record_on` with the same context check (one new `unsafe`
   block with its `// SAFETY:` text); `await_convert(slot, backend)` is called per visual before `step_with`
   (implementers: `FE/video/card.rs:710`, `test_support.rs:434`, `tests/fences.rs:116`). `peak_maps_at` is used
   on **every** frame (new layout `[target][4 + n*n]`, `gpu_track/src/dcf/device.rs:480-482,614-621`);
   `peak_at` then has no product caller and is deleted or test-gated (`check_rust_unused_pub.py`).
3. **Charges** (06:V9; B26). The admission check, the estimate and `true_up` add the same term for the output
   surfaces and the tracker state; a reduction charges the smaller amount first instead of giving the whole
   charge back and asking again. The smallest profile (727 MiB pool) still admits what it admits today
   (`FE/video/analyser/tests/lookahead.rs:35-45,291-360`).
4. **No allocation per letterbox launch** (06:V11; B27). The descriptor block lives in the video's `Writer` and
   is refilled in stream order. Events are **not** reused: slots, held pictures and fences keep an
   `Arc<Event>` and ask whether it is done.
5. First change of the lane: `FE/video/analyser.rs` (977 lines) is split by concern.

### Wave 2: after wave 1 is merged, compiled and measured

First commit of the wave: `FE/metrics.rs` and `FE/settings.rs` split by concern (B15).

| Lane | Delivers | Findings | Note |
|---|---|---|---|
| `speed-trt-inflight` | Launch and finish split for the TensorRT sessions, so two batches are in flight | 03:R3 = 04:K9 = 05:F7 | Rust only; medium risk (buffer lifetime, guard order); device tests judge it |
| `speed-branch-chains` | A photo's branches run as concurrent chains after round 1 | 02:F5 = 05:F9 | Rust only; cancel and overload paths |
| `speed-ocr-widths` | Recogniser width buckets, the prepared set of 32 shapes with row classes, and the backlog gate at the door | 05:F1, 05:F2, 02:F6; `08_ocr_design.md` D1, D2 points 1 to 4, D5 point 3 | **Answer change** (D1): word accuracy and character error rate keep 0.99 of today's on COCO-Text lines, lines wider than 320 reported alone |
| `speed-video-cadence` | Detector and tracker cadence in media time | 06:V2 | **Answer change** on clips above 30 fps |
| `speed-contexts` | Contexts and graphs for the batch sizes used, not every size | 03:R5 | Depends on what 03:R4 makes the batcher send |
| `speed-host-decode` | HEIC, RAW and the other host-route photos decode on a CPU pool of their own before they take a device permit; a fresh device deadline after the decode; pinned upload | 02:F2 = 01:P1, 01:P13 | B5, B6: a new pool, a new `Device` method, `stage_round1` after the permit, release on cancel. Tests that change are listed in B6. A JPEG that nvJPEG refuses is still decoded on the lane with the permit |
| `speed-nvjpeg-free` | An nvJPEG free does not wait for the whole context; lanes share buffers | 01:P7, 01:P10 | Photos over 26 MP stall every model and video today; matters on a 12 GB card |
| `speed-video-skip` | Packets of pictures nobody references are dropped before the parser | 06:V3 (second step) | B1: by NAL type, H.264 and HEVC only, keeping the picture a still is due on; defines what `frames` counts |
| `speed-small` | One letterbox per distinct input; planar rendition input; the batches-by-width counter | 01:P12 = 05:F15, 01:P15 | B22, B25: each needs its bytes shown equal on a card |
| `speed-client` | The API's cap on engine calls across processes; overloads wait instead of failing | 02:F4 (client half) | Python |

### Wave 3: kernels (needs the kernel builder and a card)

04:K1 (arg-max, one thread per anchor), 04:K2 (score filter first, late decode, shared-memory suppression),
04:K4 (finite guard folded into the arg-max), 04:K5 (video letterbox); CUDA C: the sums kernel (02:F8, 01:P14),
one batched crop launch (01:P11), a rendition cascade (02:F9, answer change). Each keeps its host reference and
tolerance row; a kernel that must store the same bytes says so in its test.

### Wave 4: one batch of engine-build changes (a full engine rebuild on every install)

Collected so the rebuild is paid once: PE image and crop encoders share weights (03:R10); the text detector's
profile and batch (05:F4, `08` D3.3 and D3.4); the recogniser's arg-max in the graph and its wider-batch profile (`08` section C); the engines' tuning batch (03:R11, 05:F16); rectangular detector inputs for
video (06:V1); the recogniser's output (03:R9); a TensorRT text tower (03:R12). Each needs its accuracy bar and
its measured gain before it joins the batch.

### An owner decision: FP16 for the two text networks

Both run FP32 today because FP16 misses a bar of *agreement with FP32* (mask overlap 0.889 against 0.95), not an
accuracy bar. It needs the existing setting `OP_FRAME_ENGINE_OCR_PRECISION=fp16` and an engine build per install,
no export change. What was measured on 24 Dec, on private FP16 copies of the two engines:

- **Speed** (baseline, "FP16 text networks"): 1.3x on text-only work, nothing on the full library plan as it
  runs today.
- **Answers** ([`10_fp16_ocr_accuracy.md`](33_engine_speed_review/10_fp16_ocr_accuracy.md), through the engine
  with the product's text plan): with true text (COCO-Text 400, TextOCR 400) FP16 keeps 99.85 % or more of every
  FP32 score and no difference can be told from chance. On 548 public photos of 8 to 51 MP it finds 99.1 % of
  the lines FP32 finds, adds one false line on 175 photos without text, and 93.7 % of matched lines have exactly
  the same text (97.0 % where both scores are 0.5 or more). Each arm repeats itself exactly, so these differences
  are the precision's.
- **What is still missing:** true text for large photos. No public set on this host has it, so on large photos
  the evidence is agreement, not accuracy. Text under 16 px on large photos is thin (56 lines). Other cards than
  the A6000 were not run.

So the accuracy side no longer speaks against FP16, and the speed side does not yet speak for it on the full plan.
Decide it together with the detector's input size, after the wave 1 measurements say what paces the detector in
the mix. If the owner decides for it, the lane changes the default and the agreement bar's wording, moves the
comparison scripts into `scripts/bench/`, and adds a labelled set of large photos with dense text. Until then
nothing changes.

### Not planned here

Hardware JPEG decode (01:P5: Ada and newer cards only), HEIC through NVDEC (01:P3: feasibility first), video on
two cards (06:V12, plan 05 L-i). They are recorded in the review files, as are the small findings no wave takes: 02:F10, 02:F13, 03:R14, 04:K6 to K8, 05:F11, 05:F13, 06:V06, 06:V8, 06:V10. 01:P4 is covered by `speed-runtime` item 2 and 05:F12 by `speed-ocr` item 4. Dropped after review: 03:R13 (B20) and the header-first read of 02:F4 (B7).

## 5. Order and dependencies

1. Baseline rows (section 2) under load, then on a quiet host; the wave 0 settings on the same image.
2. Wave 1 lanes code in parallel, with no build and no commit.
3. When builds are allowed: each lane's worktree is compiled, fixed and committed (hooks on); the coordinator
   checks each hand-back against the code and merges with `--no-ff`, one merge commit per lane so each can be
   reverted alone; the batcher change of `speed-runtime` is merged last. (Since `fam-idle-batch` merged on top of
   it, the batcher change can no longer be reverted alone: the idle launch `132fb5aba7` is reverted first.)
4. The wave of section 6 on the merged tree. Reds go back to one lane each.
5. Baseline rows again on the merged build, once without and once with the batcher change. The numbers decide
   the order of wave 2.
6. Wave 2, then 3, then 4, each closed by the same rows.

Between lanes: the permit shrink and the early signals both add scratch that no permit charges for a moment, so
the shrink keeps the later scratch (admit 1). The blocking-wait setting is measured after `speed-crops` 1 and
`speed-video` 2 are merged (they remove host waits), at 1 and at 128 photos in flight. `speed-admit` 2 and
`speed-ocr` 3 both spend the request's deadline and use one margin constant. Wave 2's `speed-contexts` is designed
from the batch sizes measured after `speed-runtime` 3.

## 6. The compile and test wave, in two stages

The host is shared with another project that compiles hard. So the work is split by what it costs the host.
Stage A runs beside that load at a small, agreed share. Stage B wants most of the CPU and one whole card, and
waits until the other project is done or gives a window.

### Stage A: at a small share, any time (8 build jobs, niced, one build at a time)

1. Each lane compiles, fixes, tests its own crates and commits in its worktree (the lane brief). One lane at a
   time. The lanes share ONE build folder, one after another: every command that can compile, `git commit`
   included, runs with the same exported `CARGO_TARGET_DIR` and `CARGO_BUILD_JOBS=8`. Cargo then reuses the
   compiled dependencies and only the workspace crates are built again. (The wrapper `scripts/dev/native_cargo.sh`
   gives each checkout its own folder through `CARGO_TARGET_DIR`, and the shared compile cache keys on every
   `CARGO_*` variable, so separate folders start cold each time: about 20 to 44 GB and 30 to 40 minutes on the
   loaded host. Tooling item: let the wrapper pass the folder as `--config build.target-dir=...` where the
   command is cargo; measure the hit rate before and after.)
2. Merge the lanes into `int/engine-speed` with `--no-ff`, `speed-runtime`'s batcher commit last. A merge that
   touches `engine/` runs the pre-merge-commit hooks, which compile and test: run it as
   `nice -n 19 env CARGO_BUILD_JOBS=8 CARGO_TARGET_DIR=<the shared folder> git merge --no-ff <branch>`, in the
   background, never under `timeout`. The worktree needs `frontend/node_modules` linked to the main checkout's
   (the duplicate-code hook).
3. Research, reviews and documents. Short settings rows on our own card (the kit, section "How to run these
   rows again" of the baseline), which use little CPU.

### Stage B: the heavy wave, when the host is free

**The whole wave as one ordered command list, with plan 34's and plan 35's steps in place, is [the stage B runbook](36_stage_b_runbook.md). Where it differs from the text below (tags, the two extra images, the order of the kernel lanes), the runbook is right.**

Before it starts: the other project says it is done or sends its START message, the card is free
(`nvidia-smi`), the build disk has 250 GB free. Then, from the worktree of `int/engine-speed`, in this order. A red
stops the wave and goes back to one lane.

```bash
# 1. the merged tree, host only
scripts/dev/native_cargo.sh cargo fmt --all -- --check
scripts/dev/native_cargo.sh cargo clippy --workspace --all-targets --locked -- -D warnings
scripts/dev/native_cargo.sh cargo test --workspace --locked
scripts/dev/native_cargo.sh cargo xtask kernels check
.venv/bin/python -m pytest tests/ -q --no-cov -m 'not live and not families and not db and not native and not differential'
.venv/bin/python -m pytest tests/native/ -q --no-cov -m native
make contracts-check
.venv/bin/python scripts/docs/build_roadmap.py          # the roadmap data is stale since the plan was indexed
.venv/bin/pre-commit run --all-files
.venv/bin/pre-commit run --all-files --hook-stage pre-push

# 2. the card: every device test and golden, one card, nothing else on it
scripts/test/gpu_device_tests.sh --gpu <card> --env-file <main checkout>/scripts/test/test_inputs.env

# 3. the image of the branch, then the same rows as the baseline
docker build -f docker/frame-engine/Dockerfile --build-context contracts_json=contracts/json \
    -t op-local/openprocessor-frame-engine:speed-wave1 .
#    then the kit: scripts/bench/engine_speed/README.md, steps 5 to 8, with BENCH_IMAGE set to that tag,
#    the lists and plans of the baseline pass, the tag `wave1`, and twice more: an image with the idle launch
#    `132fb5aba7` reverted, and one with that and then the batcher commit reverted (the batcher commit alone
#    does not revert cleanly). Each change is judged alone against its neighbour (runbook S4.1, S6.4).
.venv/bin/python scripts/bench/engine_speed/report.py compare <baseline rows> <wave1 rows>
```

What the card step must show for wave 1, beyond green (collected from the lanes' hand-backs):

| Lane | New or changed device test | What else to look at on the card |
|---|---|---|
| `speed-runtime` | `frame_engine/tests/wait_mode_device.rs` (the driver takes every wait mode) | The goldens and parity tests with the batcher change in. CPU per photo with `OP_FRAME_ENGINE_WAIT=block` against `spin` on the full plan |
| `speed-crops` | `gpu_frame/tests/frame_pool_device.rs` (an ordered upload keeps its bytes when its source is reused at once) | Crop goldens. The first doubt is the lifetime of the upload's source |
| `speed-admit` | none new: the shrink on the real lane (`frame_engine/src/engine/gpu.rs`) is covered only through the fake | That no branch writes more scratch after the decode than the round-1 charge. Refusals and held memory on a 20 MP row at 32 and 64 in flight. Whether the 5 s run margin fits a loaded run |
| `speed-ocr` | the first-pass and best-class tests of the TensorRT trunk | Text goldens unchanged. The text detector's wall time per call, alone and in the full plan, split into graph time and host time |
| `speed-video` | the event-order and sink tests of `gpu_frame` and `gpu_video` | Tracker goldens. Frames per second at 1, 4 and 16 slots |

A wave is accepted when no golden or parity test moved, no row is slower beyond its run-to-run spread (3 % on
the loaded host), and the rows the wave aimed at are faster. The result table goes into
`33_engine_speed_baseline.md`, "After each wave". Timing never decides a device test: a test that asserts a
duration is rewritten to judge order or counts before the wave.

### What comes after wave 1: plan 34

[`34_engine_families_and_kernels_plan.md`](34_engine_families_and_kernels_plan.md) continues this plan. It holds the
lane cards for the whole YOLO26 family (detect, pose, segment, oriented boxes, classify), the kernel work left
after plan 12, batching and sizing, and the measurements that decide their order. It takes over three items of
this plan by name: the first item of `speed-small` (one canvas per distinct input), `speed-trt-inflight`, and
wave 3's arg-max items. Its section E lists the steps the heavy wave gains. Its lanes follow the same two stages.

## 7. Open questions that only a measurement answers

- How much of a batch's 30 to 50 ms in the evidence run was card sharing, text-path captures or the loaded host
  (03 section E2 gives the profiler run).
- The split of `decode` seconds by route (needs the label of `speed-admit` item 2).
- Whether blocking waits cost latency at one photo in flight (the setting of `speed-runtime` item 3 gives the A/B).
- The worker and lane counts once the permit is smaller (sweep 16, 24, 32).

## 8. State of the work (25 Dec 2026)

Wave 1 is **compiled, committed and merged** into `int/engine-speed`: six merges in the order of section 6
(runtime part 1, crops, admit, ocr, video, and the batcher change last), each with the engine hooks on. Every
lane compiled without a design change. The host tests of each lane passed (between 1,346 and 2,113 per lane,
by the crates it touched), and each lane saw its behaviour tests fail on the old code first. **Nothing of
wave 1 has run on a card, and no speed is measured.** That is stage B of section 6.

What was added after the lanes' first hand-backs:

- `speed-ocr`: an independent review of its `unsafe` graph capture, which now also runs while serving. The
  review found no sequence that gives a wrong answer. Its fixes are merged: a guard that ends an abandoned
  capture (a panic or a stored driver error could leave the stream capturing), a complete SAFETY text, the
  drop order of two structs, three host tests, and five card tests for the dangerous orders. Two of those card
  results need care: the pinned-memory test may fail and would then confirm an older open question (pinned
  memory is freed outside the gate), and one case rests on an assumption about a synchronise during capture.
- `speed-video`: the extra memory charge for output surfaces and tracker state was left out. It would cut the
  1080p videos that fit from 17 to 13 and refuse 8K. It is an owner decision after stage B measures real use.
- Still open from the lanes: the doc comment of the call limit in `frame_engine/src/settings.rs` (it counts
  from the batch's start now), short real sleeps in `frame_engine/src/photo/tests_admit.rs`, three capture
  isolation tests in `gpu_nn/tests/gpu/capture_isolation.rs` that no automated run reaches, a lint error in a
  card test of `vit_rs`, and the changelog entries of the wave.

The table below is the lanes' first hand-back, kept as the record of what each wrote.

| Lane | Written | Left out or changed against the card | Look first when compiling |
|---|---|---|---|
| `speed-admit` | Permit shrink (`Permit::shrink_to` on `OwnedSemaphorePermit::split`, trait `FrameHold`, target = frame plus the scratch of the widest later output; a whole-budget photo is never shrunk). One wait rule: `min(setting, time left - RUN_MARGIN)` for the host and the frame budget together; the overload text prints the wait given | The photo count does not fall on a shrink (the photo is still in work). `RUN_MARGIN` is 5 s by judgement: with less than 9 s left the default 4 s wait is shorter than today. A text-line reader plan is charged the reader's width | Timings in `photo/tests_admit.rs` on a loaded host; `gpu_memory` answers and the pool peak (rendition buffers and two jobs of one photo are charged to no permit, as before, with less slack now) |
| `speed-runtime` | Units finished inside their launch are answered there, front first. `OP_FRAME_ENGINE_WAIT=auto\|block\|spin` (default `auto`, no driver call) through `Context::set_wait_mode` in `gpu_frame/src/cuda/wait_mode.rs`. The batcher: a group leaves early at its least preferred size or the cap, and the batch that leaves takes whole calls up to `max_batch` | A finished unit behind a queued one is answered when that one completes. `block` does not cover waits on events made without the blocking flag (`gpu_runtime/src/cuda.rs:232`, the video convert) | `settings.rs` is at 986 lines; the two rewritten batcher tests; rows the coordinator adds: `env_catalog.toml` and `settings_cases.json` for the new setting |
| `speed-ocr` | The detector map read in place and scanned in one pass (`08` D3.5); the call limit counted from the start of the call's own batch (D5 points 1, 2); a one-batch session answers its first use with a plain pass and captures on the second (D2 point 5, new `trunk/pass.rs`); the best-class read with buffers kept and one pinned read-back (D6); the two shape-load counters on TensorRT (D0); one upload per recogniser call (D4) | The arg-max is still launched after the graph, not captured in it. One upload per launch job needs `engine/gpu.rs`. `bytemuck` is a new direct dependency of `frame_engine` (already in the lock file), and tokio's `test-util` for tests: `ATTRIBUTION.md` needs the row | `trunk/session.rs` `queue_pass` and `load_in` (borrows; `load_in` is near the 100-line lint); `trunk/pass.rs` `capture` (the existing `unsafe` capture, now also run while serving: review its `SAFETY` text); `run/best_read.rs` `read_best_into`; texts that still say the limit covers the queue (`docs-site` frame-engine and environment pages, `env_catalog.toml`, `settings.rs:72`) |
| `speed-crops` | `FramePool::upload_ordered` for the resample weights (one stream; pageable source staged by the driver, the contract of `Stream::copy_from_host`); `FramePool::with_lane_budget` (release threshold = cap plus the lanes' bytes); signals start first after round 1 and are collected in `finish` | The driver still synchronises the stream before a copy from pageable memory ("API synchronization behavior"), so only a measured row shows the gain; pinned weights are a wave 2 item. The threshold counts the most lanes that can start, which is too many on a small card | `photo/phases.rs` `finish<D: Device<Input = I>>` (`Later` became `Later<I>`); the `signals` stage seconds now mean max(job time, wait in finish) |
| `speed-video` | `analyser.rs` split into `analyser/decode.rs` and `analyser/track.rs`; `Event::order` (the one new `unsafe`) so each tracker's stream waits for the convert on the card; `peak_maps_at` on every frame (260 floats a target instead of 516); `FrameSink::wants` before `make_room`; one descriptor block per writer | Map on demand saves nothing on the default tracker profile (the correlation filter reads every picture). Interlaced sequences still map every picture. **The added charge of 06:V9 is left out**: with it the smallest profile (762 MB at 1080p) admits 13 videos instead of 17, and one 8K video never fits; only "a reduction never falls below what the decoder needs" is in. Decision for wave 2: a larger cap, fewer default slots, or the documented under-count | `gpu_video/src/session.rs` `Core::show` (a damaged picture may be counted less often); `gpu_nn/src/kernels/vprep.rs` `DescriptorBlock` (borrow order, drop on another thread); `analyser/tests/golden.rs` is at 999 lines |

Added to wave 2 from the lanes: resample weights uploaded from pinned memory (removes the driver's own stream
synchronisation, `speed-small`); the arg-max inside the recogniser's captured graph; one upload per launch job for
the line warps; the video charge decision above.
