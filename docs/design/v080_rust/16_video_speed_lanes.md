# v0.8.0 plan 16: video speed and processing, what is done and the lanes still open

Status: **built. Built: the video speed lanes, merged. Open: K2 casts only on evidence.** on `int/v080` at `6bef0dc7a3` (code read in the `int-v080` worktree). Owner
direction of 12 Dec: the TensorRT-like native work includes the video speed and processing; code everything in
parallel now, measure after all coding. This file takes stock of the video frame path against the measured
findings, ranks what is still open, and cards the lanes. It does not re-plan the tracker (plan 14's planner owns
`gpu_track` and the track side) or the fusion lanes of [plan 12](12_native_fusion_plan.md) (F4, F5, F6, K2 are
running).

The user's job comes first: a person points the app at photos and videos, the detectors find the objects, the person
labels them in their own classes cluster by cluster, then exports and trains a model. For video that means the
engine must analyse many videos at once, fast and light on the card, so the stills and boxes reach labeling; every
lane below serves that rate, the start time or the card memory, and nothing else.

Paths are under `engine/crates/` unless they start at the repository root. Codes V1 to V5 are local to this plan
(plain names first, codes after). Marks: [M] measured, [I] inferred from code or arithmetic, [P] plan estimate,
[U] unknown until measured.

## 1. What the findings were

**W0, the coordinator's measurement** (private results `artifacts_local/native_runtime/video_gate/W0_RESULTS.md`).
Taken on `int/v080` at `3df5c7b32d`, **before** the scheduler (A1), session (B2), staged pipeline (D1) and later lanes
merged; every speed figure untimed (host load 20 to 62), the start split GPU-bound and solid:

- Engine load about 175 s: 166 s of it FP32 eager passes run before each FP32 graph capture (`conv_nhwc_f32` 163 s;
  SCRFD 64 sizes 121 s, YOLO 32 sizes 45 s); FP16 eager passes 5.4 s (YOLO 1.2, SCRFD 4.2); all 192 captures and
  instantiates 0.24 s; host work under 3 s [M].
- Base VRAM 4,886 MiB: SCRFD arena 2,200, YOLO arena 900, input arena 1,024, context about 336, captured inputs 225,
  graphs about 115, weights about 80 [M].
- One video 90 to 102 frames/s, six 276 to 290, sixteen 320 to 326 [M, untimed]; mean batch 1.0 to 3.7; every call
  waited the full 5 ms batch window (5.2 ms at one video against 4.3 ms of compute); the real CUDA path fed no queue or
  batch series [M].
- Memory slope 68.6 MiB per video from 1 to 6, 42 to 46 MiB from 6 to 16 [M].

**The end-to-end video code review** (28 items, mapped to owners in plan 06 section 6.3). Speed items: 46 % of the
time in batcher waits (item 14), about 10 host waits per detector frame (item 15), NVDEC with no decode-ahead
(item 16). Its bug items went to v8-video-robust, C1 and D1 (all merged).

## 2. Stock-take: each finding against today's code

| Finding | State | Evidence (file:line on `6bef0dc7a3`) |
|---|---|---|
| FP32 eager warm-up and FP32 graphs (166 s of 175) | **done** (B2 `v8-vp-sessions`, merge `041fc11fc5`) | `gpu_nn/src/net/cuda/dual.rs:10` ("an FP16 session holds no FP32 graph and runs no FP32 warm-up pass"); only flagged images rerun in FP32 eagerly, `gpu_nn/src/net/cuda/dual/rerun.rs:1`; `op_frame_engine_model_fp16_reruns`, `frame_engine/src/models/metrics.rs:105`. Real-engine load not re-measured (owed) |
| FP16 eager pass per batch size before each capture (5.4 s at W0; times 3 with rect shapes) | **open** (V1) | `gpu_nn/src/net/cuda/graph.rs:205` to `:213`: every size uploads a zero input, runs `bound.run`, synchronizes, then captures; the module comment `graph.rs:13` gives the reason (cuBLASLt plans), which conv-only programs do not have |
| Capture count (192 at W0) | **partly**: FP16 only now (96 per shape); the configs still allow 32 and 64 | `models/yolo26_small_trt/config.pbtxt` max 32, `models/scrfd_10g_bnkps_uint8/config.pbtxt` and `models/scrfd_10g_bnkps/config.pbtxt` max 64; owner question 4 of plan 06 (max 16) not applied (V5) |
| Precision arenas (SCRFD 2.2 GB, YOLO 0.9 GB) | **done** for precision (B2: 1,100 and 450 MiB measured on the planner); **open** for the max batch (V5) | `gpu_nn/src/net/cuda/dual.rs:177` (`PrecisionSessions`, `SessionShape`); one shared arena for the three rect shapes (D2, `0ab041ecf7`) |
| Input arena 1 GiB | **open, not a lane here**: sized by the installer's GPU profile | `frame_engine/src/settings.rs:160` (default 1,024), `:224`; `setup-openprocessor.sh:1548`, `scripts/lib/gpu.sh:159` (coordinator row R-region below) |
| Own streams per model | **done** (B2) | `frame_engine/src/models/device.rs:90` (`session_runtime`: one kernel runtime and stream per capturing session); per-video prep stream `frame_engine/src/video/card.rs:348` |
| Every call waits the 5 ms window | **done** (A1 `v8-vp-sched`, `eea1621d65`): video calls carry their own zero delay and a per-video key | `frame_engine/src/video/card.rs:56` (`VIDEO_CALL_DELAY = ZERO`), `:520` to `:523`; `gpu_sched/src/batcher.rs:344` (due = enqueued + own delay). The 0, 0.5, 1 ms arm is owed |
| Real CUDA path feeds no queue/batch metrics | **done** (A1) | `frame_engine/src/models/families.rs:429` wraps every family in `Metered`; `op_frame_engine_model_batch_rows`, `..._queue_wait_seconds` (`models/metrics.rs:66`, `:86`) |
| Video stage timers on `/metrics` | **open** (V2): stage clocks exist, but only as a debug log at the end of a run | `frame_engine/src/video/metrics.rs:1` to `:5` ("No Prometheus series"), `:185` (`log_sink`), wired at `frame_engine/src/video/wiring.rs:412`; no `op_frame_engine_video_*` series in `frame_engine/src/metrics.rs` |
| Mean batch 1 to 3.7 | **done in code** (D1 look-ahead: a video submits up to 4 future detector frames), **not re-measured** | `frame_engine/src/video/stage.rs:54` to `:65` (`LOOKAHEAD_TARGET_BATCH` 4, `lookahead`) |
| 10 host waits per detector frame | **partly**: D1 removed the per-input syncs (one event hands the inputs to the models); A2 removed the tracker's per-call events. Left per detector frame with the visual tracker on: map (inherent), the convert sync, two answer waits, the tracker's read and its learn sync, about 6 | convert sync `frame_engine/src/video/card.rs:428` (V3); answers `frame_engine/src/video/stage.rs:514`; tracker `gpu_track/src/dcf/device.rs:485` (learn) and `:498` (read): **tracker-owned, handed to plan 14** (section 6) |
| NVDEC no decode-ahead | **partly**: the decode thread runs ahead of the track thread (D1); the display delay exists in the crate (C2, `8e85aab8e6`) but the product cannot set it; one output surface, so a frame must be fully converted before the next map | `gpu_video/src/session.rs:455` (`open_with_display_delay`), product opens with 0 at `frame_engine/src/video/wiring.rs:323` to `:324`; `gpu_video/src/ffi.rs:247` (`num_output_surfaces: 1`) (V2 knob, V3 surfaces) |
| 46 % of time in batcher wait | **done** (A1 zero delay) | as the 5 ms row |
| Convert and detector inputs: one launch (plan 06 §2.4, K4b) | **partly**: convert on `vprep` (E2, `ef6bb677e5`); the letterbox kernel K4b is built and exact but **has no caller**: video inputs still use the photo resample (two passes) plus up to four pad memsets per call | `gpu_nn/src/kernels/vprep.rs:305` (`letterbox`, only definition); `frame_engine/src/video/card.rs:366` to `:397` (`write_input`), `video/bands.rs` (V3) |
| Face rows read whole | **done** (E3 `6975b10b6d`; the video caller since `c150f4551d`) | `frame_engine/src/video/analyser.rs:550` (`detector_floor` picks the cell read) |
| Rect detector inputs | **done in code, off** (D2, F1): arms R0/R1 owed | `frame_engine/src/video/settings.rs:204` to `:205`, `:230` |
| Admission by bytes, busy is `UNAVAILABLE` | **done** (D1) | `frame_engine/src/video/ring.rs:60` to `:71`; `video/stage.rs:43` (`BUSY_BOUND`) |
| Per-image FP16 cast launch at batch 64 (B2 owed its cost) | **open, small** | `gpu_nn/src/net/cuda/run16.rs` (one cast launch per image); K2's file now (section 6) |
| Runner waits for a batch's outputs before launching the next (plan 06a F2) | **open** (V4) | `gpu_runtime/src/runner.rs` (one batch per loop), `gpu_nn/src/net/cuda/run/readback.rs:5` (one wait per batch) |
| Tracker learn sync (plan 06a E1) | **open, tracker-owned** | `gpu_track/src/dcf/device.rs:485` (`learn` ends with `finish`, a stream sync); plan 14 does not mention it (section 6) |
| NV12 look-ahead ring (plan 06a F3) | **on evidence only** | fallback for a failed memory slope; no row yet |

Which lanes A1 to F3 of [06a](06a_video_lanes_and_order.md) merged: A1, A2, A3, B1, B2, C1, C2, D1, D2, E2, E3, F1
(plus plan 05 L-v, L-f, L-p). Not merged: E1 (tracker), F2 (V4 here), F3 (fallback).

## 3. Which video models the running fusion lanes help

On the card per frame the video runs two networks: the object detector (YOLO26 s by default) and the face detector
(SCRFD 10G). Everything else runs on the kept stills through the photo engine (plan 13: `embed_frame`, `ocr`,
`faces` + `face_embed`, `pose`, and SAM 3 prompts in the segmenter service).

| Model, where it runs on video | Merged plan 12 work | Running plan 12 lane | Note |
|---|---|---|---|
| YOLO26 s, every detector frame (engine) | F1 tile per served batch, K1 larger tiles | **F5** (sibling 1x1: `yolors/src/arch/**`, lane `v8-fuse-siblings`) | video batches are 1 to 4, so F1's small-batch tile buckets matter more than K1's large tiles |
| SCRFD 10G, every face pass (engine) | F1, K1 | **F5 card names the SCRFD heads**, but the lane's diff so far touches `yolors` only | if F5 leaves SCRFD out, a short follow-up in `faces_rs/src/scrfd/**` after F5 merges (coordinator's call; not carded here) |
| ArcFace (`face_embed` on stills) | F1 (its largest gain), F2 (fc) | **K2** PReLU in the conv epilogue | |
| PE `embed_frame` (stills, poster) | F2, F3 | **F6** GELU with the GEMM | |
| PP-OCRv6 det and rec (`ocr` on stills) | F3 | **F6** (`pw1`), K2 (SE, if S0 says) | |
| YOLO26 pose (`pose` on stills) | F1, K1 | **F5** applies where it shares the C3k2 blocks | |
| Plate reader (video plate reading, owner task 208, later) | F2, F3 | **F4** head padding (`vit_rs/src/cct/**`) | |

No lane below touches a file of F4, F5, F6 or K2 (checked against their worktrees' diffs on 12 Dec: F6 edits
`gpu_nn/src/net/cuda/{dual,run,lower,lower16,op_info,seq16}.rs` and `kernels/linear.rs`; K2 edits `run16.rs`,
`lower16.rs`, `mod.rs`, `kernels/convmma.rs` and the kernel sources).

## 4. Open items ranked by expected gain

The baseline is W0 with the merged lanes' own measured or computed changes applied; every "after" figure is [I] or
[P] until the coordinator's round. The bars are plan 06 section 1 (6 videos at least 450 frames/s, one video at least
200, slope at most 45 MiB, base at most 1,500 MiB video-only) and plan 00's B5 (warm start at most 10 s).

| Rank | Item | Bar it moves | Arithmetic |
|---|---|---|---|
| 1 | **Detector max batch 16** (V5) plus the input arena sized for video (row R-region) | base VRAM | W0 base 4,886 MiB; B2 halved the arenas (SCRFD 2,200 to 1,100, YOLO 900 to 450 [M on the planner]) and dropped the FP32 captured inputs (-112) and half the graphs (-about 57): about 3,170 MiB [I]. An arena is the largest plan, linear in the max batch (B2's lease tests): SCRFD 64 to 16 is 1,100 to about 275, YOLO 32 to 16 is 450 to about 225, captured inputs 112 to 38, graphs 96 to 32 per shape (-about 40): about **-1,170 MiB, to about 2,000** [I]. The input arena then decides the 1,500 bar: video needs `W` calls per model per video (plan 06 §2.6: 2.3 MiB at W 1 square), about 40 MiB at 16 videos; 1,024 to 128 MiB brings the base to about **1,100 MiB** [I]. Video speed unchanged (its batches are at most about 4). Photo risk: per-image cost at batch 16 against 32 (the coordinator's photo rows decide, owner question 4) |
| 2 | **One eager pass per launch plan, not per size** (V1) | start time (B5) | FP16 eager passes 5.4 s of the detectors' load [M at W0]; after B2 the detectors' load is about 5.4 + 3 (host) + 0.24 (captures) = about 8.6 s [I]. Kernel functions are resolved when a kernel set is built (`gpu_nn/src/kernels/convmma.rs:408`, `conv.rs:289`, cudakit 0.3.0 `Runtime::function`), so a conv-only program needs no pass to load kernels; the passes then cost about 0, and the load about **3.3 s** [I]. With rect shapes (F1 arm R1) 3 x 5.4 = 16 s of passes go to about 0. A model load while videos run (VC3 `LoadModel`) stalls the card for less. Throughput unchanged |
| 3 | **Video series on `/metrics` and the decode-ahead setting** (V2) | none directly; every timing row | W0 needed an uncommitted scratch counter (`scratch_patches.diff`) to see queue time; the stage clocks (busy share, blocking calls per frame) exist but end in a debug log. The decode-ahead arm (plan 06a C2) cannot run in the product today. Decode-ahead estimate for one video: NVDEC idles during the display callback's work (convert, submit, about 0.3 to 0.5 ms [P]) against about 1.34 ms per 1080p H.264 frame per engine (748 frames/s, plan 06 §2.5): up to about 25 % on a decode-bound single video [P], at 2 more decode surfaces (3.1 MB each at 1080p NV12) per video |
| 4 | **Decode side: no convert sync, one letterbox launch** (V3) | one video (T_dec), GPU time per frame | One `cuStreamSynchronize` per shown frame on the decode thread (`card.rs:428`), about 0.1 to 0.3 ms of convert latency plus the wake-up [P]: 3 to 9 % of the 3.3 ms per frame that 300 frames/s allows one video. Inputs: plan 06 §2.4 "convert and detector inputs" 0.06 to 0.04 ms of 2.08 ms per frame [P], about 1 % GPU time, and 4 to 12 launches per detector frame become 1. K4b stops being a kernel with no caller |
| 5 | **Pipelined runner** (V4, plan 06a F2) | 16-video rate | The host gap per batch between the read's wait and the next launch, about 50 to 150 us [P], against a batch of 4 to 13 ms [M at W0]: 1 to 4 %. Waits for F6 (shared `dual.rs`, `run.rs`) |
| 6 | Tracker learn sync (E1) | T_trk waits | 1 of about 4 blocking calls per detector frame on the track thread (06a E1 bar: at most 2). **Handed to plan 14** |
| 7 | Per-image FP16 cast launches | large batches only | at video batches of at most 4, at most 4 graph nodes; at batch 64, 64 nodes of a few us inside one replay [P]. **K2 by message, only if a profile shows more than 2 % of a model's time** |
| - | NV12 ring (06a F3), batch grouping by delay class (06a A1 follow-up), several GPUs for video (plan 05 L-i) | memory slope / photo batches / scale | on evidence only (section 6): F3 and the grouping are alternatives to today's code, so coding them without the row would mean a switch or a rewrite |

## 5. Lane cards

Common to every lane: the wave 7 rules (`.claude/tmp/v8_wave7_common.md` and `v8_brief_common.md`, both binding):
`taskset -c 12-23,36-47 nice -n 10`, `CARGO_BUILD_JOBS=6`, a per-lane `CARGO_TARGET_DIR`,
pytest at most `-n 8`; device tests short, **GPU 1 only**
(`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`, through
`artifacts_local/speed_1113/tools/oplock.sh shared 600 <cmd>`), never GPU 2, never GPU 0; **no timing claims** (timing
rows are owed to the coordinator); tests red first; one commit per concern, hooks on; docs pages for what is added
(checked by `scripts/docs/check_docs_vs_code.py`); official docs first, cited with versions in the commit bodies.

**Kernel-writer rule.** No lane here edits kernel sources (`engine/kernels/op-nn-kernels/**`,
`frame_engine/kernels/*.cu`). Plan 12's K2 is the wave's kernel writer. A lane that finds it needs a kernel change
stops and reports; the coordinator sends it to K2 or queues it after K2.

**Disjoint files.** V1 to V5 share no file with each other or with F4, F5, F6, K2, the tracker lanes
(`v8-trk-kalman`, `v8-trk-harness`) or `v8-round-reds`, except where a start condition says otherwise.

| Lane | Files | Start | Model, effort |
|---|---|---|---|
| **V1** `v8-vid-capture` | `gpu_nn/src/net/cuda/graph.rs` (the capture loop only), new `gpu_nn/tests/capture_passes.rs`; `docs-site/docs/developer-guide/image-engine.mdx` (the load paragraph) | now | Sonnet, high; Opus review before merge |
| **V2** `v8-vid-metrics` | `frame_engine/src/metrics.rs`, `frame_engine/src/video/metrics.rs`, `frame_engine/src/video/wiring.rs`, `frame_engine/src/video/settings.rs` and `video/settings/tests.rs`; `scripts/codegen/frame_engine_contract.py`, `contracts/json/frame_engine_v1.json` (generated); the `OP_VIDEO_*` lines of `env.template`; `monitoring/README.md`, `docs-site/docs/operations/monitoring.mdx`, `docs-site/docs/operations/frame-engine.mdx` | now; the `env.template` commit after `v8-round-reds` merges (it edits the same block) | Sonnet, medium |
| **V3** `v8-vid-front` | `gpu_video/src/{session,ffi}.rs`, `gpu_video/tests/nvdec_device.rs`; `frame_engine/src/video/{card,kernel,bands}.rs`, `video/card/tests.rs`; `frame_engine/src/video/analyser.rs` (`DecodeHalf`'s `FrameSink` impl only); the stub sinks in `video/service/tests.rs`, `video/service/tests/stages.rs`, `frame_engine/tests/video_rig/gate.rs`, `frame_engine/tests/video_gate_device.rs`; new `frame_engine/tests/video_letterbox_device.rs`; `docs-site/docs/architecture/frame-engine-and-ingest.mdx` (video paragraph) | now | Sonnet, high; Opus review before merge |
| **V4** `v8-vid-runner` | `gpu_runtime/src/{runner,unit}.rs`, `gpu_runtime/tests/runner.rs`; `gpu_nn/src/net/cuda/{run.rs,dual.rs}`, `gpu_nn/src/net/cuda/run/readback.rs`; `frame_engine/src/models/wired.rs` | after F6 (`v8-fuse-gelu`) merges, and after V1 merges (V1's `graph.rs` sits under `dual.rs`) | Sonnet, high; Opus review before merge |
| **V5** `v8-vid-batch16` | `models/yolo26_small_trt/config.pbtxt`, `models/scrfd_10g_bnkps/config.pbtxt`, `models/scrfd_10g_bnkps_uint8/config.pbtxt`; tests and docs that pin those values (the lane lists them with `rg`) | now; merged only with the coordinator's photo rows (owner question 4 of plan 06) | Haiku, low (Sonnet if a pinned test needs judgment) |

### V1 One eager pass per launch plan, not per size (`v8-vid-capture`)

- **Why.** `CapturedSession::capture` (`gpu_nn/src/net/cuda/graph.rs:177`) runs every batch size once eagerly before
  capturing it: a zero input uploaded, `bound.run`, a stream sync (`graph.rs:205` to `:213`). The comment gives the
  reason: cuBLASLt plans cannot be prepared during a capture (`graph.rs:13`). A program with no linear step (YOLO,
  SCRFD, pose) prepares nothing of cuBLASLt, and its kernel functions are already resolved when the kernel set is
  built (`gpu_nn/src/kernels/convmma.rs:408`, `conv.rs:289`). At W0 these FP16 passes were 5.4 s of the detectors'
  load; with rect shapes they triple.
- **Change.** For a program with no step that needs cuBLASLt (read from the bound plan in `graph.rs`, no edit of
  `run.rs`, which F6 holds): no eager pass before a capture. A program with such a step keeps one eager pass per size
  (the plan cache needs it). `LoadReport::eager_passes` reports the passes actually run.
- **Read first** and cite: CUDA C++ Programming Guide 13.x, "CUDA Graphs" (stream capture: what may not happen during
  a capture, allocation and synchronisation) and "Lazy Loading" (when a kernel's code is loaded in the driver API;
  whether a launch during capture can trigger a load); cudakit 0.3.0 `src/graph.rs` (the note at line 63: "finish
  lazy library setup and weight uploads before calling this") and `src/runtime.rs` (`function`). **Fail closed:** if
  the docs do not prove that a never-run kernel cannot load during capture, keep one eager pass per distinct set of
  kernel functions (the tile choice per batch, `gpu_nn/src/net/tune.rs`, buckets 1, 2 to 8, 9 and more) instead of
  none, and say so in the report. No fallback that retries a failed capture with an eager pass: a failed capture
  refuses the load, as today.
- **Also check** that `bound.run` allocates nothing on its first run (a lazy scratch would be an allocation inside the
  capture); if it does, stop and report (it lives in `run.rs`).
- **Tests, red first.** Host: the rule that decides the passes (`needs_eager(plan)`) on a conv-only and a
  linear-bearing program. Device (GPU 1, `gpu_nn/tests/capture_passes.rs`, tiny YOLO and SCRFD fixtures and one
  linear-bearing fixture): `load_report().eager_passes` is 0 (or the distinct-set count) for the conv programs and
  `max_batch` for the linear one (red on today's code: equal to `max_batch` for all); the replay of every size equals
  the eager pass's output bit for bit at sizes 1, 2, 5 and max, FP16 and FP32; `graphs_captured()` equal before and
  after traffic; the rect set (three shapes) on the shared arena the same.
- **Owed rows.** GPU 1 (lane): the device tests above. Coordinator: the real-engine load time per model
  (`op_frame_engine_model_load_seconds`) square and rect, against W0's split; the full model set's warm start
  against B5 (at most 10 s).

### V2 Video series on `/metrics` and the decode-ahead setting (`v8-vid-metrics`)

- **Why.** The coordinator's round must read the video's own figures from the product build: W0 needed a scratch
  counter, and the stage clocks of D1 end in a debug log (`frame_engine/src/video/metrics.rs:1` to `:5`, `:185`).
  The display delay of C2 exists in `gpu_video` but the product opens NVDEC with 0 (`video/wiring.rs:323` to
  `:324`), so its arm cannot run.
- **Change.**
  1. Series, registered beside the engine's (`frame_engine/src/metrics.rs`, OpenMetrics through
     `prometheus-client` 0.26), fed by a `RunSink` that replaces `log_sink` at `video/wiring.rs:412` (the debug line
     stays inside the sink): `op_frame_engine_video_frames` (counter, by `kind` = decoded, shown, detector),
     `op_frame_engine_video_stage_seconds` (histogram by `stage`, the closed `StageName` list),
     `op_frame_engine_video_blocking_calls` (counter by thread: `dec`, `trk`), `op_frame_engine_video_decode_errors`
     (counter), `op_frame_engine_video_runs` (counter by outcome), `op_frame_engine_video_slots_busy` and
     `..._ring_slots` (gauges), `op_frame_engine_video_lookahead` (gauge, current W). Labels are closed vocabularies
     (prometheus.io "Instrumentation" and "Metric and label naming": bounded cardinality, base units, `_total` on
     counters by the client). Per-run totals arrive when a run ends; for a live busy share the gauges are updated per
     window. Names go through `scripts/codegen/frame_engine_contract.py` and the regenerated contract.
  2. `OP_VIDEO_DECODE_AHEAD` (0 to 4, default 0): passed to `NvdecFactory::open_with_display_delay`
     (`gpu_video/src/session.rs:455`); refused out of range at start like every `OP_VIDEO_*` setting. The env text says
     it is an arm (plan 06a C2): the value that wins becomes the constant and the setting is deleted, as F1's arm says.
- **Tests, red first.** The sink turns a `RunTotals` into the series (unit, with a fixed totals value); every stage
  name has a series and no other label value can appear; the contract lists the new names (contract check fails
  first); the setting's parse and refusal; the wiring passes the value to the factory (a stub `Decoders` records it).
- **Owed rows.** GPU 1 (lane): none needed beyond `cargo test -p frame_engine`. Coordinator: the series read live at
  1, 6, 16 videos; decode-only rate and decoder memory at `OP_VIDEO_DECODE_AHEAD` 0 and 2 (C2's row).

### V3 Decode side: no convert sync, one letterbox launch (`v8-vid-front`)

Two commits, in this order.

1. **No host wait after the convert.** Today `FrontCard::convert` waits for its stream
   (`frame_engine/src/video/card.rs:428`) because the decoder unmaps the surface when the sink returns, and the
   decoder maps one surface at a time (`gpu_video/src/ffi.rs:247`, `num_output_surfaces: 1`). Change: the sink
   returns the event recorded after its last read of the mapped frame; `gpu_video` keeps up to `k` mapped frames
   (`ulNumOutputSurfaces` = `k`, NVDEC guide 13.0 §4.2.2: "the maximum number of output surfaces that the client will
   simultaneously map") and unmaps a frame only after its event completed (`cuEventQuery`, or `cuEventSynchronize` when
   all `k` are held, at the end of the stream, on a flush and on drop). The `FrameSink` contract in
   `gpu_video/src/session.rs:1` to `:14` and `:140` changes with it; every sink returns its event (the stub sinks
   return none, which means "done when I returned"). `k` is a named constant (2 or 3; the lane picks it from the
   guide and the decoder-memory figure of 06 §2.6 and says why).
   **Hazards the lane must close:** an unmap before the event completes lets NVDEC overwrite a frame a kernel still
   reads; a cancel or a decoder rebuild on a sequence change (v8-video-robust) must wait for every held event before
   the decoder is destroyed; the event must belong to the primary context the decoder uses.
2. **One letterbox launch per detector frame.** `write_input` (`card.rs:366` to `:397`) fills the pad bands with
   memsets (`video/bands.rs`) and runs the photo resample's two passes per call. Change: both detectors' canvases in
   one `vprep_letterbox_u8` launch through `gpu_nn::kernels::vprep::Vprep::letterbox` (`gpu_nn/src/kernels/vprep.rs:305`;
   K4b, which equals `prep.cu`'s `resample_h` + `resample_v` + fill byte for byte, 06a B1 result), taking the weight
   sets the video already caches (`WeightCache`). Delete `video/bands.rs` and the memset path if nothing else uses
   them (no dead code). **Hazard:** the canvas descriptors reach the card by a copy; with commit 1 the host no longer
   waits per frame, so a pinned descriptor block must not be refilled while a copy still reads it (the same hazard
   A2's result names for the tracker's upload). Tie a descriptor block to the input slot or the ring slot it serves,
   released by the same fence.
- **Tests, red first.** Commit 1: a stub decoder in `gpu_video` that holds `k` mapped frames and unmaps each only
  after its event (a fake event that completes on command): it never unmaps early, never holds more than `k`, and
  frees all on cancel and on drop; the analyser's sink returns the event of its convert; device (GPU 1,
  `nvdec_device.rs`): the same frames in the same order and bytes with `k` surfaces as with 1 on the fixture clips,
  and no host sync in the convert path (count `cuStreamSynchronize` through the stage clock's blocking-call counter:
  one fewer per shown frame). Commit 2: host, the descriptor words for both canvases equal what the two-pass path
  would write (window, fill, weight sets); device (GPU 1, `video_letterbox_device.rs`): the canvases from one launch
  equal the present `write_input` bytes on NV12 and P016 frames, square and rect, odd sizes, turns 0 to 3, the bilinear
  and the antialiased filters; then a 12-clip dump equality is owed.
- **Owed rows.** GPU 1 (lane): the device tests above. Coordinator: `video_analyse_device` dumps equal on the 12
  capture clips; blocking calls per frame per thread (V2's series); one-video and six-video rows.

### V4 Pipelined runner (`v8-vid-runner`, plan 06a F2)

- **Change.** The runner launches the next batch (input copies, graph launch) before it waits for the current
  batch's outputs; outputs land in distinct pooled pinned blocks (B2's pool); stream order keeps the session's fixed
  buffers safe (the next replay's writes are queued after the current read's copy on the same stream, CUDA
  Programming Guide 13.x "Streams"); an FP32 rerun gathers its inputs again from the calls' slots. At most two batches
  in flight per model; the bound is a named constant.
- **Start condition.** F6 merged (it edits `gpu_nn/src/net/cuda/{dual,run}.rs`), and V1 merged.
- **Tests, red first.** Stub executor with a fake stream: batch n+1's launch happens before batch n's wait; at most
  two in flight; answers in submit order per key; a failure in batch n answers n's calls and leaves n+1 correct;
  shutdown drains both. Device (GPU 1): outputs equal to the one-at-a-time runner bit for bit for tiny YOLO and SCRFD
  at batch 1, 3 and 8, including a planted FP16 overflow.
- **Owed rows.** Coordinator: model stream idle share in an nsys profile at 6 and 16 videos before and after (adopt
  by plan 06 §5.3); photo rows unchanged.

### V5 Detector max batch 16 (`v8-vid-batch16`)

- **Change.** `max_batch_size: 16` and `preferred_batch_size: [ 4, 8, 16 ]` in the three detector configs. Update the
  tests and docs that pin 32 or 64 for these models (list them with `rg -n 'max_batch_size' tests engine docs-site`).
  Nothing else: arenas, captured sizes and leases follow the config (B2).
- **Tests, red first.** A test that reads the three configs and asserts the video detectors' maximum is 16 (fails on
  today's files); the lease tests of `yolors`/`faces_rs` stay green (they compare against the planner, not a constant).
- **Owed rows.** Coordinator: base VRAM of the video-only engine before and after; photo ingest rows (per-image
  detector time at the photo path's real batch sizes) against today's, the condition of owner question 4; captures at
  load 16 per shape.

## 6. Hand-offs and items not carded

| Item | Goes to | What to send |
|---|---|---|
| Tracker learn sync (06a E1): `gpu_track/src/dcf/device.rs:485` ends `learn` with a stream sync; `VisualBackend` gains `flush`, the analyser calls it when the next step issues no read and at the end; the pinned upload block must then not be refilled while a copy reads it | plan 14's planner (tracker) | 06a card E1 and A2's result note; bar: blocking calls on the track thread at most 2 per detector frame, 1 per other frame; V2's series measure it |
| Per-image FP16 cast launches (`run16.rs`) | K2 (`v8-fuse-k2`, the kernel writer, which already edits `run16.rs`) by message | only if a profile at batch 32 or 64 shows the casts above 2 % of a model's time; one cast launch over the batch writing one overflow word per image |
| SCRFD sibling heads in F5 | coordinator | F5's diff touches `yolors` only so far; its card names SCRFD heads |
| NV12 look-ahead ring (06a F3) | coordinator, on evidence | start only if the slope from 6 to 16 videos (1080p) fails 45 MiB or 4K admission gives fewer slots than wanted |
| Batch grouping by delay class (06a A1 follow-up) | coordinator, on evidence | only if photo rows per batch fall with video running at square inputs |
| Several GPUs for video (`video/wiring.rs` opens card `CARD`; plan 05 L-i) | not now | after the single-card bars are met |
| Video call delay 0, 0.5, 1 ms (`VIDEO_CALL_DELAY`, `card.rs:56`) | coordinator | an arm by scratch builds (06a A1 card: the value is a named constant) |
| Input arena for video (row R-region) | coordinator / installer GPU profiles | measure the region's high-water mark at 16 videos (video-only); set the video-only profile's `OP_FRAME_ENGINE_INPUT_MIB` from it |

## 7. Rows the coordinator owes after all coding (merged work plus V1 to V5)

GPU 1 for device correctness, timing by the coordinator in its round (quiet host, booked card). One combined round,
not per lane.

1. **W0 again on the merged tree ("W1")**: start-time split per model (square and rect), base VRAM parts video-only,
   1, 6 and 16 videos frames/s, queue time and rows per batch per model (`op_frame_engine_model_queue_wait_seconds`,
   `..._batch_rows`), the video series (V2), memory slope 1 to 6 and 6 to 16, 1080p and 4K.
2. Merged lanes' owed rows: A1 (queue time under 0.5 ms at one video, photo rows with video running); B2 (overlap of
   the two detectors in nsys, the 12-clip dumps, `fp16_reruns` 0 on the FP16 legs); D1 (dumps at W 1, 2, 4,
   busy share, blocking calls per thread, `vram_per_slot_parts`, `vram_base_parts`); C2 and V2 (decode rate and memory
   at delay 0 and 2); D2/F1 (arms R0 and R1 on the 91 clips, both clocks and both truths, COCO through the video
   path, the 4K slice); E2 (`video_convert_device`, dumps); E3 (SCRFD compact against full on 64 photos); B1 kernel
   time per frame; L-p YOLO precision auto against the COCO bars.
3. V1 to V5 rows from their cards.
4. Adoption by plan 06 section 5.3; a lane whose row fails is reverted or sent back as code work to one lane.

## 8. Sources read for this plan

- Plans [05](05_video_and_detector_speed_plan.md), [06](06_video_gpu_pipeline_plan.md),
  [06a](06a_video_lanes_and_order.md), [06b](06b_video_stages_design.md), [09](09_tensorrt_executor_plan.md),
  [12](12_native_fusion_plan.md), [13](13_video_stage_choice_plan.md), [14](14_tracker_reid_plan.md); the lane results
  in [01_lane_cards.md](01_lane_cards.md) (A1, A2, A3, B1, B2, D1, D2, E3, L-f); the private tracker and W0 results.
- Code on `6bef0dc7a3` at the lines cited above; the running lanes' diffs (F4, F5, F6, K2, tracker lanes,
  `v8-round-reds`) on 12 Dec.
- External pages each lane must read and cite (versions pinned by the lane): NVIDIA Video Codec SDK 13.0, NVDEC
  Video Decoder API Programming Guide §4.1.1, §4.2.2, §4.2.4; CUDA C++ Programming Guide 13.x, "Streams", "CUDA
  Graphs", "Lazy Loading"; cudakit 0.3.0 `src/graph.rs`, `src/runtime.rs`; prometheus-client 0.26 docs and
  prometheus.io "Metric and label naming", "Instrumentation"; Triton dynamic batcher, "Delayed Batching" (for V5's
  preferred sizes).
