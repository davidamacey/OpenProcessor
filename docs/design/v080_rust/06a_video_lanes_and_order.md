# v0.8.0 plan 06a: video pipeline lanes and their order

Status: **the one ordered list of the video speed work.** Written 9 Dec 2026 by the fix pass of plan 06 (lane
v8-plan06-fix) from the independent review of plan 06, on `int/v080` at `a623958ef0`. The design, the budget and the
kernels are in [06_video_gpu_pipeline_plan.md](06_video_gpu_pipeline_plan.md) ("plan 06"); this file holds what was
its section 4 (work packages) and section 5.4 (waves), re-ordered. Where plan 06 and
[05_video_and_detector_speed_plan.md](05_video_and_detector_speed_plan.md) ("plan 05") overlap on video speed, this
file is the order; section 3 says which plan 05 lanes remain. Plan 05's photo detector steps (D0 to D9), the
three-stack benchmark and the gate rows are not changed.

Paths are under `engine/crates/` unless they start at the repository root. "Video tree" is `frame_engine/src/video/**`
with its tests. Codes are local to plans 06 and 06a: waves A to F, lanes A1 to F3, the coordinator's measurement W0.
Plan 06's old lane codes (L1 to L10) appear only in the "was" column below.

## 1. Rules for every lane

They add to [01_lane_cards.md](01_lane_cards.md).

- Read the cited pages for the pinned versions first and name them in the commits.
- Tests red first; the report lists each red. One concern per commit, hooks on, never `--no-verify`.
- **No GPU in a lane** (owner rule; v8-gate2 holds the cards now). A lane runs unit and contract tests, fmt, clippy
  `-D warnings`, the crate layering hook and the touched files' hooks:
  `scripts/dev/native_cargo.sh cargo test -p <crate> --locked`. Device tests are written in the lane and listed as
  "pending wave run"; the coordinator's wave runs them on GPU 2. No timing in a lane.
- Kernel builds are the coordinator's: a lane commits kernel source, launchers, host references and tests; the
  coordinator builds in the pinned image (`docker/kernel-builder/run.sh build <area>` or `frame-cubins`, then
  `check --rebuild`) and commits the generated set on the lane branch in one commit. A tolerance row is added,
  never widened.
- Every queue and every wait is bounded; no `unwrap`; a `// SAFETY:` on every unsafe block; no dead code and no
  switch that keeps an old path alive.
- A lane touches only the files of its row in section 2. A file it needs beyond them is a question to the
  coordinator, not an edit.
- Every truth row is reported on both clocks: the judged truth as timed before the face-recall lane's correction,
  and re-timed to the container clock (`scripts/research/video/clock_correction.json`, lane v8-face-recall
  `82984aab25`); and on the original and the extended truth (round 3 added 91 judged faces, 1,725 in all).

## 2. The order

Running, off-limits until merged: **v8-face-recall**, **v8-video-robust** (= plan 05 L-v), **v8-yolo-legacy**,
**v8-gate2**, **v8-bench3** (= plan 05 L-b).

Table rules: no file in two lanes that can be open at once; no lane writes code a later lane rewrites; the GPU column
is the coordinator's wave run, never the lane's.

| Wave | Lane (was) | Files | Start condition | Wave run (coordinator) |
|---|---|---|---|---|
| A | **A1** `v8-vp-sched` (L1 + plan 05 L-a) **running** | `gpu_sched/src/{lib,batcher,queue}.rs`, `gpu_sched/tests/{batcher,queue,rows}.rs`; `gpu_runtime/src/{runner,unit}.rs`, `gpu_runtime/tests/{common/mod.rs,runner.rs}`; `gpu_frame/src/model_calls.rs`; `frame_engine/src/engine/gpu.rs` (the `ModelCalls` impl only); `frame_engine/src/models/{in_process,job,metrics,tests}.rs`; `frame_engine/src/video/card.rs` (`run_call`'s `Queueing` only), `video/analysers.rs`; `monitoring/README.md`, `docs-site/docs/operations/monitoring.mdx` | started 9 Dec from `a623958ef0` | service tests; queue time and rows per batch at 1 and 6 videos; photo rows per batch with video running |
| A | **A2** `v8-vp-trackio` (L6 steps 1 to 3) **running** | `gpu_track/src/dcf/{device.rs,backend.rs}`, `gpu_track/tests/device.rs`; `gpu_nn/src/kernels/track.rs` (launchers taking checked addresses). Not `visual_seam.rs` or `lifecycle.rs` | started 9 Dec from `a623958ef0` | replay and device legs equal; events and blocking calls per frame |
| A | **A3** `v8-vp-convref` (e2e 27) **running** | new `frame_engine/tests/video_convert_device.rs` | started 9 Dec from `a623958ef0` | old `video.cu` against `to_rgb_host`: turns 0 to 3, NV12 and P016, odd crops |
| A | **R0** `v8-plan06-fix` (this pass, docs only) | `docs/design/v080_rust/{05,06,06a}*.md`, the index rows in `00_plan.md` and `docs/design/README.md` | running | none |
| W0 | coordinator measurement, not a lane | `artifacts_local/` only; native figures to 02_sources section E, "Video profile 2" | the next GPU window after v8-gate2 frees the cards; runs on today's tree, so it need not wait for wave A | section 4 |
| B | **B1** `v8-vp-kernels` (L2, L7's kernel, L8a, K5) | `engine/kernels/op-nn-kernels/src/{common.rs,conv.rs,convmma/layers.rs,norm/select.rs,norm/rows.rs,vprep/**,track/peak.rs,lib.rs}` and its `Cargo.toml`; `engine/xtask/src/kernels/projects.rs`; `gpu_nn/src/kernels.rs`, `gpu_nn/src/kernels/{conv,norm,vprep,track}.rs`; `gpu_nn/src/reference/{conv,select,emulate,vprep,track}.rs`; `gpu_nn/tests/{numerics*.rs,exact_kernels.rs,kernel_abi.rs,kernel_entries.rs,gpu/**}`; `engine/kernels/{manifest.toml,tolerances.toml}`. The top-k launcher signatures are kept, so `gpu_nn/src/net/cuda/{run_heads,heads}.rs` stay untouched | v8-yolo-legacy merged; the K5 commit only after A2 merged (both touch `gpu_nn/src/kernels/track.rs`) | `exact` rows; golden bytes of today's first layer; YOLO rows identical on the 64 photos |
| B | **B2** `v8-vp-sessions` (new) | `gpu_nn/src/net/cuda/{run.rs,graph.rs,graph/**,dual.rs,run/device_input.rs}`, new `gpu_nn/tests/session_streams.rs`; `yolors/src/exec/**`; `faces_rs/src/exec/**`; `frame_engine/src/models/{wired.rs,device.rs}`; `frame_engine/src/engine/gpu_native.rs` | v8-yolo-legacy, v8-gate2 and plan 05 L-f merged; W0's start attribution done | two models overlap on the card; per-image overflow equal to FP32; captures at load only; start time; base VRAM |
| C | **C1** plan 05 **L-s** `v8-video-interval` | `frame_engine/src/video/{settings,wiring,sampling}.rs` and their tests; `gpu_track/src/{lifecycle,sort}.rs`, `gpu_track/tests/{lifecycle,sort,replay}.rs`; the `OP_VIDEO_*` lines of `env.template` | v8-face-recall and v8-video-robust merged | truth rows on both clocks |
| C | **C2** `v8-vp-decode-delay` (L3 item 5 only) | `gpu_video/src/{session,ffi}.rs`, `gpu_video/tests/nvdec_device.rs` | v8-video-robust merged; or folded into v8-video-robust's brief now if it has not coded `session.rs` yet | decode-only rate and decoder memory at delay 0 and 2 |
| D | **D1** `v8-vp-stages` (L4 + plan 05 L-m + VS3) | the video tree: `video/{service,analyser,analysers,card,stills,settings,sampling,mod}.rs` and their tests, new `video/{stage,ring,metrics}.rs`; `frame_engine/Cargo.toml` (feature `nvtx`); `frame_engine/tests/{video_analyse_device.rs,video_gate_device.rs,video_rig/**}`; new `scripts/research/video/video_prep_coco.py`, `tests/research_scripts/test_video_prep_coco.py` | A1, B2, C1, v8-video-robust and v8-gate2 merged; the design note and its review (D1 card) | dumps equal on 12 clips, then the 91 clips; busy share; blocking calls per frame; memory parts |
| D | **D2** `v8-vp-rect` (L5's shape part, fixed set) | `faces_rs/src/scrfd/graph.rs`; `frame_engine/src/geometry.rs`, `frame_engine/tests/golden_geometry.rs`; `frame_engine/src/models/{yolo.rs,faces.rs,rows.rs}`; `frame_engine/src/branches/{detect.rs,faces/mod.rs,faces/passes.rs}`; `gpu_nn/src/net/tune.rs` (rows for the rect shapes); a rect reference fixture under `export/weights/` | B2 and v8-yolo-legacy merged | rung 3 at the rect shapes; batch 1 equals batch 8 |
| E | **E1** `v8-vp-trackio-b` (L6 step 4, K5's read) | `gpu_track/src/dcf/{device.rs,backend.rs}`, `gpu_track/tests/device.rs`; `frame_engine/src/video/analyser.rs` (the flush call) | D1 and B1 (K5) merged | replay equal; poison-slot guard; events per frame |
| E | **E2** `v8-vp-prep-switch` (L8b) | `frame_engine/src/video/{kernel.rs,card.rs}`, `video/convert.rs` only if A3 found `to_rgb_host` wrong; deletes `frame_engine/kernels/video.cu`, its `engine/kernels/frame_cubins.toml` entry and `frame_engine_cubins::VIDEO` | D1 and B1 (K4) merged; A3's verdict | dumps equal on 12 clips |
| E | **E3** `v8-vp-facerows` (L7 host side) | `faces_rs/src/scrfd/{heads.rs,graph.rs}`, `faces_rs/src/manifest.rs`; `frame_engine/src/models/rows.rs`; `frame_engine/src/branches/faces/{scrfd.rs,mod.rs}`; the SCRFD manifest writer under `export/weights/` | B1 (K3 kernel) and D2 merged | detections equal, FP32 and FP16; host decode time |
| F | **F1** `v8-vp-rect-switch` (L9) | `frame_engine/src/video/{analyser.rs,wiring.rs,settings.rs}`; `frame_engine/tests/video_gate_device.rs` | E1, D2 and C1 merged | arms on the 91 clips, both clocks, both truths; COCO through the video path |
| F | **F2** `v8-vp-runner2` (L10, only on evidence) | `gpu_runtime/src/{runner,unit}.rs`, `gpu_nn/src/net/cuda/{run.rs,graph/device_input.rs}`, `frame_engine/src/models/wired.rs` | D1, B2 and A1 merged; a profile shows a model stream idle more than 5 % with calls queued | one hold |
| F | **F3** `v8-vp-nv12ring` (fallback, planned) | `frame_engine/src/video/{ring.rs,card.rs,kernel.rs}` and their tests | D1 and E2 merged; D1's memory rows show the 1080p slope above 45 MiB, or 4K admission below the owner's slot count | memory parts at 1080p and 4K; dumps equal |

**Concurrency check.** A1, A2, A3 and R0 share no file with each other or with a running lane. B1 and B2 are
disjoint (B1 keeps the `run_heads.rs` and `heads.rs` API). C1 and C2 are disjoint. D1 (video tree) and D2 (models,
branches, geometry) are disjoint. E1 (`analyser.rs`, `gpu_track`), E2 (`card.rs`, `kernel.rs`) and E3 (faces, rows)
are disjoint. F1 follows E1 on `analyser.rs`; F3 follows E2 on `card.rs` and `kernel.rs`. Against plan 05's
remaining lanes, see section 3.

**Overlap.** While one wave's run goes on, the next wave's lanes code. B1 can start the day v8-yolo-legacy merges;
C1 and C2 the day v8-video-robust (and, for C1, v8-face-recall) merge, whatever wave B's state.

## 3. Plan 05's lanes after this order

| Plan 05 | Now |
|---|---|
| L-a rows-aware batching | merged into **A1** (running) |
| L-b three-stack bed | remains (running as v8-bench3); touches nothing here |
| L-v demux and decode robustness | remains (running as v8-video-robust); it owns e2e 1, 3, 6 to 9, 13, 20, 25, 26. Plan 06's old L3 is dropped except the display delay (**C2**) |
| L-m video probe | folded: its NVTX ranges, metrics dump, VRAM part legs and COCO leg go into **D1** (one owner of the video tree, so no write-then-rewrite of the analyser); its `video.cu` device test is **A3** |
| L-s interval, tracker choice, skipped-frame rules, face cap 300 | remains as **C1**, the one owner of `MAX_FACES` (e2e 12) and of the tracker rules, including the lifecycle fixes the face-recall attribution names |
| design note `05a_video_pipeline_design.md` | replaced by D1's design note `06b_video_stages_design.md` (written before D1, reviewed by a second Opus reader) |
| L-e1 waits and stages (VS3, VS4c) | superseded by **D1** (VS3 a, b, d and f as its first commits; VS3 c is **C2**; VS3 e is D1's decode stage) |
| L-e2 video sessions and batch former | not built: the per-call delay (A1) replaces the scratch repository and the derived sessions; the per-session streams are **B2** |
| L-c, L-d batched tracker | not built now; plan 05's bar (tracker at most 15 % of GPU time at 16 videos) decides after E1 |
| L-e3 NV12 and the tracker frame | split: the coalesced turned read (e2e 19) is K4a in **B1**/**E2**; the NV12 ring is the planned fallback **F3**; the fixed tracker resolution (VS5) is a 4K-only input change, after F3, judged on truth |
| L-f `yolors bench` | remains; starts when v8-yolo-legacy merges and **merges before B2** (both edit `gpu_nn/src/net/cuda/graph.rs` and `yolors/src/exec/**`) |
| L-p YOLO precision `auto` | remains; it edits `engine/gpu_native.rs` (B2's) and `video/wiring.rs` (C1's, F1's): briefed only when none of B2, C1 and F1 is open |
| L-g detector kernels (D4) | remains; after DW1, **B1 and D2 merged** (shared `kernel_abi.rs`, `tolerances.toml`, `manifest.toml`, `tune.rs`) |
| L-h residency and base | remains for the governor, instance counts, max batch per model and the pool's slot reservation (e2e 2); its arena items (FP16-planned arenas, the FP32 rerun) are **B2**'s. Starts after B2 merged (shared `dual.rs`, `yolors/src/exec/**`, `faces_rs/src/exec/**`, `models/device.rs`) |
| L-i several GPUs | unchanged |
| Detector steps D0 to D9, DW1, BW, VG | unchanged; the gate against DeepStream (plan 05 section 3.4) runs after wave F, privately |

## 4. W0: the coordinator's measurement

On today's tree (wave A need not have merged), in the next GPU window after v8-gate2 frees the cards. It replaces
plan 05's VS1 and VS2a. Results: native figures to 02_sources section E ("Video profile 2"); the raw reports under
`artifacts_local/native_runtime/video_gate/`.

1. **Start-time breakdown** of the about 180 s before the first frame: lowering, eager runs, graph capture per size
   and precision, weight upload; `nsys --trace=cuda,osrt --sample=cpu` from process start. B2's capture rule is
   scoped from this.
2. **Profile A twice** (today's binary, the same 20 s window) on a quiet host with `osrt`: the multi-millisecond
   tails of every driver call (plan 06 section 2.1) and the claim that kernel time per frame repeats within 2 %.
3. **One video** on today's tree (the 92 frames/s figure predates the tracker merge).
4. **Queue time per model** (`op_frame_engine_model_queue_seconds`) at 1 and 6 videos: what the batcher's delay
   really costs, against the configured 5 ms.
5. **Base VRAM parts** on the real engine (video-only configuration): context, weights per precision, each session's
   arena, the graphs, frame pool, input arena, encoders; with `scripts/research/video/gate_vram.py`.

## 5. Cards

Each card adds to its row in section 2. A1 to A3 are running: their cards record the brief, they do not re-brief.

### A1 `v8-vp-sched` (running; Sonnet, high)

- **Change.** A submission carries its rows (`models/job.rs` `rows()`) and an optional delay (`None` = the model's
  `max_queue_delay`). A group's due time is the earliest of its items' `enqueued + delay`; a batch's rows never
  exceed `max_batch`; a job above it is refused at submit with a typed error; `op_frame_engine_model_batch_rows`
  is the rows histogram. Through the `ModelCalls` seam (`gpu_frame/src/model_calls.rs`, impls in
  `engine/gpu.rs` and `models/in_process.rs`) a caller passes its `Queueing` (class, fairness key, delay) and an input
  hand-off, and can submit owned inputs now and collect later. Video calls: `Class::Ingest`, a `FairnessKey` from
  `video_ref`. In `card.rs` only `run_call` changes, to pass the `Queueing` (D1 replaces the call path).
- **The video delay is a measured value, not zero by decree.** With one detector frame in flight per video, a batch
  holds at most the number of videos, and with zero delay an idle runner sends a batch of 1 (SCRFD costs 42 % more
  per image at batch 1 than at batch 8, 02_sources section E "Faces FP16"). The wave reads rows per batch and queue
  time at delays 0, 0.5 and 1 ms; the value is a named constant beside the video call.
- **Photo batches.** Groups are keyed by shape (`gpu_sched/src/batcher.rs`, `ready_groups`) and a batch takes items of
  every fairness key of that shape, so while video uses the square input a ready video item also sends the photo
  items queued with it, before their delay. The wave measures photo rows per batch with video running; if they fall,
  a short follow-up in A1's files groups by (shape, delay class) until F1 moves video to its own shapes.
- **Tests, red first.** Rows bound, dispatch at a preferred size, refusal above `max_batch`, FIFO within a key; a
  zero-delay item leaves at once with the queued items of its group; a photo item alone still waits; two videos'
  calls alternate; a call's class, key and hand-off reach the queue through the seam.

### A2 `v8-vp-trackio` (running; Sonnet, high)

- **Change.** (1) No tracked slice per call: the frame and pool buffers reach the kernels as raw device addresses
  with checked lengths, through launchers in `gpu_nn::kernels::track`; everything the backend touches is on its one
  stream, so stream order is enough (CUDA Programming Guide 2.5.2). This removes `Lent::of`'s two events per call,
  and with them `upgrade_device_ptr`, whose event creation unwraps inside cudarc (`core.rs`). (2) One upload per
  call from `gpu_runtime::PinnedPool`. (3) Reads into pinned blocks. **`learn` keeps its final sync** (e2e 5: the
  shown frame is overwritten each `load` until D1's ring exists); E1 removes it.
- **Tests, red first.** Replay fixtures and device legs equal; no event create and no allocation in a steady-state
  frame (the backend's own counters); a backend error is a fault, not a panic.
- **Done on counts, not time.** The profile's `cuEventDestroy` mean (252 us) is a stall tail (median 1.7 us), so the
  bar is events per frame and blocking calls per frame in the wave's profile.

### A3 `v8-vp-convref` (running; Sonnet, medium)

- A device test of today's `video.cu` against `to_rgb_host` (`video/convert.rs`) on turns 0 to 3, NV12 and P016,
  odd crops. It decides K4a's reference (plan 06 section 3.5): nvcc contracts multiply-adds by default
  (`-fmad=true`) and cuda-oxide's LLVM path may choose differently. If the two agree, K4a must equal both. If they
  differ, the old cubin is the reference (the truth rows were measured on it): `to_rgb_host` is corrected in E2, or
  K4a is judged as an input change on truth. **Pending: A3's verdict.**

### B1 `v8-vp-kernels` (Sonnet, high; Opus after two failures)

- **Commits in order:** K1 (first layer), K2 (top-k), K4a and K4b (area `vprep`), K3's kernel `norm_rows_above_f32`,
  K5 (after A2 merged). Designs, parity and bars: plan 06 sections 3.2 to 3.6.
- **Before K1 changes anything:** golden outputs of today's first-layer kernel are committed as fixtures (both modes,
  odd sizes, strides 1 and 2, 28 and 32 output channels, batch 1 and 8), and the new kernel equals them byte for
  byte (old and new share entry names, so they cannot run in one build).
- **Device legs** under `gpu_nn/tests/gpu/`, pending wave run. The coordinator builds and commits the generated set
  (`engine/kernels/manifests/*`, `gpu_kernels_ptx_sm{75,80,120}/ptx/*`, the embeds) after each kernel commit.
- **Docs.** [04_kernel_lessons.md](04_kernel_lessons.md); the cuda-oxide book, "supported features"; Alabi et al. 2012.

### B2 `v8-vp-sessions` (Sonnet, high; Opus review before merge)

- **Why.** Every model session takes the stream of the one shared `NnRuntime` (`gpu_nn/src/net/cuda/run.rs`,
  `stream: Arc::clone(runtime.stream())`; one runtime in `engine/gpu_native.rs`). Profile B: all graph launches on one
  stream. So the two detectors never overlap, a runner's pageable read waits for the other model's graph, and a hand-off
  wait on that stream would stall every model on the card, photos included.
- **Change.**
  1. One stream per session: an `NnRuntime` per model on the primary context (as `video/wiring.rs` already does for
     the tracker), so each session's buffers, captures and replays use its own stream and its own cudarc context
     object.
  2. Outputs read into pinned blocks (`gpu_runtime/src/staging.rs`), not pageable `clone_dtoh`.
  3. **Graph capture stays at load, before traffic.** cudakit's capture synchronizes and pauses cudarc's event
     tracking on the context object (`cudakit-0.3.0/src/graph.rs`, `EventTrackingPause`), and our SAFETY contract
     (`gpu_nn/src/net/cuda/graph.rs`) requires that no other thread uses the stream; a capture during traffic breaks
     both. Only the batch sizes the config can form are captured (owner question 4: max batch 16 for the video
     detectors cuts 96 captures to 32 per precision). The scope follows W0's start attribution: if capture is not
     the cause of the 180 s, this item shrinks to the formable sizes and the named cause gets the fix.
  4. **FP16 overflow per image.** Today one flag per pass (`run.rs`, `Bound::overflowed`) sends the whole batch to
     FP32, so a video's output depends on its batch-mates. The cast writes a flag per image; only the overflowing
     images rerun in FP32, eagerly (no FP32 graph), in chunks that fit the arena.
  5. Arenas planned for the session's precision (FP16 on sm_80 and newer, FP32 on sm_75).
  6. A hand-off makes the session's own stream wait on the caller's event, never a shared one.
- **Tests, red first.** Two sessions report different streams; a pending hand-off on one model does not delay the
  other model's batch (stub); a batch with one planted overflow gives the other images their FP16 batch-1 bytes and
  the overflowing image its FP32 bytes; the capture count at load equals the formable sizes and nothing is captured
  after load; the arena lease equals the precision's plan. Device legs pending wave run.
- **Docs.** CUDA Programming Guide 2.5 (streams, events), 4.2 (graphs: capture, fixed addresses); cudakit 0.3.0 and
  cudarc 0.19.10 sources named above.

### C1 = plan 05 L-s (Sonnet, high)

Plan 05's card (section 6.3), with two additions: it is the one owner of `MAX_FACES` 300; and the face-recall
attribution found the remaining face gap in the tracker's lifecycle (181 of 188 aligned misses: the detector found
the face, no track reported it), so the lifecycle fixes it names (probation, early termination, shadow targets not
reported) land in C1's files unless v8-face-recall carries them before it merges.

### C2 `v8-vp-decode-delay` (Sonnet, medium)

`NvdecFactory` takes a display delay (0 by default): the parser's `max_display_delay` and that many more decode
surfaces (NVDEC guide 4.1.1). Test: with delay 2 the same frames in the same order as with delay 0 (device, pending
wave run). Adopted only if the one-video row gains by plan 06 section 5.3 and the memory row still passes. If
v8-video-robust has not coded `session.rs` yet, the coordinator adds this to its brief instead of a lane.

### D1 `v8-vp-stages` (Sonnet, high; design note and Opus review first)

- **Before coding:** an Opus design note `docs/design/v080_rust/06b_video_stages_design.md` (stage types, the ticket,
  the ring and its events, the trait changes), reviewed by a second Opus reader against the code. The reference dumps
  are taken after C1 and v8-video-robust merged, so they are cut once on the final clock and tracker rules.
- **Commits in order, each measurable alone** (plan 05's VS3 steps):
  1. Objects and faces submitted together through A1's owned-input submit.
  2. Inputs handed to the models by event (B2's per-session streams).
  3. One decoder-stream event instead of the map sync plus the convert sync.
  4. The ring of shown frames. **A slot is released by events, not host order:** each use (detector inputs on
     `S_prep`, tracker on `S_trk`, still on the encoder's stream) records the slot's last-use event, and `S_prep`
     waits on them on the card before the next convert into that slot (e2e 5).
  5. The two stages. **The NVDEC display callback does no stage work:** the `FrameSink` runs inside it with the
     decoder's `Core` mutex held (`gpu_video/src/session.rs`, `display`) and under `catch_unwind`
     (`gpu_video/src/ffi.rs`, `guarded`), so it only converts into a slot and queues a ticket. Submission, the still
     and the back-pressure wait run on `T_dec` after `parse` returns; `T_trk` never touches the decoder; cancel
     closes the channels. A panic in stage code is an engine fault (`INTERNAL`), never `video_corrupt`.
  6. The look-ahead (plan 06 section 2.5). **Admission and growth:** a video reserves its base 3 slots when admitted;
     growth beyond them (W rises when other videos end) is optional and a refusal keeps W, never an error; admission
     counts bytes per resolution, so a 16th 4K video waits or is answered `UNAVAILABLE` with the resume time, never a
     fault (plan 06 section 2.6).
  7. **One owner of the still schedule:** the decode stage decides; `WindowBuilder` takes the outcome
     (`video/sampling.rs`: `closed` is known only to the window side today, so two copies disagree after a refusal
     or the final window).
  8. Busy handling (e2e 2: bounded retry, then `UNAVAILABLE`), a failed still logged and the encoder returned on a
     panic (e2e 23), padding written in the bands only (e2e 24).
  9. Stage timers, and plan 05 L-m's NVTX ranges behind the feature `nvtx` (off by default), named after the same
     stages, with the live target count and rows as payload; the rig's metrics dump to `OP_GATE_METRICS_OUT`;
     `vram_per_slot_parts` and a `vram_base_parts` leg; the COCO leg through the video prep path and
     `video_prep_coco.py`.
- **Accepted deviations (coordinator, 10 Dec, after the 06b review and fix pass).** The design note
  [06b](06b_video_stages_design.md) is the authority where it differs from the steps above:
  - step 4: the tracker's use of a slot is released when its step returns (`HostCompleteStep`, 06b section 3.3),
    not by a last-use event; E1 replaces that with an event fence without touching the ring;
  - step 5: the shown frame is handed over inside the display callback (bounded, `halt`-polled wait for a slot;
    convert, submit, still and ticket there; no spill slots), because only `T_dec` takes the decoder mutex and a
    panic in a callback is a fault (06b section 3.2, rule 2);
  - steps 6 and 8: a busy card answers `UNAVAILABLE` "the card is busy" with no resume time and bounded retries; a
    video that can never fit is refused at admission as a fault (06b finding 7);
  - step 9: no NVTX ranges in D1 (cudarc's `nvtx` needs `libnvToolsExt`, removed in CUDA 12.9; 06b section 8).
- **Tests, red first.** On the stub: observations and events of a scripted clip equal the present path's, byte for
  byte, at windows 1, 2 and 4, asserting that no FP16 overflow occurred (or run in FP32); the decode stage never
  holds more than its window; a slot is not converted into while its events are pending (stub events); a cancel
  while `T_dec` waits on a full ring returns within the bound; cancel, drain, a client that stops reading and a fault
  in each stage free every slot and pending call (the 18 service tests stay green); the still decision after a
  refusal and after the final window; admission refuses by bytes. Device: `video_analyse_device` dumps equal on the
  12 capture clips (pending wave run).
- **Done when.** Tests green; the wave's profile shows the busy share and at most 3 blocking calls per frame on
  `T_trk`; frames/s as plan 06 section 2.4's row.
- **Docs.** CUDA Programming Guide 2.5; NVDEC guide 4.4; the sibling's window pipeline (`ot-whisper/src/pipeline/`
  on `release/v0.8.0`, ordered results from a bounded source).

### D2 `v8-vp-rect` (Sonnet, high)

- **Shared files with B2 (merged):** B2 changed `frame_engine/src/models/{yolo,faces}.rs` (the builders take the
  session's precision: `YoloBuilder::with_precision`/`with_spec_at`, `FacesBuilder::with_precision`; the arena lease
  is `gpu_nn::net::cuda::session_arena_bytes`, the largest plan of that precision) and `families.rs`
  (`Sessions::yolo_precision`, `faces_precision`, required). A rect set plans its lease the same way: the largest
  plan of the session's precision over every shape, and the FP32 rerun chunk comes from `SessionShape`.

- **A fixed shape set per model:** 640 x 640, 640 x 384 and 384 x 640 (the longer side the manifest's side, both
  multiples of the largest stride), all lowered, the arena planned once at load for the largest, all captured at
  load (B2's rule). **A video's shape depends only on its own geometry** (aspect at least 5:3 takes 640 x 384, at most
  3:5 takes 384 x 640, the rest square), never on what else runs; there is no least-recently-used set and no
  fallback that depends on load.
- **A rect letterbox:** `letterbox_geometry` (`frame_engine/src/geometry.rs`) has one target for both axes; it gains
  one per axis, with undo tests (landscape, portrait, odd crop, the face top-left pass). `detect::canvas_rect` and
  the faces' `whole_pass_rect` use it. SCRFD's decode is already safe for h != w (`branches/faces/scrfd.rs`).
- **A rect reference for rung 3:** no dynamic-shape ONNX of YOLO26 or SCRFD exists in `export/`; the lane adds a
  rect reference fixture (a dynamic ONNX export or a numpy reference) after v8-yolo-legacy merged. Tile rows for the
  rect shapes in `gpu_nn/src/net/tune.rs`.
- **Tests, red first.** Rung 3 at 640 x 384 and 384 x 640 for YOLO26 s and SCRFD 10G; batch 1 equals batch 8 bit for
  bit at each shape; the shape a video gets does not change with other videos' shapes; geometry undo tests. The
  video does not switch yet (F1).

### E1 `v8-vp-trackio-b` (Sonnet, high)

`learn` no longer ends with a stream sync: `VisualBackend` gains `flush`, which the analyser calls when a learn is
pending and the next step issues no read, and at the end of the stream; K5's single read per frame into a pinned
block. Tests: replay equal; a frame freed right after `learn` without `flush` fails under the debug guard that
poisons a released slot; events per frame. Done on counts: blocking calls of `T_trk` at most 2 per detector frame and
1 per other frame.

### E2 `v8-vp-prep-switch` (Sonnet, medium)

`video/{kernel.rs,card.rs}` call the `vprep` launchers through the card's `NnRuntime`; `video.cu`, its
`frame_cubins.toml` entry and `frame_engine_cubins::VIDEO` are deleted in the same commit (the coordinator regenerates
the frame cubins). If A3 found `to_rgb_host` wrong, it is corrected here. Device dumps of the 12 capture clips equal
before and after (pending wave run).

### E3 `v8-vp-facerows` (Sonnet, high)

- **The compact read never refuses a caller.** The manifest gains `decode_score_floor`; a pass whose threshold is at
  or above the floor reads compact rows, a pass below it reads the full grid as today. Photo face calls take the
  same path.
- **A compact decode entry:** `decode_rows(row_ids, values, net_h, net_w)` beside `decode` in
  `branches/faces/scrfd.rs` (today's `decode` refuses anything but the full anchor grid), with the same arithmetic:
  the stride from the row range, the centre from the index.
- **Tests, red first.** `decode_rows` equals `decode` on the full grid, including ties at equal scores (stable order
  by row id) and NaN; detections of the compact path equal the full path's, FP32 and FP16, on the SCRFD fixtures; a
  crowd above the cap takes the full read; a caller below the floor gets the full read.
- **Measured:** the host's split, copy and decode time per image before and after (the gain is host CPU; the copy
  itself is small, plan 06 section 3.4).

### F1 `v8-vp-rect-switch` (Sonnet, high; the coordinator runs the arms)

- **Change.** `object_canvas` uses `detect::canvas_rect`; the face call uses the rect whole pass; the face input's
  longer side is a constant set from the arms. `MAX_FACES` is C1's.
- **Arms, in order** (91 clips, untimed, about 10 minutes each; then one timed hold):

  | Arm | Object input | Face input | Face cost against today [P] |
  |---|---|---|---|
  | R0 (today) | 640 x 640 | 640 x 640 | 1.00 |
  | R1 | 640 x 384 | 640 x 384 | 0.60 |
  | R2, only after the lifecycle rows of C1 | 640 x 384 | 960 x 544 | 1.28 |
  | R3, only if R2 gains coverage | 640 x 384 | 1280 x 736 | 2.30 |

- **Why R2 waits.** The face-recall attribution puts almost all of the remaining misses in the tracker's lifecycle
  (181 of 188 aligned misses), not in the detector. A larger face input can only recover the detector-miss share, so
  it is measured once the lifecycle fixes are in, or it would be credited with gains it cannot make.
- **Adoption.** R1 replaces R0 if the truth rows are not worse (plan 06 section 5.3). R2 replaces R1 if coverage is
  better beyond the bootstrap interval, purity is not worse, and the 6-video row still meets the design target. The
  4K slice is run with bilinear and with antialias tables (e2e 11). Every row on both clocks and both truths.

### F2 `v8-vp-runner2` (only on evidence)

The runner enqueues the next batch (input copies and graph launch) before it waits for the current batch's outputs;
outputs go to pinned blocks; an overflow rerun gathers its inputs again from the calls' slots. Stream order keeps the
session's fixed buffers safe. Expected: up to the idle share measured, and no more [U].

### F3 `v8-vp-nv12ring` (planned fallback)

The look-ahead slots hold NV12 (3.1 MB a 1080p frame, 12.4 MB at 4K) and one RGB frame is converted just before the
tracker and the detector inputs read it. Reorder-only for the outputs (the same RGB bytes reach every reader), so
the dumps must be equal. A fixed tracker resolution for 4K (plan 05 VS5) is an input change and comes only after,
judged on truth (owner question 6).

## 6. Wave runs

| After wave | Correctness (untimed, GPU 2) | Timed hold (booked) |
|---|---|---|
| A | A1 service tests, rows per batch and queue time at delays 0, 0.5, 1 ms, photo rows with video running; A2 replay and device legs, events per frame; A3's verdict | 1, 6, 16 videos, A = today, B = wave A; profile of B |
| W0 | section 4 | its own holds |
| B | B1 `exact` rows, golden bytes, YOLO rows identical; B2 overlap in the profile, per-image overflow, capture count, start time, base VRAM | 1, 6, 16 videos; profile |
| C | C1 truth rows on both clocks and both truths; C2 decode-only rate and memory at delay 0 and 2 | none unless C2 is a candidate |
| D | D1 dumps equal on 12 clips, then the 91 clips' truth rows (equal to wave C's exactly); memory parts at 1, 6, 16 videos, 1080p and 4K; D2 rung 3 at the rect shapes | 1, 6, 16 videos; profile; busy share and blocking calls per frame |
| E | E1, E2 dumps equal; E3 detections equal, host decode time | the same |
| F | F1 arms R0, R1, then R2 (and R3); COCO through the video path; F2 and F3 if triggered | the same; then the memory rows on the real engine; then the private gate (plan 05 section 3.4) |
