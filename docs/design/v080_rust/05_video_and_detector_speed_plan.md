# v0.8.0 plan 05: video and detector speed

Status: **plan only; nothing here is built.** Written 9 Dec 2026 on `int/v080` at `7bb1a522e0`, updated after the
merge of v8-video-perf (`9edc9bdad5`), then revised the same day after two independent reviews (one of this plan,
one end to end of the video code), the merge of v8-track-speed (`a0f513a948`) and the merge of v8-fp16-tol (the FP16
kernel limits as one derived bound, 04_kernel_lessons "FP16 limits"). Lanes running at the revision: v8-gate2,
v8-yolo-legacy and v8-face-recall (section 6.1). This plan adds to [00_plan.md](00_plan.md): bars B6 and B12, phases
6 and 7, and the quiet windows. It also changes one method there. The "both arms in one engine through `Routed`"
comparison can no longer run, because lane v8-rust-teardown deleted `Routed` and the Triton filling. The TensorRT arm
is now two things: the published v0.7.0 stack, and the same TensorRT plans timed alone (section 5); 00_plan §5.3, §7,
§9.3 and §10 point here. Marks: **[E]** measured, **[P]** this plan's design or arithmetic, **[U]** unknown until
measured.

**No DeepStream figure appears in this file or any tracked file** (licence, section 5.6): no timing, VRAM, accuracy
or agreement figure of it, and no ranking or pass/fail result of a comparison with it. The private comparison is
`artifacts_local/native_runtime/video_gate/RESULTS.md` in the main checkout. Where a bar compares with DeepStream,
this file names the row and the method, never the number. Every target here is this plan's own choice from native
figures.

**Codes** are local to this file: video steps VS1 to VS11, face-recall options FR0 to FR7, detector steps D0 to D9,
gate rows G-track, G-detect, G-speed and G-vram, windows VW1, DW1, BW and VG, lanes L-a to L-v. They are not
00_plan §9.2's V0, V1, V2a and V2b, nor the P-numbers of 01_lane_cards. Findings of the end-to-end review of the
video code are "e2e 1" to "e2e 28"; section 6.5 carries each one with its evidence, fix, lane and test.

## 0. The job

An existing detector finds the objects in the user's photos and videos: vehicles, people, faces, text and plates. The
user labels their own classes, cluster by cluster, and trains a model. Two things follow:

1. **Video.** The engine's video service must track at DeepStream's standard or better, on truth, speed and VRAM per
   slot. Only then can DeepStream (17.3 GB image, local only, results unpublishable) be deleted.
2. **Detectors.** YOLO26, YOLO11, YOLOv8 and YOLOv5 must run at high throughput. This serves photo ingest of
   libraries of 500k+ photos and pre-labelling with the user's own custom models.

**Owner direction (9 Dec).** The Rust video engine meets or exceeds DeepStream end to end. The levers are:

- parallel processing: stages that overlap, and the two detectors run at once (VS3);
- prefetch: decode ahead of analysis (VS3);
- zero copy where possible: event hand-offs instead of host waits, NV12 straight into the detector and nvJPEG (VS3,
  VS5b);
- smart batching: rows-aware batching (L-a), the cross-slot batch former (VS2b), the batched visual tracker (VS4).

Tracking stays in Rust (`gpu_track`). DeepStream is deleted only when every row of section 3.4 passes.

## 1. Where things stand

| Fact | Value | Source |
|---|---|---|
| First video gate | native figures: throughput 0.94 video hours per wall hour (6 slots, 32 frames/s; one slot 26); 95 MiB VRAM per slot; RV6 rows in 02_sources. Every row's comparison is private (`RESULTS.md`); the owner dropped row 1 and replaced row 3 with truth rows (9 Dec) | [E] 02_sources §E "Video gate" |
| Lane v8-video-perf (merged `9edc9bdad5`) | NVDEC map-stream race fixed (it caused stale frames, and the FP16 detection drop: FP32 and FP16 now agree to the third digit); at most two shared nvJPEG still encoders; one NVDEC output surface; the video object detector's letterbox is bilinear (INTER_LINEAR, as Ultralytics trains), tied with antialias on COCO and on the judged faces | [E] 02_sources §E "Video perf" |
| RV6 truth after it | faces of at least 40 px: purity 0.990, **coverage 0.763**, 1.30 tracks per appearance; at least 96 px: 0.998, 0.856, 1.26. FP16 faces equal FP32 on every measure (paired bootstrap 0). Judged-face detection recall is 0.85 with every resize filter: coverage is bounded by the face detector's recall, not by the filter. | [E] same |
| Speed now | 6 slots: 6,358 frames in 25.4 s, 250 frames/s, 7.3 video hours per wall hour; one slot 92 frames/s (was 26); the 91 RV6 clips in 564 s (was 7,952). All untimed, on a shared host. | [E] same |
| VRAM per slot now | 69 MiB (one slot 3,937, six 4,281 MiB). Parts: NVDEC decoder 17 to 19 MiB, shown frame about 5, visual-tracker state 6; an nvJPEG encoder takes 27 MiB at its first still, two per card. Measured on the test rig (`frame_engine/tests/video_rig`), whose pool and input arena are sized from the slots (128 MiB and 4 MiB per slot, floor 512 MiB; `455c3b5afd`) and which carries rig-only settings (`reserve_bytes` 1,024 MiB, a 30 s call timeout). The product engine is measured in VW1. | [E] same; code |
| Faces FP16 (merged) | SCRFD 55 to 2.9 ms per image at batch 1, 2.0 ms at batch 8; ArcFace 0.67 to 1.6 ms | [E] 02_sources §E "Faces FP16" |
| nsys, 6 slots, before v8-track-speed | card 89 % busy: 55 % detector kernels, 43 % visual-tracker kernels; 56k `cuEventDestroy` per 10 s. The mean batch and the queue wait were not reported. | [E] 02_sources §E "Video perf" |
| Visual tracker after v8-track-speed (merged `a0f513a948`) | one `learn` plus one `localize` of 16 targets: 1.36 ms of kernel time before, 0.11 ms after (12x); the device backend allocates nothing per call (host 70 to 80 µs per call pair became 27 µs); cudarc's `disable_event_tracking` measured and not adopted (a context-wide switch); `track_features_f32` (22 µs) is the largest kernel left. The backend still synchronizes at the end of `learn`, because the frame it reads is reused (e2e 5). | [E] 01_lane_cards P7.4 "Track speed" |
| Waits in the video path (code facts, end-to-end review) | The objects and the faces detector run one after the other, each a blocking call. Below 8 slots no preferred size forms, so each call waits the batcher's full 5 ms: one slot spends about 46 % of its wall time queued [P: 46 detector frames/s x 2 calls x 5 ms]. At least 10 host waits per detector frame and 5 per other frame. `InProcess::infer_after` (an input hand-off by event) exists, but the video calls pass none. NVDEC runs with `max_display_delay` 0, so it never decodes ahead. | e2e 14 to 16 |
| Photo detector | YOLO26 s FP16 about 3.5 ms per frame (untimed); **default precision is FP32**: `OP_FRAME_ENGINE_YOLO_PRECISION` is read into a bool (`yolo_fp16`, `fp32` or `fp16` only, `engine/crates/frame_engine/src/models/config.rs`), while faces have an `auto` enum; the photo canvas (`branches::detect::canvas`) resamples antialiased, tied with bilinear on COCO; no timed comparison with v0.7.0 yet | [E] code; lane figures |
| FP16 kernel limits (lane v8-fp16-tol, merged) | one derived bound for every FP16 kernel leg (`gpu_nn/tests/common/fp16_bound.rs`), from published error analysis | [E] 04_kernel_lessons "FP16 limits" |
| Batching machinery | `gpu_sched::BatcherCore` (Triton semantics); a captured CUDA graph for every batch size `1..=max` (`gpu_nn::net::cuda::graph::PerBatch`); input arena; event hand-off from prep to models (P2.4b) | [E] code |

## 2. Documented patterns, read first

Each lane re-reads the pages for its pinned versions and cites them in its commits (lane rule 1).

| Pattern | Source | What we take | Custom code, and why |
|---|---|---|---|
| Batching frames across sources | DeepStream `nvstreammux` (new): round-robin collection, `max-same-source-frames=1`, adaptive batch size equal to the source count, a batch pushed when full or when an fps-derived timeout from the first buffer expires, partial batches allowed, no scaling | One batch former per card. It takes at most one frame per active slot, waits a bounded time, and sends one detector call per batch. | DeepStream is GStreamer; our engine is not, so the former is about 300 lines of Rust over the existing batcher. No library does this for a non-GStreamer pipeline. |
| One inference call per batch; detect every n-th frame | `nvinfer` `batch-size`, `interval` (our `objects.txt`: `interval=1`) | Batched calls; the interval as a measured setting | none |
| Tracker batch mode; NvSORT, NvDCF | Gst-nvtracker: one low-level call per batch, "at most one frame from each stream"; NvDCF batching "extended from multi-object batching to the batching of multiple streams"; NvSORT "computationally efficient since it does not involve any pixel data processing" and recommended with "medium or high accuracy detectors such as ... YOLO"; `featureImgSizeLevel`: lower is faster "at the cost of accuracy and robustness"; `minTrackerConfidence`: a target below it "on the fly" is tracked in shadow mode; `useColorNames`/`useHog` raise cost; memory "almost linearly proportional to the total number of objects"; `tracker-width`/`tracker-height` scale frames before tracking | The visual tracker batched over every target of every slot; a fixed tracker resolution; NvSORT against NvDCF judged on truth | The licence forbids reading DeepStream binaries (02_sources §E), so `gpu_track` stays our own code, written from this page; defaults come from the page, never from a tool run against the plugin |
| Decoder surfaces and threads | NVDEC Programming Guide §4.2.2 (more decode surfaces pipeline better but cost memory), §4.2.4 (`cuvidMapVideoFrame` blocks; map on another thread through a producer-consumer queue; with many decoders NVDEC itself may be the limit), §4.4 (`ulNumDecodeSurfaces = min_num_decode_surfaces`; share one CUDA context across sessions; the driver queues 4 frames), §4.5 (dynamic surface allocation lowers memory per session), §4.7 (`cuvidReconfigureDecoder`); the parser's `ulMaxDisplayDelay` ("0 = no delay (recommended values 2..4)"); the SDK's `NvDecoder` picks adaptive deinterlacing for an interlaced sequence | Display delay with extra surfaces first, then a decode thread per slot feeding a bounded queue; minimum surfaces plus the delay; one context | none |
| Presentation clock | v0.7.0 `engine/video_engine/src/pipeline/stream_clock.cpp` (the start is the minimum over every primary stream, audio included, through the GStreamer segment); ISO/IEC 14496-12 edit lists (an empty edit is a dwell) | The same start rule in `gpu_video` (L-v) | none |
| Graphs for dynamic batch | CUDA Programming Guide, "CUDA Graphs" (fixed addresses, capture per shape); vLLM `cudagraph_capture_sizes` (capture a set of sizes, pad a batch to the next captured size, eager above the largest) | Today: exact sizes `1..=max`. Bucketed sizes with padding only if start time or VRAM bars fail (D2). | none |
| Dynamic batcher and statistics | Triton dynamic batcher (preferred sizes, the delay timer from the oldest request, a request's batch dimension counts toward the batch); statistics extension `batch_stats` (per-batch-size counts) | Rows-aware batching; a batch-size histogram | Our batcher counts jobs, not rows (gap, lane L-a) |
| Ranges in a profile | NVIDIA NVTX documentation; Nsight Systems `--trace=nvtx`; cudarc 0.19.10's `nvtx` feature, reached as `cudakit::cudarc` | Named ranges per analyser stage, with the live target count as payload | none |
| Reduced-precision accuracy | MLPerf Inference rules (`inference_rules.adoc`): a model must reach 99 % of its FP32 reference accuracy (99.9 % for a high-accuracy variant), YOLO on COCO at 99 % | D1's second bar, against our own FP32 run | none |
| Kernel fusion | TensorRT best practices (layer, pointwise and Q/DQ fusion); CUTLASS implicit-GEMM convolution and epilogue fusion (`LinearCombination*`, EVT); speakrs lessons (04_kernel_lessons "Speed") | Bias, activation and residual already in K1's epilogue; next: FP16 residual stream, coalesced FP16 stores, fused pools | Only on per-kernel evidence |
| Timing method | TensorRT "Performance Benchmarking" (CUDA events after warm-up; `nsys --cuda-graph-trace=node` for graphed kernels; control clocks, power, throttling; record clock state) | Every timing row (section 5.4) | none |

## 3. Video

**Goal (owner, 9 Dec):** the Rust video path **meets or exceeds DeepStream on every row**, tracking and faces included.
DeepStream is deleted only then. It is never kept as the product path, and a row that fails gets more rounds of work,
not a release with a stated deficit.

### 3.0 What v0.7.0 used from DeepStream, and the Rust equivalent

Read from `engine/video_engine/src/pipeline/{pipeline,slots,probes}.*`, `src/server/*` and `configs/*`.

| DeepStream feature used by v0.7.0 (element, setting) | Rust equivalent | Status |
|---|---|---|
| `nvurisrcbin` demux (decodebin's demuxers and parsers), one bin per slot, added to and removed from one long-lived pipeline | `gpu_video::demux`: MP4 and MOV (`mp4-atom`), fragmented MP4, WebM and Matroska (`matroska-demuxer`), Annex-B; one thread per video against resident sessions | done (462 of 468 set V MP4/MOV; Ogg answers `video_codec`); the `stsz` bound, Matroska header stripping and the Cues seek are L-v (e2e 7, 13, 20) |
| NVDEC through `nvv4l2decoder`; the gate probe refuses any non-NVDEC decoder; decoder warnings counted, only an error refuses | `gpu_video::session` on `libnvcuvid`: H.264, HEVC (10-bit as P016), AV1, VP8/VP9 in Matroska; `video_codec` refusal | done; map-stream race fixed. **Differs:** one failed picture refuses the video and `decode_errors` is always 0; interlaced video is woven; a sequence change at the same size keeps the old decoder (L-v, e2e 6, 8, 9) |
| Container-size crop of coding padding (`fit_to_container`, `nvvideoconvert` `src-crop`) | `sampling::frame_geometry` and NVDEC's `display_area` | done |
| `nvvideoconvert` `flip-method` (rotation) to NV12 caps | `kernels/video.cu`: NV12 or P016 to RGB, with crop and clockwise turn | done (to RGB; VS5b may read NV12 directly; the turned read is uncoalesced, e2e 19) |
| Stream clock: segment PTS to seconds from the presentation start, the start taken over every primary stream | `sampling` and `service` (frames before the start feed the reorder buffer and are not shown) | **differs:** the start comes from the video track only, an MP4 without an edit list takes `min(ctts offset)` instead of the earliest presentation time, and empty edits are dropped (L-v, e2e 1) |
| Resume by flushing key-unit seek | key-frame seek in the sample table plus a parser discontinuity | done (Matroska reads from the file start, e2e 20) |
| Backpressure brake: a slot pauses past two undelivered windows | bounded event queue per video | done |
| Slots, fresh slots, solo, refusal codes, idle release, drain (`server/*`) | `video/slots.rs`, `video/service.rs` | done; a busy engine ends a video with `INTERNAL`, and a panic reads as `video_corrupt` (L-e1, L-v; e2e 2, 3) |
| `nvstreammux` (new): round-robin, `max-same-source-frames=1`, adaptive batch (`configs/mux.txt`) | the shared batcher, through concurrent per-video calls in photo ingest's queue class | **partial**; VS2b builds the former if VS2a shows a gain |
| `nvinfer` objects: YOLO26 s end-to-end, FP16, `interval=1`, threshold 0.25, top-k 300, end-to-end parser | `yolors` session plus `branches::detect` settle; the same threshold and interval | done (FP16 by setting; D1 decides the default) |
| `nvinfer` faces, path F (primary SCRFD on the whole frame, threshold 0.5, `topk=300`) | `faces_rs` plus `branches::faces`; a cap of 100 faces (`video/wiring.rs` `MAX_FACES`) | done; cap to 300 (L-s, e2e 12); coverage work in section 3.5 |
| `nvinfer` faces, path P (secondary SCRFD on person boxes, after the tracker) | none | **missing** (not the default; RV6 chose path F) |
| `--detector-precision int8` (Q/DQ graphs) | none (INT8 is research only, 00_plan §5.3) | **missing**, by decision |
| `nvtracker` NvDCF (`tracker_nvdcf_perf.yml`, ColorNames, level 2), batch mode | `gpu_track` SORT plus the visual tracker on the card, per video | done; kernels 12x faster (v8-track-speed); batching is VS4b, only on VS1's evidence |
| `nvtracker` NvSORT and IOU; NvDCF with ReID | SORT = `gpu_track` without the visual tracker; no IOU tracker; no ReID | partial (SORT); IOU and ReID **missing** (not used by v0.7.0's product config) |
| Tracker lists `outputTerminatedTracks`, `outputShadowTracks` | `FrameResult.terminated`; shadow targets are not reported | done for what the service reads; a target below `minTrackerConfidence` on a skipped frame stays reported (L-s, e2e 10) |
| Stills: `nvds_obj_encode` (GPU to RGB, then libjpeg on the CPU) | nvJPEG on the GPU, two shared encoders | done (a still failure leaves no log, e2e 23) |
| Prometheus `/metrics`: frames decoded and inferred, refusals, `slots_busy`, `slots_held`, `idle_releases` (`server/metrics.*`) | window counters travel in the stream events; no video series on the engine's metrics endpoint | **missing**: the switch lane P7.5 adds them. VS1 does not wait for them: it reads the model series and L-m's NVTX ranges. |
| TensorRT engines deserialized once per process | resident sessions with captured graphs | done |

### 3.1 How the video path runs today (code facts, `engine/crates/frame_engine/src/video/`)

- **One blocking thread per video** (`service.rs` `run_video`) does demux, NVDEC decode, analysis, windows and send, in
  that order. The analyser runs inside the decoder's display callback. NVDEC's `max_display_delay` is 0
  (`gpu_video/src/ffi.rs`), so that callback runs inside the parse call that submitted the picture: the map waits for
  the decode, and NVDEC idles while the frame is analysed.
- **Host waits** (at least 10 per detector frame, at least 5 per other frame):
  - the stream sync after the map (`gpu_video/src/session.rs`);
  - `load` synchronizes after the NV12-to-RGB conversion, because the decoder reuses its surface;
  - `write_input` synchronizes after each model input is written (twice: objects, then faces);
  - each model call is a `block_on` until its answer comes back, and `CapturedSession::run` reads the overflow flag,
    then the outputs;
  - the visual tracker's `localize` reads its results back, and `learn` ends with a synchronize, because the shown
    frame it reads is overwritten by the next conversion (`gpu_track/src/dcf/device.rs`, e2e 5).
  - With the visual tracker on, every frame is converted, detector frame or not.
- **The two detectors run one after the other**, each a blocking call (`analyser.rs`, `card.rs`).
- **Batching across videos comes from the shared batcher, not from the design.** `models/yolo26_small_trt/config.pbtxt`
  sets `max_batch_size` 32, preferred sizes `[8, 16, 32]`, a 5 ms queue delay and two instances; both SCRFD configs set
  preferred `[8, 16, 32]` and a 5 ms delay.
  - With K synchronous analysers, at most K calls wait at once.
  - Below 8 slots no preferred size forms, so **every** call waits the full 5 ms.
  - The batcher counts jobs, not rows (`gpu_sched::BatcherCore`).
  - Video calls queue as `Queueing::default()`: photo ingest's class and one fairness key for every video, so there is
    no round-robin between slots and a photo burst is served first (e2e 2).
- **The visual tracker runs per video:** about six launches per video per frame; after v8-track-speed no allocation
  per call.
- **Defaults:** `OP_VIDEO_ENGINE_SLOTS` 16 slots, 2 of them held fresh (`OP_VIDEO_ENGINE_FRESH_SLOTS`). The detectors
  run every second frame (`DETECTOR_INTERVAL` 1, a constant). `tracker_nvdcf_perf.yml` (read through `include_str!`)
  sets `visualTrackerType: 2`, `useColorNames: 1`, `useHog: 0`, `featureImgSizeLevel: 2` and
  `maxTargetsPerStream: 150`.

### 3.2 Targets and the GPU-time budget

Targets [P], this plan's own:

- **at least 450 frames/s at 6 slots**, and at least that at 16 slots (today 250, untimed);
- **at least 200 frames/s on one slot** (today 92);
- **VRAM: slope at most 45 MiB per slot, and a base of at most 1,500 MiB** (section 3.3).

450 is 1.8 times today's 250; at 90 % busy it leaves 2.0 ms of GPU per frame, the budget below. The 1,500 MiB base is
chosen from the native parts (3.3); VS11 tests it. The owner expects well above 250 to be reachable.

Before v8-track-speed the card was 89 % busy at 250 frames/s, so a frame cost about 3.6 ms of GPU time: about 2.0 ms of
detectors and 1.5 ms of visual tracker. At 450 frames/s and 90 % busy, the budget is 2.0 ms per frame:

| Part | Before v8-track-speed (ms of GPU per frame) | Budget [P] | Steps |
|---|---|---|---|
| Object detector | about 2.0 for both detectors together | at most 0.5 | VS2 batching; D1 FP16; D4 kernels |
| Face detector, including any tiling 3.5 picks | | at most 0.6 | VS2; faces_rs FP16 kernels (D4's list applied to SCRFD); 3.5 picks the cheapest option that passes truth |
| Visual tracker | about 1.5; about 0.1 to 0.2 expected after the 12x kernels [P, VS1 measures] | at most 0.3 | VS4 only if VS1 finds it over this budget |
| Convert, prep, stills, NVDEC post-processing | small | at most 0.3 | VS3, VS5b |
| Headroom | | 0.3 | |

Each lane reports its part against this budget, measured in a booked hold. A face option from 3.5 that breaks the face
budget is not dropped for that reason: the truth comes first, and the faces kernel work then grows until the total
fits. VS1 also records NVDEC utilization (`nvidia-smi dmon -s u`, the `dec` column), because 450 frames/s of 1080p
must stay under the decoder's ceiling.

**One slot** has no batch across videos. Its first levers are the waits: about 46 % of its wall time is spent in the
batcher's delay (3.1), which VS2a's configuration and VS3's concurrent detectors remove. Its batching lever is batching
**within** one video: `nvstreammux`'s `max-same-source-frames` above 1. The former takes several future detector frames
of the same video into one batch, since detection does not depend on tracking, and the tracker then consumes the
results in frame order. The look-ahead is `ceil(target batch / active slots)`, capped at 4. It costs one shown frame
per extra frame held.

### 3.2b Ordered steps

Each step is measured, then adopted or dropped. **Adoption rule (phase 6 of 00_plan, applied to video)**, on the 12
capture clips:

- **Speed:** ABAB with at least three pairs (A B A B A B) in one booked hold. The primary measure is GPU ms per frame
  (the kernel sum of an nsys run divided by the frames, or CUDA events), which is stable on a shared card; frames/s is
  reported beside it. A step is adopted when its gain at 6 **and** at 16 slots is at least 3 % **and** more than twice
  the larger same-arm spread of the two arms (the spread rule of section 5.4). A same-arm spread above 5 % voids the
  comparison: it is repeated in a quieter hold and never adopted on that run.
- **Or VRAM:** at least -10 % per slot (two runs of the same arm agree to the MiB).
- **And** the tracker outputs are unchanged:
  - a change that only reorders work (batching, events, threads) must give bit-identical boxes and ids; the replay
    test checks this on the capture;
  - a change that alters outputs must keep the RV6 truth rows not worse (paired bootstrap, both readings).

Every timing runs in a booked hold on GPU 0 (section 5.4); correctness rows run in the coordinator's wave on GPU 2.

| # | Step | Hypothesis | Measurement | Fallback |
|---|---|---|---|---|
| VS1 | **Measure first** (coordinator, VW1; needs L-m and L-a merged) | none; this step sets the order of the rest | Release build, 12 capture clips, 1, 6 and 16 slots, on the real engine process with the video service on and on the rig. `nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node`, with L-m's NVTX ranges (one per analyser stage, the live target count as payload). Per model: mean rows per batch from `op_frame_engine_model_batch_rows` (L-a); `op_frame_engine_model_inference_count` / `exec_count` counts **jobs**, which equals rows only while each call carries one image (a face call with tiles is one job of several rows). `op_frame_engine_model_queue_seconds` per call; host syncs and allocations per frame (none expected from the tracker after `a0f513a948`); NVDEC `dec` utilization; L-m's metrics dump and VRAM legs (VS10, VS11). Results go in a 02_sources §E table, "Video profile 2". | none |
| VS2a | **How much batching and the wait can win, without code** (coordinator, VW1) | Detector GPU time per frame falls from the batch-1 rate toward the batch-K rate, and the 5 ms waits disappear (about 46 % of one slot's time) | VS1 rerun with a scratch repository whose detector configs have no preferred sizes and a delay of 0 | sets the expected gain of VS2b and of the video sessions (L-e2) |
| VS3 | **Waits and stages** (lane L-e1, cheap wins first, each sub-step measured alone) | The card idles between one video's serial steps and in the batcher's delay | (a) objects and faces at once on the resident frame: both inputs written, both calls submitted, then joined; (b) inputs handed to the models by event through `infer_after` (L-a's seam) instead of a synchronize per input; (c) NVDEC display delay 2 to 4 with `min_num_decode_surfaces` plus the delay (about +3 MiB per surface at 1080p NV12); (d) one decoder-stream event instead of the map sync plus the convert sync; (e) a decode thread per slot with a bounded queue, only if (c) leaves the decode exposed; (f) a ring of two shown frames per slot with events, before any stage converts frame N+1 while frame N is tracked (e2e 5). Syncs per frame; GPU busy %; frames/s at 1, 6 and 16 slots. Also adopted at +10 % on one slot under the same spread rule (one long video is a common user case). | keep the sub-steps that passed; the rest stay as today |
| VS2b | **Cross-slot batch former** (nvstreammux pattern, lane L-e2) | One call of B rows per model per batch (B = slots holding a frame) beats K single calls. **Built only if VS2a shows a gain of at least 3 % from larger batches beyond what removing the waits gives.** It also gives the batched tracker (VS4b) its batch. | Mean rows near the active slots; detector GPU ms per frame; frames/s | If VS2a's gain is all from the waits: L-e2 is only the video sessions with VS2a's configuration, no former. If the former fails its stub tests twice: per-video calls with the video sessions. |
| VS4 | **Visual tracker cost** | **(a)** done by v8-track-speed: parallel `weights` and `train`, one-launch FFT, parallel peak, no allocation per call. **(b)** One launch set per batch for all targets of all slots (NvDCF batch mode), lanes L-c then L-d, **only if VS1 shows the tracker above its 0.3 ms budget or bound by launches.** **(c)** No frame conversion on a frame with no detector run and no live target (L-e1). **(d)** Read back only the T x D similarities at the detection centres and the T peaks, not the complex maps (150 targets at side 32 read 1.2 MiB per frame, half of it unused; e2e 17), into pinned staging, asynchronously (L-d). Precondition of (d) and of removing `learn`'s final synchronize: L-e1's shown-frame ring (VS3 f) has merged. | GPU µs per DCF call against live targets: a regression gives the fixed cost and the per-target slope, from L-m's NVTX range carrying the target count. DCF share of GPU time. Bar [P]: at most 15 % at 16 slots. | (b) per video, as today |
| VS5 | **Fixed tracker resolution** (`tracker-width`/`tracker-height` of Gst-nvtracker; lane L-e3) | Feature sampling and the per-slot frame stop growing with video size (the 4K RGB frame is 25 MB) | VRAM per slot at 1080p and 4K; frames/s; RV6 rows. Defaults are the documented ones on the Gst-nvtracker page; no tool is run against DeepStream's binaries. | Full-resolution frame |
| VS5b | **Detector input and still straight from NV12** (lane L-e3, after VS3 and VS10) | `nvinfer` scales from the NV12 surface; nvJPEG encodes YUV input. Dropping the full-size RGB frame saves one pass and 6 to 25 MB per slot. The turned read of a portrait video is made coalesced (e2e 19) and the chroma siting follows the stream (e2e 22). | Rung-1 comparison of the detector input against today's two-step path (bilinear on RGB), 4K slice included, antialiased against bilinear (e2e 11); VRAM; frames/s; RV6 rows | Keep the RGB frame |
| VS7 | **FP16 detectors** (D1 decides the object detector's switch; L-p adds `auto`) | DeepStream ships `nvinfer` FP16, so FP16 is the like-for-like product setting. **Faces are settled:** the RV6 rows are identical in FP16 and FP32 [E Video perf]. The object detector's FP16 rows agree with FP32 to the third digit since the race fix. | COCO mAP (D1) | FP32 for the family that fails |
| VS8 | **Detector interval** (setting by L-s) | RV6 stage B (intervals 1, 2 and 4) never ran. With the visual tracker, interval 2 may hold truth at half the detector cost. **Prerequisite:** L-s's expiry fix (e2e 4), or the safety net splits tracks at intervals 2 and 4 exactly in these arms. | RV6 rows at intervals 1, 2 and 4. Cost is detector calls per media second (a count, as RV6 registered). | Interval 1 |
| VS9 | **NvSORT or NvDCF as the default** (settings by L-s) | RV6 chose NvDCF for the shipped configuration ([video_trackers.md](../../research/video_trackers.md)); ours may differ. L-s's skipped-frame shadow rule (e2e 10) merges first, since it changes what both arms report. | Our SORT and our NvDCF on the RV6 rows, plus GPU ms per frame and VRAM per slot. NvDCF at `featureImgSizeLevel` 1 against 2 as a cost arm. | NvDCF default; SORT remains a configuration |
| VS10 | **VRAM per slot** (section 3.3) | The slope is what the bar compares. The named parts explain only about half of today's 69 MiB. | `gate_vram.py` at 1, 6 and 16 slots on the real engine process, with the slope taken over 6 to 16 slots so the second still encoder (27 MiB, made between 1 and 6 slots) does not inflate it. L-m extends `vram_per_slot_parts` to every per-slot object: stream, resample weight cache (`WEIGHT_CACHE_BYTES`), input-slot leases, the stream-ordered pool's growth step, the visual tracker's scratch. | none |
| VS11 | **Base VRAM** (section 3.3; measured in VW1, changed by L-h and L-e2) | The base is the engine's whole configuration: the frame pool, the input arena, every session's arena planned at its config's `max_batch_size` (YOLO 32, SCRFD 64: SCRFD's FP32 arena is 36 MB per image at batch 1 [E Faces FP16]), the graphs of every size, both weight copies, and the context. The rig's 3,937 MiB also carries rig-only settings. | L-m's base leg at one slot, part by part: context, cuBLASLt, weights (FP16 and FP32 copies), each arena, the graphs, frame pool, input arena, encoders. Then the real engine's video-only configuration (3.3) at 1 and 16 slots. | none |

**Stream layout** (target of L-e1 and L-e2):

- Per slot: decode with NVDEC post-processing on its own stream; the frame handed on by an event; two shown frames.
- Per card: one prep stream for the batch former; the model sessions' runner streams; one tracker stream.
- No call ever passes a null stream (the v8-video-perf lesson). Every queue between stages is bounded.

### 3.3 VRAM budget: per slot and base (1080p, [P] unless marked)

| Item | Today [E Video perf, rig] | Target |
|---|---|---|
| NVDEC decoder, `min_num_decode_surfaces` plus one output surface | 17 to 19 MiB | plus about 3 MiB per surface of VS3's display delay |
| Shown RGB frame | about 5 MiB (25 MB at 4K) | two for the ring (VS3 f), then the tracker-size frame (VS5) or none beyond it (VS5b) |
| Visual tracker state, 150 targets, level 2 | 6 MiB | unchanged |
| Detector inputs | one input slot per call per video | per-card batch buffers, not per slot |
| Still encoders | 27 MiB each, 2 per card (counted per card, not per slot) | unchanged |
| Not yet attributed | about 34 MiB (69 minus the second encoder's 27 spread over five slots, minus the three parts above) | attributed by VS10, then cut |
| **Slope** | 69 MiB (95 at the first gate) | **at most 45 MiB [P]** at 1080p; 4K reported |

**The base.** DeepStream's process is configured with only the video models. Ours, as measured, held the photo
engine's whole configuration on the rig. Two configurations matter:

- **Video-only** (what the gate compares). The real engine process (`frame-engine`, the video service on through
  `OP_VIDEO_ENGINE_PORT`) with only the video detectors preloaded (`OP_FRAME_ENGINE_PRELOAD`). The frame pool is sized
  from the slots (`OP_FRAME_ENGINE_POOL_MIB`: shown frames plus look-ahead), and so is the input arena
  (`OP_FRAME_ENGINE_INPUT_MIB`: one batch of inputs per model). Each video session's max batch is derived from the
  settings, not measured: the object session's is `OP_VIDEO_ENGINE_SLOTS` rows (at least 4, the one-slot look-ahead),
  the face session's that times the face passes per frame. Its arena is planned at FP16, with the FP32 rerun split
  into batch-1 passes so the arena need not hold an FP32 batch. The FP32 weight copy is loaded on the first overflow
  (D8). CUDA lazy module loading stays on.
  - *Target [P]:* at most 1,500 MiB at one slot.
- **Shared** (the product: one engine per card serving photos and video). The shared parts (context, weights, pool,
  encoders) count once. The video's increment is the engine with video on, minus the same engine with video off.
  - *Reported beside the bar, not gated.*

*Recommendation:* gate G-vram on the video-only configuration's **total at 1 slot and at 16 slots**, which covers base
and slope together, as DeepStream's process is measured. Report the shared increment for the product. A slope-only bar
would hide the base. The base work is lane L-h (arenas, weights, pool and arena sizes from the slots) plus L-e2 (the
video sessions).

### 3.4 The video gate and the decision on DeepStream

The rows are run in one booked hold, on public set V only, with both arms on the same card (GPU 0). DeepStream runs at
its shipped settings (`interval=1`, NvDCF perf, FP16). The engine runs at its product settings; where those differ, it
is also run at DeepStream's settings, and both rows are reported (privately). L-v's clock fix (e2e 1) merges before
any row that matches the RV6 truth by time.

| Row | Bar | Blocking | Tool and notes |
|---|---|---|---|
| G-track: tracker on truth | RV6, 91 clips: purity, coverage and tracks per appearance not worse than DeepStream's NvDCF arm (paired bootstrap, 10,000 resamples, seed 14: the 95 % interval of native minus the other arm does not lie wholly below 0, or wholly above 0 for tracks per appearance), at 40 px **and** at 96 px | yes | `trackers_eval.py`; already in 00_plan §9.3 |
| G-detect: detection on truth | Objects: COCO val2017 (5,000 photos) through the **video** prep path (`OBJECT_FILTER` letterbox, the video object session): mAP50-95 not below the other arm's on the same photos by more than 0.3 point (00_plan §9.3's detector margin). Faces: judged-face recall on RV6, paired bootstrap as G-track. | yes | L-m's device leg `coco_through_the_video_detector` and `scripts/research/video/video_prep_coco.py` (scoring through `scripts/curation/bakeoff/metrics.py`); the other arm's run on the same photos is a private harness step of the coordinator. Replaces "F1 at least 0.97 against `nvinfer`" (owner, 9 Dec). |
| G-speed: throughput | video hours per wall hour at 1, 6 and 16 slots not worse; ABAB with a same-arm spread of at most 10 %; host load under the ceiling | yes | the real engine process through the `op.video_engine.v1` client; the timing counts only in a quiet hold |
| G-vram: VRAM | video-only configuration (3.3): process total at 1 slot and at 16 slots not worse (per process, `nvidia-smi`) | yes | the real engine process, never the rig |
| IDF1 against DeepStream's tracks | | no (owner, 9 Dec: dropped) | private information only |

The decision:

- **Every blocking row passes:** lane P7.5 deletes `engine/video_engine/`, `docker/video-engine/`, the
  `video-engine-0` and `video-engine-1` compose services, the DeepStream notes in `ATTRIBUTION.md` and
  `OP_VIDEO_DETECTOR_PRECISION`. `tracker_nvdcf_perf.yml` moves to a new home. `docs/research/video_engine.md` stays
  as a dated record.
- **A blocking row fails:** DeepStream stays for now. The row goes to one lane, and the next wave reruns it.
- **The plan works until every row passes.** After two rounds on the same row, the coordinator brings the owner the
  measured cause and the next option from sections 3.2 to 3.5 (question 9). A release with a stated deficit is not an
  option.

### 3.5 Raising face coverage on judged video frames

Coverage at 40 px is 0.763; judged-face detection recall is 0.85 with every resize filter [E Video perf]. Every option
below is measured **against the RV6 truth** (purity, coverage, tracks per appearance; paired bootstrap over the 91
clips, both readings) and by its cost: SCRFD passes and GPU ms per detector frame. None is measured against
DeepStream's output. A run of the 91 clips takes about 10 minutes now (564 s), so each arm is one untimed wave slot on
GPU 2, run by the coordinator (not a lane device run). Staging follows RV6: no full factorial. FR0 first, then the two
most promising single options, then their best combination.

| # | Option | Why it may help | Cost | Where |
|---|---|---|---|---|
| FR0 | **Attribute the misses first** (no GPU) | For every judged face of at least 40 px that coverage misses, read the native RV6 dump and the truth (`trackers_eval.py`) and classify the miss: (i) no detection on the judged frame or the nearest detector frame (a detector miss); (ii) a detection, but no reported box on the judged frame (tracker lifecycle: probation, early termination, shadow targets not reported); (iii) a box at IoU under 0.5 (localization); (iv) a clock offset: the judged time falls on another native frame (e2e 1; per clip, the native first-frame time against the other arm's, privately, and the `missing` judged frames per arm). Split by face size in the frame **and in the SCRFD input**, orientation and resolution. | none | `scripts/research/video/face_misses.py`, lane v8-face-recall (running; it measures (iv) now) |
| FR1 | **Detector input scale** | A 40 px face in a 1920-wide frame is about 13 px in the 640 input, below SCRFD's smallest anchors at stride 8 (16 px). Input sides of 960 and 1280 give 20 and 27 px. The 4K slice is also run antialiased against bilinear (e2e 11). | pixels: 2.25x and 4x SCRFD time | a scratch repository entry with larger dims (if `faces_rs` plans the shape from the config, which the lane checks, this needs no code) |
| FR2 | **Tiles for small faces** (SAHI pattern) | **The photo path already tiles:** `FaceSpec.coarse`, `tile_side` and `overlap` drive `branches/faces/passes.rs` `plan_passes`; the photo plan cases use coarse 256, tile_side 1920, overlap 160. The video sets all three to 0 (`video/wiring.rs`). Arms: tile_side 1280 and 1920, overlap 64 and 160, plus the whole pass; the existing settle and NMS merge the passes. | 5 to 7 passes per detector frame, batched | settings (v8-face-recall) |
| FR3 | **Face threshold** | The video uses the photo threshold (`FACE_THRESHOLD`, 0.5). A face scored 0.4 is dropped before the tracker, whose own `tentativeDetectorConfidence` and probation exist for low-score boxes. Arms: 0.4 and 0.3. | none | setting (v8-face-recall) |
| FR4 | **Faces every frame** (objects stay at interval 1) | Probation (`probationAge` 2) is reached sooner, and a judged frame is more often a detector frame | 2x SCRFD calls | a face interval (v8-face-recall) |
| FR5 | **Tracker lifecycle for faces**, only if FR0 finds (ii) | Probation, early termination and the reporting of shadow targets, through the documented tracker keys only | none | the tracker config; card after FR0 |
| FR6 | **A larger SCRFD** (34G against 10G), only if FR1 to FR3 fall short | The SCRFD paper and the insightface model zoo report higher WIDER-hard AP for the larger models | about 3.4x FLOPs; converter and wave rows | `faces_rs` converter path; the insightface model-zoo terms for pretrained weights are quoted in 02_sources §H before the arm runs |
| FR7 | **Unbias the truth**, if FR0 finds many real faces that match no truth box | The truth's face boxes all came from one detector run, DV14c's SCRFD proposals at score 0.5 ([video_trackers.md](../../research/video_trackers.md), Data). A face that detector missed is not in the truth at all, so "recall" partly measures agreement with that run. Add the native (and FR2-tiled) proposals at the judged frames as new crops, judge them by the same two-judge and adjudicator protocol (round 3, added crops only, registered before scoring), and score both arms on the original and on the extended truth. | judge time, no GPU | question 11 |

**Adoption.** The cheapest set of options that meets or exceeds DeepStream's arm (G-track, G-detect) on all three of:

- coverage;
- purity;
- tracks per appearance.

Then cost decides, measured in GPU ms per detector frame in the next timed hold, against the face budget of 3.2. An
option that raises coverage but lowers purity is not adopted (RV6 ranks purity first).

## 4. Detectors across YOLO families

### 4.1 Today

- **Families.** `yolors` serves YOLO26 and YOLO11, all five tasks. Lane v8-yolo-legacy is adding YOLOv8, which uses
  the DFL head and C2f like YOLO11, and YOLOv5 (an anchor head with objectness, or `yolov5u`).
- **On the GPU already:** the decode and NMS (K9, K10); the FP16 tensor-core convolutions (`convmma`); captured
  graphs for each size; an FP32 rerun of a batch whose FP16 pass overflows.
- **Precision.** FP32 is the default for YOLO and FP16 is opt-in: a bool (`yolo_fp16`) read from `fp32` or `fp16`.
  Faces already use `auto` (the `FacesPrecision` enum in `models/config.rs`).

### 4.2 Ordered steps

Adoption: at least +3 % plan-F photos/s, or at least -5 % GPU ms per batch at the preferred size, in both cases more
than twice the larger same-arm spread of an ABAB with at least three pairs (as 3.2b). In both cases rung 2, BI-1 and
the family's rows must be unchanged. A change that alters outputs is judged by D1's accuracy bars.

| # | Step | What and how | Measurement |
|---|---|---|---|
| D0 | **Measure** (window DW1, GPU 0, about 4 holds; after v8-yolo-legacy, L-f and L-b merge and the coordinator has converted the models) | **Models**, converted and pinned by sha256 by the coordinator before DW1 with `export/weights/yolo.py` from the public Ultralytics weights (licence AGPL-3.0, recorded in 02_sources §H): YOLO26 n, s and m, YOLO11 s, YOLOv8 s, YOLOv5 s and su. **Native arm:** `yolors bench` (lane L-f) times graph replays with the input already on the device, CUDA events around the replay only, the median of 50 after a warm-up, at batch 1, 8, 16, 32 and 64, each model in FP32 and FP16; reported as ms per batch and ms per image. The full `run` (upload, replay, overflow flag, read back) is reported beside it. **TensorRT arm:** the same ONNX built FP16 by the `openprocessor-export:0.7.0` TensorRT and by stack A's version, timed the same way through the TensorRT Python API: a CUDA graph and a device input (00_plan's M3 method; `scripts/research/detector_speed/trt_arm.py`, lane L-b). **Per-kernel table:** `nsys --cuda-graph-trace=node` for YOLO26 s and YOLOv8 s at batch 32. **Engine level:** plan F photos/s, stack B against C (section 5). | 02_sources §E, a "Detector speed" table |
| D1 | **FP16 wherever it holds parity**; `OP_FRAME_ENGINE_YOLO_PRECISION=auto` (FP16 on compute capability 8.0 and newer, as for faces), which lane L-p adds | **Kernel legs:** lane v8-fp16-tol has merged; every FP16 kernel leg uses its derived bound (04_kernel_lessons "FP16 limits", `gpu_nn/tests/common/fp16_bound.rs`). D1 defines no kernel tolerance of its own. **Model level**, on COCO val2017 (5,000 photos), both bars per family: (a) 00_plan §9.3: mAP50-95 at most 0.3 point below the reference, and photos agreeing at IoU 0.9 at least 0.98, against our FP32 outputs and against v0.7.0's TensorRT outputs (stack B), both reported; (b) the MLPerf rule: the FP16 run's mAP50-95 at least 99 % of our own FP32 run on the same photos. Tool: L-b's `accuracy_equal.py` (COCO AP with `ap_small` through `scripts/curation/bakeoff/metrics.py`; agreement at IoU 0.9). mAP_small is reported (small boxes are where FP16 faces lost IoU). No overflow reruns on the sets: the delta of `op_frame_engine_model_fp16_fallbacks_total` over the run is 0, a count, never restated as a rate. Turing (sm_75) stays FP32 (question 8). | rung 4 and D0 |
| D2 | **Batch sizes and graphs** | Preferred sizes from D0's curve: the smallest size within 5 % of the best ms per image, then its doubles up to the cap. Graph capture time and graph memory measured per preloaded model. Switch to bucketed sizes with padding (vLLM pattern) only if B5 (a warm start of at most 10 s) or VRAM fails. | load timings, ledger |
| D3 | **Batches actually formed in ingest** | Plan F at 8, 32, 64 and 128 photos in flight: mean rows per batch and photos/s. The ingest concurrency and each detector's queue delay are set from that curve (the smallest delay whose mean batch reaches D2's knee). | engine metrics, the rows histogram (L-a) |
| D4 | **Kernels and fusion, only where D0's table points** | (1) FP16 residual stream between blocks (speakrs: 8 to 10 %). (2) Coalesced FP16 epilogue stores (owed by P2.3; 5.3 %). (3) A tile table measured on each card, persisted and keyed by layer shape, never by batch. (4) SPPF's three pools fused, and upsample plus concat written as views. (5) The fused C2PSA attention wherever its shapes allow. (6) A per-layer cuDNN arm only for a layer still more than 1.5x behind TensorRT (00_plan §5.3). | rung 2 row per kernel (the FP16 bound for FP16 kernels); D0 rerun |
| D5 | **Outputs** | Verify with nsys that only `[B,300,6]` crosses PCIe, once per batch, into pinned staging (owed by P2.4) | one nsys run |
| D6 | **Prep overlapping inference** | Event hand-off exists (P2.4b). nsys must show the next batch's prep overlapping the current graph. Time the device copy into the session input (1.2 MB per 640x640 uint8 image). Zero-copy input slots only if they pass the adoption rule above. | nsys |
| D7 | **Sessions per card** | `instance_group.count` is 2 for yolo26 and yolo11 today. Measure 1, 2 and 3 at 64 in flight, for photos/s and VRAM, and keep the fewest within the noise. | D0 hold |
| D8 | **Several models resident** (pre-labelling with custom models) | VRAM rows per family: FP16 weights, the FP32 rerun copy, the arena at max batch, and the graphs, for v5 s, v8 s, 11 s and 26 s (also m). Preload all four within the ledger. Load the FP32 copy on first overflow only if the rows show it matters (large models). Cap the max batch per model to the family budget. | ledger, NVML per process |
| D9 | **Several GPUs** (measure first, in BW) | One engine process per card. Model calls already spread over the serving profile's servers by least outstanding requests (`src/clients/model_router.py`, built in `src/app/lifespan.py`), but photo ingest's frame calls go to one address (`OP_FRAME_ENGINE_URL`, `src/config/frame_engine.py`). Measure plan F on GPU 0 alone, then with a second engine on GPU 2 fed by a second API process. If the photo path must use both cards from one API, lane L-i adds several frame-engine addresses. GPU 1 belongs to the peer project and is used only for a fit check, with its owner's all-clear. | photos/s, 1 card against 2 |

### 4.3 Detector bars

| Bar | Value |
|---|---|
| Accuracy (D1) | as above, both bars; a family that fails either stays FP32 |
| Engine throughput (B6) | plan F photos/s not below stack B by more than the TensorRT-against-TensorRT spread (B against B); the goal is faster, and the gain is recorded |
| Model level | GPU ms per image at the preferred size, native against TensorRT, reported per family; above 1.5x sends the family to D4 |
| VRAM (B4) | YOLO26 s weights plus arena at batch 32 at most 400 MiB; an m model at most 800 MiB [P] |
| Start (B5) | a warm start of the preload set, all graphs included, in at most 10 s |
| Host CPU (B7) | per photo, not above stack B |
| Multi-GPU | 2 cards at least 1.8x one card on plan F [P] (v0.6.0's data-parallel PE reached 1.91x, [PERFORMANCE.md](../../PERFORMANCE.md)) |

## 5. The three-stack benchmark (owner, 9 Dec)

### 5.1 The stacks

| | A: Python + Triton | B: published v0.7.0 | C: v0.8 full Rust |
|---|---|---|---|
| Source | tag `baseline-python-before-rust` (`e5f88dc58`) | tag `v0.7.0`, images `davidamacey/openprocessor-*:0.7.0` | `int/v080` at the measured commit (later the v0.8.0 tag) |
| Photo path | the Python frame engine (`python -m frame_engine`), then Triton | the Rust frame engine, then Triton | the engine in process |
| Models | TensorRT plans built by A's own export image | TensorRT 11.5 plans built by `openprocessor-export:0.7.0` | verified safetensors; FP16 where gated |
| Video | none (no video analysis service at that tag) | DeepStream video engine, a local build from the tag (`docker/video-engine/`) | the engine's video service |
| Store | OpenSearch and PostgreSQL | PostgreSQL | PostgreSQL |

### 5.2 Bringing them up side by side

- **Worktrees.** One per stack, detached at its tag or commit: `.claude/worktrees/bench-a`, `bench-b`, `bench-c`.
  Each is removed after the window.
- **Driver scripts** run with the main checkout's `.venv`. The stacks run in containers.
- **Images**, local-only tags only (never `:latest`, never pushed; the watchtower hazard):
  - A: built from `bench-a` with its own `docker-compose.dev.yml`, tagged `opbench-a/<service>:baseline`.
  - B: the published 0.7.0 images pulled by digest and retagged `opbench-b/<service>:0.7.0`; the video engine built
    from the tag as `opbench-b/video-engine:0.7.0` (DeepStream licence: local only).
  - C: built from `bench-c` as `opbench-c/<service>:<sha>`.
- **Compose.** Project names `opbench-a`, `opbench-b` and `opbench-c`, never the default. Each worktree has its own
  `.env`, with ports offset per stack and `OP_BIND_ADDRESS=127.0.0.1`.
- **Secrets.** B and C point `OP_SECRETS_DIR` at a throwaway folder under their worktree's `.claude/tmp/`. A's compose
  has no `OP_SECRETS_DIR`, so its throwaway secrets go in the worktree's ignored `secrets/`. The main checkout's
  secrets are never used.
- **Card.** Every timed row runs on GPU 0 (A6000, sm_86, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `TRITON_GPU_ID` and
  `FRAME_ENGINE_GPU_ID` set to 0).
  - All three stacks stay up together. Each loads only the models of the plan under test: Triton's explicit model
    control for A and B, `OP_FRAME_ENGINE_PRELOAD` for C.
  - A check row compares C alone with C co-resident. If the difference exceeds the noise floor, the stacks run one at
    a time, and container starts happen only inside the window, with the peers' all-clear.
- **Same weights.**
  - Each model has one upstream source, pinned by sha256.
  - A and B build their TensorRT plans from the same published v0.7.0 ONNX assets
    (`scripts/release/publish_onnx_assets.py`). Plan hashes and TensorRT versions are recorded; the version
    difference is part of the stack difference.
  - C converts from the same upstream sources (`export/weights/*.py`; `model.json` records the source sha256).
- **Same inputs**, mounted read-only from `artifacts_local/datasets/` at the same path in every stack, each list with
  its sha256 file:
  - photos: COCO val2017, the 2,000-photo pin and the full 5,000 for mAP; `commons_hires_500`; the public part of
    `op-bench-v1`;
  - videos: the 12 capture clips and the 91 RV6 clips of `video_set_v`, plus its 4K, AV1 and 60 fps slice.
  - Set P and the NAS photos appear only in private rows.

### 5.3 Levels

| Level | What | Client | Stacks |
|---|---|---|---|
| L1 engine | photo bytes in, model outputs out; plans F, C and full, plus detector-only; 1, 8, 32 and 64 in flight | `op-fe-loadgen` (protocol version 1; one binary, built from C) | A, B, C |
| L2 product | photo in to stored and findable: images/s and the time until a search returns the item | each stack's own ingest route and its own tag's `scripts/bench/suite_ingest.py` | A, B, C |
| L3 model | GPU ms per batch at 1, 8, 32 and 64 per family | `yolors bench` and the family benches against `trt_arm.py` | A's and B's TensorRT against C |
| L4 video | video hours per wall hour, VRAM per slot, truth rows | one `op.video_engine.v1` client (the unchanged proto) | B (DeepStream), C |

**Compatibility check first.** Run the loadgen on 20 photos against each stack. The protocol grew additively after the
baseline, so a field a stack refuses is dropped from the bed's plan file. A stack is never changed.

### 5.4 Protocol

1. **Booking.** The window is booked with the peer sessions by relay (OpenTranscribe needs a 5-minute notice).
   Exclusive holds of at most 10 minutes go through the main checkout's
   `artifacts_local/speed_1113/tools/oplock.sh exclusive <max-wait-seconds> <command...>` (exit 75 when the lock was
   not obtained in time). An exclusive hold is never shared, so two lanes or windows never time in one hold.
2. **Host load.** The 1-minute load average is recorded at the start and end of every row. A row above 8 is void and
   rerun.
3. **Clocks.** `nvidia-smi -q -d CLOCK,PERFORMANCE` runs before and after each row; an active power or thermal throttle
   reason voids the row. Clocks are recorded, not locked (TensorRT's docs make no definite recommendation; locking
   needs sudo, question 7).
4. **Order and warm-up.** The order inside a hold is A B C C B A, run twice, so each stack has four passes and a
   linear drift cancels. Each stack gets 30 s of warm-up, excluded, before its first pass. A pass is one fixed list,
   the 2,000-photo pin for L1.
5. **Noise floor.** The noise floor is the same-stack spread over its four passes. A difference counts only beyond
   twice the larger spread of the two stacks; a spread above 10 % voids the row.
6. **Accuracy first.** Before any speed is compared, run the 2,000-photo pin through every stack:
   - pairwise, at least 98 % of photos match (class, IoU 0.9);
   - each stack's COCO mAP within 0.3 of the others;
   - embeddings: minimum cosine 0.999 between B and C (the TensorRT-against-TensorRT floor reported beside it).
   - A stack that fails is reported as "not equal work". Its speed is never compared as equal.
7. **Evidence per row** (00_plan §10): the set and its sha256 list, hardware, driver, CUDA, image digests, commits,
   weight and plan hashes, the PTX manifest, the exact command, load, and clocks.
   - Raw rows go to the main checkout's `artifacts_local/native_runtime/bench3/<date>/` (the driver's `--out`; its
     default is resolved from `git rev-parse --git-common-dir`, so a run from a worktree writes there too).
   - Publishable summaries go to 02_sources §E and, at the release, `docs/PERFORMANCE.md`.
   - DeepStream rows stay in the private folder.
8. **Holds needed:** L1 and L3 about 8, L4 about 4, L2 about 4. That is two windows.

### 5.5 What each row proves

| Row | Shows |
|---|---|
| A against C | what the whole rewrite gained: Python and Triton against Rust in process |
| B against C | what removing Triton and TensorRT gained, with the same Rust decode and prep |
| A against B | what the Rust frame engine alone gained (already partly in plan 17 N0) |
| C alone, by family and level | the paper's native tables |

### 5.6 Licences: what may be published

| Comparison | Terms (checked 9 Dec 2026) | Publishable |
|---|---|---|
| C alone | our code (AGPL); the CUDA Toolkit EULA v13.5 has no benchmarking clause | yes |
| A or B (photo path, L1 to L3) against C | Triton is BSD-3. NVIDIA's "Deep Learning Containers: Benchmarking" notice (v. 12 Nov 2024) says no permission is needed to disclose "benchmarking, regression or performance data" for `nvcr.io/nvidia/tritonserver:*` and `nvcr.io/nvidia/tensorrt:*`. The TensorRT SDK licence (main agreement v. 24 May 2021, TensorRT supplement v. 25 Feb 2021) has no benchmarking clause; its §2.5 forbids subjecting the SDK to an open-source licence. | yes, **after step BL-1** |
| B video (DeepStream) against C (L4, G-track, G-detect, G-speed, G-vram) | DeepStream SDK EULA §3.I: "You are not permitted to disclose the results of any benchmarking or other competitive analysis relating to the SDK without the prior written permission from NVIDIA". §2.5 forbids use that would subject it to an open-source licence. The container licence 4.b forbids reverse engineering, and 4.g restricts benchmarking (as RV6 read it). | **private**; publish only with NVIDIA's written permission (question 5) |
| nsys profiles | the Nsight Systems licence restricts only comparisons with non-NVIDIA platforms | yes |

**BL-1, licence record before any stack-B figure is published** (coordinator, Haiku). Read the licence files bundled
in the exact images used and quote them in a new 02_sources §H row, with the version and date of each:

- the TensorRT licence (the SLA page and the image's bundled copy);
- the NGC Deep Learning Container licence;
- the Triton `LICENSE`;
- the CUDA EULA;
- DeepStream's `LicenseAgreement.pdf` and `LicenseAgreementContainer.pdf` from the pinned image.

Record that B's Triton image is `nvcr.io/nvidia/tritonserver` plus our model repository.

The tracked figures computed from DeepStream's output (the `nvinfer` F1 rows, the resize table's comparison column,
the gate's comparative verdicts and the DeepStream engine's VRAM and RAM figures) moved to the private file on 9 Dec
(lane v8-plan05-fix); the removed text is kept there with its source line. BL-1 searches the tracked tree again for
the private file's figures before anything is published.

The owner approves before anything is published. The DeepStream video engine image is never distributed (EULA §2.5
against our AGPL images); it already is local only.

**Asking NVIDIA (option).** The owner may ask NVIDIA for written permission to publish the DeepStream comparison. The
coordinator drafts the request in `.claude/work/` with the method, the rows and the wording, and the owner sends it.
Recommended timing: after the video gate passes, so the request carries final figures. Until then the paper publishes
native video figures alone, plus the A, B and C photo comparisons.

## 6. Lanes

Every lane follows the rules of [01_lane_cards.md](01_lane_cards.md): docs first, red first, light checks only, its
own worktree and `CARGO_TARGET_DIR`, the shared `.venv`, one commit per concern, hooks on. Rust tests run as
`scripts/dev/native_cargo.sh cargo test -p <crate> --locked`, Python as `.venv/bin/python -m pytest <files> -v`
(the main checkout's `.venv`). **No lane runs the GPU**: device legs are listed as "pending wave run". The one
exception is 00_plan question 7: the kernel lanes L-d and L-g may run short kernel and model tiers (at most 10
minutes, through `oplock.sh exclusive`, after the coordinator's cubin build). **Kernel builds are the coordinator's**
(L-d, L-g, L-e3): a lane commits kernel source, host references and tests; the coordinator builds in the pinned image
(`docker/kernel-builder/run.sh build <area>` or `frame-cubins`, then `check --rebuild`) and commits the generated set
on the lane branch in one commit. A tolerance row is added, never loosened. Timing happens only in the coordinator's
windows.

### 6.1 Running lanes (do not touch their files until they merge)

v8-track-speed merged at `a0f513a948`, so `gpu_track` is free; v8-fp16-tol has merged, so `engine/kernels/tolerances.toml`
and the `gpu_nn` FP16 tests are free. v8-video-perf merged at `9edc9bdad5`.

| Lane | Owns |
|---|---|
| v8-gate2 | `frame_engine/src/models/wired.rs`, `frame_engine/tests/video_rig/mod.rs`, `frame_engine/Cargo.toml`, `gpu_runtime/src/registry.rs`, `gpu_runtime/tests/registry.rs`, `docker/frame-engine/*`, `.github/workflows/ci.yml`, `.pre-commit-config.yaml`, `tests/test_native_workspace.py` |
| v8-yolo-legacy | `yolors/**` (sources, templates, tests, fixtures); the anchor decode (`gpu_nn/src/kernels/yolo/anchor.rs`, `gpu_nn/src/net/{anchor.rs,cuda/anchor.rs,host/anchor.rs}`, `gpu_nn/src/reference/anchor.rs`, `engine/kernels/op-nn-kernels/src/yolo/anchor.rs`); `export/weights/{yolo,yolo_numpy,yolo_onnx,yolo_spec,yolov5_pt}.py`; `tests/export/{test_yolo_converter,test_yolov5_converter,yolov5_tiny}.py` |
| v8-face-recall (the face-recall card below) | `scripts/research/video/{face_misses,face_sheets}.py`, `tests/research_scripts/test_face_misses.py`, `frame_engine/src/video/{settings,wiring,analyser}.rs` and their `tests.rs`, the `OP_VIDEO_*` lines of `env.template` |

### 6.2 New lanes

Paths are under `engine/crates/` unless they start at the repository root. "Video tree" is
`frame_engine/src/video/**` with its tests.

| Lane | Starts after | Files | Model, effort |
|---|---|---|---|
| **L-a** v8-sched-rows | now | `gpu_sched/src/{lib,batcher,queue}.rs`, `gpu_sched/tests/{batcher,queue}.rs`, new `gpu_sched/tests/rows.rs`; `gpu_runtime/src/{runner,unit}.rs`, `gpu_runtime/tests/{common/mod.rs,runner.rs}`; `gpu_frame/src/model_calls.rs`; `frame_engine/src/models/{in_process,job,metrics,tests}.rs`; `monitoring/README.md`, `docs-site/docs/operations/monitoring.mdx` | Sonnet high |
| **L-b** v8-bench3 | now | `docker/bench/three_stacks/**`, `scripts/research/bench3/**`, `scripts/research/detector_speed/trt_arm.py`, `tests/research_scripts/test_bench3_*.py`, `tests/research_scripts/test_trt_arm.py` | Sonnet medium; Opus review of the protocol before merge |
| **L-v** v8-video-robust | now (after this plan merges) | `gpu_video/src/{demux,matroska,fragments,annexb,session,ffi,error}.rs` and their test modules, `gpu_video/tests/{demux,matroska,fragments,set_v_demux,nvdec_device}.rs` and `gpu_video/tests/fixtures/**`; `frame_engine/src/video/service.rs`, `frame_engine/src/video/service/tests.rs`; new `scripts/research/video/clock_parity.py` and `tests/research_scripts/test_clock_parity.py` | Sonnet high |
| **L-m** v8-video-probe | v8-face-recall and v8-gate2 merged | `frame_engine/src/video/{analyser,card}.rs` and `video/analyser/tests.rs`, `video/card/tests.rs`; `frame_engine/Cargo.toml` (feature `nvtx`); `frame_engine/tests/{video_rig/mod.rs,video_gate_device.rs,video_convert_device.rs}`; new `scripts/research/video/video_prep_coco.py` and `tests/research_scripts/test_video_prep_coco.py`; a `--crate-externals` row in `scripts/codegen/check_layering.py` only if a new external is needed | Sonnet high |
| **L-s** v8-video-interval | v8-face-recall and L-v merged | `frame_engine/src/video/{settings,wiring,sampling}.rs` and `video/settings/tests.rs`, `video/sampling/tests.rs`; `gpu_track/src/{lifecycle,sort}.rs`, `gpu_track/tests/{lifecycle,sort,replay}.rs`; the `OP_VIDEO_*` lines of `env.template` | Sonnet high |
| **L-e1** v8-video-pipeline | L-a, L-m, L-s, L-v merged; VW1 done; the design note `05a_video_pipeline_design.md` reviewed | the video tree; `gpu_video/src/{session,ffi}.rs`, `gpu_video/tests/nvdec_device.rs`; `frame_engine/tests/video_analyse_device.rs` | Sonnet high; Opus review before merge |
| **L-c** v8-track-phases (only if VS1 shows the tracker over budget) | VW1 done, L-s merged | `gpu_track/src/{sort,visual}.rs`, `gpu_track/src/dcf/{backend,cpu,mod}.rs`, `gpu_track/tests/{replay,visual_seam,dcf,sort}.rs`, new `gpu_track/tests/batched.rs` | Sonnet high |
| **L-d** v8-dcf-batch (only with L-c) | L-c merged; merges after L-e1 | `gpu_track/src/dcf/device.rs`, `gpu_track/tests/device.rs`; `engine/kernels/op-nn-kernels/src/track/**`; `gpu_nn/src/{kernels,reference}/track.rs`; `gpu_nn/tests/{numerics_track.rs,kernel_abi.rs,gpu/main.rs,gpu/track.rs,gpu/track_fft.rs,gpu/track_speed.rs}`; the `track` rows of `engine/kernels/tolerances.toml`. Generated by the coordinator: `engine/kernels/manifests/track.manifest`, `engine/kernels/manifest.toml`, `gpu_kernels_ptx_sm{75,80,120}/ptx/track.*` and the embeds | Sonnet high; Opus after two failures |
| **L-e2** v8-video-batch (only on VS2a's evidence) | L-e1 and v8-gate2 merged; the design note covers it | the video tree; `gpu_runtime/src/registry.rs`, `gpu_runtime/tests/registry.rs`; `frame_engine/src/repository/{config,native}.rs`, `repository/{config_tests,tests}.rs`; `frame_engine/src/models/families.rs` | Sonnet high; Opus review before merge |
| **L-e3** v8-video-nv12 (scope; carded after VS10) | L-e2 merged or not built, L-d merged or not built | the video tree; `frame_engine/kernels/video.cu`; `gpu_frame/src/nvjpeg.rs` and `gpu_frame/src/nvjpeg/**`; `gpu_track/src/{config.rs,dcf/params.rs}` if VS5 needs a scale. Generated by the coordinator: `engine/kernels/frame_cubins.toml`, `frame_engine_cubins/**` | Sonnet high |
| **L-f** v8-yolo-bench | v8-yolo-legacy merged | `yolors/src/bin/yolors.rs`, `yolors/src/exec/**`, `gpu_nn/src/net/cuda/graph.rs` and `graph/**`, new `yolors/tests/bench_cli.rs` | Sonnet medium |
| **L-p** v8-yolo-auto | D1 passed, and no open lane holds `video/wiring.rs` or `frame_engine/src/settings.rs` (the coordinator places it between L-e1's merge and L-e2's brief, or after the video lanes) | `frame_engine/src/models/config.rs`, `frame_engine/src/engine/gpu_native.rs`, `frame_engine/src/video/wiring.rs` (the one call site), `frame_engine/src/settings.rs` (its precision refusal test), `frame_engine/tests/golden/settings_cases.json` and its generator, `env.template`, `docs-site/docs/getting-started/model-export.mdx`, `export/README.md` | Sonnet medium |
| **L-g** v8-yolo-speed (scope; carded after DW1) | DW1 done; v8-yolo-legacy and L-f merged; L-d merged or not built (shared test and tolerance files) | `engine/kernels/op-nn-kernels/src/convmma/**`, `gpu_nn/src/net/cuda/{lower16,run16}.rs`, `gpu_nn/src/net/tune.rs`, `yolors/src/plan/**`, `gpu_nn/tests/{numerics_convmma.rs,gpu/convmma.rs,kernel_abi.rs,gpu/main.rs}`, rows of `engine/kernels/tolerances.toml`; generated set by the coordinator | Sonnet high |
| **L-h** v8-residency (scope; carded after DW1 and VS11) | DW1 and VW1 done; L-a, v8-gate2, L-p merged; L-e2 merged or not built | `gpu_runtime/src/{governor.rs,governor/**,registry.rs,weights.rs,weights/**}`, `frame_engine/src/models/{families,device}.rs`, `frame_engine/src/settings.rs` and `tests/golden/settings_cases.json`, `models/*/config.pbtxt`, `gpu_nn/src/net/cuda/dual.rs`, `yolors/src/exec/**`, `faces_rs/src/exec/**`, the docs-site model pages | Sonnet medium |
| **L-i** v8-multigpu (scope; only if D9 shows the need) | BW's D9 row | `src/config/frame_engine.py`, `src/clients/frame_engine.py`, `src/clients/model_router.py`, `src/app/lifespan.py`, their tests under `tests/` | Sonnet medium |

**Order without cycles.** L-a, L-b and L-v start now; L-m and L-s after the running video lanes; VW1 after L-a and
L-m; L-e1 after VW1 and the design note; L-c, L-d and L-e2 only on VW1's evidence and after L-e1 (L-d merges after
it); L-e3 last on the video tree. The detector chain is v8-yolo-legacy, then L-f with L-b, then DW1, then L-p, L-g and
L-h. No lane writes code a later lane rewrites: the design note fixes L-e1's seams for L-e2 before L-e1 starts, and
VS2a's result is known before either is briefed.

### 6.3 Cards

Each card names its change, red-first tests, command, "done when" and fallback. Every Rust card's command is the
wrapper with `-p` of each crate it touches, plus `cargo fmt`, clippy `-D warnings` and `cargo doc` through the hooks.

- **Face recall (v8-face-recall, running)** (section 3.5).
  - *Change:* FR0's attribution script, including the clock-offset class (iv). Then video settings for the existing
    `FaceSpec` fields and a face interval. Proposed names, unless the lane has already chosen others with the
    coordinator: `OP_VIDEO_FACE_INTERVAL` (frames skipped between face runs, 0 to 4, default 1),
    `OP_VIDEO_FACE_THRESHOLD` (0.05 to 0.95, default 0.5), `OP_VIDEO_FACE_TILE_SIDE` (0 or 640 to 3840, default 0),
    `OP_VIDEO_FACE_TILE_OVERLAP` (0 to half the tile side, default 0), `OP_VIDEO_FACE_COARSE` (0 or 128 to 640,
    default 0). Out-of-range values are refused at start, as every `OP_VIDEO_*` setting is. Each is documented in
    `env.template`. Defaults stay as today until the wave's RV6 arms decide.
  - *Tests, red first:* the attribution on a tiny synthetic dump and truth file the lane builds (the real dump lives
    only in the main checkout's `artifacts_local/`); settings parsing and refusal; the analyser calls the planned
    passes on the stub `Pixels`; faces every frame with objects at interval 1.
  - *Done when:* the tests pass; the wave's FR arms are listed as pending.
  - *Owed to the wave:* FR0 on the real dump, then the RV6 arms in section 3.5's order (coordinator, GPU 2).
- **L-a, rows-aware batching and the caller's queueing.**
  - *Change:* a submission carries its rows (reuse `models/job.rs` `rows()`); a batch's rows never exceed
    `max_batch`. A job whose rows reach a preferred size dispatches at once (Triton counts the batch dimension). A job
    with more rows than `max_batch` is refused at submit with a typed error. `BatchItem`/`Batch` carry the rows, so
    the metrics count rows, not `batch.items.len()`. Add the histogram `op_frame_engine_model_batch_rows`, the
    analogue of Triton's `batch_stats`. Through the `ModelCalls` seam (`gpu_frame/src/model_calls.rs`), a caller
    passes its own queueing (class and fairness key) and an input hand-off (`infer_after`); a provided default keeps
    every other implementation unchanged. `gpu_runtime/src/registry.rs` passes `Submission` through unchanged and is
    not edited (v8-gate2's).
  - *Tests, red first:* `gpu_sched/tests/rows.rs` (rows bound, immediate dispatch at a preferred size, refusal, FIFO
    within a key); the existing batcher, runner and models tests updated for the new field; the series in
    `models/metrics.rs`; a call through the seam with its own fairness key and hand-off.
  - *Command:* the wrapper with `-p gpu_sched -p gpu_runtime -p gpu_frame -p frame_engine`.
  - *Done when:* the tests pass and the histogram is exported with rows as the observed value.
  - *Fallback:* none needed; a smaller change is not useful.
  - *Docs:* Triton batcher and statistics extension; prometheus-client histogram.
- **L-b, the three-stack bed.**
  - *Change:* compose overlays (project name, ports, GPU pin, local tags, model subset), plus an `up.sh` that refuses
    the default project name. `run_hold.py`: the A B C C B A order run twice, the load and clock checks, the voiding
    rules, the evidence rows, and `--out` (default resolved from `git rev-parse --git-common-dir` to the main
    checkout's `artifacts_local/native_runtime/bench3/<date>/`). `accuracy_equal.py`: section 5.4 step 6 (98 % match
    at IoU 0.9; COCO mAP within 0.3, `ap_small` reported, through `scripts/curation/bakeoff/metrics.py`; cosine
    0.999), also D1's tool with D1's two bars. `report.py` splits publishable from private output by row kind; no
    DeepStream figure ever goes to a tracked path. `trt_arm.py`: a TensorRT plan timed through the Python API with a
    CUDA graph and a device input, run inside the export images.
  - *Reuse:* the deleted N0 bed, read with `git show d11634b101^:docker/frame-engine/compose.n0.yml` and
    `scripts/bench/frame_engine_bed.sh` (the lock, load gate and device guard).
  - *Tests, red first:* the voiding rules, the order, the spread rule, the output directory and the publishable split
    on fixture rows; D1's two bars on fixture APs; `trt_arm.py`'s argument and row schema with the TensorRT import
    stubbed. shellcheck on scripts.
  - *Command:* `.venv/bin/python -m pytest tests/research_scripts/test_bench3_*.py tests/research_scripts/test_trt_arm.py -v`.
  - *Done when:* the tests pass and `up.sh` refuses the default project; the bring-up itself is the window's.
- **L-v, video demux and decode robustness** (e2e 1, 3, 6, 7, 8, 9, 13, 20, 25, 26).
  - *Change:* (1) the presentation start as v0.7.0's clock takes it: per track the first presentation time after the
    edit list (an empty edit adds its dwell; with no edit list, the earliest `dts + ctts`, not `min(ctts)`), then the
    minimum over the video and audio tracks; for Matroska, the minimum block time over tracks in the first cluster.
    (7) The `stsz` sample count is checked against `MAX_SAMPLES` before any vector is built. (8) A failed picture
    (`cuvidGetDecodeStatus`) is counted into `decode_errors` and decoding goes on; a truncated last sample ends the
    stream with one counted error; only a stream with no decodable frame is refused. (9) An interlaced sequence
    (`progressive_sequence` 0) decodes with adaptive deinterlacing. (6) The decoder key includes the surface count,
    or the decoder is reconfigured (NVDEC guide §4.7). (3) A panic in a decoder callback is caught and stored as a sink
    fault; the parser's failure is a bitstream refusal only when a callback or the decode status reported one;
    `run_video` runs under `catch_unwind` and ends with `INTERNAL`, never a silent end of stream. (13) Matroska
    header stripping is applied; every other content encoding is refused by name. (20) A Matroska seek takes the key
    frame from the Cues, with the linear scan only for a file without Cues.
  - *Tests, red first:* `gpu_video/tests/demux.rs`: a no-edit-list IPBB fixture where `min(ctts)` differs from the
    earliest presentation time, an empty-edit fixture, audio starting before video, an `stsz` with a huge count;
    `gpu_video/tests/matroska.rs`: header stripping, a Cues seek; `service/tests.rs`: a panicking analyser gives
    `INTERNAL`, a failed picture is counted and the video goes on (the test that codifies today's refusal changes);
    `nvdec_device.rs` (device, pending wave run): strictly increasing pts and frame count equal to sample count after
    `flush` on B-pyramid H.264, HEVC with B frames and a VFR clip; a mid-stream sequence change; a tiny interlaced
    H.264 fixture (made with ffmpeg `-flags +ildct+ilme`, committed). `clock_parity.py` compares the native start with
    `ffprobe -show_entries format=start_time` on a clip list (the coordinator runs it on the 91 RV6 clips).
  - *Command:* the wrapper with `-p gpu_video -p frame_engine`;
    `.venv/bin/python -m pytest tests/research_scripts/test_clock_parity.py -v`.
  - *Done when:* the host tests pass; the device legs and the clock parity on RV6 are listed for the wave.
  - *Fallback:* none for 1, 3, 7 and 8 (correctness); 9 and 13 may refuse by name instead if the documented path fails.
- **L-m, the video probe** (e2e 27).
  - *Change:* NVTX ranges behind a `frame_engine` feature `nvtx` (off by default) through cudarc's `nvtx` feature as
    `cudakit::cudarc`: one range per analyser stage (convert, object call, face call, `localize`, `learn`, still),
    the live target count (`SortTracker::live`) and the call's rows as payload. The rig writes the model metrics
    (prometheus-client text encoding of `metrics.models`) to the file named by `OP_GATE_METRICS_OUT` at the end of
    `serve_clips_through_the_service`. `vram_per_slot_parts` covers every per-slot object (VS10), and a new leg
    `vram_base_parts` attributes the base at one slot (VS11). The device leg `coco_through_the_video_detector` writes
    COCO detections through the video prep path; `video_prep_coco.py` scores them (G-detect). A device test of
    `video.cu` against `to_rgb_host` on turns 1 to 3, P016 and an odd crop (e2e 27).
  - *Tests, red first:* the feature builds and the ranges are no-ops without it; the metrics file holds the model
    series; the scoring script on a tiny fixture of detections and truth. Device legs pending wave run.
  - *Command:* the wrapper with `-p frame_engine`, with and without `--features nvtx`;
    `.venv/bin/python -m pytest tests/research_scripts/test_video_prep_coco.py -v`.
  - *Done when:* the host tests pass and VS1 can read every measure in its row.
  - *Fallback:* without the NVTX binding, VS1 reads nsys's CUDA API and kernel summaries and the metrics dump only.
- **L-s, the interval, the tracker choice and the skipped-frame rules** (e2e 4, 10, 12).
  - *Change:* `OP_VIDEO_OBJECT_INTERVAL` (frames skipped between object runs, 0 to 4, default 1, replacing the constant
    `DETECTOR_INTERVAL`); `OP_VIDEO_TRACKER` (`nvdcf` default, or `sort`); `OP_VIDEO_TRACKER_FEATURE_LEVEL` (1 to 5,
    the Gst-nvtracker range of `featureImgSizeLevel`, default from the tracker file). (4) The track expiry check counts
    detector frames, or requires `expiry_frames > (max_shadow + 1) * (interval + 1)`; the interval reaches
    `WindowBuilder` and `ExpiryNet::new` (`service.rs`'s construction is one line, after L-v merged). (10) On a skipped
    frame, an Active target whose tracker confidence is below `minTrackerConfidence` moves to shadow tracking without
    ageing, as the Gst-nvtracker page documents. (12) The video face cap is 300, v0.7.0's `topk`.
  - *Tests, red first:* settings parsing and refusal; at intervals 2 and 4 with a shadow age of 51, one object stays
    one track through a long gap (today two); a skipped frame with a low-confidence target reports no box for it;
    replay on `crossing.jsonl` and `interval.jsonl` unchanged at interval 1 except where rule (10) applies, each
    difference listed.
  - *Command:* the wrapper with `-p gpu_track -p frame_engine`.
  - *Done when:* the tests pass; VS8 and VS9 arms are listed for the wave.
- **Design note before L-e1** (Opus planning pass, written to `docs/design/v080_rust/05a_video_pipeline_design.md`,
  reviewed by a second Opus reader against the code). It fixes, from VS1 and VS2a: the stage seams and module names
  of the video tree, the decode-ahead form (display delay, then a thread if needed), the shown-frame ring and its
  events, the batched input shape (`Pixels` today works on one resident frame, `analyser.rs`), the trait changes, and,
  if VS2a shows a gain, the former's seam and the exact files in `gpu_runtime`, `repository` and `models` that L-e2
  claims. L-e1 builds those seams; L-e2 plugs into them.
- **L-e1, waits and stages** (VS3, VS4c; e2e 2, 5, 14 to 16, 23, 24).
  - *Change, in this order, one commit each:* (a) objects and faces at once; (b) inputs handed over by event through
    L-a's seam; (c) NVDEC display delay 2 to 4 with the extra surfaces; (d) one decoder-stream event in place of two
    syncs; (e) a decode thread per slot only if VW1's rerun shows the decode still exposed; (f) the shown-frame ring
    with events (the precondition of any overlap and of L-d's removal of `learn`'s final synchronize); (g) VS4c, no
    conversion on a frame with no detector run and no live target. Also: video calls queue under their own class and a
    fairness key per video (L-a's seam); a pool cap, a slice overload or a call overload is retried with a bounded
    backoff, then answered `UNAVAILABLE` with `resume_s`, never `INTERNAL` (e2e 2); a failed still is logged and an
    encoder is returned even when its user panics (e2e 23); the input slot pads only the bands (e2e 24).
  - *Tests, red first:* bit-identical observations against the current per-video path on the stub `Pixels`; a stub
    model that refuses with overload gives `UNAVAILABLE` after the bounded retries; two slots share calls round-robin;
    the ring never hands a frame to the converter while the tracker's event is pending (stub events); cancel, drain
    and the refusal codes (the existing service tests stay green); every queue bounded. Device legs pending wave run.
  - *Command:* the wrapper with `-p frame_engine -p gpu_video`.
  - *Done when:* the tests pass; each sub-step is a commit the coordinator can time alone in the next hold.
  - *Fallback:* a sub-step that fails the adoption rule is reverted alone.
- **L-c, tracker in phases** (only if VS1 shows the tracker over its budget). Split `SortTracker::step_with` into
  four steps, without changing behaviour: `predict_and_requests` (per video); `localize` over many videos (the new
  `BatchBackend` trait: `localize_batch(&[(VideoId, &Frame, &[Request])])`, `learn_batch(...)`);
  `associate_and_updates` (per video); `learn` over many videos. `step_with` stays as the composition of the four, so
  `video/analyser.rs` is not edited. `BatchBackend` has a provided default that loops per video, so `GpuBackend`
  (`dcf/device.rs`) compiles unchanged until L-d. `CpuBackend` implements the trait.
  - *Tests, red first:* `gpu_track/tests/batched.rs`: N videos batched give bit-identical results to each alone, on
    the replay fixtures (`crossing.jsonl`, `interval.jsonl`).
  - *Command:* the wrapper with `-p gpu_track`. *Done when:* bit identity holds. *Fallback:* per-video calls.
- **L-d, batched visual tracker on the card** (only with L-c; VS4b, VS4d; e2e 17).
  - *Change:* `GpuBackend` implements `BatchBackend` with one launch set over every target of every video; the T x D
    similarities at the detection centres and the T peaks computed on the card and read back into pinned staging
    asynchronously (not the complex maps). The final synchronize of `learn` is removed only once L-e1's ring has
    merged (L-d merges after L-e1).
  - *Tests, red first:* host emulation of each new kernel against the reference (rung 2, planted defect); device
    batched equals device per video, bit for bit (device, pending wave run or a short kernel-tier hold); replay.
  - *Command:* the wrapper with `-p gpu_nn -p gpu_track`; `scripts/dev/native_cargo.sh cargo xtask kernels check`.
  - *Done when:* host tests pass, the coordinator's cubin commit passes `check --rebuild`, and the next hold shows the
    DCF share at most 15 % at 16 slots. *Fallback:* (b) per video, keep (d).
- **L-e2, the video sessions and the batch former** (VS2b, only on VS2a's evidence).
  - *Change:* the detectors run as video sessions with VS2a's configuration (no preferred sizes, delay 0): the registry
    loads the same repository model under a derived id, the weight store holds the weights once (identical tensor
    hashes), and each video session's max batch comes from the settings (3.3). If VS2a shows a gain from larger
    batches too: the per-card former (round-robin, at most one frame per slot, a bounded wait, a look-ahead of up to 4
    frames for one slot), batched prep into one input slice of B rows handed off by event, one call per model, the
    tracker through L-c's phases if they exist.
  - *Tests, red first:* former fairness and its bounded wait; bit-identical observations against L-e1's path on the
    stub `Pixels`; the registry's derived id shares weights (tensor hashes); every queue bounded.
  - *Command:* the wrapper with `-p frame_engine -p gpu_runtime`. *Done when:* tests pass and the next hold shows
    the mean rows near the active slots. *Fallback:* the video sessions without the former.
- **L-e3, NV12 and the tracker frame** (VS5, VS5b; e2e 11, 19, 22). Scope only; carded after VS10 shows the shown
  frame's share. A kernel change in `video.cu` is source only; the coordinator runs `frame-cubins`.
- **L-f, `yolors bench`.**
  - *Change:* the CLI command the docs promise, refused today: batches from a list, precision, JSON rows carrying the
    evidence fields. A timed replay accessor on the captured session (`gpu_nn/src/net/cuda/graph.rs`): CUDA events
    around `graph.launch()` only, with the input already on the device, so the native arm matches the TensorRT arm;
    the full `run` is timed beside it.
  - *Tests, red first:* argument and row-schema tests on the host; the accessor's host stub. Device rows owed to DW1.
  - *Command:* the wrapper with `-p yolors -p gpu_nn`. *Done when:* the tests pass and the command runs on the stub.
- **L-p, YOLO precision `auto` and the FP16 default** (VS7, D1).
  - *Change:* today `OP_FRAME_ENGINE_YOLO_PRECISION` is read into a bool (`yolo_fp16` in `models/config.rs`). One
    precision enum is shared by YOLO and faces (`FacesPrecision` generalised and renamed, no second copy): `auto`
    (FP16 on compute capability 8.0 and newer, FP32 below with a log note), `fp32`, `fp16`. The YOLO default becomes
    `auto` in the same change only if D1 passed both its bars for the family: kernel legs within v8-fp16-tol's
    derived bound (04_kernel_lessons "FP16 limits"); at model level, COCO mAP50-95 at most 0.3 point below the
    reference (00_plan §9.3) **and** at least 99 % of our own FP32 run on the same photos (MLPerf Inference rules,
    YOLO at 99 %). The docs say what `auto` means on sm_75.
  - *Tests, red first:* the settings golden case for `auto` and the refusal message; resolution on 7.5 and 8.6.
  - *Command:* the wrapper with `-p frame_engine`. *Done when:* the golden and the docs agree.
  - *Fallback:* the enum lands with the default left at `fp32` for a family that failed D1.
- **L-g, detector kernels** (D4). Scope only; carded after DW1 from D0's per-kernel table. Each kernel change gets a
  rung-2 row with its planted defect (FP16 kernels within v8-fp16-tol's derived bound), BI-1, and FP16 against FP32
  rows; read [04_kernel_lessons.md](04_kernel_lessons.md) first. Kernel source only; the coordinator builds.
- **L-h, residency and the base** (VS11, D2, D3, D7, D8). Scope only; carded after DW1 and VS11: instance counts and
  preferred sizes from D2, D3 and D7; per-family VRAM rows; max batch per model capped by budget; the pool and input
  arena sized from the slots when the video service is on (e2e 2's reservation); FP16-planned arenas with the FP32
  rerun in batch-1 passes (`PrecisionSessions` in `gpu_nn/src/net/cuda/dual.rs` and its users in `yolors` and
  `faces_rs`); the lazy FP32 copy only on D8's evidence. *Test, red first:* the ledger's lease for a video session
  equals its FP16 plan.
- **L-i, several GPUs** (D9). Scope only; carded after BW's D9 row: several frame-engine addresses, the choice per
  call by least outstanding requests, reusing the router's choice as one shared helper, not a copy. API rules: no
  `asyncio.gather` fan-out in handlers.

### 6.4 Coordinator jobs, in order

| # | When | What | Card |
|---|---|---|---|
| 0 | done (lane v8-plan05-fix) | DeepStream figures moved out of the tracked tree; 00_plan's pointers to this plan | |
| 1 | this plan merged | brief L-a, L-b and L-v; ask the owner the section 9 questions | |
| 1b | v8-face-recall merged | wave: FR0 attribution, then the RV6 arms of section 3.5 (about 10 minutes each, untimed) | 2 |
| 2 | v8-face-recall and v8-gate2 merged | brief L-m; brief L-s once L-v has merged too | |
| 3 | v8-yolo-legacy merged | brief L-f; convert and pin the seven D0 models (CPU, `export/weights/yolo.py`) | |
| 4 | L-a and L-m merged | wave run (replay, the video device legs) on GPU 2, then **VW1** on GPU 0 in booked exclusive holds (VS1, VS2a, VS10, VS11; 2 to 3 holds) | 2, then 0 |
| 5 | VW1 done | Opus design note `05a_video_pipeline_design.md`, its review, then brief L-e1 (L-s and L-v merged); decide L-c and L-d from VS1 and L-e2 from VS2a; brief L-c if built | |
| 6 | L-f, L-b merged and the models pinned | **DW1** (D0; about 4 holds, GPU 0); D1 accuracy rows (COCO 5,000, untimed, in the wave) | 0 |
| 7 | DW1 done | brief L-p if D1 passed (at the first point no lane holds its files), then L-h; brief L-g (after L-d, if built) | |
| 8 | L-e1 merged | brief L-e2 if built; brief L-d (L-c merged) | |
| 9 | the video lanes merged | wave: L-v's clock parity on the 91 RV6 clips; replay bit identity; RV6 91 clips in FP32 and FP16 at 16 slots (untimed); VS7 to VS9 rows; then L-e3's card from VS10 | 2 |
| 10 | all of the above merged | **BW and VG windows**: the three-stack rows (section 5), the video gate (section 3.4), D9; BL-1; the DeepStream decision; L-i only if D9 shows the need | 0 |

Merges are `--no-ff` into `int/v080`, with the guards after every merge. Files are disjoint by construction (6.1,
6.2). A lane that needs a running lane's file waits; nothing is rebased across lanes.

### 6.5 End-to-end review findings and their owners

From an end-to-end read of the video code at `063496e09f` (nothing built or run). Paths are under `engine/crates/`.

| e2e | Kind | Finding (evidence) | Fix | Lane | Red-first test |
|---|---|---|---|---|---|
| 1 | bug, blocking | The presentation start is not v0.7.0's: MP4 without an edit list takes `min(ctts offset)` (`gpu_video/src/demux.rs`), empty edits are dropped (`find_map(e.media_time)`), and only the video track counts (`demux.rs`, `matroska.rs`); v0.7.0 takes the minimum over every primary stream (`stream_clock.cpp`). RV6 matches judged frames by time within about one frame (`trackers_eval.py`), so an offset costs coverage. | as v0.7.0 (L-v card) | L-v; FR0 measures the effect now | `gpu_video/tests/demux.rs` IPBB, empty edit, audio first; `clock_parity.py` |
| 2 | bug | A busy engine ends a video with `INTERNAL` (`video/card.rs`: a pool cap or a 30 s slice wait is a fault; `CallError::Overload` too), and video calls share photo ingest's class and one fairness key (`models/in_process.rs` `Queueing::default()`) | own queueing per video; bounded retry, then `UNAVAILABLE` with `resume_s`; pool reserved for the slots | L-a (seam), L-e1 (mapping), L-h (reservation) | stub overload gives `UNAVAILABLE`; round-robin between two slots |
| 3 | bug | A panic in a decoder callback, or a driver fault in the parser, becomes `video_corrupt` (`gpu_video/src/ffi.rs` `guarded`, `session.rs`); a panic in `run_video` ends the stream with no status | catch and classify; `catch_unwind` around `run_video` | L-v | `service/tests.rs` panicking analyser gives `INTERNAL` |
| 4 | bug | The track expiry check ignores the detector interval (`gpu_track/src/lifecycle.rs`; shadow age grows only on detector frames, `sort.rs`): at intervals 2 and 4 the safety net splits tracks | count in detector frames, or scale by the interval | L-s; prerequisite of VS8 | one track through a gap at intervals 2 and 4 |
| 5 | bug, latent | The shown frame is overwritten each `load` (`video/card.rs`) while the DCF reads it on its own stream; safe only because `learn` ends with a synchronize (`gpu_track/src/dcf/device.rs`, kept by v8-track-speed) | the shown-frame ring with events | L-e1; precondition of L-d's removal and of VS4d | the ring never hands a busy frame to the converter (stub events) |
| 6 | bug | A new sequence of the same size with more decode surfaces keeps the old decoder (`gpu_video/src/session.rs`, key without the surface count) | key on the count, or `cuvidReconfigureDecoder` | L-v | mid-stream sequence change (device, wave) |
| 7 | bug | A corrupt `stsz` count allocates before the bound check (`demux.rs`, `vec![size; count]`): a 16 GiB allocation aborts the engine | check the count first | L-v | `stsz` with a huge count is refused |
| 8 | gap | One failed picture refuses the video; `decode_errors` is always 0 (`video/service.rs`); a truncated tail is refused; v0.7.0 counted warnings and went on | count and go on | L-v | a failed picture is counted, the video continues |
| 9 | gap | Interlaced video is woven, `progressive_sequence` never read (`gpu_video/src/ffi.rs`, `session.rs`) | adaptive deinterlacing when interlaced | L-v | interlaced fixture (device, wave) |
| 10 | gap | On a skipped frame a target below `minTrackerConfidence` stays Active and is reported at its prediction (`gpu_track/src/sort.rs` `step_predict_only_with`) | to shadow tracking without ageing | L-s | low-confidence target on a skipped frame reports no box |
| 11 | gap | 4K is downscaled bilinearly without antialias, never measured (`video/analyser.rs` `OBJECT_FILTER`, `branches/faces/mod.rs`) | measure the 4K slice antialiased against bilinear | wave (FR1), L-e3 (VS5b rung) | rung-1 row on the 4K slice |
| 12 | gap | The video face cap is 100 (`video/wiring.rs` `MAX_FACES`); v0.7.0's was 300 | 300 | L-s | the cap reads 300 |
| 13 | gap | Matroska `ContentEncoding` (header stripping) is ignored (`gpu_video/src/matroska.rs`) | apply it; refuse others by name | L-v | header-stripped fixture |
| 14 | perf | One slot waits the batcher's 5 ms twice per detector frame, about 46 % of its time (configs, `gpu_sched/src/batcher.rs`, serial calls in `analyser.rs`) | concurrent detectors; video sessions without the delay | L-e1 (VS3 a), VS2a, L-e2 | timed in the hold |
| 15 | perf | About 10 host waits per detector frame; `infer_after` exists but is unused by video (`models/in_process.rs`) | hand-off by event; one decoder event | L-a seam, L-e1 (VS3 b, d) | syncs per frame in VS1's rerun |
| 16 | perf | NVDEC never decodes ahead (`gpu_video/src/ffi.rs` `max_display_delay` 0) | display delay 2 to 4 with extra surfaces | L-e1 (VS3 c) | NVDEC `dec` and frames/s in the hold |
| 17 | perf | The DCF reads back whole complex maps and uses the real half (`dcf/device.rs`) | read only T x D similarities and peaks | L-d (VS4 d) | host emulation; device equality |
| 18 | perf | Nine allocations and zero-fills per frame in the DCF | done by v8-track-speed (`a0f513a948`: nothing allocated per call) | none | VS1 confirms no allocation per frame |
| 19 | perf | A turned video converts with uncoalesced reads (`frame_engine/kernels/video.cu`) | shared-memory tile or launch over source pixels | L-e3 (VS5b) | rung-1 against `to_rgb_host` |
| 20 | perf | A Matroska seek reads the file from the start (`matroska.rs` `key_before`) | key frame from the Cues | L-v | Cues seek fixture |
| 21 | nit | Status reports the YOLO precision for faces; `registry_ok` is constant (`video/wiring.rs`) | correct both | P7.5 | status test in that lane |
| 22 | nit | Chroma sited at the centre; the MP4 `colr` box ignored; no HDR transfer (`video.cu`, `session.rs`) | follow the stream's siting and `colr` | L-e3 (VS5b) | rung-1 rows |
| 23 | nit | A failed still is not logged; a panic in `use_it` loses an encoder (`video/stills.rs`, `video/card.rs`) | log; a guard that returns the encoder | L-e1 | panicking user returns the encoder |
| 24 | nit | Two allocations per packet (`demux.rs`); the whole input slot written before the resample (`video/card.rs`) | pad bands only; packets when L-v touches them | L-e1, L-v | none (no behaviour change) |
| 25 | test | Decode order to display order on real B-frame clips is never asserted (`gpu_video/tests/nvdec_device.rs`) | assert strictly increasing pts and the count | L-v | that test (device, wave) |
| 26 | test | The presentation start against v0.7.0's clock | fixtures and `clock_parity.py` | L-v | as e2e 1 |
| 27 | test | `video.cu` has no device test against its host reference | device leg on turns 1 to 3, P016, odd crop | L-m | that leg (device, wave) |
| 28 | test | No test covers items 2 to 9 | each item's test above | per item | as listed |

## 7. Code standards and how they are checked

| Standard | Applies to | Check |
|---|---|---|
| Rust (`~/.claude/rules/rust.md`, lane rule 8): fmt, clippy `-D warnings`, doc, `cargo test --locked`, `cargo deny`; no `unwrap`; `// SAFETY:` on every unsafe block; `#[expect]`; bounded queues and timeouts | the Rust lanes | the `^engine/` cargo hooks; review asks for a bound test for each new queue (L-e1, L-e2) |
| Layering (00_plan §4.2): no new crate edge without a row | L-c, L-d, L-e1, L-e2, L-m | `check-crate-layering` hook |
| Kernels: tolerance row and planted defect per kernel, blocked sums, byte-for-byte rebuild; FP16 kernels within the derived bound; the coordinator builds | L-d, L-g, L-e3 | `xtask kernels check --rebuild`; `tests/gpu` legs in the wave |
| Python: ruff, mypy, pytest `-v` with the `.venv` binaries; `python -I` on data scripts | L-b, L-v, L-m, L-i | pre-commit on touched files |
| Shell: shellcheck; bounded waits; no `pgrep -f`, no `pkill` | L-b | the shellcheck hook; review |
| Docker: `docker compose -p` always; local-only tags; no `:latest` | L-b, windows | `up.sh` refuses the default project; review |
| API (`~/.claude/rules/api.md`): thin handlers, no fan-out for speed | L-i | review |
| Docs: routes, `OP_*` names and links checked; no private names; **no DeepStream figure or comparison result in a tracked file** | every lane | `check_docs_vs_code.py`, the naming-leak hook, and a coordinator search of the diff for the private file's figures before merge (a hook is proposed, not yet added) |
| Tests seen red first; no relaxed bar | every lane | lane report lists each red; review |

## 8. Risks

| Risk | Response |
|---|---|
| The stage pipeline and the former are concurrency changes to a 683-line service | the design note first, stub-tested stages, bounded queues, the existing service tests kept, an Opus review before merge |
| Batching changes bits | BI-1 holds for every family [E]; bit-identity tests (L-c, L-d, L-e1, L-e2) |
| Overlapping stages tear the shown frame | the ring with events (e2e 5) before any overlap; L-d merges after it |
| A clock offset biases the truth rows | L-v's start rule and the parity check before G-track and G-detect |
| GPU 2 carries about 36 GB of other sessions' memory | timing on GPU 0 (VW1, DW1, BW, VG); video correctness on GPU 2 |
| Shared host makes timings noisy | holds, load ceiling, ABAB with three pairs, the spread rule, voiding |
| Stack A's protocol or TensorRT version differs | compatibility check; versions recorded as part of the stack |
| A second detector session for video costs arena VRAM | measured in G-vram; rows in D8 |
| FP16 loses on small boxes | mAP_small and the IoU tail reported; the 99 % rule; a family that fails stays FP32 |
| Publishing a figure the licence forbids | the scrub of 9 Dec, BL-1, the private split in `report.py`, the owner's approval |
| The face option 3.5 picks costs more than the face budget | truth first; faces kernel work (D4's list on SCRFD) grows until the budget of 3.2 holds |
| No RTX 40 or 50 card on the host (sm_89, sm_120) | the cubins exist; running them stays a release item (cloud rental, the owner decides); nothing in this plan needs it |

## 9. Owner questions (recommendation first; the plan proceeds on it)

Answered on 9 Dec: 1, 2 and 9, plus the goal of section 3 and the FP16 prerequisite of D1 (lane v8-fp16-tol, now
merged). Questions 3 to 8 and 10 to 12 proceed on their recommendation.

1. **Drop gate row 1** (IDF1 against DeepStream's own tracks) and keep it as private information. *Recommended: yes.*
   *Answered 9 Dec: yes.*
2. **Restate row 3** (detection agreement at 0.97 against `nvinfer`) as G-detect, truth rows whose bar is "not worse
   than DeepStream". *Recommended: yes.* *Answered 9 Dec: yes.*
3. **Video detector interval as a product setting** (`OP_VIDEO_OBJECT_INTERVAL`): allow 2 or 4 if the RV6 rows are not
   worse (VS8). *Recommended: yes.*
4. **YOLO FP16 by default** (`auto`) after D1 passes, as for faces. *Recommended: yes.*
5. **Ask NVIDIA for permission** to publish the DeepStream comparison. *Recommended: decide after the gate passes;
   publish native video figures and the A, B and C photo rows meanwhile.*
6. **Two booked GPU 0 windows** for the three-stack benchmark and the video gate, about 16 holds in all.
   *Recommended: yes.*
7. **Lock GPU clocks** (`nvidia-smi -lgc`, sudo) during windows. *Recommended: no; record clocks and throttle reasons.*
8. **Turing (T4, cloud g4dn)**: FP16 YOLO needs an sm_75 `mma.m16n8k8` path. *Recommended: FP32 on sm_75 in v0.8; a
   later lane on evidence.*
9. **A row still failing after two rounds.** *Answered 9 Dec:* DeepStream stays until the row passes. The plan's goal is
   passing, through more rounds of work; there is no deficit release, and DeepStream is never the long-term product
   path.
10. **Upstream DeepStream sources** are now on GitHub under Apache-2.0 (`NVIDIA/DeepStream`, 9.2), while the prebuilt
    runtime libraries stay under the SDK licence. If the low-level tracker's source were there, may `gpu_track` read
    it? *Recommended: a lane checks first whether it is there (likely only the plugin wrappers); any reading waits for
    the owner's yes.*
11. **Extend the RV6 face truth** (FR7) with crops proposed by a second detector (native SCRFD, tiled), judged by the
    same protocol, registered before any arm is scored. Both the original and the extended truth are reported.
    *Recommended: yes, if FR0 shows real faces outside the truth.* Today every truth box came from one detector run,
    so detection "recall" partly measures agreement with that run.
12. **VRAM bar: the base too, or the slope only.** *Recommended: the base too.* G-vram compares the video-only
    configuration's process total at 1 and 16 slots (3.3); the shared configuration's increment is reported beside it.

## 10. Sources

- Ours: [00_plan.md](00_plan.md) §1, §5.3, §9.3, §10; [01_lane_cards.md](01_lane_cards.md) P2.3, P2.4, P4.1, P4.2,
  P7.0 to P7.5 (P7.4 "Track speed"); [02_sources.md](02_sources.md) §E; [04_kernel_lessons.md](04_kernel_lessons.md)
  ("FP16 limits"); [video_trackers.md](../../research/video_trackers.md) (RV6);
  [video_engine.md](../../research/video_engine.md); [PERFORMANCE.md](../../PERFORMANCE.md);
  [engine/kernels/README.md](../../../engine/kernels/README.md) (who builds kernels); code named in sections 3.1, 4.1
  and 6.5.
- DeepStream:
  - [Gst-nvtracker](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvtracker.html);
  - [Gst-nvstreammux (new)](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvstreammux2.html);
  - [DeepStream EULA](https://developer.nvidia.com/deepstream-eula);
  - [NVIDIA/DeepStream](https://github.com/NVIDIA/DeepStream) (licence statement, release assets).
- [NVDEC Video Decoder API Programming Guide](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvdec-video-decoder-api-prog-guide/index.html),
  §4.2.2, §4.2.4, §4.4, §4.5, §4.7, and the parser's `ulMaxDisplayDelay`.
- [NVTX](https://nvidia.github.io/NVTX/) and the cudarc `nvtx` feature (cudarc 0.19.10, through `cudakit::cudarc`).
- [MLPerf Inference rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc) (accuracy
  targets: 99 % of the FP32 reference).
- CUDA graphs and batch sizes:
  - [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html), "CUDA Graphs";
  - [vLLM config: `cudagraph_capture_sizes`](https://docs.vllm.ai/en/latest/api/vllm/config/vllm/);
  - [vLLM `cudagraph_dispatcher`](https://docs.vllm.ai/en/latest/api/vllm/v1/cudagraph_dispatcher/).
- [Triton dynamic batcher](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html).
- TensorRT:
  - [TensorRT best practices](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/best-practices.html);
  - [Performance Benchmarking](https://docs.nvidia.com/deeplearning/tensorrt/11.3.0/performance/benchmarking.html);
  - [HW/SW environment](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/hw-sw-environment.html)
    (clock locking).
- Small faces:
  - Akyon, Altinuc and Temizel, "Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection", ICIP 2022
    ([arXiv:2202.06934](https://arxiv.org/abs/2202.06934); library `sahi`);
  - Guo et al., "Sample and Computation Redistribution for Efficient Face Detection" (SCRFD,
    [arXiv:2105.04714](https://arxiv.org/abs/2105.04714));
  - [insightface SCRFD model zoo](https://github.com/deepinsight/insightface/tree/master/detection/scrfd).
- CUTLASS:
  - [CUTLASS convolution](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/implicit_gemm_convolution.html);
  - [Ampere conv2d fprop example](https://github.com/NVIDIA/cutlass/blob/main/examples/16_ampere_tensorop_conv2dfprop/ampere_tensorop_conv2dfprop.cu).
- Licences:
  - [TensorRT SLA](https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html);
  - [NVIDIA Deep Learning Containers: Benchmarking](https://docs.nvidia.com/nvidia-containers-benchmarking.pdf)
    (v. 12 Nov 2024);
  - [CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html);
  - [TensorRT for RTX SLA](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/reference/sla.html) (§2.13 has a
    benchmarking clause; not used here);
  - [Nsight Systems licences](https://archive.docs.nvidia.com/nsight-systems/2026.1/CopyrightAndLicenses/index.html).
