# v0.8.0 plan 05: video and detector speed

Status: **plan only; nothing here is built.** Written 9 Dec 2026 on `int/v080` at `7bb1a522e0` and updated after the
merge of v8-video-perf (`9edc9bdad5`). Three lanes were still running then: v8-track-speed, v8-yolo-legacy and
v8-gate2. This plan adds to
[00_plan.md](00_plan.md): bars B6 and B12, phases 6 and 7, and the quiet windows. It also changes one method there.
The "both arms in one engine through `Routed`" comparison (§5.3, window WG) can no longer run, because lane
v8-rust-teardown deleted `Routed` and the Triton filling. The TensorRT arm is now two things: the published v0.7.0
stack, and the same TensorRT plans timed alone (section 5). The coordinator updates §5.3 and §10 of 00_plan to point
here. Marks: **[E]** measured, **[P]** this plan's design or arithmetic, **[U]** unknown until measured.

**DeepStream figures never appear in this file or any tracked file** (licence, section 5.6). The private comparison is
`artifacts_local/native_runtime/video_gate/RESULTS.md`. Where a bar compares with DeepStream, this file names the row
and the method, never the number.

## 0. The job

An existing detector finds the objects in the user's photos and videos: vehicles, people, faces, text and plates. The
user labels their own classes, cluster by cluster, and trains a model. Two things follow:

1. **Video.** The engine's video service must track at DeepStream's standard or better, on truth, speed and VRAM per
   slot. Only then can DeepStream (17.3 GB image, local only, results unpublishable) be deleted.
2. **Detectors.** YOLO26, YOLO11, YOLOv8 and YOLOv5 must run at high throughput. This serves photo ingest of
   libraries of 500k+ photos and pre-labelling with the user's own custom models.

## 1. Where things stand

| Fact | Value | Source |
|---|---|---|
| First video gate | native figures: throughput 0.94 video hours per wall hour (6 slots, 32 frames/s; one slot 26); 95 MiB VRAM per slot; RV6 rows in 02_sources. Every row's comparison is private (`RESULTS.md`); the owner dropped row 1 and replaced row 3 with truth rows (9 Dec) | [E] 02_sources §E "Video gate" |
| Lane v8-video-perf (merged `9edc9bdad5`) | NVDEC map-stream race fixed (it caused stale frames, and the FP16 detection drop: FP32 and FP16 now agree to the third digit); at most two shared nvJPEG still encoders; one NVDEC output surface; the video object detector's letterbox is bilinear (INTER_LINEAR, as Ultralytics trains), tied with antialias on COCO and on the judged faces | [E] 02_sources §E "Video perf" |
| RV6 truth after it | faces of at least 40 px: purity 0.990, **coverage 0.763**, 1.30 tracks per appearance; at least 96 px: 0.998, 0.856, 1.26. FP16 faces equal FP32 on every measure (paired bootstrap 0). Judged-face detection recall is 0.85 with every resize filter: coverage is bounded by the face detector's recall, not by the filter. | [E] same |
| Speed now | 6 slots: 6,358 frames in 25.4 s, 250 frames/s, 7.3 video hours per wall hour; one slot 92 frames/s (was 26); the 91 RV6 clips in 564 s (was 7,952). All untimed, on a shared host. | [E] same |
| VRAM per slot now | 69 MiB (one slot 3,937, six 4,281 MiB). Parts: NVDEC decoder 17 to 19 MiB, shown frame about 5, visual-tracker state 6; an nvJPEG encoder takes 27 MiB at its first still, two per card | [E] same |
| Faces FP16 (merged) | SCRFD 55 to 2.9 ms per image at batch 1, 2.0 ms at batch 8; ArcFace 0.67 to 1.6 ms | [E] 02_sources §E "Faces FP16" |
| nsys, 6 slots | card 89 % busy: 55 % detector kernels; 43 % visual-tracker kernels (`track_weights_f32` 29 %: one thread per target loops over channels x 256 bins; `fft_lines` 5 %, `train` 4 %, `features` 4 %). 56k `cuEventDestroy` per 10 s (about 170 µs each), from cudarc event tracking on per-frame allocations. The lane found the analysers card-bound and "the batcher already batches calls across slots"; the mean batch and the queue wait were not reported. | [E] same; lane v8-track-speed is fixing the kernel and the allocations |
| Photo detector | YOLO26 s FP16 about 3.5 ms per frame (untimed); **default precision is FP32** (`OP_FRAME_ENGINE_YOLO_PRECISION`, `engine/crates/frame_engine/src/models/config.rs`); the photo canvas (`branches::detect::canvas`) resamples antialiased, tied with bilinear on COCO; no timed comparison with v0.7.0 yet | [E] code; lane figures |
| Batching machinery | `gpu_sched::BatcherCore` (Triton semantics); a captured CUDA graph for every batch size `1..=max` (`gpu_nn::net::cuda::graph::PerBatch`); input arena; event hand-off from prep to models (P2.4b) | [E] code |

## 2. Documented patterns, read first

Each lane re-reads the pages for its pinned versions and cites them in its commits (lane rule 1).

| Pattern | Source | What we take | Custom code, and why |
|---|---|---|---|
| Batching frames across sources | DeepStream `nvstreammux` (new): round-robin collection, `max-same-source-frames=1`, adaptive batch size equal to the source count, a batch pushed when full or when an fps-derived timeout from the first buffer expires, partial batches allowed, no scaling | One batch former per card. It takes at most one frame per active slot, waits a bounded time, and sends one detector call per batch. | DeepStream is GStreamer; our engine is not, so the former is about 300 lines of Rust over the existing batcher. No library does this for a non-GStreamer pipeline. |
| One inference call per batch; detect every n-th frame | `nvinfer` `batch-size`, `interval` (our `objects.txt`: `interval=1`) | Batched calls; the interval as a measured setting | none |
| Tracker batch mode; NvSORT, NvDCF | Gst-nvtracker: one low-level call per batch, "at most one frame from each stream"; NvDCF batching "extended from multi-object batching to the batching of multiple streams"; NvSORT "computationally efficient since it does not involve any pixel data processing" and recommended with "medium or high accuracy detectors such as ... YOLO"; `featureImgSizeLevel`: lower is faster "at the cost of accuracy and robustness"; `useColorNames`/`useHog` raise cost; memory "almost linearly proportional to the total number of objects"; `tracker-width`/`tracker-height` scale frames before tracking | The visual tracker batched over every target of every slot; a fixed tracker resolution; NvSORT against NvDCF judged on truth | The licence forbids reading DeepStream binaries (02_sources §E), so `gpu_track` stays our own code, written from the documentation |
| Decoder surfaces and threads | NVDEC Programming Guide §4.2.2 (more decode surfaces pipeline better but cost memory), §4.2.4 (`cuvidMapVideoFrame` blocks; map on another thread through a producer-consumer queue; with many decoders NVDEC itself may be the limit), §4.4 (`ulNumDecodeSurfaces = min_num_decode_surfaces`; share one CUDA context across sessions; the driver queues 4 frames), §4.5 (dynamic surface allocation lowers memory per session) | A decode thread per slot feeding a bounded queue; minimum surfaces; one context | none |
| Graphs for dynamic batch | CUDA Programming Guide, "CUDA Graphs" (fixed addresses, capture per shape); vLLM `cudagraph_capture_sizes` (capture a set of sizes, pad a batch to the next captured size, eager above the largest) | Today: exact sizes `1..=max`. Bucketed sizes with padding only if start time or VRAM bars fail (D2). | none |
| Dynamic batcher and statistics | Triton dynamic batcher (preferred sizes, the delay timer from the oldest request, a request's batch dimension counts toward the batch); statistics extension `batch_stats` (per-batch-size counts) | Rows-aware batching; a batch-size histogram | Our batcher counts jobs, not rows (gap, lane L-a) |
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
| `nvurisrcbin` demux (decodebin's demuxers and parsers), one bin per slot, added to and removed from one long-lived pipeline | `gpu_video::demux`: MP4 and MOV (`mp4-atom`), fragmented MP4, WebM and Matroska (`matroska-demuxer`), Annex-B; one thread per video against resident sessions | done (462 of 468 set V MP4/MOV; Ogg answers `video_codec`) |
| NVDEC through `nvv4l2decoder`; the gate probe refuses any non-NVDEC decoder | `gpu_video::session` on `libnvcuvid`: H.264, HEVC (10-bit as P016), AV1, VP8/VP9 in Matroska; `video_codec` refusal | done; map-stream race fixed |
| Container-size crop of coding padding (`fit_to_container`, `nvvideoconvert` `src-crop`) | `sampling::frame_geometry` and NVDEC's `display_area` | done |
| `nvvideoconvert` `flip-method` (rotation) to NV12 caps | `kernels/video.cu`: NV12 or P016 to RGB, with crop and clockwise turn | done (to RGB; V5b may read NV12 directly) |
| Stream clock: segment PTS to seconds from the presentation start | `sampling` and `service` (frames before the start feed the reorder buffer and are not shown) | done |
| Resume by flushing key-unit seek | key-frame seek in the sample table plus a parser discontinuity | done |
| Backpressure brake: a slot pauses past two undelivered windows | bounded event queue per video | done |
| Slots, fresh slots, solo, refusal codes, idle release, drain (`server/*`) | `video/slots.rs`, `video/service.rs` | done |
| `nvstreammux` (new): round-robin, `max-same-source-frames=1`, adaptive batch (`configs/mux.txt`) | the shared batcher, through concurrent per-video calls | **partial**; V2b builds the former, if measured worth it |
| `nvinfer` objects: YOLO26 s end-to-end, FP16, `interval=1`, threshold 0.25, top-k 300, end-to-end parser | `yolors` session plus `branches::detect` settle; the same threshold and interval | done (FP16 by setting; D1 decides the default) |
| `nvinfer` faces, path F (primary SCRFD on the whole frame, threshold 0.5) | `faces_rs` plus `branches::faces` | done; coverage gap, section 3.5 |
| `nvinfer` faces, path P (secondary SCRFD on person boxes, after the tracker) | none | **missing** (not the default; P failed RV6 coverage in every tracker) |
| `--detector-precision int8` (Q/DQ graphs) | none (INT8 is research only, 00_plan §5.3) | **missing**, by decision |
| `nvtracker` NvDCF (`tracker_nvdcf_perf.yml`, ColorNames, level 2), batch mode | `gpu_track` SORT plus the visual tracker on the card, per video | done; speed lane running; batching is V4b |
| `nvtracker` NvSORT and IOU; NvDCF with ReID | SORT = `gpu_track` without the visual tracker; no IOU tracker; no ReID | partial (SORT); IOU and ReID **missing** (not used by v0.7.0's product config) |
| Tracker lists `outputTerminatedTracks`, `outputShadowTracks` | `FrameResult.terminated`; shadow targets are not reported | done for what the service reads |
| Stills: `nvds_obj_encode` (GPU to RGB, then libjpeg on the CPU) | nvJPEG on the GPU, two shared encoders | done |
| Prometheus `/metrics`: frames decoded and inferred, refusals, `slots_busy`, `slots_held`, `idle_releases` (`server/metrics.*`) | window counters travel in the stream events; no video series on the engine's metrics endpoint | **missing**: the switch lane P7.5 adds them |
| TensorRT engines deserialized once per process | resident sessions with captured graphs | done |

### 3.1 How the video path runs today (code facts, `engine/crates/frame_engine/src/video/`)

- **One blocking thread per video** (`service.rs` `run_video`) does demux, NVDEC decode, analysis, windows and send, in
  that order. The analyser runs inside the decoder's frame sink, so decode never runs ahead of analysis.
- **Host waits per frame** (`card.rs`, `gpu_track/src/dcf/device.rs`):
  - `load` synchronizes after the NV12-to-RGB conversion, because the decoder reuses its surface;
  - `write_input` synchronizes after each model input is written;
  - each model call is a `block_on` until its answer comes back;
  - `CapturedSession::run` reads the overflow flag, then the outputs;
  - the visual tracker's `localize` copies the peaks and the full response maps back, and `learn` synchronizes.
  - With the visual tracker on, every frame is converted, detector frame or not.
- **Batching across videos comes from the shared batcher, not from the design.** `models/yolo26_small_trt/config.pbtxt`
  sets `max_batch_size` 32, preferred sizes `[8, 16, 32]`, a 5 ms queue delay and two instances; both SCRFD configs set
  preferred `[8, 16, 32]` and a 5 ms delay.
  - With K synchronous analysers, at most K calls wait at once.
  - Below 8 slots, a call can wait up to the 5 ms for a preferred size it cannot reach.
  - The batcher counts jobs, not rows (`gpu_sched::BatcherCore`).
  - v8-video-perf saw calls batched across slots but did not report the mean batch or the wait; V1 measures both.
- **The visual tracker runs per video:** about six launches per video per frame, plus allocations and read-backs.
- **Defaults:** `OP_VIDEO_ENGINE_SLOTS` 16 slots, 2 of them held fresh (`OP_VIDEO_ENGINE_FRESH_SLOTS`). The detectors
  run every second frame (`DETECTOR_INTERVAL` 1). `tracker_nvdcf_perf.yml` sets `visualTrackerType: 2`,
  `useColorNames: 1`, `useHog: 0`, `featureImgSizeLevel: 2` and `maxTargetsPerStream: 150`.

### 3.2 Targets and the GPU-time budget

Targets [P], set by this plan; whether they beat DeepStream is read only in the private comparison:

- **at least 450 frames/s at 6 slots**, and at least that at 16 slots (today 250, untimed);
- **at least 200 frames/s on one slot** (today 92);
- **VRAM: slope at most 45 MiB per slot, and a base of at most 1,500 MiB** (section 3.3).

The owner expects well above 250 to be reachable.

Today the card is 89 % busy at 250 frames/s, so a frame costs about 3.6 ms of GPU time: about 2.0 ms of detectors and
1.5 ms of visual tracker. At 450 frames/s and 90 % busy, the budget is 2.0 ms per frame:

| Part | Today (ms of GPU per frame) | Budget [P] | Steps |
|---|---|---|---|
| Object detector | about 2.0 for both detectors together | at most 0.5 | V2 batching; D1 FP16; D4 kernels |
| Face detector, including any tiling 3.5 picks | | at most 0.6 | V2; faces_rs FP16 kernels (D4's list applied to SCRFD); 3.5 picks the cheapest option that passes truth |
| Visual tracker | about 1.5 | at most 0.3 | V4 (a) to (d), V5 |
| Convert, prep, stills, NVDEC post-processing | small | at most 0.3 | V3, V5b |
| Headroom | | 0.3 | |

Each lane reports its part against this budget, measured in a booked hold. A face option from 3.5 that breaks the face
budget is not dropped for that reason: the truth comes first, and the faces kernel work then grows until the total
fits.

V1 also records NVDEC utilization (`nvidia-smi dmon -s u`, the `dec` column), because 450 frames/s of 1080p must stay
under the decoder's ceiling.

**One slot** has no batch across videos. Its lever is batching **within** one video: `nvstreammux`'s
`max-same-source-frames` above 1. The former takes several future detector frames of the same video into one batch,
since detection does not depend on tracking, and the tracker then consumes the results in frame order. The look-ahead
is `ceil(target batch / active slots)`, capped at 4. It costs one shown frame per extra frame held.

### 3.2b Ordered steps

Each step is measured, then adopted or dropped. **Adoption rule (phase 6 of 00_plan, applied to video)**, on the 12
capture clips:

- at least +3 % frames/s at 6 **and** at 16 slots, **or** at least -10 % VRAM per slot;
- and the tracker outputs are unchanged.
  - A change that only reorders work (batching, events, threads) must give bit-identical boxes and ids. The
    replay test checks this on the capture.
  - A change that alters outputs must keep the RV6 truth rows not worse (paired bootstrap, both readings).

Every timing runs in a booked hold (section 5.4); correctness rows run in the coordinator's wave.

| # | Step | Hypothesis | Measurement | Fallback |
|---|---|---|---|---|
| V1 | **Measure first** (coordinator, VW1, after v8-track-speed merges) | none; this step sets the order of the rest | Release build, 12 capture clips, 1, 6 and 16 slots. `nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node`. Per model: mean batch = Δ`op_frame_engine_model_inference_count` / Δ`op_frame_engine_model_exec_count`, and `op_frame_engine_model_queue_seconds` per call. Host syncs and `cuEventDestroy` per frame. `gate_vram.py` per process. Results go in a 02_sources §E table, "Video profile 2". | none |
| V2a | **How much batching can win, without code** (coordinator) | Detector GPU time per frame falls from the batch-1 rate toward the batch-K rate, and the 5 ms waits disappear | V1 rerun with a scratch repository whose detector configs have no preferred sizes and a delay of 0 | sets the expected gain of V2b |
| V2b | **Cross-slot batch former** (nvstreammux pattern, lane L-e) | One call of B rows per model per batch (B = slots holding a frame) beats K single calls. **Built only if V1 and V2a show a gain of at least 3 %.** Since the card is busy (55 % detector kernels), the gain must come from GPU time per image at larger batches, or from removing the waits; V2a shows which. It also gives the batched tracker (V4b) its batch. | Mean batch near the active slots; detector GPU ms per frame; frames/s | If V2a shows no gain: keep per-video calls, and give the batched tracker its batch from L-c's phases at the analyser level. If the former fails its stub tests twice: per-video calls with V2a's video-only batcher config. |
| V3 | **Stage pipeline, fewer host waits** (lane L-e) | Since the card idles between one video's serial steps, decode-ahead and event hand-offs keep it fed | Syncs per frame; GPU busy %; frames/s at 1, 6 and 16 slots. Also adopted at +10 % on one slot (one long video is a common user case). | Keep the decode thread, keep the waits |
| V4 | **Visual tracker cost** | **(a)** lane v8-track-speed (running): parallel `track_weights`, no per-frame allocation, event tracking off. **(b)** One launch set per batch for all targets of all slots (NvDCF batch mode), lane L-d. **(c)** No frame conversion on a frame with no detector run and no live target. **(d)** Preallocated pinned read-backs. | GPU µs per DCF call against live targets: a regression gives the fixed cost and the per-target slope, from an NVTX range carrying the target count. DCF share of GPU time. Bar [P]: at most 15 % at 16 slots (43 % now). | (b) per video, as today |
| V5 | **Fixed tracker resolution** (`tracker-width`/`tracker-height` of Gst-nvtracker; lane L-d) | Feature sampling and the per-slot frame stop growing with video size (the 4K RGB frame is 25 MB) | VRAM per slot at 1080p and 4K; frames/s; RV6 rows. Read the plugin defaults with `gst-inspect-1.0 nvtracker` in the pinned image: that is documentation, not reverse engineering. | Full-resolution frame |
| V5b | **Detector input and still straight from NV12** (lane L-e, only after V2 to V5) | `nvinfer` scales from the NV12 surface; nvJPEG encodes YUV input. Dropping the full-size RGB frame saves one pass and 6 to 25 MB per slot. | Rung-1 comparison of the detector input against today's two-step path (bilinear on RGB); VRAM; frames/s; RV6 rows | Keep the RGB frame |
| V7 | **FP16 detectors** (D1 decides the object detector's switch) | DeepStream ships `nvinfer` FP16, so FP16 is the like-for-like product setting. **Faces are settled:** the RV6 rows are identical in FP16 and FP32 [E Video perf]. The object detector's FP16 rows agree with FP32 to the third digit since the race fix. | COCO mAP (D1) | FP32 for the family that fails |
| V8 | **Detector interval** | RV6 stage B (intervals 1, 2 and 4) never ran. With the visual tracker, interval 2 may hold truth at half the detector cost. | RV6 rows at intervals 1, 2 and 4. Cost is detector calls per media second (a count, as RV6 registered). | Interval 1 |
| V9 | **NvSORT or NvDCF as the default** | RV6 stage A (on DeepStream) failed NvSORT on coverage (pass or fail only, [video_trackers.md](../../research/video_trackers.md)). Ours may differ. | Our SORT and our NvDCF on the RV6 rows, plus GPU ms per frame and VRAM per slot. NvDCF at `featureImgSizeLevel` 1 against 2 as a cost arm. | NvDCF default; SORT remains a configuration |
| V10 | **VRAM per slot** (section 3.3) | The slope is what the bar compares. The named parts explain only about half of today's 69 MiB. | `gate_vram.py` at 1, 6 and 16 slots, with the slope taken over 6 to 16 slots so the second still encoder (27 MiB, made between 1 and 6 slots) does not inflate it. Lane v8-video-perf's `vram_per_slot_parts` leg is extended to every per-slot object: stream, resample weight cache (`WEIGHT_CACHE_BYTES`), input-slot leases, the stream-ordered pool's growth step, the visual tracker's scratch. | none |
| V11 | **Base VRAM** (section 3.3; lanes L-h and L-e) | Today's 3,937 MiB at one slot is the photo engine's configuration: a 2 GiB frame pool, the input arena, every session's arena planned at its config's `max_batch_size` (YOLO 32, SCRFD 64: SCRFD's FP32 arena is 36 MB per image at batch 1 [E Faces FP16]), the graphs of every size, both weight copies, and the context | Attribution at one slot, part by part: context, cuBLASLt, weights (FP16 and FP32 copies), each arena, the graphs, frame pool, input arena, encoders. Then the video-only configuration (3.3) at 1 and 16 slots. | none |

**Stream layout** (target of L-e):

- Per slot: a decode thread with NVDEC post-processing on its own stream; the frame handed on by an event.
- Per card: one prep stream for the batch former; the model sessions' runner streams; one tracker stream.
- No call ever passes a null stream (the v8-video-perf lesson). Every queue between stages is bounded.

### 3.3 VRAM budget: per slot and base (1080p, [P] unless marked)

| Item | Today [E Video perf] | Target |
|---|---|---|
| NVDEC decoder, `min_num_decode_surfaces` plus one output surface | 17 to 19 MiB | unchanged; a second output surface only if V3's decode-ahead needs it |
| Shown RGB frame | about 5 MiB (25 MB at 4K) | tracker-size frame (V5), or none beyond it (V5b) |
| Visual tracker state, 150 targets, level 2 | 6 MiB | unchanged |
| Detector inputs | one input slot per call per video | per-card batch buffers, not per slot |
| Still encoders | 27 MiB each, 2 per card (counted per card, not per slot) | unchanged |
| Not yet attributed | about 34 MiB (69 minus the second encoder's 27 spread over five slots, minus the three parts above) | attributed by V10, then cut |
| **Slope** | 69 MiB (95 at the first gate) | **at most 45 MiB [P]** at 1080p; 4K reported |

**The base.** DeepStream's process holds only the video models. Ours, as measured, holds the photo engine's whole
configuration. Two configurations matter:

- **Video-only** (what the gate compares). The engine started with only the video detectors preloaded
  (`OP_FRAME_ENGINE_PRELOAD`). The frame pool is sized from the slots (`OP_FRAME_ENGINE_POOL_MIB`: shown frames plus
  look-ahead), and so is the input arena (`OP_FRAME_ENGINE_INPUT_MIB`: one batch of inputs per model). Each video
  session's max batch is the former's largest batch, not the photo config's 32 and 64; its arena is planned at FP16,
  with the FP32 rerun split into batch-1 passes so the arena need not hold an FP32 batch. The FP32 weight copy is
  loaded on the first overflow (D8). CUDA lazy module loading stays on.
  - *Target [P]:* at most 1,500 MiB at one slot.
- **Shared** (the product: one engine per card serving photos and video). The shared parts (context, weights, pool,
  encoders) count once. The video's increment is the engine with video on, minus the same engine with video off.
  - *Reported beside the bar, not gated.*

*Recommendation:* gate P2 on the video-only configuration's **total at 1 slot and at 16 slots**, which covers base and
slope together, as DeepStream's process is measured. Report the shared increment for the product. A slope-only bar
would hide the base, which is today's larger gap. The base work is lane L-h (sessions, arenas, weights) plus L-e (pool
and arena sizes from the slots).

### 3.4 The video gate and the decision on DeepStream

The rows are run in one booked hold, on public set V only, with both arms on the same card. DeepStream runs at its
shipped settings (`interval=1`, NvDCF perf, FP16). The engine runs at its product settings; where those differ, it is
also run at DeepStream's settings, and both rows are reported.

| Row | Bar | Blocking | Notes |
|---|---|---|---|
| T1 tracker on truth | RV6, 91 clips: purity, coverage and tracks per appearance not worse than DeepStream's NvDCF arm (paired bootstrap, 10,000 resamples, seed 14), at 40 px **and** at 96 px | yes | already in 00_plan §9.3 |
| T2 detection on truth | object mAP50-95 on COCO val through the **video** prep path not worse than DeepStream's detector on the same photos; judged-face recall on RV6 not worse than DeepStream's (paired bootstrap) | yes | replaces "F1 at least 0.97 against `nvinfer`" (owner, 9 Dec); the `nvinfer` F1 is private information only |
| P1 throughput | video hours per wall hour at 1, 6 and 16 slots not worse; ABAB with a same-arm spread of at most 10 %; host load under the ceiling | yes | the timing counts only in a quiet hold |
| P2 VRAM | video-only configuration (3.3): process total at 1 slot and at 16 slots not worse (per process, `nvidia-smi`) | yes | covers base and slope |
| I1 imitation | IDF1 and switches against DeepStream's tracks | no (owner, 9 Dec: dropped) | private information only |

The decision:

- **Every blocking row passes:** lane P7.5 deletes `engine/video_engine/`, `docker/video-engine/`, the
  `video-engine-0` and `video-engine-1` compose services, the DeepStream notes in `ATTRIBUTION.md` and
  `OP_VIDEO_DETECTOR_PRECISION`. `tracker_nvdcf_perf.yml` moves to a new home. `docs/research/video_engine.md` stays
  as a dated record.
- **A blocking row fails:** DeepStream stays for now. The row goes to one lane, and the next wave reruns it.
- **The plan works until every row passes.** After two rounds on the same row, the coordinator brings the owner the
  measured cause and the next option from sections 3.2 to 3.5 (question 9). A release with a stated deficit is not an
  option.

### 3.5 Closing the face-recall gap on judged video frames

Coverage at 40 px is 0.763; judged-face detection recall is 0.85 with every resize filter [E Video perf]. Every option
below is measured **against the RV6 truth** (purity, coverage, tracks per appearance; paired bootstrap over the 91
clips, both readings) and by its cost: SCRFD passes and GPU ms per detector frame. None is measured against
DeepStream's output. A run of the 91 clips takes about 10 minutes now (564 s), so each arm is one untimed wave slot on
GPU 2. Staging follows RV6: no full factorial. F0 first, then the two most promising single options, then their best
combination.

| # | Option | Why it may help | Cost | Where |
|---|---|---|---|---|
| F0 | **Attribute the misses first** (no GPU) | For every judged face of at least 40 px that coverage misses, read the native RV6 dump and the truth (`trackers_eval.py`) and classify the miss: (i) no detection on the judged frame or the nearest detector frame (a detector miss); (ii) a detection, but no reported box on the judged frame (tracker lifecycle: probation, early termination, shadow targets not reported); (iii) a box at IoU under 0.5 (localization). Split by face size in the frame **and in the SCRFD input**, orientation and resolution. | none | `scripts/research/video/face_misses.py`, lane L-k |
| F1 | **Detector input scale** | A 40 px face in a 1920-wide frame is about 13 px in the 640 input, below SCRFD's smallest anchors at stride 8 (16 px). Input sides of 960 and 1280 give 20 and 27 px. | pixels: 2.25x and 4x SCRFD time | a scratch repository entry with larger dims (if `faces_rs` plans the shape from the config, which the lane checks, this needs no code) |
| F2 | **Tiles for small faces** (SAHI pattern) | **The photo path already tiles:** `FaceSpec.coarse`, `tile_side` and `overlap` drive `branches/faces/passes.rs` `plan_passes`; the photo plan cases use coarse 256, tile_side 1920, overlap 160. The video sets all three to 0 (`video/wiring.rs`). Arms: tile_side 1280 and 1920, overlap 64 and 160, plus the whole pass; the existing settle and NMS merge the passes. | 5 to 7 passes per detector frame, batched | settings only (lane L-k) |
| F3 | **Face threshold** | The video uses the photo threshold (`FACE_THRESHOLD`, 0.5). A face scored 0.4 is dropped before the tracker, whose own `tentativeDetectorConfidence` and probation exist for low-score boxes. Arms: 0.4 and 0.3. | none | setting (L-k) |
| F4 | **Faces every frame** (objects stay at interval 1) | Probation (`probationAge` 2) is reached sooner, and a judged frame is more often a detector frame | 2x SCRFD calls | a per-model interval (L-k) |
| F5 | **Tracker lifecycle for faces**, only if F0 finds (ii) | Probation, early termination and the reporting of shadow targets, through the documented tracker keys only | none | the tracker config (L-k) |
| F6 | **A larger SCRFD** (34G against 10G), only if F1 to F3 fall short | The SCRFD paper and the insightface model zoo report higher WIDER-hard AP for the larger models | about 3.4x FLOPs; converter and wave rows | `faces_rs` converter path; licence as for 10G |
| F7 | **Unbias the truth**, if F0 finds many real faces that match no truth box | The truth's face boxes all came from one detector run, DV14c's SCRFD proposals at score 0.5 ([video_trackers.md](../../research/video_trackers.md), Data). A face that detector missed is not in the truth at all, so "recall" partly measures agreement with that run. Add the native (and F2-tiled) proposals at the judged frames as new crops, judge them by the same two-judge and adjudicator protocol (round 3, added crops only, registered before scoring), and score both arms on the original and on the extended truth. | judge time, no GPU | question 11 |

**Adoption.** The cheapest set of options that meets or exceeds DeepStream's arm (T1, T2) on all three of:

- coverage;
- purity;
- tracks per appearance.

Then cost decides, measured in GPU ms per detector frame in the next timed hold, against the face budget of 3.2. An option that raises coverage but
lowers purity is not adopted (RV6 ranks purity first).

## 4. Detectors across YOLO families

### 4.1 Today

- **Families.** `yolors` serves YOLO26 and YOLO11, all five tasks. Lane v8-yolo-legacy is adding YOLOv8, which uses
  the DFL head and C2f like YOLO11, and YOLOv5 (an anchor head with objectness, or `yolov5u`).
- **On the GPU already:** the decode and NMS (K9, K10); the FP16 tensor-core convolutions (`convmma`); captured
  graphs for each size; an FP32 rerun of a batch whose FP16 pass overflows.
- **Precision.** FP32 is the default for YOLO and FP16 is opt-in. Faces already use `auto`.

### 4.2 Ordered steps

Adoption: at least +3 % plan-F photos/s, or at least -5 % GPU ms per batch at the preferred size. In both cases rung 2,
BI-1 and the family's rows must be unchanged. A change that alters outputs is judged by D1's accuracy bars.

| # | Step | What and how | Measurement |
|---|---|---|---|
| D0 | **Measure** (window DW1, GPU 0, about 4 holds, after v8-yolo-legacy and L-f merge) | **Native arm:** `yolors bench` (lane L-f) times graph replays with CUDA events: the median of 50 after a warm-up, at batch 1, 8, 16, 32 and 64. Models: YOLO26 n, s and m, YOLO11 s, YOLOv8 s, YOLOv5 s and su, each in FP32 and FP16. **TensorRT arm:** the same ONNX built FP16 by the `openprocessor-export:0.7.0` TensorRT and by stack A's version, timed through the TensorRT Python API with a CUDA graph and a device input (the M3 method, `scripts/research/detector_speed/trt_arm.py`). **Per-kernel table:** `nsys --cuda-graph-trace=node` for YOLO26 s and YOLOv8 s at batch 32. **Engine level:** plan F photos/s, stack B against C (section 5). | 02_sources §E, a "Detector speed" table |
| D1 | **FP16 wherever it holds parity**; `OP_FRAME_ENGINE_YOLO_PRECISION=auto` (FP16 on compute capability 8.0 and newer), as for faces | **Prerequisite:** lane v8-fp16-tol (issue #166) has merged. It owns the FP16 limits: derived from published error analysis, with fault-injection tests. D1 defines no tolerance of its own; it applies that lane's rule per family. Then the task-level family bars of 00_plan §9.3, on COCO val2017 (5,000 photos): mAP50-95 within 0.3, and photos agreeing at IoU 0.9 at least 0.98. mAP_small is reported (small boxes are where FP16 faces lost IoU); no overflow reruns on the sets. Turing (sm_75) stays FP32 (question 8). | rung 4 and D0 |
| D2 | **Batch sizes and graphs** | Preferred sizes from D0's curve: the smallest size within 5 % of the best ms per image, then its doubles up to the cap. Graph capture time and graph memory measured per preloaded model. Switch to bucketed sizes with padding (vLLM pattern) only if B5 (a warm start of at most 10 s) or VRAM fails. | load timings, ledger |
| D3 | **Batches actually formed in ingest** | Plan F at 8, 32, 64 and 128 photos in flight: mean batch and photos/s. The ingest concurrency and each detector's queue delay are set from that curve (the smallest delay whose mean batch reaches D2's knee). | engine metrics, the batch histogram (L-a) |
| D4 | **Kernels and fusion, only where D0's table points** | (1) FP16 residual stream between blocks (speakrs: 8 to 10 %). (2) Coalesced FP16 epilogue stores (owed by P2.3; 5.3 %). (3) A tile table measured on each card, persisted and keyed by layer shape, never by batch. (4) SPPF's three pools fused, and upsample plus concat written as views. (5) The fused C2PSA attention wherever its shapes allow. (6) A per-layer cuDNN arm only for a layer still more than 1.5x behind TensorRT (00_plan §5.3). | rung 2 row per kernel; D0 rerun |
| D5 | **Outputs** | Verify with nsys that only `[B,300,6]` crosses PCIe, once per batch, into pinned staging (owed by P2.4) | one nsys run |
| D6 | **Prep overlapping inference** | Event hand-off exists (P2.4b). nsys must show the next batch's prep overlapping the current graph. Time the device copy into the session input (1.2 MB per 640x640 uint8 image). Zero-copy input slots only if they win 3 %. | nsys |
| D7 | **Sessions per card** | `instance_group.count` is 2 for yolo26 and yolo11 today. Measure 1, 2 and 3 at 64 in flight, for photos/s and VRAM, and keep the fewest within the noise. | D0 hold |
| D8 | **Several models resident** (pre-labelling with custom models) | VRAM rows per family: FP16 weights, the FP32 rerun copy, the arena at max batch, and the graphs, for v5 s, v8 s, 11 s and 26 s (also m). Preload all four within the ledger. Load the FP32 copy on first overflow only if the rows show it matters (large models). Cap the max batch per model to the family budget. | ledger, NVML per process |
| D9 | **Several GPUs** | One engine per card, both listed in the serving profile (`src/services/serving_router.py`). Measure plan F scaling on GPU 0 plus GPU 2. If the router pins a model to one server, lane L-i adds a least-outstanding-requests choice per call (gRPC client-side load balancing). GPU 1 belongs to the peer project and is used only for a fit check, with its owner's all-clear. | photos/s, 1 card against 2 |

### 4.3 Detector bars

| Bar | Value |
|---|---|
| Accuracy (D1) | as above; a family that fails stays FP32 |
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
   Exclusive holds of at most 10 minutes go through `oplock.sh exclusive`.
2. **Host load.** The 1-minute load average is recorded at the start and end of every row. A row above 8 is void and
   rerun.
3. **Clocks.** `nvidia-smi -q -d CLOCK,PERFORMANCE` runs before and after each row; an active power or thermal throttle
   reason voids the row. Clocks are recorded, not locked (TensorRT's docs make no definite recommendation; locking
   needs sudo, question 7).
4. **Order and warm-up.** The order inside a hold is A B C C B A. Each stack gets 30 s of warm-up, excluded, before its
   first pass. A pass is one fixed list, the 2,000-photo pin for L1.
5. **Noise floor.** The noise floor is the same-stack spread. A difference counts only beyond twice the larger spread of
   the two stacks; a spread above 10 % voids the row.
6. **Accuracy first.** Before any speed is compared, run the 2,000-photo pin through every stack:
   - pairwise, at least 98 % of photos match (class, IoU 0.9);
   - each stack's COCO mAP within 0.3 of the others;
   - embeddings: minimum cosine 0.999 between B and C (the TensorRT-against-TensorRT floor reported beside it).
   - A stack that fails is reported as "not equal work". Its speed is never compared as equal.
7. **Evidence per row** (00_plan §10): the set and its sha256 list, hardware, driver, CUDA, image digests, commits,
   weight and plan hashes, the PTX manifest, the exact command, load, and clocks.
   - Raw rows go to `artifacts_local/native_runtime/bench3/<date>/`.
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
| B video (DeepStream) against C (L4, T1, T2, P1, P2) | DeepStream SDK EULA §3.I: "You are not permitted to disclose the results of any benchmarking or other competitive analysis relating to the SDK without the prior written permission from NVIDIA". §2.5 forbids use that would subject it to an open-source licence. The container licence 4.b forbids reverse engineering, and 4.g restricts benchmarking (as RV6 read it). | **private**; publish only with NVIDIA's written permission (question 5) |
| nsys profiles | the Nsight Systems licence restricts only comparisons with non-NVIDIA platforms | yes |

**BL-1, licence record before any stack-B figure is published** (coordinator, Haiku). Read the licence files bundled
in the exact images used and quote them in a new 02_sources §H row, with the version and date of each:

- the TensorRT licence (the SLA page and the image's bundled copy);
- the NGC Deep Learning Container licence;
- the Triton `LICENSE`;
- the CUDA EULA;
- DeepStream's `LicenseAgreement.pdf` and `LicenseAgreementContainer.pdf` from the pinned image.

Record that B's Triton image is `nvcr.io/nvidia/tritonserver` plus our model repository.

BL-1 also reviews the tracked results for any figure computed from DeepStream's output. The "F1 against `nvinfer`"
figures in 02_sources §E ("Video perf", rows 3 and the resize table) are such figures. If the licence reading counts
them as competitive analysis, they move to the private folder and the tracked row keeps only the verdict.

The owner approves before anything is published. The DeepStream video engine image is never distributed (EULA §2.5 against our AGPL images); it
already is local only.

**Asking NVIDIA (option).** The owner may ask NVIDIA for written permission to publish the DeepStream comparison. The
coordinator drafts the request in `.claude/work/` with the method, the rows and the wording, and the owner sends it.
Recommended timing: after the video gate passes, so the request carries final figures. Until then the paper publishes
native video figures alone, plus the A, B and C photo comparisons.

## 6. Lanes

### 6.1 Running lanes (do not touch their files until they merge)

v8-video-perf merged at `9edc9bdad5`, so `frame_engine/src/video/*` and `gpu_video` are free for L-k, then L-e.

| Lane | Owns | GPU |
|---|---|---|
| v8-track-speed | the `track` kernel area, `gpu_nn::kernels::track`, `gpu_nn::reference::track`, `gpu_track/src/dcf/*` | 0 |
| v8-yolo-legacy | `engine/crates/yolors/*`, `export/weights/yolo.py`, fixtures | 0 |
| v8-gate2 | tests and tooling; it has `frame_engine/src/models/wired.rs`, `frame_engine/tests/video_rig/mod.rs`, `docker/frame-engine/*` and CI staged | 0 |

### 6.2 New lanes

Every lane follows the rules of [01_lane_cards.md](01_lane_cards.md): docs first, red first, light checks only, its
own worktree and `CARGO_TARGET_DIR`, the shared `.venv`, one commit per concern, hooks on. GPU device runs are short
(at most 10 minutes, kernel and model tiers only, through `oplock.sh`). Timing happens only in the coordinator's
windows.

| Lane | Starts after | Files | Model, effort | GPU |
|---|---|---|---|---|
| **L-a** v8-sched-rows | now | `gpu_sched/src/{batcher,queue}.rs`, `gpu_runtime/src/{registry,runner,unit}.rs`, `frame_engine/src/models/{in_process,job,metrics}.rs` (`wired.rs` only after v8-gate2 merges) | Sonnet high | none |
| **L-b** v8-bench3 | now | `docker/bench/three_stacks/**`, `scripts/research/bench3/**`, `scripts/research/detector_speed/trt_arm.py`, `tests/research_scripts/test_bench3_*.py`; `frame_engine_loadgen` only if the compatibility check needs it | Sonnet medium; an Opus review of the protocol before merge | none |
| **L-c** v8-track-phases | v8-track-speed | `gpu_track/src/{sort,visual}.rs`, `gpu_track/src/dcf/{backend,cpu,mod}.rs` | Sonnet high | none |
| **L-d** v8-dcf-batch | L-c | `gpu_track/src/dcf/device.rs`, the `track` kernel area and its PTX and cubins, `gpu_nn/src/{kernels,reference}/track.rs`, tests | Sonnet high; Opus after two failures | 0 |
| **L-k** v8-face-recall | now | `scripts/research/video/face_misses.py` and its test; `frame_engine/src/video/{settings,wiring,analyser}.rs` (face input size, tiles, threshold, a per-model interval) | Sonnet high | 2, short device runs |
| **L-e** v8-video-mux | L-k, v8-gate2, L-a, L-c; built only on V2a's evidence | `frame_engine/src/video/**`, `gpu_video/src/session.rs`, `frame_engine/tests/video_*.rs`, `video_rig/` | Sonnet high; an Opus design review before merge | 2 |
| **L-f** v8-yolo-bench | v8-yolo-legacy | `yolors/src/bin/yolors.rs` (`bench`), a timing hook in `yolors/src/exec/`, tests | Sonnet medium | 0 |
| **L-g** v8-yolo-speed | window DW1 | `engine/kernels/op-nn-kernels/src/convmma/**`, `gpu_nn/src/net/cuda/{lower16,run16}.rs`, `gpu_nn/src/net/tune.rs`, `yolors/src/plan/**` | Sonnet high | 0 |
| **L-h** v8-residency | L-a, DW1 | `gpu_runtime/src/{governor*,registry.rs,weights*}`, `frame_engine/src/models/{families,device,config}.rs`, `models/*/config.pbtxt` (counts, preferred sizes), docs-site model pages | Sonnet medium | none |
| **L-i** v8-multigpu (only if D9 shows pinning) | DW1 | `src/clients/model_router.py`, `src/services/serving_router.py`, tests | Sonnet medium | none |

### 6.3 Cards

- **L-a, rows-aware batching.**
  - *Change:* a submission carries its rows, and a batch's rows never exceed `max_batch`. A job whose rows reach a
    preferred size dispatches at once (Triton counts the batch dimension). A job with more rows than `max_batch` is
    refused at submit with a typed error. Add the histogram `op_frame_engine_model_batch_rows`, the analogue of
    Triton's `batch_stats`.
  - *Tests, red first:* property tests in `gpu_sched` (rows bound, immediate dispatch, refusal, FIFO within a key);
    the metric's series in `models/metrics.rs`.
  - *Docs:* Triton batcher and statistics extension; prometheus-client histogram.
- **L-b, the three-stack bed.**
  - *Change:* compose overlays (project name, ports, GPU pin, local tags, model subset), plus an `up.sh` that refuses
    the default project name.
  - *Driver:* `run_hold.py`, for the ABAB order, the load and clock checks, the voiding rules and the evidence rows.
  - *Checks:* `accuracy_equal.py` (section 5.4 step 6) and `report.py`, which splits publishable from private output
    by row kind; no DeepStream figure ever goes to a tracked path.
  - *TensorRT arm:* `trt_arm.py`, run inside the export images.
  - *Reuse:* the deleted N0 bed, read with `git show d11634b101^:docker/frame-engine/compose.n0.yml` and
    `scripts/bench/frame_engine_bed.sh` (the lock, load gate and device guard).
  - *Tests:* the voiding rules, the order, and the publishable split on fixture rows (red first). shellcheck on
    scripts.
- **L-c, tracker in phases.** Split `SortTracker::step_with` into four steps, without changing behaviour:
  1. `predict_and_requests` (per video);
  2. `localize` over many videos (the new `BatchBackend` trait: `localize_batch(&[(VideoId, &Frame, &[Request])])`,
     `learn_batch(...)`);
  3. `associate_and_updates` (per video);
  4. `learn` over many videos.

  `CpuBackend` implements the trait. *Red-first test:* N videos batched give bit-identical results to each video alone,
  on the replay fixtures (`crossing.jsonl`, `interval.jsonl`).
- **L-d, batched visual tracker on the card.**
  - *Change:* `GpuBackend` implements `BatchBackend` with one launch set over every target of every video;
    preallocated buffers and pinned read-backs; no conversion when no target is live and no detector ran (V4c); the
    fixed tracker resolution behind a setting (V5).
  - *Tests:* device batched equals device per video, bit for bit; the tolerance rows unchanged; replay.
  - *Kernel builder:* `build`, then `check --rebuild`.
- **L-k, face recall** (section 3.5).
  - *First:* F0's attribution script, with tests on fixture dumps (red first).
  - *Then:* video settings for the existing `FaceSpec` fields (`input_size` through the model choice, `coarse`,
    `tile_side`, `overlap`, `score_min`) and a separate face-detector interval. Defaults stay as today until the wave's
    RV6 arms decide.
  - *Tests:* settings parsing and refusal; the analyser calls the planned passes on the stub `Pixels`; faces every
    frame with objects at interval 1.
  - *Owed to the wave:* the RV6 arms in section 3.5's order.
- **L-e, batch former and stage pipeline** (V2b, V3, V5b last).
  - *Threads and queues:* a decode thread per slot into a bounded frame queue (§4.2.4 pattern); a per-card former
    (round-robin, at most one frame per slot, a bounded wait).
  - *Batched calls:* batched prep into one input slice of B rows, handed off by event; one call per model with B rows.
  - *Tracker:* through L-c's phases.
  - *Video detector sessions:* the detectors run as their own sessions with a video batcher config (no preferred
    sizes, delay 0). The registry loads the same repository model under a derived id, and the weight store holds the
    weights once (identical tensor hashes; this is what Triton's two model folders would do, without the second file
    on disk).
  - *Tests, red first:* former fairness and its bounded wait; bit-identical observations against the current per-video
    path on the stub `Pixels`; cancel, drain and the refusal codes (the 18 service tests stay green); every queue
    bounded.
- **L-f, `yolors bench`.**
  - *Change:* the CLI command the docs promise, refused today: CUDA events around graph replay; batches from a list;
    precision; JSON rows carrying the evidence fields.
  - *Tests:* argument and row-schema tests on the host; device rows owed to DW1.
- **L-g, detector kernels.** D4's items, in the order D0's per-kernel table gives. Each change gets a rung-2 row with
  its planted defect, BI-1, and FP16 against FP32 rows. Read [04_kernel_lessons.md](04_kernel_lessons.md) first.
- **L-h, residency.**
  - *Change:* instance counts and preferred sizes from D2, D3 and D7; per-family VRAM rows; max batch per model capped
    by budget; the lazy FP32 copy only on D8's evidence.
  - *Video-only base (V11, 3.3):* video sessions at the former's largest batch; FP16-planned arenas with the FP32
    rerun in batch-1 passes; the FP32 weights loaded on first overflow.
  - *Test, red first:* the ledger's lease for a video session equals its FP16 plan.
  - *YOLO default:* `OP_FRAME_ENGINE_YOLO_PRECISION` becomes `auto` once D1 passes (one commit; the docs say what
    `auto` means on sm_75).
- **L-i, several GPUs.** A least-outstanding-requests choice in the model router. Tests with fake servers. API rules:
  no `asyncio.gather` fan-out in handlers.

### 6.4 Coordinator jobs, in order

| # | When | What | Card |
|---|---|---|---|
| 1 | now | brief L-a, L-b and L-k; ask the owner the section 9 questions | |
| 1b | L-k merged | wave: F0 attribution, then the RV6 arms of section 3.5 (about 10 minutes each, untimed) | 2 |
| 2 | v8-track-speed merged | wave run (replay, the video device legs), then **VW1** (V1, V2a; 2 holds) | 2 (or 0 if 2 is shared) |
| 3 | v8-yolo-legacy merged | brief L-c, L-f; then L-d | |
| 4 | L-f merged | **DW1** (D0; about 4 holds); D1 accuracy rows (COCO 5,000, untimed, in the wave) | 0 |
| 5 | L-a, L-c, L-k and v8-gate2 merged, and V2a done | brief L-e if V2a shows a gain; brief L-g and L-h from DW1's table | |
| 6 | L-d and L-e merged | wave: replay bit-identity, then RV6 91 clips in FP32 and FP16 at 16 slots (untimed; 10 to 15 minutes once the speed work holds), V7 to V9 rows | 2 |
| 7 | all of the above merged | **BW and VG windows**: the three-stack rows (section 5) and the video gate (section 3.4); BL-1; the DeepStream decision | 0 |

Merges are `--no-ff` into `int/v080`, with the guards after every merge. Files are disjoint by construction (6.1,
6.2). A lane that needs a running lane's file waits; nothing is rebased across lanes.

## 7. Code standards and how they are checked

| Standard | Applies to | Check |
|---|---|---|
| Rust (`~/.claude/rules/rust.md`, lane rule 8): fmt, clippy `-D warnings`, doc, `cargo test --locked`, `cargo deny`; no `unwrap`; `// SAFETY:` on every unsafe block; `#[expect]`; bounded queues and timeouts | L-a, L-c to L-h | the `^engine/` cargo hooks; review asks for a bound test for each new queue (L-e) |
| Layering (00_plan §4.2): no new crate edge without a row | L-c, L-d, L-e | `check-crate-layering` hook |
| Kernels: tolerance row and planted defect per kernel, blocked sums, byte-for-byte rebuild | L-d, L-g | `xtask kernels check --rebuild`; `tests/gpu` legs in the wave |
| Python: ruff, mypy, pytest `-v` with the `.venv` binaries; `python -I` on data scripts | L-b, L-i | pre-commit on touched files |
| Shell: shellcheck; bounded waits; no `pgrep -f`, no `pkill` | L-b | the shellcheck hook; review |
| Docker: `docker compose -p` always; local-only tags; no `:latest` | L-b, windows | `up.sh` refuses the default project; review |
| API (`~/.claude/rules/api.md`): thin handlers, no fan-out for speed | L-i | review |
| Docs: routes, `OP_*` names and links checked; no private names; **no DeepStream figure in a tracked file** | every lane | `check_docs_vs_code.py`, the naming-leak hook, and a coordinator grep of the diff for the private file's figures before merge |
| Tests seen red first; no relaxed bar | every lane | lane report lists each red; review |

## 8. Risks

| Risk | Response |
|---|---|
| The batch former and stage pipeline are concurrency changes to a 683-line service | stub-tested stages, bounded queues, the existing service tests kept, an Opus review before merge |
| Batching changes bits | BI-1 holds for every family [E]; bit-identity tests (L-c, L-d, L-e) |
| GPU 2 carries about 36 GB of other sessions' memory | timing on GPU 0; video correctness on GPU 2 |
| Shared host makes timings noisy | holds, load ceiling, ABAB, voiding rules |
| Stack A's protocol or TensorRT version differs | compatibility check; versions recorded as part of the stack |
| A second detector session for video costs arena VRAM | measured in P2; rows in D8 |
| FP16 loses on small boxes | mAP_small and the IoU tail reported; a family that fails stays FP32 |
| Publishing a figure the licence forbids | BL-1, the private split in `report.py`, the owner's approval |
| The face option 3.5 picks costs more than the face budget | truth first; faces kernel work (D4's list on SCRFD) grows until the budget of 3.2 holds |
| No RTX 40 or 50 card on the host (sm_89, sm_120) | the cubins exist; running them stays a release item (cloud rental, the owner decides); nothing in this plan needs it |

## 9. Owner questions (recommendation first; the plan proceeds on it)

Answered on 9 Dec: 1, 2 and 9, plus the goal of section 3 and the FP16 prerequisite of D1 (lane v8-fp16-tol).
Questions 3 to 8 and 10 to 12 proceed on their recommendation.

1. **Drop gate row 1** (IDF1 against DeepStream's own tracks) and keep it as private information. *Recommended: yes.*
   *Answered 9 Dec: yes.*
2. **Restate row 3** ("detection F1 at least 0.97 against `nvinfer`") as T2, truth rows whose bar is "not worse than
   DeepStream". *Recommended: yes.* *Answered 9 Dec: yes.*
3. **Video detector interval as a product setting**: allow 2 or 4 if the RV6 rows are not worse (V8). *Recommended:
   yes.*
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
11. **Extend the RV6 face truth** (F7) with crops proposed by a second detector (native SCRFD, tiled), judged by the
    same protocol, registered before any arm is scored. Both the original and the extended truth are reported.
    *Recommended: yes, if F0 shows real faces outside the truth.* Today every truth box came from one detector run,
    so detection "recall" partly measures agreement with that run.
12. **VRAM bar: the base too, or the slope only.** *Recommended: the base too.* P2 compares the video-only
    configuration's process total at 1 and 16 slots (3.3); the shared configuration's increment is reported beside it.

## 10. Sources

- Ours: [00_plan.md](00_plan.md) §1, §5.3, §9.3, §10; [01_lane_cards.md](01_lane_cards.md) P2.3, P2.4, P4.1, P4.2,
  P7.0 to P7.5; [02_sources.md](02_sources.md) §E; [04_kernel_lessons.md](04_kernel_lessons.md);
  [video_trackers.md](../../research/video_trackers.md) (RV6); [video_engine.md](../../research/video_engine.md);
  [PERFORMANCE.md](../../PERFORMANCE.md); code named in sections 3.1 and 4.1.
- DeepStream:
  - [Gst-nvtracker](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvtracker.html);
  - [Gst-nvstreammux (new)](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvstreammux2.html);
  - [DeepStream EULA](https://developer.nvidia.com/deepstream-eula);
  - [NVIDIA/DeepStream](https://github.com/NVIDIA/DeepStream) (licence statement, release assets).
- [NVDEC Video Decoder API Programming Guide](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvdec-video-decoder-api-prog-guide/index.html),
  §4.2.2, §4.2.4, §4.4, §4.5.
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
