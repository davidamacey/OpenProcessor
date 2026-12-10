# v0.8.0 plan 06: the video GPU pipeline

Status: **plan only; nothing here is built.** Written 9 Dec 2026 on `int/v080` at `a0f513a948` (after the merge of
lane v8-track-speed). It is an independent design for the video path. It was formed from the code, two Nsight
profiles and primary documentation first, and only then compared with
[05_video_and_detector_speed_plan.md](05_video_and_detector_speed_plan.md) and its two reviews (section 6). Where
this plan and plan 05 differ on **video**, this plan says so and gives the evidence; the coordinator picks. Plan
05's photo detector work (D0 to D9), the three-stack benchmark (its section 5) and the gate rows (its section 3.4)
are not repeated here and stay as they are.

Marks: **[E]** measured (source named), **[P]** this plan's design or arithmetic, **[U]** unknown until measured.

**No DeepStream figure appears in this file.** Every bar that compares with DeepStream is "compared privately", in
`artifacts_local/native_runtime/video_gate/RESULTS.md` (DeepStream EULA section 3.I). Facts about how DeepStream is
built come from NVIDIA's public documentation, from our own v0.7.0 configuration in `engine/video_engine/`, and
from source files in the DeepStream 9.2 image that carry `SPDX-License-Identifier: Apache-2.0`. **Nothing is ported
from those sources**, so no lane needs an Apache-2.0 notice or an `ATTRIBUTION.md` entry for them.

## 1. The job and the bar

An existing detector finds the objects and faces in the user's library. The user labels their own classes, cluster
by cluster, and trains a model. For a video that means: find objects and faces, follow each one across frames, and
save stills, so the user can search and label them.

v0.7.0 did this with DeepStream. v0.8.0 does it in the engine's own Rust code. DeepStream is deleted only when the
Rust path **meets or exceeds it on every row**: frames per second with many videos at once, the rate of one video,
GPU memory, and accuracy on the judged truth (tracks and faces). Accuracy is never traded for speed without a
measured "not worse" on the truth rows.

| Bar | Owner's target | This plan's design target [P] | Where the number comes from |
|---|---|---|---|
| 6 videos at once (also 16) | at least 450 frames/s | **at least 600 frames/s** | section 2.4: about 1.0 ms of GPU time per frame at the end of this plan, run at 60 % busy or better |
| One video | at least 200 frames/s | **at least 300 frames/s** | section 2.5: one H.264 1080p session cannot pass one NVDEC engine's rate; 300 leaves a wide margin under it |
| Memory per extra video (1080p) | at most 45 MiB | at most 45 MiB, taken as the slope from 6 to 16 videos | section 2.6 |
| Base memory, video-only configuration | at most 1,500 MiB | at most 1,500 MiB; expected lower | section 2.6 |
| Truth rows | not worse than DeepStream, compared privately | the same; and every lane that only reorders work is bit-identical | section 5 |

The owner's targets stay the pass line. The design targets are what the arithmetic below supports; if a lane's
measurement falls short of its row in section 2.4, the plan says which later lane must carry the difference.

## 2. The target architecture

### 2.1 What was measured (native figures only)

**Profile A** [E]: `fp16_s6`, lane v8-video-perf, 9 Dec, before the tracker speed-up; 10 s, 6 videos, 2,540 frames.

**Profile B** [E]: this plan, 9 Dec, `int/v080` at `a0f513a948`, GPU 2 (RTX A6000, sm_86), release build of
`frame_engine/tests/video_gate_device.rs` (`serve_clips_through_the_service`), FP16 detectors, shared host (load 22
to 40), untimed. `nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --delay=215
--duration=20`, 6 videos, the 91-clip list. The profile is kept privately as
`artifacts_local/native_runtime/video_gate/nsys/plan06_s6_after_trackspeed.nsys-rep`.

| Measure | Profile A | Profile B (today) |
|---|---|---|
| Frames per second, 6 videos | 254 | 301 under nsys; 286 without (12 clips, 6,358 frames in 22.2 s) |
| GPU kernel time per frame | 3.50 ms | **2.08 ms** |
| Share of wall time the card runs any kernel | 89 % | **61 %** |
| Mean detector batch (model calls per graph launch) | about 2.7 | 3.25 |
| Tile convolutions (`convmma_f16_t*`, `dw`, `maxblur`, pools, upsample, attention, cast) | 1.43 ms | 1.35 ms |
| First layer, `convmma_first_u8_f16` | 0.31 ms | **0.32 ms** (1.04 ms per batch) |
| Top-k, `norm_topk_chunks` + `norm_topk_merge` (+ `norm_argmax_f32`) | 0.20 ms | **0.17 ms** |
| Tracker kernels | 1.49 ms | 0.16 ms, of which `track_features_f32` 0.12 |
| `nv12_to_rgb` | 0.03 ms | 0.02 ms |
| `resample_h` + `resample_v` | 0.04 ms | 0.04 ms |
| NVDEC post-processing, nvJPEG kernels | 0.01 ms | 0.01 ms |
| `cuStreamWaitEvent` / `cuEventRecord` per frame | 98 / 55 | 60 / 42 |
| `cuEventCreate` and `cuEventDestroy` per frame | 22 each | 5.3 each; **a destroy takes 252 us on average** |
| `cuLaunchKernel` per frame | 15 | 11.5 |
| Blocking calls per frame (`cuStreamSynchronize` + D2H copies) | 6.5 | 6.2 |
| D2H bytes per frame | 0.52 MB | 0.58 MB |
| Device-to-device copies per frame | 1 of 1.23 MB | 1 of 1.23 MB |

Other facts of the same run [E]:

- The process ran about 180 s at one core before the first frame (model load; the per-size graph capture is the
  likely cause, [U] until attributed).
- Each video thread spent 1.2 to 1.7 s of the 20 s inside `cuEventDestroy` (about 4 per frame, 1.3 ms per frame of
  that thread). The count matches the tracked slice the visual tracker makes of the frame on each of its two
  calls per frame, two events each (`Lent::of`, `gpu_track/src/dcf/device.rs`); L6 confirms it by removing it.
- Each model's runner thread was inside CUDA calls less than half of the time. The runners wait for work.
- 93,842 voluntary context switches for 6,358 frames: about 15 waits per frame.
- The process used about one core in total, so the waits block; they do not spin.

**What this says.** The tracker speed-up removed 43 % of the GPU work, and throughput rose only from 250 to 286
frames/s. The card is now idle 39 % of the time. The limit is no longer GPU work: it is the way one video's steps
wait on each other.

- One thread per video does demux, decode, convert, object detector, face detector, tracker, still and send, in
  that order, and blocks at each step (`frame_engine/src/video/service.rs`, `card.rs`).
- Each detector call waits the batcher's full 5 ms for a preferred batch of 8 that fewer than 8 videos can never
  form (`models/yolo26_small_trt/config.pbtxt`, `models/scrfd_10g_bnkps_uint8/config.pbtxt`:
  `preferred_batch_size [8,16,32]`, `max_queue_delay_microseconds 5000`; `BatcherCore::poll` has no rule for an
  idle runner). Two calls per detector frame, one after the other.
- So all videos move in step: wait 5 ms, run a small batch, wait 5 ms, run a small batch, track, repeat.

Two further findings are in the kernel table. They are not in plan 05:

- The **first layer** of each detector costs 15 % of all GPU time. It is not a tensor-core kernel:
  `first_u8_entry!` (`engine/kernels/op-nn-kernels/src/common.rs`) runs one thread per output element, and every
  thread reads its 27 input bytes again and divides each by 255.
- The **top-300 selection** of YOLO26 costs 8 %. `norm_topk_merge` runs 300 serial rounds in one block per image.

### 2.2 Design in one paragraph

Each video becomes two stages joined by a small ring of shown frames. The **decode stage** runs ahead: it decodes,
converts the frame into a ring slot, writes both detector inputs with one kernel, hands them to the two models by
event (no host wait), encodes a still when one is due, and passes a ticket on. The **track stage** takes tickets in
frame order: it collects the detector answers (usually already there), steps the tracker on the frame in the ring
slot, builds windows and sends events. Detector calls from all videos, and from several future frames of the same
video, meet in the existing per-model batcher, which now sends at once when a video call is waiting. Batches form
because calls queue while the model is busy, not because anyone waits. The detectors themselves get cheaper: a
rectangular input that drops the letterbox padding, a first layer and a top-k that are rewritten, and face rows
compacted on the card. No cross-video "batch former" is built, and the tracker stays per video.

### 2.3 A frame's journey

Threads per video: `T_dec` (decode stage) and `T_trk` (track stage), both blocking threads as today's one.
Streams per video: the decoder's own (`gpu_video::session::Core::stream`, exists), `S_prep` (convert, detector
inputs) and `S_trk` (tracker). Per model: the runner's stream (exists). Per still encoder: its stream (exists, two
encoders per card).

| # | Stage | Thread, stream | Memory | Waits and events | Batched or parallel |
|---|---|---|---|---|---|
| 1 | **File to packets.** `PacketSource::next_packet` (`gpu_video/src/demux.rs`, `matroska.rs`), unchanged. | `T_dec`, host | one packet | file read | The look-ahead (stage 6) is the read-ahead: `T_dec` runs up to 8 frames ahead of `T_trk`, so a slow read does not stall tracking. A reader thread (NVDEC guide 4.4 names three threads: demux, parse and decode, map) is added only if the stage timer shows demux above 5 % of `T_dec`. |
| 2 | **Decode.** `Parser::parse`, `cuvidDecodePicture`, `cuvidMapVideoFrame` (`gpu_video/src/session.rs`), unchanged. | `T_dec`; NVDEC hardware; the decoder's stream for the post-processing | NVDEC's decode surfaces (`min_num_decode_surfaces`) and one output surface, as today | the map blocks until the picture is decoded (guide 4.2.4); then one sync of the decoder's stream (the `NvDecoder` pattern) | NVDEC is its own engine and costs no SM time. Sessions of all videos decode in parallel on the card's NVDEC engines. `ulMaxDisplayDelay` stays 0 by default (section 2.5). |
| 3 | **Convert into the ring.** `nv12_to_rgb` or `p016_to_rgb` writes the shown frame (crop and turn applied, interleaved RGB) into a free ring slot. Same pixels as today. | `T_dec`, `S_prep` | a ring slot from `FramePool` (6.2 MB at 1080p) | one sync of `S_prep`, then the sink returns and the session unmaps the surface | The frame is now ours: nothing later depends on NVDEC's surface. |
| 4 | **Detector inputs** (detector frames only, every `DETECTOR_INTERVAL + 1`-th frame). One kernel launch writes the object detector's input and the face detector's input from the ring slot, padding included (section 3, K4). | `T_dec`, `S_prep` | two slots of `InputArena` (0.74 MB each at 640 x 384) | no host wait: `S_prep.record()`, `Handoff::of(event)`, both calls submitted with `InProcess::infer_with(call, queueing, Some(handoff))`; the model's stream waits on the event on the card | The two detectors run at the same time on their own runner streams. Calls of all videos and of this video's next detector frames share batches. |
| 5 | **Still** (only on a frame the schedule marks; about one per second of media). nvJPEG from the ring slot, on one of the card's two shared encoders. | `T_dec`, the encoder's stream | the encoder's own buffers (27 MiB each, per card) | the encode's own sync | Runs while earlier frames are being tracked. The schedule depends only on media time, the detector-frame flag and earlier outcomes (`StillSchedule::due`), so `T_dec` can decide it. |
| 6 | **Ticket.** Frame time, geometry, ring slot, the two pending answers, the still. | `T_dec` to `T_trk` | | `T_dec` blocks when its look-ahead window is full (the ring has no free slot): this is the back-pressure | Window size, section 2.5. |
| 7 | **Detector answers.** `T_trk` takes the two answers of a detector frame and settles them on the host as today (`detect::settle`, `faces::settle`). | `T_trk`; the answers come from the runners | 7.2 kB per image for the object rows; the face rows shrink from 1.0 MB to at most 16 kB per image (K3) | at most one wait per detector frame, usually none because the frame was submitted several frames ago | |
| 8 | **Tracker.** `SortTracker::step_with` / `step_predict_only_with` on the ring slot: localize, associate on the host, learn (`gpu_track`). Unchanged rules. | `T_trk`, `S_trk` | filter state (6 MiB), one staging block | **one** blocking read per frame (peaks and response maps in one copy); learn is not waited for: the next frame's read on the same stream orders it | Per video, concurrent across videos on their own streams. Frame t+1's localize needs frame t's learn, so this chain is one host round trip per frame by construction (CSR-DCF: localize, then update). |
| 9 | **Windows and send.** `WindowBuilder::add_frame`, events to the gRPC stream. Unchanged. | `T_trk` | | the bounded event channel (`EVENT_QUEUE`), as today | A slow client stops `T_trk`, the ring fills, `T_dec` stops: back-pressure reaches the decoder without a new rule. |
| 10 | **Release.** The ring slot of frame t is free when the tracker step of frame t+1 has returned (or after one `S_trk` sync at the end of the stream). | `T_trk` | | none | |

Zero-copy, stated exactly:

- The decoded picture is read once, by the convert kernel, out of NVDEC's mapped output surface. No host copy of
  pixels anywhere.
- The shown frame is written once (stage 3) and read in place by the detector-input kernel, the tracker and nvJPEG.
- A detector input is written once into its arena slot. The model then copies it into its session input with one
  device-to-device copy (`Runner::copy_input_from_device`), because a captured graph reads a fixed address. This
  copy stays: 0.74 MB per image, about 6 us of GPU time. Removing it means capturing graphs per input address or
  updating graph node parameters per batch (`cudaGraphExecKernelNodeSetParams`); the gain is under 1 % [P].
- Keeping decoded frames mapped in NVDEC's own output surfaces (`ulNumOutputSurfaces` above 1) instead of the ring
  was weighed and rejected: the count is fixed when the decoder is made, so the look-ahead could not follow the
  number of active videos; the frame would stay NV12, which the tracker and nvJPEG do not read; and the saving is
  one 20 us kernel per frame.

### 2.4 GPU time per frame: the budget

All rows are GPU kernel time per video frame at 1080p, detectors on every second frame, from Profile B.
"After" is this plan's arithmetic; each lane measures its own row (section 5).

| Part | Today [E] | After [P] | Lane | Arithmetic |
|---|---|---|---|---|
| Tile convolutions, both detectors | 1.35 ms | 0.75 ms | L5, L9 | A 1920 x 1080 frame fits 640 x 360 of the 640 x 640 input: 44 % of the input is padding. A 640 x 384 input has 60 % of the pixels, so 60 % of the convolution work: 0.81 ms. Larger batches (stage 4 and the look-ahead fill 6 to 8 where today's mean is 3.25) take about a further 8 % (SCRFD measured 2.86 ms at batch 1 and 2.01 ms per image at batch 8, 02_sources section E "Faces FP16"). |
| First layer | 0.32 ms | 0.02 ms | L2, L9 | One thread per output pixel instead of per output element: 32 times fewer byte loads, no division (table), same sums. Then 60 % of the pixels. |
| Top-k and arg-max | 0.17 ms | 0.02 ms | L2 | 300 serial rounds become eight counting passes and one small sort. |
| Tracker kernels | 0.16 ms | 0.12 ms | L6 | `track_features_f32` alone is 0.12 ms because it runs twice per frame; one call when the learn region equals the localize region is a later, measured step. |
| Convert and detector inputs | 0.06 ms | 0.04 ms | L8 | Four launches (fill, fill, `resample_h`, `resample_v` twice) become one. |
| NVDEC post-processing, nvJPEG, input copies | 0.02 ms | 0.02 ms | | |
| **Total** | **2.08 ms** | **about 0.97 ms** | | |

At 0.97 ms per frame the card can carry about 1,000 frames/s. The design target of 600 needs it 60 % busy; the
owner's 450 needs 44 %. If the rectangular input (L9) were refused on a truth row, the total would be about 1.5 ms
and 600 frames/s would need a 90 % busy card; the pass line of 450 would still hold at 68 %.

What makes the card busy is the staging (L1, L4), not a kernel. Expected, lane by lane [P]:

| After lane | 6 videos | One video | Why |
|---|---|---|---|
| today | 286 [E] | 92 [E, before the tracker merge] | |
| L1 zero-wait calls | about 370 | about 170 | two 5 ms waits leave each detector frame: 10 ms of a 40 ms cycle at 6 videos, 10 ms of 21.8 ms at one |
| L4 staged pipeline | about 430 | about 300 | the card becomes the limit: 2.08 ms per frame at 90 % busy; one video batches its own future frames |
| L2 kernels | about 540 | about 330 | 1.64 ms per frame |
| L5 + L9 rectangular input, L7 face rows | 700 to 900 | 350 to 500 | about 1.0 ms per frame; one video is bound by its decoder and by one tracker round trip per frame |

### 2.5 Parallelism, batching, fairness, the look-ahead

**What runs in parallel.** The NVDEC decode of frame t+8, the detector graphs of frames t+2 to t+8 of this and
other videos, the tracker kernels of frame t, the host association of frame t, and a still encode. Today these run
one after the other on one thread.

**How batches form.** `BatcherCore` keeps Triton's semantics for photo calls. A submission gains an optional delay
of its own (`Submission::delay`; `None` means the model's `max_queue_delay`). A video call carries zero. A group
with such an item is ready at once; the runner takes every queued item of the same shape, up to the cap. While the
runner is busy with one batch the next calls queue, so batches grow with load and never by waiting. This is the
dynamic batcher's default behaviour ("will not delay when forming batches"; raise the delay only if it helps,
Triton user guide, "Delayed Batching" and "Recommended Configuration Process"). Photo calls keep the model's
configured delay and preferred sizes; a photo item that is waiting rides along in a video batch of the same shape.

**The look-ahead** (plan 05 section 3.2 has the same idea; here it is the core, not an option). Detection does not
depend on tracking, so `T_dec` may submit several future detector frames. The window is counted in detector frames
in flight per video:

```text
W = clamp(ceil(LOOKAHEAD_TARGET_BATCH / active videos), 1, MAX_DETECTOR_FRAMES_AHEAD)      (4 and 4)
frames ahead = W x (DETECTOR_INTERVAL + 1);   ring slots = frames ahead + 1
1 video: W 4, 9 slots.   2 or 3 videos: W 2, 5 slots.   4 or more: W 1, 3 slots.
```

`active videos` is read for every frame, so a video's window shrinks when others start. The window is also the
fairness rule: no video can hold more than `W` calls per model in the queue, so a photo call waits behind at most
one video batch.

**Fairness with photos.** Today every video call and every photo call use `Class::Ingest` and the one default
`FairnessKey` (`Queueing::default()`, `frame_engine/src/models/in_process.rs`). Each video gets its own key
(from its `video_ref`). `ClassQueue` rotates over keys, so a photo batch and a video batch take turns when both are
waiting, and videos take turns among themselves. Video inputs have their own shape (section 3, rectangular), so a
video batch never displaces photo rows inside a photo batch. Whether backlog videos should sit in a lower class is
owner question 2.

**Busy means queue, never fail.** A full input arena, a frame-pool cap refusal or `CallError::Overload` makes the
stage wait and retry within a bound (the hint the error carries, at most 30 s in all), then end the call with
`UNAVAILABLE` and the resume time, as a drain does. Never `INTERNAL` (e2e review item 2).

**The decoder.** `ulMaxDisplayDelay` stays 0 and the surfaces stay at the minimum. With `T_dec` running ahead, the
decode is already off the tracker's path; a display delay would only close the short gap between two pictures
inside `T_dec`, and costs decode surfaces (guide 4.1.1: "better pipelining but increases GPU memory consumption").
It is measured as an option for the one-video case (L3) and adopted only by the rule of section 5.

**The decoder's ceiling.** NVIDIA's NVDEC application note (Video Codec SDK 13.0) gives decode rates per NVDEC
engine and says one session cannot pass one engine's rate; its Ampere figures for 1080p 4:2:0 are 748 frames/s for
H.264 and 1,415 for HEVC. The RTX A6000 has two NVDEC engines (support matrix; confirm with `nvidia-smi dmon -s u`
in the first hold). So 6 videos have about 1,500 frames/s of H.264 decode available, and one H.264 video at most
about 750. Lane P7.0 measured 392 to 1,303 decoded frames/s per session on a loaded host.

### 2.6 Memory

Per extra video at 1080p, four or more videos active [P]:

| Item | Today [E] | After [P] |
|---|---|---|
| NVDEC decoder, minimum surfaces, one output surface | 17 to 19 MiB | the same |
| Shown frames | one, 5 to 6 MiB | a ring of 3 (18.6 MB); 5 slots with 2 or 3 videos active, 9 with one |
| Tracker state (150 targets, level 2) | 6 MiB | the same, plus one small staging block |
| Resample weight cache (`WEIGHT_CACHE_BYTES`), streams | up to 2 MiB | the same |
| Detector inputs | one arena slot per call | at most `W` per model, from the shared arena (not per video) |
| **Slope** | 69 MiB measured from 1 to 6 videos | **about 44 MiB** from 6 to 16 videos |

The 69 MiB measured between one and six videos is not all per-video memory: the second still encoder (27 MiB) and
the larger detector batches (arena pages touched at batch 6 that batch 1 never touched) fall in that range. The bar
is therefore the slope from 6 to 16 videos, with both encoders and full batches already present.

4K: a shown frame is 24.9 MB, so a ring of 3 is 75 MB. 4K is reported beside the bar. If it must fit, the ring can
hold NV12 (12.4 MB a frame) with one RGB frame converted just before the tracker reads it; that is a later card,
not part of this plan's lanes.

Base, video-only configuration [P]: the CUDA context and libraries, two detectors' weights, the session arenas,
the graphs, two still encoders, a frame pool and an input arena sized from the slots. Today the arena of each
session is planned for the config's `max_batch_size` (32 and 64) in FP32, and a graph is captured for every size
from 1 to that maximum at load, in both precisions. L5 plans the arena for FP16, runs the rare FP32 rerun in chunks
that fit it, and captures a graph the first time a size is used. Whether the two detector configs' `max_batch_size`
drops to 16 is owner question 4. The parts are measured one by one before any target tighter than 1,500 MiB is set.

The memory rows are measured on the real engine process with the video service on (`video/wiring.rs`), not on the
test rig, whose pool and arena sizes are its own (plan 05 review, finding 13).

## 3. The kernels

All new kernel code is cuda-oxide Rust in `engine/kernels/op-nn-kernels`, built for sm_75, 80, 86, 89, 90 and 120
by the pinned builder (`docker/kernel-builder/`). A lane commits source, launchers, references and tests; the
coordinator builds and commits PTX, cubins, manifests and embed modules in one commit (`engine/kernels/README.md`,
"Adding an area"). Read [04_kernel_lessons.md](04_kernel_lessons.md) first. Every kernel has a row in
`engine/kernels/tolerances.toml`; rows are added, never widened.

### 3.1 Existing kernels the video path uses

| Kernel | Language | Kept, changed or replaced |
|---|---|---|
| `nv12_to_rgb`, `p016_to_rgb` (`frame_engine/kernels/video.cu`) | CUDA C | replaced by K4a (same arithmetic, Rust) |
| `resample_h`, `resample_v` (`frame_engine/kernels/prep.cu`) | CUDA C | kept for photos; the video path stops using them (K4b) |
| `convmma_f16_t64x128`, `t64x64w8`, `t64x64w4`, `t64x32`, `t32x32`, `convmma_dw_f16`, `maxblur`, `maxpool5`, `upsample2`, `attn`, casts | Rust | kept; tile choice per layer is plan 05 D4, with this plan's Profile B as its first table |
| `convmma_first_u8_f16`, `conv_first_u8_f32` (`first_u8_entry!`) | Rust | changed, K1 |
| `norm_topk_chunks`, `norm_topk_merge` | Rust | replaced, K2 |
| `norm_argmax_f32`, `yolo_gather_scores_f32`, `yolo_decode_rows_f32` | Rust | kept |
| `track_features_f32`, `track_fft2_f32`, `track_respond_f32`, `track_train_f32`, `track_weights_f32`, `track_peak_f32` | Rust | kept; K5 changes only what `track_peak_f32` leaves for the read |

### 3.2 K1: the first layer (bit-identical rewrite)

- **Today.** `first_u8_entry!` launches one thread per output element (`launch_first_u8`,
  `gpu_nn/src/kernels/conv.rs`: `batch x oh x ow x oc` threads). Each thread reads 27 bytes from global memory,
  divides each (`byte / 255.0`, or `(2 x byte - 255) / 510` when centred) and adds 27 products. For a 640 x 640
  input and 32 output channels that is 3.3 million threads, 88 million byte loads and 88 million divisions per
  image, for a layer of 88 million multiply-adds.
- **Design.** One thread per output **pixel** (`batch x oh x ow`). The block copies the layer's weights
  (`27 x oc` values) into a `SharedArray` once. Each thread loads its 27 bytes once, turns each into its float
  through a 256-entry table passed from the host (the same division, done once per byte value on the host), then
  for each output channel adds the 27 products **in the order the present kernel uses** (ky, kx, c, each step an
  explicit fused multiply-add) and stores through the same activation and store. Loads fall 32 times; the
  divisions are gone; the sums and their order are unchanged.
- **Why not the tensor-core path.** Three input channels padded to a tensor-core K waste most of each `mma`; the
  layer is bound by loads, not by arithmetic.
- **Architectures.** No tensor-core instruction, so one source serves FP16 storage (`convmma_first_u8_f16`) and
  FP32 (`conv_first_u8_f32`, the sm_75 path). Check `ptxas -v`: no spills.
- **Parity.** Class `exact`: the new kernel equals the old one bit for bit. Red first: (1) an exhaustive device
  test that the table entry of every byte value, in both modes, equals what the present kernel computes (it fails
  if the host and device divisions differ, and then the table is filled on the device instead); (2) the existing
  f64 reference rows of the first layer (`gpu_nn/src/reference/conv.rs`, `gpu_nn/tests/numerics.rs`) at odd sizes,
  strides 1 and 2, 28 and 32 output channels; (3) a planted wrong tap order fails the 2^24-then-ones hand value.
- **Gain and proof.** 0.32 ms to at most 0.03 ms per frame [P]. Measured with the pattern of
  `gpu_nn/tests/gpu/track_speed.rs` (a CUDA event pair around 8 launches, median of 50) at batch 1 and 8, 640 x 640
  and 384 x 640, old against new in the same minute. Done when at least 8 times faster at batch 8.

### 3.3 K2: exact top-k by radix select

- **Today.** YOLO26's decode takes the top 300 anchors by best class score (n 8,400), then the top 300 of the
  24,000 scores of those anchors. `norm_topk_chunks` and `norm_topk_merge` each run k serial rounds of a
  block-wide maximum. One top-k call takes 0.49 ms, and a batch makes two.
- **Design.** One block per row (image). The 64-bit keys the present kernels compare (score bits, then the index
  so that the lower index wins a tie) are selected by most-significant-digit radix: eight passes of a 256-bin
  histogram in shared memory find the k-th largest key exactly; one pass compacts the k keys at or above it into
  shared memory; a bitonic sort of at most 512 keys puts them in order. Published method: Alabi, Blanchard,
  Gordon and Steinbach, "Fast k-selection algorithms for graphics processing units" (ACM JEA 17, 2012). FAISS's
  WarpSelect (Johnson, Douze, Jegou, arXiv 1702.08734, section 4) is the alternative for k up to 1,024; radix
  select is chosen because it is simpler to prove exact.
- **Why not a score threshold on the card.** The video only reads rows scored 0.25 and above, so a
  threshold-and-compact kernel would be even cheaper. It is rejected: the model's contract is the top 300, the
  photo path and the COCO rows read lower scores, and an exact kernel changes no output anywhere.
- **Architectures.** Integer work and shared memory only: every tier.
- **Parity.** Class `exact` against `gpu_nn/src/reference/select.rs` and against the old kernels on the device:
  planted ties, all-equal rows, k equal to n, n not a multiple of the block, NaN and negative scores as the present
  key builder orders them. Red first: the new entry points are missing; then a planted off-by-one in the k-th key
  must fail the tie cases.
- **Gain and proof.** 0.17 ms to at most 0.02 ms per frame [P]; the same timing method as K1. Done when both
  top-k calls together take under 60 us at batch 8.

### 3.4 K3: face rows compacted on the card

- **Today.** SCRFD's program returns every anchor of every image: 16,800 anchors x 15 floats = 1.008 MB per
  640 x 640 image, read to the host by the runner, split into nine tensors (`Heads::split`,
  `faces_rs/src/scrfd/heads.rs`), copied again into `OutputTensor` bytes (`ScrfdForward::forward`,
  `frame_engine/src/models/rows.rs`), then decoded, thresholded and suppressed on the video's thread
  (`branches/faces/scrfd.rs`). A batch of 8 is an 8 MB read on the runner's stream, between two graphs.
- **Design.** A generic kernel `norm_rows_above_f32` in a new file `norm/rows.rs`: for each image, every row whose
  key column is at or above a floor is written to `out[image][slot]` with its row index, the slot taken from an
  atomic counter per image; rows beyond the cap are counted, not written. The session reads `counts` and
  `cap x 16` floats per image (cap 256: 16 kB instead of 1 MB). The host sorts each image's rows by row index and
  runs the present decode and NMS on them (`scrfd::decode` over the kept rows). An image whose count passes the cap
  is read in full, as today. The floor is the smallest face threshold any caller of the model may use, a field of
  the model's manifest (`decode_score_floor`); a caller asking for less is refused when the plan is read.
- **Why it is exact.** Today's decode drops every anchor under the threshold before NMS. The kernel applies the
  same comparison to the same stored score, so the rows that reach NMS are the same rows.
- **Architectures.** Atomics and global memory only: every tier. FP16 sessions cast the head to FP32 before the
  output today; the kernel reads that FP32 buffer.
- **Parity.** `exact`: on the SCRFD fixtures and 64 captured frames, the detections of the compact path equal the
  full path's, box for box and score for score, FP32 and FP16; a crowd fixture above the cap takes the full path
  and is equal too. Red first: a test that asks the session for compact rows fails to compile; then a floor set
  above the caller's threshold must be refused.
- **Gain and proof.** D2H bytes per frame 0.58 MB to about 0.02 MB; the runner's read after an SCRFD batch falls
  from about 1 ms per image to tens of microseconds [P]; three host passes over 1 MB per image leave the video
  thread. Photos gain the same on every face pass. Measured as the SCRFD runner's time between two graph launches
  in the nsys profile.

### 3.5 K4: the video prep area `vprep` (new, Rust)

- **K4a `vprep_nv12_rgb_u8`, `vprep_p016_rgb_u8`.** A port of `video.cu`, with the arithmetic of
  `frame_engine/src/video/convert.rs` (`to_rgb_host` stays the reference, line for line). One change: for a frame
  turned by 90 or 270 degrees the launch grid is transposed, so the threads of a warp read along a source row
  instead of 32 different rows (e2e review item 19; portrait phone video is the common case). Parity: `exact`
  against `to_rgb_host` on the device for turns 0 to 3, NV12 and P016, odd crops (the device test the e2e review
  found missing, item 27), and equal to the old cubin on the same frames before `video.cu` is deleted.
- **K4b `vprep_letterbox_u8`.** One launch writes up to eight planar `u8` canvases from the interleaved RGB shown
  frame. Each canvas has a descriptor: destination address, height, width, row stride, the image window inside it,
  the fill value, and its weight tables (`xmin`, `xcnt`, `wx`, `ymin`, `ycnt`, `wy`: the tables `PrepKernels`
  already builds and caches for `resample_h` and `resample_v`). A thread owns one destination pixel: outside the
  window it writes the fill; inside it adds the row sums of the at most `kmax` source rows, then the column sum,
  in the order of `resample_h_body` and `resample_v_body` with explicit fused multiply-adds, rounds half to even
  and clamps, as `out_level` does. The video uses two canvases (objects: centred, fill 114, bilinear; faces: top
  left, fill 0, bilinear); face tiles, if the truth work adopts them (plan 05, F2), are further canvases of the
  same launch.
  - *Parity:* the bytes equal `memset` + `resample_h` + `resample_v` on fixtures (landscape, portrait, odd sizes,
    4K down, antialias tables with `kmax` above 2); against an f64 bilinear oracle every byte is within one level,
    with the count of differing bytes recorded in the tolerance row. Red first: the launcher is missing; then a
    planted swap of the two passes' order must fail the exact comparison on a non-square fixture.
  - *Why from RGB and not from NV12:* the tracker reads the RGB frame on every frame, so the conversion happens
    anyway; from RGB the taps are bytes and the result is bit-identical to today's input, which no NV12 variant
    can promise.
- **Architectures.** No tensor cores, every tier. Rounding half to even is written with integer arithmetic, so the
  area needs no libdevice call.
- **Gain and proof.** Per detector frame: 2 fills, 4 launches and 2 pool allocations become 1 launch; GPU time
  0.06 to about 0.04 ms per frame [P], 3 fewer launches and 4 fewer allocation calls per detector frame. This is
  under the noise of a frames-per-second row; it is adopted on kernel time and call counts from the profile, and
  because it removes the last CUDA C from the video path.

### 3.6 K5: what the tracker reads back

`track_peak_f32` already writes four floats per target. The response map is read back as complex pairs of which
only the real half is used (`gpu_track/src/dcf/device.rs`, `localize`). K5 adds the real halves behind the peaks
in one buffer (`[target][4 + n x n]`), so a frame's localize is **one** D2H copy of exactly the bytes used. Same
values, so the existing device legs hold; a planted wrong offset must fail the replay test.

### 3.7 Kernels weighed and not written

| Idea | Arithmetic | Verdict |
|---|---|---|
| Tracker features straight from NV12 | It would save `nv12_to_rgb`: 0.02 ms per frame, 1 % of today's GPU time. It would cost a conversion at each of up to 4 x 64 taps per feature cell, and new numerics in the tracker's input. | No. Revisit only for 4K, where the conversion is four times larger. |
| Detector input straight from NV12 | The RGB frame exists anyway (tracker). Saves nothing while the visual tracker is on. | No. |
| nvJPEG from YUV (`nvjpegEncodeYUV`) | Skips nvJPEG's own colour conversion, 13 us per still, one still per 30 frames. JPEG expects full-range BT.601; video is studio-range BT.709, so a matrix pass is needed anyway. | No. |
| First layer fused into the prep kernel | Saves one 0.74 MB write per image, a few microseconds; ties prep to each model's weights. | No. |
| One tracker launch set for all videos (plan 05 V4b) | Tracker kernels are 0.16 ms per frame, 8 % of GPU time, and run on per-video streams at the same time. The cost that hurts is on the host (section 4, L6), and L6 removes it without a cross-video batch. | Not now; plan 05's own bar (tracker at most 15 % of GPU time at 16 videos) decides after L6. |
| `spectra` fusion (features and FFT in one block) or the tracker chain as a captured graph | Would cut 12 launches per frame to 5, or to 2. At about 22 us a launch that is 0.15 to 0.2 ms of host time per frame. | After L6, only if launches are still above 10 % of `T_trk`'s frame time. |

## 4. Work packages

Rules for every lane (they add to [01_lane_cards.md](01_lane_cards.md)): read the cited pages for the pinned
versions first and name them in the commits; tests red first, and the report lists each red; one concern per
commit, hooks on, never `--no-verify`; the lane runs unit and contract tests, fmt, clippy `-D warnings`, the crate
layering hook and the touched files' hooks, nothing more; device runs are short (under 10 minutes), on the named
card, with the host lock the brief gives; no timing in a lane; every queue and every wait is bounded; no `unwrap`,
a `// SAFETY:` on every unsafe block; no dead code and no switch that keeps an old path alive. The coordinator
merges with `--no-ff`, builds kernels, and measures in waves (section 5).

Order: cheap and certain first. Lanes in one wave have disjoint files.

| Wave | Lanes |
|---|---|
| 1 | L1 zero-wait calls, L2 detector kernels, L3 decoder, L5 shapes, L8a prep kernels (source) |
| 2 | L4 staged pipeline (after L1), L7 face rows (after L2 and L5) |
| 3 | L6 tracker host I/O, L8b prep switch, L9 rectangular switch and face scale (all after L4; L9 also after L5) |
| 4 | L10 runner depth, only on evidence |

### L1 Zero-wait video calls (`v8-vp-nowait`; Sonnet, high; no GPU)

- **Goal.** A video's detector call never waits for a batch to fill, and each video has its own turn in the queue.
- **Files.** `engine/crates/gpu_sched/src/batcher.rs` (and `lib.rs` exports), `gpu_sched/tests/batcher.rs`;
  every constructor of `Submission` (`gpu_runtime/tests/common/mod.rs`, `gpu_runtime/tests/runner.rs`,
  `frame_engine/src/models/in_process.rs`, `frame_engine/src/models/tests.rs`);
  `frame_engine/src/models/in_process.rs` (`Queueing` gains `delay: Option<Duration>`; a public entry that takes
  owned inputs, a `Queueing` and an optional `Handoff`, so a caller can submit and collect later: today
  `InProcess::call` is `pub(crate)`); `frame_engine/src/video/card.rs` (only `run_call`: pass the video's
  `Queueing`), `frame_engine/src/video/analysers.rs` (`PixelsFactory::open` takes the request's `video_ref` for
  the key).
- **Change.** `Submission::delay`; in `BatcherCore::poll` a group's due time is the earliest of its items'
  `enqueued + delay`; nothing else changes (preferred sizes, cap, class order, expiry). Video calls: delay zero,
  `FairnessKey` from `video_ref`, `Class::Ingest`.
- **Conflict note.** Plan 05's lane L-a (rows-aware batching) owns the same files. One agent does both, or L1
  merges first. This plan does not need L-a: a video call is one row.
- **Tests, red first.** `gpu_sched`: a zero-delay item with an idle poll leaves at once with every queued item of
  its key; a photo item alone still waits its delay; a zero-delay item does not release a group of another key;
  the timer of the oldest item is unchanged. `frame_engine`: two videos' calls alternate (keys), and a call's
  class and key reach the queue.
- **Done when.** Tests green; the coordinator's wave shows the mean time from submit to dispatch of a video call
  under 0.5 ms at one video (it is 5 ms today) and frames/s by section 2.4's row.
- **Docs.** Triton user guide, dynamic batcher ("Delayed Batching", "Recommended Configuration Process").

### L2 Detector hot kernels (`v8-vp-kernels`; Sonnet, high, Opus after two failures; GPU 2, short)

- **Goal.** K1 and K2.
- **Starts after** lane v8-fp16-tol merges (it owns the FP16 rows of `tolerances.toml` and `gpu_nn/tests`).
- **Files.** `engine/kernels/op-nn-kernels/src/common.rs` (`first_u8_entry!`, `first_u8_sum`), `src/conv.rs`,
  `src/convmma/layers.rs`, `src/norm/select.rs`; `engine/crates/gpu_nn/src/kernels/conv.rs` (`launch_first_u8`),
  `gpu_nn/src/kernels/norm.rs`; `gpu_nn/src/reference/{conv,select,emulate}.rs`;
  `gpu_nn/src/net/cuda/run_heads.rs` and `heads.rs` (the two top-k calls and their scratch);
  `gpu_nn/tests/{numerics.rs,numerics_yolo.rs,exact_kernels.rs,kernel_abi.rs,kernel_entries.rs}`, new device legs
  under `gpu_nn/tests/gpu/`; `engine/kernels/manifest.toml`, `engine/kernels/tolerances.toml`. The coordinator
  commits the built outputs (`engine/kernels/manifests/*`, `engine/crates/gpu_kernels_ptx_sm{75,80,120}/ptx/*`,
  the embed module).
- **Tests and done criteria.** Sections 3.2 and 3.3. YOLO's decoded rows on the 64 reference photos are identical
  to the rows before the lane (BI-1 and the rung-3 rows of [00_plan.md](00_plan.md) section 7 hold unchanged).
- **Docs.** [04_kernel_lessons.md](04_kernel_lessons.md); the cuda-oxide book, appendix "supported features"
  (`SharedArray`, `#[launch_bounds]`); Alabi et al. 2012.

### L3 Decoder robustness and options (`v8-vp-decode`; Sonnet, medium; GPU 2, short)

- **Goal.** `gpu_video`'s session is correct on the streams the e2e review lists, and the display-delay option
  exists for measurement.
- **Files.** `engine/crates/gpu_video/src/{session.rs,ffi.rs,error.rs}`, `gpu_video/tests/nvdec_device.rs`. Not
  `demux.rs` or `matroska.rs`: the presentation-clock lane owns them (e2e review items 1, 7, 13 and 20 go there).
- **Change.**
  1. The decoder key includes the surface count, or the decoder is reconfigured (e2e item 6; NVDEC guide 4.7).
  2. A panic or a driver fault inside a parser callback is a fault of the engine, never `video_corrupt` (item 3).
  3. A picture that fails to decode is counted and the stream goes on (`cuvidGetDecodeStatus`, guide 4.2.6); the
     count reaches `DecodedFrame` so L4 can fill `FrameObs::decode_errors` (item 8).
  4. An interlaced sequence is decoded with adaptive deinterlacing (item 9; the SDK's `NvDecoder` does this).
  5. `NvdecFactory` takes a display delay (0 by default): the parser's `max_display_delay` and that many more
     decode surfaces.
- **Tests, red first.** A mid-stream sequence change with more surfaces; a sink that panics; a stream with one
  damaged picture; strictly increasing presentation times and frame count equal to sample count on B-frame clips
  (e2e item 25); with delay 2, the same frames in the same order as with delay 0.
- **Done when.** Tests green on GPU 2; the coordinator's wave has the decode-only rate of one 1080p H.264 and one
  HEVC clip at delay 0 and 2, and the decoder's memory at both. Delay 2 is adopted only if the one-video row gains
  by the rule of section 5 and the memory row still passes.
- **Docs.** NVDEC Video Decoder API Programming Guide (Video Codec SDK 13.0) 4.1.1, 4.2.2, 4.2.4, 4.2.6, 4.4, 4.7.

### L4 The staged pipeline (`v8-vp-stages`; Sonnet, high; Opus design review of the stage types before coding; GPU 2, short)

- **Goal.** Section 2.3, stages 3 to 10, with today's kernels. Output identical to today's.
- **Starts after** L1.
- **Files.** `engine/crates/frame_engine/src/video/{service.rs,analyser.rs,analysers.rs,card.rs,stills.rs,
  settings.rs,mod.rs}` and their `tests.rs`; new `video/stage.rs` (the two stages and the ticket), `video/ring.rs`
  (the ring of shown frames over `FramePool`), `video/metrics.rs` (stage timers); `sampling.rs` only to let a
  caller hold a `StillSchedule` of its own; `frame_engine/tests/{video_analyse_device.rs,video_gate_device.rs}`
  and `tests/video_rig/` (after lane v8-gate2 merges).
- **Change.**
  1. `Pixels` becomes a card side that can hold several frames: `load(frame, geometry) -> Shown` (a ring slot),
     `submit(&Shown, &DeviceCall) -> Pending` (no wait: input written on `S_prep`, event recorded, call spawned on
     the runtime through L1's entry), `Pending::wait`, `encode_jpeg(&Shown)`, and the tracker's frame view made
     from a `Shown`. The stub in `analyser/tests.rs` follows.
  2. `service.rs`: `Run` splits. The decode stage is the `FrameSink`: it owns the detector-frame counter, a
     `StillSchedule` and the look-ahead rule of section 2.5 (`LOOKAHEAD_TARGET_BATCH`, `MAX_DETECTOR_FRAMES_AHEAD`
     in `settings.rs`), and sends tickets. The track stage owns `SortTracker`, the visual tracker and
     `WindowBuilder`. `WindowBuilder::wants_still` must agree with the ticket; a disagreement ends the call as a
     fault.
  3. The object and face calls of a frame are submitted together, objects first.
  4. Slot release by the rule of stage 10. Drop order: tracker backend, then ring, then streams.
  5. Busy handling of section 2.5; `decode_errors` from L3 when it has merged.
  6. Stage timers as histograms (`decode`, `convert`, `inputs`, `still`, `answers`, `track`, `send`) and the
     counters the windows already carry, printed by `serve_clips_through_the_service` at its end.
- **Tests, red first.** On the stub: the observations and events of a scripted clip equal the present path's,
  byte for byte, at windows of 1, 2 and 4 (this is the bit-identity proof for a reorder-only lane); the decode
  stage never holds more than its window (bound test); a cancel, a drain, a client that stops reading and a fault
  in each stage free every slot and pending call (the 18 service tests stay green); a still is the frame whose
  boxes it carries; the window follows the count of active videos. On the device: `video_analyse_device` dumps
  equal before and after on the 12 capture clips.
- **Done when.** Tests green; in the wave's profile the card is at least 85 % busy at 6 videos, blocking calls on
  `T_trk` are at most 3 per frame, and frames/s meet section 2.4's row.
- **Docs.** CUDA Programming Guide 2.5 (streams, `cudaStreamWaitEvent`); NVDEC guide 4.4; the sibling's window
  pipeline (`ot-whisper/src/pipeline/{mod,queue,order}.rs`, branch `release/v0.8.0`: bounded source, results back
  in order) as the pattern for ordered results.

### L5 Shapes: rectangular inputs, lazy graphs, FP16-sized arenas (`v8-vp-shapes`; Sonnet, high; GPU 2, short)

- **Goal.** One loaded detector serves more than one input shape, captures a graph when a size is first used, and
  plans its arena for FP16.
- **Files.** `engine/crates/gpu_nn/src/net/cuda/{graph.rs,graph/device_input.rs,dual.rs,run/device_input.rs}`;
  `yolors/src/exec/**`; `faces_rs/src/exec/**`, `faces_rs/src/scrfd/graph.rs`;
  `frame_engine/src/models/{wired.rs,yolo.rs,faces.rs,rows.rs,device.rs}`;
  `frame_engine/src/branches/{detect.rs,faces/mod.rs,faces/passes.rs}` (new rectangular canvases beside the square
  ones; no caller changes); tests in those crates.
- **Change.**
  1. A session holds programs by input shape (`[3, h, w]`, both multiples of the largest stride, the longer side
     equal to the manifest's side). `yolors::arch::lower(spec, hw)` and `scrfd::lower` already take the size;
     `expect_total` accepts the bytes of any resident shape; `ShapeKey` already separates batches by shape.
  2. `PerBatch` captures the graph of a batch size on its first use (the eager run it does before a capture is
     that first batch). The FP32 graphs of an FP16 session are captured on the first overflow rerun.
  3. At most four shapes resident per model, least recently used out, never one in use. A fifth shape is served
     by the square input.
  4. The arena is planned for FP16 at the largest resident shape and batch; an FP32 rerun runs in chunks that fit.
  5. `detect::canvas_rect` and the faces' `whole_pass_rect`: the same scale and resample window as the square
     canvas, in a canvas cut to the next multiple of 32. The picture's pixels in the input are therefore the same
     bytes as today's; only the padding differs.
- **Tests, red first.** A program lowered at 384 x 640 and 640 x 384 matches ONNX Runtime CPU on the
  dynamic-shape ONNX of the same weights (rung 3 bars of [00_plan.md](00_plan.md) section 7), YOLO26 s and
  SCRFD 10G; batch 1 equals batch 8 bit for bit at each shape; a fifth shape falls back; an FP16 overflow at a
  rectangular shape is rerun in FP32 and equal to the FP32 session; the lease of a session equals its FP16 plan;
  the content rows of a rectangular canvas equal the same rows of the square one.
- **Done when.** Tests green; the wave shows the time from process start to the first frame under 15 s in the rig
  (about 180 s today) and the session arenas' device bytes per model.
- **Docs.** Ultralytics docs, predict mode ("By default, predict uses rect=True"; "scaled to fit inside `imgsz`
  and padded only to the nearest stride multiple") and `LetterBox` (`auto`); SCRFD paper (figures at 640 x 480);
  CUDA Programming Guide 4.2 (graphs: capture, fixed addresses).

### L6 Tracker host I/O (`v8-vp-trackio`; Sonnet, high; GPU 2, short)

- **Goal.** The visual tracker costs `T_trk` one blocking read per frame and no event bookkeeping.
- **Starts after** L4 (the ring makes a frame immutable while the tracker may read it; e2e review item 5 is the
  hazard this order avoids).
- **Files.** `engine/crates/gpu_track/src/dcf/{device.rs,backend.rs}`; `gpu_nn/src/kernels/track.rs`;
  `engine/kernels/op-nn-kernels/src/track/peak.rs` (K5) with its reference and tests; one call site in
  `frame_engine/src/video/analyser.rs` (the flush at the end of a stream).
- **Change.**
  1. No tracked slice per call: the frame and the pool buffers reach the kernels as raw device addresses with
     checked lengths, through launchers in `gpu_nn::kernels::track` that take addresses. Everything the backend
     touches is on `S_trk`, and a stream runs its work in order (CUDA Programming Guide 2.5.2), so no event is
     needed. This removes about 4 event creates and destroys and about 100 event calls per frame without the
     context-wide switch lane v8-track-speed rightly refused.
  2. One upload per call: boxes, slots and rates in one block of `gpu_runtime::PinnedPool`, one copy.
  3. One read per frame: K5's buffer into a pinned block.
  4. `learn` no longer ends with a stream sync. `VisualBackend` gains `flush`, which the analyser calls when a
     learn is pending and the next step issues no read, and at the end of the stream.
- **Tests, red first.** The replay fixtures (`crossing.jsonl`, `interval.jsonl`) and the device legs give the same
  results as before the lane; a test with a frame freed right after `learn` without `flush` must fail under the
  debug guard that poisons a released slot; no allocation and no event create in a steady-state frame (counted
  through the backend's own counters).
- **Done when.** Tests green; the wave's profile shows `cuEventDestroy` under 0.2 per frame, blocking calls of
  `T_trk` at most 2 per detector frame and 1 per other frame, and `T_trk`'s time in CUDA calls under 0.3 ms per
  frame (about 2 ms today).
- **Docs.** cudarc 0.19 `driver::safe::core` (what a tracked slice records; `disable_event_tracking` and why it
  is not used); CUDA Best Practices Guide 10.1 (one large transfer instead of several small; pinned memory).

### L7 Face rows on the card (`v8-vp-facerows`; Sonnet, high; GPU 2, short)

- **Goal.** K3, for video and photos.
- **Starts after** L2 (the `norm` area) and L5 (the SCRFD session and `rows.rs`).
- **Files.** new `engine/kernels/op-nn-kernels/src/norm/rows.rs` and its registration; `gpu_nn/src/kernels/norm.rs`,
  `gpu_nn/src/reference/select.rs`; `faces_rs/src/scrfd/{graph.rs,heads.rs}`, `faces_rs/src/manifest.rs`
  (`decode_score_floor`); `export/weights/` only where the SCRFD manifest is written;
  `frame_engine/src/models/rows.rs`; `frame_engine/src/branches/faces/{scrfd.rs,mod.rs}`; tests; the tolerance and
  manifest rows.
- **Tests and done criteria.** Section 3.4. `MAX_FACES` in `video/wiring.rs` goes to 300 in L9, not here.

### L8 Video prep kernels in Rust (`v8-vp-prep`; Sonnet, high; GPU 2, short)

- **L8a (wave 1), source only.** New area `vprep`: `engine/kernels/op-nn-kernels/src/vprep/` (K4a, K4b), the
  feature in its `Cargo.toml`, `src/lib.rs`, `engine/xtask/src/kernels/projects.rs`, manifest and tolerance rows;
  `gpu_nn/src/kernels/vprep.rs` and its registration in `gpu_nn/src/kernels.rs`; `gpu_nn/src/reference/vprep.rs`;
  `gpu_nn/tests/numerics_vprep.rs`, `gpu_nn/tests/gpu/vprep.rs`.
- **L8b (wave 3, after L4).** `frame_engine/src/video/{kernel.rs,card.rs}` call the new launchers through the
  `NnRuntime` the card already opens for the tracker; `frame_engine/kernels/video.cu`, its entry in
  `engine/kernels/frame_cubins.toml` and `frame_engine_cubins::VIDEO` are deleted in the same commit.
- **Tests and done criteria.** Section 3.5; the device dumps of the 12 capture clips are equal before and after
  L8b.

### L9 Rectangular switch and face input scale (`v8-vp-rect`; Sonnet, high; coordinator runs the arms)

- **Goal.** The video uses rectangular detector inputs, and the face input's size is chosen on the truth.
- **Starts after** L4 and L5 (and L8b if it has merged).
- **Files.** `frame_engine/src/video/{analyser.rs,wiring.rs,settings.rs}` and tests;
  `frame_engine/tests/video_gate_device.rs` (an override of the face side for the arms, like the present
  `OP_GATE_OBJECT_FILTER`).
- **Change.** `object_canvas` uses `detect::canvas_rect`; the face call uses the rectangular whole pass;
  `MAX_FACES` 300, as v0.7.0's `topk` (e2e review item 12). The face input's longer side is a constant decided by
  the arms below.
- **Arms, in the coordinator's wave (91 clips, untimed, about 10 minutes each; then one timed hold).**

  | Arm | Object input | Face input | Face cost against today [P] |
  |---|---|---|---|
  | R0 (today) | 640 x 640 | 640 x 640 | 1.00 |
  | R1 | 640 x 384 | 640 x 384 | 0.60 |
  | R2 | 640 x 384 | 960 x 544 | 1.28 |
  | R3, only if R2 gains coverage | 640 x 384 | 1280 x 736 | 2.30 |

  A 40 px face in a 1920-wide frame is 13 px in a 640-wide input, under SCRFD's smallest anchor (16 px at stride
  8), and 20 px in a 960-wide one. The rectangular input pays for most of that: R2's two detectors together cost
  about the same GPU time as today's.
- **Adoption.** R1 replaces R0 if the truth rows are not worse (section 5.3). R2 replaces R1 if coverage is
  better beyond the bootstrap interval, purity is not worse, and the 6-video row still meets the design target.
  The 4K slice of set V is run with bilinear and with antialias tables for both (e2e review item 11).
- **Done when.** The arms' rows are in 02_sources section E and the constants are set from them.

### L10 Runner depth two (`v8-vp-runner2`; only on evidence)

- **Trigger.** After waves 1 to 3, the profile shows a model's stream idle more than 5 % of the time while its
  queue holds calls (the gap between one batch's read and the next batch's graph launch).
- **Change.** The runner enqueues the next batch (input copies and graph launch) before it waits for the current
  batch's outputs; outputs go to pinned blocks; an overflow rerun gathers its inputs again from the calls' slots.
  Stream order keeps the session's fixed buffers safe (CUDA Programming Guide 2.5.2).
- **Files.** `gpu_runtime/src/{runner.rs,unit.rs}`, `gpu_nn/src/net/cuda/{run.rs,graph/device_input.rs}`,
  `frame_engine/src/models/wired.rs`.
- **Expected.** Up to the idle share measured, and no more [U].

### Not in these lanes, with the reason

- The presentation clock, `stsz` bound, Matroska header stripping and Cues seek: `gpu_video/src/{demux,matroska}.rs`,
  the clock lane's files (e2e review items 1, 7, 13, 20).
- Tracker rules (e2e review items 4 and 10; plan 05 V8, V9) and the face options F0, F3 to F7 of plan 05 section
  3.5: they change what is tracked, not how fast; plan 05 and lane L-k own them. Item 4 (track expiry against the
  detector interval) must be fixed before any interval arm.
- FP16 as the object detector's default (`OP_FRAME_ENGINE_YOLO_PRECISION`): plan 05 D1. Every figure in this plan
  assumes FP16 detectors on sm_80 and newer. On sm_75 the tensor-core path does not exist and both detectors run
  the FP32 kernels; the video targets are not claimed there.
- Tile choice per convolution and the other items of plan 05 D4: plan 05's lane L-g, started from Profile B's
  table (1.35 ms per frame is in the tile kernels; after this plan they are three quarters of all GPU time).

## 5. Measuring and adopting

### 5.1 Tools

- **Frames per second and memory:** the kept private harness
  (`artifacts_local/native_runtime/video_gate/perf_harness/`: `build.sh`, `ab.sh`) and
  `scripts/research/video/gate_vram.py`; rows at 1, 6 and 16 videos.
- **Where GPU time goes:** `nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none
  --delay=<load time> --duration=20` around `serve_clips_through_the_service` on the 91-clip list, then
  `nsys export --type sqlite` and three queries: kernel time by name divided by the count of convert launches
  (frames); the union of kernel intervals over the window (busy share); CUDA calls by name per frame and per
  thread. `--cuda-graph-trace=node` is required, or graphed kernels are invisible (Nsight Systems User Guide, CLI
  options; it adds overhead, so frames/s are never read from a profiled run).
- **Stages on the host:** L4's stage timers. NVTX ranges are optional: if a lane adds them they are feature-gated
  and named after the same stages.
- **One kernel:** `ncu --kernel-name <name> --launch-skip 200 --launch-count 20` on the gate binary for occupancy
  and memory throughput (Nsight Compute CLI 5.4.4; Profiling Guide, "Occupancy", "Speed Of Light"); and the
  event-pair timing test of `gpu_nn/tests/gpu/track_speed.rs` for before and after.
- **Truth:** `scripts/research/video/video_gate.py` and `trackers_eval.py` on the 91 clips (purity, coverage,
  tracks per appearance; paired bootstrap over clips, 10,000 resamples, seed 14; both face-size readings);
  detector recall at the judged frames (`detect_at_judged_frames`); COCO val2017 through the video prep path for
  the object detector.
- **Decoder:** `nvidia-smi dmon -s u` (the `dec` column) during the 6- and 16-video rows.

### 5.2 Timing protocol

A and B are two binaries built once each (before and after a wave), copied under their own process names. In one
booked hold, on one card: A B A B, at 1, 6 and 16 videos, the same clip list, a 30 s warm-up before each arm's
first pass, load recorded at the start and end of every pass. A pass is void when the 1-minute load is above the
hold's ceiling or a throttle reason is active (plan 05 section 5.4).

### 5.3 Adoption rules

- **A lane that only reorders work** (L1, L3 at delay 0, L4, L6, L8, L10) must give identical boxes, ids, stills
  and windows on the capture clips. That is a test, not a measurement.
- **A lane that replaces a kernel with an exact one** (L2, L7, K4, K5) must pass its `exact` rows.
- **A lane that changes detector inputs** (L9, and L3's deinterlacing on interlaced clips) must keep every truth
  row not worse: the 95 % bootstrap interval of (new minus old) must not lie wholly on the worse side, on purity,
  coverage and tracks per appearance, at 40 px and at 96 px; COCO mAP50-95 within 0.3.
- **Speed.** The same-arm spread of this host has reached 10 %. So:
  - a gain is claimed on frames/s only when both B passes beat both A passes and the gain is more than twice the
    larger same-arm spread;
  - a smaller gain is claimed only on a measure that does not move with host load: GPU kernel time per frame,
    CUDA calls per frame, bytes copied per frame, or MiB. These repeat within about 2 % between profiles of the
    same binary (to be confirmed by profiling A twice in the first hold);
  - a change with neither is not adopted.
- **Tolerances** are never widened to pass. A truth row that gets worse stops the lane's change; the arm table of
  L9 says which smaller change is tried next.

### 5.4 The waves

| After wave | Correctness (wave run, untimed, GPU 2) | Timed hold |
|---|---|---|
| 1 | L1: service tests; L2: kernel rows, YOLO rows identical; L3: device tests; L5: rung-3 rows at the new shapes | 1, 6, 16 videos, A = today, B = wave 1; profile of B |
| 2 | L4: dumps equal on the 12 clips, then the 91 clips' truth rows (must equal wave 1's exactly); L7: detections equal | the same; profile; busy share and blocking calls per frame |
| 3 | L6, L8b: dumps equal; L9: arms R0 to R2 on the 91 clips and COCO | the same; then the memory rows on the real engine at 1, 6, 16 videos, 1080p and 4K |
| 4 | L10 if triggered | one hold |

The gate against DeepStream (plan 05 section 3.4) runs after wave 3, privately.

## 6. Plan 05 and the two reviews, item by item

### 6.1 Plan 05 (video sections)

| Plan 05 | This plan | Why |
|---|---|---|
| Targets 450 / 200 frames/s, 45 MiB, 1,500 MiB (3.2) | kept as the pass line; design targets 600 / 300 | Profile B: the card is 61 % busy at 301 frames/s, and 1.1 ms of the 2.08 ms per frame has a named, exact fix |
| Budget in GPU ms per frame (3.2) | **agree**, and used as the adoption measure | it does not move with host load |
| V1 measure first, then order the steps | **done here** (Profile B); the order is set | the measurement changed the picture: the card is no longer the limit |
| V2a, a scratch repository with delay 0 and no preferred sizes | **replaced** by a delay per call (L1) | the photo path keeps its config; no second copy of a model's settings |
| V2b, a cross-video batch former on the `nvstreammux` pattern (at most one frame per video, a bounded wait), built if V2a shows a gain | **not built** | The measured problem is videos moving in step and waiting. A former makes the step explicit and adds its own wait. The per-model batcher already merges calls of all videos; with zero-wait calls and a look-ahead it stays full without a second batching layer. DeepStream needs the mux because its elements exchange batch buffers; this engine has a queue per model. The review's finding 2 shows what the former would drag in (new `Pixels` shape, registry and repository files, a circular wait with L-h). |
| Video detectors as their own sessions under a derived id (L-e) | **not built** | a second arena and graph set for the same weights; the delay per call does the job |
| V3, decode thread and event hand-offs, "adopted at +10 % on one video" | **agree, and it is the core** (L4), unconditional | it is what makes the card busy; plan 05 ranks it behind the former |
| Look-ahead within one video, capped at 4 (3.2) | **agree**; made a rule that follows the number of active videos | the same cap; the ring's size follows from it |
| V4a tracker kernels and allocations | done by lane v8-track-speed | |
| V4b one tracker launch set for all videos; L-c phases, L-d batch backend | **not now** | tracker kernels are 8 % of GPU time; the host cost is the per-call tracked slice and the reads, fixed in L6 with no change to `SortTracker`; plan 05's own 15 % bar decides later |
| V4c no conversion when no target is live and no detector ran | **agree**, falls out of L4 (the track stage asks for no kernel then; the convert stays because a later frame's still or tracker may need the slot: 0.02 ms) | |
| V4d preallocated pinned read-backs | **agree** (L6, K5) | |
| V5 fixed tracker resolution | **later, for 4K memory only** | it changes the tracker's input; it needs truth rows; at 1080p the ring fits the 45 MiB bar without it. Our v0.7.0 pipeline left `tracker-width` and `tracker-height` at the plugin's defaults, so DeepStream's tracker did read a scaled frame; that is a fact for the private comparison, not a reason to copy it blind |
| V5b detector input and still straight from NV12 | **mostly no** (3.7) | 0.02 ms per frame; the RGB frame is needed by the tracker anyway; nvJPEG's YUV input is not a free pass-through |
| V7 FP16 detectors | **agree**; a prerequisite | |
| V8 interval, V9 SORT against NvDCF | unchanged, plan 05's | after e2e item 4 is fixed |
| V10, V11 memory attribution, video-only base | **agree**; L5 adds lazy graphs and FP16 arenas; the slope is taken from 6 to 16 videos | the 180 s start and the per-size graphs were not in plan 05 |
| Decoder: minimum surfaces, no display delay by default | **agree**; the delay is a measured option (L3) | |
| Stream layout: one prep stream and one tracker stream per card | **differ**: `S_prep` and `S_trk` per video | per-video streams let videos overlap on the card and keep each video's order by stream order alone |
| Face options F1 (input scale) and F2 (tiles) | F1 becomes arms R2 and R3, at 60 % of the cost plan 05 assumed, because the input is rectangular; F2 stays plan 05's, and K4b writes its canvases in the same launch | |
| Adoption at +3 % frames/s | **differ** (5.3) | below the 10 % spread the same plan allows; the review's finding 5 |
| Not in plan 05 at all | rectangular inputs; the first-layer and top-k kernels (23 % of GPU time); the 1 MB face read per image; stills decided in the decode stage; a fairness key per video; lazy graphs | found in Profile B and in the code |

### 6.2 The independent review of plan 05 (`.claude/tmp/v8_plan05_review.md`)

| Finding | This plan |
|---|---|
| 1 DeepStream-derived figures in tracked files | agree; not this plan's files; this plan carries none, and its base target is the owner's, with the parts to be measured natively (2.6) |
| 2, 3, 10 the former lane and the batched tracker are not executable as carded and not disjoint | agree; this plan removes both from the video path, which also removes the findings |
| 5 adoption below the noise floor | agree; section 5.3 |
| 6 kernel lanes must not run the builder; generated files must be listed; FP16 tolerance lane | agree; L2, L7, L8 say so |
| 7 no instrumentation for the first measurement | agree; the first measurement was made with nsys alone (2.1), and L4 adds stage timers |
| 13 rig against product for memory | agree; 2.6 |
| 16 timing card inconsistent | the lanes' device runs are on GPU 2; timed holds are the coordinator's, on one card for both arms |
| 18 no `gst-inspect` of DeepStream plugins | agree; nothing here needs it |
| 20 colliding step names | lanes are named for what they do; codes are L1 to L10 only |
| 4, 8, 9, 11, 12, 14, 15, 17, 19, 21 to 31 | about plan 05's photo, benchmark and settings lanes; not changed by this plan. Note for 14: this plan's batch figure is model calls per graph launch, which equals rows while a video call is one row |

### 6.3 The end-to-end code review (`.claude/tmp/v8_video_e2e_review.md`)

| Item | This plan |
|---|---|
| 1 presentation clock | agree it comes first for the truth rows; the clock lane's; no stage of this plan changes a frame's time |
| 2 busy engine ends a video; shared queue | agree; L1 (key), L4 (wait, retry, `UNAVAILABLE`) |
| 3 panic reported as `video_corrupt` | agree; L3, and L4 for a panic in either stage thread |
| 4 expiry against the interval | agree; not this plan's; before any interval arm |
| 5 frame reuse depends on the tracker's final sync | agree; solved by structure: frames live in ring slots and L6 removes the sync only after L4 |
| 6 same-size sequence with more surfaces | agree; L3 |
| 7, 13, 20 demuxer | agree; the clock lane's files |
| 8 decode errors refuse the video | agree; L3 and L4 |
| 9 interlaced video | agree; L3, judged as an input change |
| 10 lost targets reported on skipped frames | agree; plan 05's tracker lane |
| 11 4K downscale without antialias | agree it is unmeasured; an arm of L9; K4b takes either table |
| 12 face cap 100 | agree; L9 |
| 14 two full batcher waits per detector frame | agree, and measured: the card is 39 % idle; L1 and L4 |
| 15 about 10 host waits per detector frame | agree; counted as 6.2 blocking calls per frame plus about 100 event calls; L4 and L6 |
| 16 a display delay of 2 to 4 as the cheaper decode-ahead | **differ in part**: it pipelines NVDEC but leaves the analysis serial behind it, and it costs surfaces per video; the decode stage does more for one ring slot. Kept as a measured option (L3) |
| 17 complex response maps read back | agree; K5. Computing the similarities on the card is not taken: the detections are on the host |
| 18 allocations per frame in the tracker | done by lane v8-track-speed; the remaining tracked slice per call is L6 |
| 19 rotated frames read uncoalesced | agree; K4a |
| 21, 22 status precision, colour siting and `colr` | not this plan's; P7.5 and the clock lane |
| 23 still failures silent; a panic loses an encoder | agree; L4 (`card.rs` `Shelf`) |
| 24 the fill writes the whole slot | agree; K4b writes each byte once |
| 25 to 28 missing tests | 25 in L3; 27 in L8; 28 with each item's lane; 26 the clock lane |

## 7. Risks and owner questions

| Risk | Response |
|---|---|
| The rectangular input changes a truth row | arms R0 and R1 are the measurement; the picture's pixels are the same bytes and only padding differs; if R1 fails, the square input stays and the pass line of 450 still holds at a 68 % busy card (2.4) |
| The staged pipeline is a concurrency change to the service | stub-tested stages with bit-identity against the present path, bounded ring, the 18 service tests kept, an Opus review of the stage types before coding |
| The gains of section 2.4 are arithmetic from one profile on a shared host | each lane has its own measured row; kernel time per frame repeats where frames/s do not; the profile is kept |
| Lazy graph capture makes the first batch of a size slow | one eager run per size and shape, tens of milliseconds, once per process; the start falls from minutes to seconds |
| More shapes mean more programs and graphs | at most four per model, least recently used out; the square input is the fallback |
| `T_dec` and `T_trk` double the threads per video | 32 threads at 16 videos, all blocking, none spinning (the process used one core in Profile B) |
| A wider face input (R2) raises GPU time | adopted only if the 6-video row still meets the design target; otherwise R1 |
| The first-layer table differs from the device's division in some byte | the exhaustive test of K1 finds it; the table is then filled on the device once at load |
| GPU 2 is shared | correctness on GPU 2; timing in booked holds only |
| The memory slope (about 44 MiB) is within 1 MiB of its bar | the parts are measured one by one on the real engine after wave 3; if the slope fails, the look-ahead frames are held as NV12 (3.1 MB each) with one RGB frame for the tracker, the same card as the 4K note in 2.6 |
| sm_89 and sm_120 cards are not on this host | the cubins are built; running them stays a release item, as in plan 05 |

Owner questions (the recommendation is first; the plan proceeds on it):

1. **Design targets of 600 frames/s at 6 videos and 300 for one video**, with 450 and 200 kept as the pass line.
   *Recommended: yes.*
2. **Backlog videos against photo ingest.** *Recommended: the same class as photos (`Class::Ingest`), one
   fairness key per video, so photo and video batches take turns and each video's look-ahead bounds its share.*
   The other choice is `Class::Background` for backlog videos; priority is strict today, so that needs the
   minimum share for lower classes that the sibling's queue has and ours dropped, ported first.
3. **Rectangular detector inputs for video**, adopted if the truth rows are not worse. *Recommended: yes.* The
   photo path keeps its square canvas until plan 05's detector rows ask the same question for photos.
4. **`max_batch_size` 16 for the two video detectors' configs** (32 and 64 today), if plan 05's photo rows show no
   loss. *Recommended: yes; it bounds the arenas and the base memory.*
5. **A face input of 960 x 544** if arm R2 gains coverage and the speed target still holds. *Recommended: yes.*
6. **4K memory**: report it beside the 1080p bar now, and card the NV12 ring only if 4K libraries need 16 slots.
   *Recommended: yes.*

## 8. Sources

Quotes were fetched on 9 Dec 2026. An item marked (unverified) was not found in the fetched text and must be
checked by the lane that relies on it.

**NVIDIA Video Codec SDK 13.0**

- NVDEC Video Decoder API Programming Guide,
  <https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvdec-video-decoder-api-prog-guide/index.html>:
  4.1.1 (`ulMaxDisplayDelay`: "Using a higher number ensures better pipelining but increases GPU memory
  consumption"; the sequence callback's return value sets the decode surfaces); 4.2.2 (`ulNumDecodeSurfaces`,
  minimum from `min_num_decode_surfaces`; `ulNumOutputSurfaces`: "the maximum number of output surfaces that the
  client will simultaneously map"); 4.2.4 ("cuvidMapVideoFrame() is a blocking call as it waits for decoding to
  complete"; it post-processes and copies to the output surface); 4.2.6 (`cuvidGetDecodeStatus`); 4.4 (three
  threads: demux, parse and decode, map; "allocate minimum number of CUDA contexts and share it across sessions");
  4.7 (reconfigure).
- Header comments, `nvcuvid.h` as in FFmpeg `nv-codec-headers` (`dynlink_nvcuvid.h`, `dynlink_cuviddec.h`):
  `ulMaxDisplayDelay` "0=no delay (recommended values: 2..4)"; `CUVIDPROCPARAMS::output_stream`.
- NVDEC Application Note,
  <https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvdec-application-note/index.html>: rates are
  "given per NVDEC engine"; "performance with a single decoding session cannot exceed performance per NVDEC";
  Ampere, 1080p 4:2:0: H.264 748 frames/s, HEVC 1,415.
- Video Encode and Decode GPU Support Matrix,
  <https://developer.nvidia.com/video-encode-and-decode-gpu-support-matrix-new>: RTX A6000, two NVDEC engines
  (read through a summary; confirm on the card).

**CUDA 13.5**

- CUDA Programming Guide (updated 31 Oct 2026): 2.5.2 (a stream "operates like a work-queue"; pinned host buffers
  for asynchronous copies), 2.5.7 (`cudaStreamWaitEvent`), 2.5.9.1 (stream priority "is only a hint"; not used
  here), 4.2 (CUDA Graphs: "CPU launch costs are reduced"; node parameters can be updated,
  `cudaGraphExecKernelNodeSetParams`), 4.3 (stream-ordered allocation).
- CUDA C++ Best Practices Guide 10.1 ("Minimize data transfer between the host and the device"; one large
  transfer "performs significantly better than making each transfer separately"; pinned memory).
- CUDA Runtime API, `cudaSetDeviceFlags` (spin, yield, blocking sync). Not changed by this plan: Profile B shows
  the waits already block.
- nvJPEG documentation: 3.1.2 (an encoder state is reused across images, one image at a time), 3.4.2
  (`nvjpegEncodeYUV`), 3.4.3 (`nvjpegEncodeImage`), 1.5 and 2.2.1 (hardware encode only on Jetson Thor; the
  hardware backend on this card is decode only).

**Nsight**

- Nsight Systems User Guide 2026.6, CLI options: `--cuda-graph-trace=node` ("collect node activities ... may
  cause significant runtime overhead"); NVTX ranges on the timeline.
- Nsight Compute 2026.4.1: CLI 5.4.4 (`--kernel-name`, `--launch-skip`, `--launch-count`); Profiling Guide
  ("Occupancy", "Speed Of Light").

**Batching**

- Triton Inference Server user guide, `docs/user_guide/batcher.md`: "Delayed Batching" (by default the batcher
  "will not delay when forming batches"), "Recommended Configuration Process" (raise the delay only while it helps
  within the latency budget).

**Detectors**

- Ultralytics documentation (8.4 line): predict mode, <https://docs.ultralytics.com/modes/predict/> ("By default,
  predict uses rect=True"; "scaled to fit inside `imgsz` and padded only to the nearest stride multiple");
  validation mode (`rect` default true); `LetterBox` in `ultralytics/data/augment.py` (`auto`: "Whether to use
  minimum rectangle"; `center`); the YOLO26 page (end-to-end head without NMS; YOLO26s 20.9 B FLOPs at 640).
- Guo et al., "Sample and Computation Redistribution for Efficient Face Detection" (SCRFD), arXiv 2105.04714:
  "Flops and APs are reported by using the VGA resolution (640 x 480)"; anchors of {16, 32}, {64, 128},
  {256, 512} at strides 8, 16, 32; most faces of the benchmark are under 32 px and are found at stride 8. That
  any multiple of 32 is a valid input size is this plan's reading of the fully convolutional network
  (unverified in the paper; L5's rung-3 test is the proof).

**Selection and tracking**

- Alabi, Blanchard, Gordon, Steinbach, "Fast k-selection algorithms for graphics processing units", ACM Journal
  of Experimental Algorithmics 17 (2012) (unverified by fetch; cited from the literature).
- Johnson, Douze, Jegou, "Billion-scale similarity search with GPUs", arXiv 1702.08734, section 4 (WarpSelect)
  (unverified by fetch).
- Bewley et al., "Simple Online and Realtime Tracking", arXiv 1602.00763, sections 3.2 and 3.3.
- Lukezic et al., "Discriminative Correlation Filter with Channel and Spatial Reliability", arXiv 1611.08461,
  section 3.4 ("Once the target is localized, a training region is extracted and used to update the filter").

**cuda-oxide, cudakit, cudarc**

- cuda-oxide v0.5.0 (`NVIDIA/cuda-rust`, commit `32b93c104dc6`), book appendix `supported-features.md`
  (`SharedArray`, `DynamicSharedArray`, `#[launch_bounds]`); the repository's own notes in
  [04_kernel_lessons.md](04_kernel_lessons.md).
- cudakit 0.3.0; cudarc 0.19.10 as `cudakit::cudarc`, `src/driver/safe/core.rs` (`enable_event_tracking`: slices
  "record usages using CudaEvent"; `disable_event_tracking` is unsafe and context-wide; `record_event`, `wait`,
  `join`).

**DeepStream 9.2: public documentation and Apache-2.0 sources (design facts only)**

- Gst-nvtracker page,
  <https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvtracker.html>: batch mode by
  default; "Frames are internally scaled in NvTracker plugin to the specified resolution for tracking".
- In the image, under `/opt/nvidia/deepstream/deepstream/sources`, each file checked for
  `SPDX-License-Identifier: Apache-2.0`: `gst-plugins/gst-nvinfer/gstnvinfer.cpp` (one scale-and-convert call for
  a whole batch into a small pool of network-sized surfaces; an input thread and an output thread; the padding
  rules of `maintain-aspect-ratio` and `symmetric-padding`), `libs/nvdsinfer/nvdsinfer_context_impl.cpp` and
  `nvdsinfer_conversion.cu` (separate streams for pre-processing, inference and post-processing joined by events),
  `libs/nvstreammux/nvstreammux_batch.cpp` (batch policy, frames per source), `gst-plugins/gst-nvtracker/*` (one
  scaled conversion per batch before the tracker; default tracker frame size). These confirm that the staged,
  event-joined design of section 2.3 is the known pattern. No code is taken from them.
- Our v0.7.0 configuration: `engine/video_engine/src/pipeline/{pipeline,slots,probes}.cpp`,
  `engine/video_engine/configs/{mux.txt,objects.txt,faces_primary.txt,tracker_nvdcf_perf.yml}` (square 640
  network inputs, objects centred and faces top-left, `interval=1`, one frame per source in a batch, tracker
  frame size left at the default).

**Ours**

- [00_plan.md](00_plan.md) sections 6.2, 6.7, 7 and 9.3; [01_lane_cards.md](01_lane_cards.md) P7.0 to P7.5;
  [02_sources.md](02_sources.md) section E ("Video gate", "Video perf", "Faces FP16");
  [04_kernel_lessons.md](04_kernel_lessons.md); [05_video_and_detector_speed_plan.md](05_video_and_detector_speed_plan.md);
  [video_trackers.md](../../research/video_trackers.md).
- The sibling engine, read only: `engine/crates/ot-whisper/src/pipeline/{mod,queue,order}.rs` and
  `engine/crates/ot-engine-gpu/src/{batcher,staging}.rs` on branch `release/v0.8.0` (ordered results from a
  bounded source; the class queue's minimum share; pinned staging, already adapted as
  `gpu_runtime/src/staging.rs`).
- Code read for this plan: `engine/crates/gpu_video/src/{session,ffi}.rs`;
  `frame_engine/src/video/{service,analyser,card,kernel,convert,sampling,wiring,settings}.rs`;
  `frame_engine/src/models/{in_process,job,wired,yolo,rows}.rs`; `frame_engine/kernels/{prep,video}.cu`;
  `gpu_sched/src/{batcher,queue,class}.rs`; `gpu_runtime/src/{runner,registry,staging}.rs`;
  `gpu_nn/src/net/cuda/{graph,dual,run,run_heads}.rs`, `gpu_nn/src/net/tune.rs`,
  `gpu_nn/src/kernels/{conv,norm,launch}.rs`; `engine/kernels/op-nn-kernels/src/{common.rs,norm/select.rs,
  track/features.rs}`; `gpu_track/src/{sort.rs,dcf/device.rs}`.
