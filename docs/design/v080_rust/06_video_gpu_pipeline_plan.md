# v0.8.0 plan 06: the video GPU pipeline

Status: **built. Built: the video GPU pipeline lanes, merged. Open: the video-versus-DeepStream gate and F2 and F3, which run only on evidence.** Written 9 Dec 2026 on `int/v080` at `a0f513a948` (after the merge of
lane v8-track-speed). It is an independent design for the video path. It was formed from the code, two Nsight
profiles and primary documentation first, and only then compared with
[05_video_and_detector_speed_plan.md](05_video_and_detector_speed_plan.md) and its two reviews (section 6). Where
this plan and plan 05 differ on **video**, this plan says so and gives the evidence; the coordinator picks. Plan
05's photo detector work (D0 to D9), the three-stack benchmark (its section 5) and the gate rows (its section 3.4)
are not repeated here and stay as they are.

**Revised 9 Dec 2026** by the fix pass v8-plan06-fix after an independent review (33 findings), checked against the
code: the models share one CUDA stream today (new lane B2), graph capture stays at load, a video's detector shape
comes from its own geometry, the FP16 overflow rerun becomes per image, the budget is recomputed with inferred rows
marked, and the face section follows the face-recall lane's results. The lanes and their order moved to
[06a_video_lanes_and_order.md](06a_video_lanes_and_order.md); wave A (A1 `v8-vp-sched`, A2 `v8-vp-trackio`, A3
`v8-vp-convref`) is already running.

Marks: **[E]** measured (source named), **[P]** this plan's design or arithmetic, **[I]** inferred from a figure that
is not itself measured for this case (to be replaced by the named measurement), **[U]** unknown until measured.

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
| One video | at least 200 frames/s | **at least 300 frames/s** | section 2.5: one H.264 1080p session cannot pass one NVDEC engine's rate; 300 leaves a wide margin under it. Today's one-video rate is [U] (W0) |
| Memory per extra video (1080p) | at most 45 MiB | at most 45 MiB, taken as the slope from 6 to 16 videos; no margin today (2.6) | section 2.6 |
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
`artifacts_local/native_runtime/video_gate/nsys/plan06_s6_after_trackspeed.nsys-rep`. The review re-queried it and
reproduced every kernel and call figure below.

Both profiles are of the **test rig** (`video_gate_device.rs`), whose frame pool, arena sizes and runtime layout are
its own. The speed attributions carry over to the product; the memory and start-time figures do not (plan 05 review,
finding 13), so those rows are measured again on the real engine (06a, W0).

| Measure | Profile A | Profile B (today) |
|---|---|---|
| Frames per second, 6 videos | 254 | 301 under nsys; 286 without (12 clips, 6,358 frames in 22.2 s) |
| GPU kernel time per frame | 3.50 ms | **2.08 ms** |
| Share of wall time the card runs any kernel (NVDEC post-processing and nvJPEG kernels included) | 89 % | **61 %** |
| Streams carrying the detector graphs | | **one**: all 1,846 graph launches on one stream; two kernels at once during 0.32 s of the 12.1 s busy |
| Mean detector batch (model calls per graph launch) | about 2.7 | 3.25 (YOLO 3.08, SCRFD 3.45) |
| Tile convolutions (`convmma_f16_t*`, `dw`, `maxblur`, pools, upsample, attention, cast) | 1.43 ms | 1.35 ms |
| First layer, `convmma_first_u8_f16` | 0.31 ms | **0.32 ms** (1.04 ms per batch) |
| Top-k, `norm_topk_chunks` + `norm_topk_merge` (+ `norm_argmax_f32`) | 0.20 ms | **0.17 ms** |
| Tracker kernels | 1.49 ms | 0.16 ms, of which `track_features_f32` 0.12 |
| `nv12_to_rgb` | 0.03 ms | 0.02 ms |
| `resample_h` + `resample_v` | 0.04 ms | 0.04 ms |
| NVDEC post-processing, nvJPEG kernels | 0.01 ms | 0.01 ms |
| `cuStreamWaitEvent` / `cuEventRecord` per frame | 98 / 55 | 60 / 42 |
| `cuEventCreate` and `cuEventDestroy` per frame | 22 each | 5.3 each; a destroy takes 252 us on average but 1.7 us at the median (next paragraph) |
| `cuLaunchKernel` per frame | 15 | 11.5 |
| Blocking calls per frame (`cuStreamSynchronize` + D2H copies) | 6.5 | 6.2 |
| D2H bytes per frame | 0.52 MB | 0.58 MB |
| Device-to-device copies per frame | 1 of 1.23 MB | 1 of 1.23 MB |

Other facts of the same run [E]:

- The process ran about 180 s before the first frame [U]: the profile starts at `--delay=215` with no sampling, so
  neither the cause (the per-size graph capture is a guess) nor the one-core reading is in it. W0 attributes it.
- Each video thread spent 0.79 to 1.69 s of the 20 s inside `cuEventDestroy`, about 4 calls per frame. **The count**
  is explained: the tracked slice the visual tracker makes of the frame on each of its two calls per frame creates
  two events, and `leak` waits on and destroys them (`Lent::of`, `gpu_track/src/dcf/device.rs`;
  `upgrade_device_ptr` and `leak` in cudarc 0.19.10 `driver/safe/core.rs`). **The time** is not destroy cost: the
  median destroy is 1.7 us, and 86 % of the total sits in calls over 1 ms. Every driver call shows the same tails on
  this host at load 22 to 40 (`cuLaunchKernel` up to 10.6 ms, `cuEventRecord` 7.9 ms, a host-to-device copy 9.6 ms).
  So lane A2's bar is set in calls per frame, not in milliseconds; a time gain is [I] until W0's quiet profile.
- Each model's runner thread was inside CUDA calls less than half of the time. Both runners average 3.4 ms in
  `cuMemcpyDtoHAsync`: the read is pageable and waits for the other model's graph on the shared stream.
- About 15 waits per frame (93,842 voluntary context switches) [U]: the profile was taken with `--cpuctxsw=none`,
  so the figure is from a separate count whose output was not kept. W0 profiles with `osrt`.

**What this says.** The tracker speed-up removed 43 % of the GPU work, and throughput rose only from 250 to 286
frames/s. The card is now idle 39 % of the time. The limit is no longer GPU work: it is the way one video's steps
wait on each other, and the one stream all models share.

- One thread per video does demux, decode, convert, object detector, face detector, tracker, still and send, in
  that order, and blocks at each step (`frame_engine/src/video/service.rs`, `card.rs`).
- **All model sessions run on one CUDA stream**: each session takes the stream of the one shared `NnRuntime`
  (`gpu_nn/src/net/cuda/run.rs`, `stream: Arc::clone(runtime.stream())`; one runtime opened in
  `frame_engine/src/engine/gpu_native.rs`). The object and face detectors therefore never overlap on the card,
  whatever the host does (06a, lane B2).
- A detector call can wait up to the batcher's 5 ms for a preferred batch of 8 that fewer than 8 videos can never
  form (`models/yolo26_small_trt/config.pbtxt`, `models/scrfd_10g_bnkps_uint8/config.pbtxt`:
  `preferred_batch_size [8,16,32]`, `max_queue_delay_microseconds 5000`; `BatcherCore::poll` has no rule for an
  idle runner). Two calls per detector frame, one after the other. How long a call really waits is [U]: once
  batches of 3 form, less than 5 ms; `op_frame_engine_model_queue_seconds` measures it (W0).
- So the videos tend to move in step: wait, run a small batch, wait, run a small batch, track, repeat.

Two further findings are in the kernel table. They are not in plan 05:

- The **first layer** of each detector costs 15 % of all GPU time. It is not a tensor-core kernel:
  `first_u8_entry!` (`engine/kernels/op-nn-kernels/src/common.rs`) runs one thread per output element, and every
  thread reads its 27 input bytes again and divides each by 255.
- The **top-300 selection** of YOLO26 costs 8 %. `norm_topk_merge` runs 300 serial rounds in one block per image.

### 2.2 Design in one paragraph

First each model session gets its own CUDA stream and pinned output blocks, its graphs still captured at load
(06a B2). Then each video becomes two stages joined by a small ring of shown frames. The **decode stage** runs
ahead: it decodes, converts the frame into a ring slot, writes both detector inputs with one kernel, hands them to
the two models by event (no host wait), encodes a still when one is due, and passes a ticket on. The **track stage**
takes tickets in frame order: it collects the detector answers (usually already there), steps the tracker on the
frame in the ring slot, builds windows and sends events. Detector calls from all videos, and from several future
frames of the same video, meet in the existing per-model batcher, where a video call carries its own short, measured
delay. Batches form because calls queue while the model is busy. The detectors themselves get cheaper: a
rectangular input that drops the letterbox padding, a first layer and a top-k that are rewritten, and face rows
compacted on the card. No cross-video "batch former" is built, and the tracker stays per video.

### 2.3 A frame's journey

Threads per video: `T_dec` (decode stage) and `T_trk` (track stage), both blocking threads as today's one.
Streams per video: the decoder's own (`gpu_video::session::Core::stream`, exists), `S_prep` (convert, detector
inputs) and `S_trk` (tracker). Per model: its own stream after B2 (today all sessions share one). Per still encoder:
its stream (exists, two encoders per card).

The decode stage's code does not run inside NVDEC's display callback: the `FrameSink` is called there with the
decoder's `Core` mutex held (`gpu_video/src/session.rs`, `display`) and under `catch_unwind`
(`gpu_video/src/ffi.rs`, `guarded`). The sink only converts into a slot and queues a ticket; stages 4 to 6 run on
`T_dec` after `parse` returns, `T_trk` never touches the decoder, and a cancel closes the channels. A wait inside
the callback would hold the decoder's mutex, and a panic there would read as `video_corrupt`. So `T_dec` makes sure
of free slots **before** it feeds a packet to `parse`, and the sink never waits for one; how many it holds free per
call (a flush can show several frames) is fixed in D1's design note.

| # | Stage | Thread, stream | Memory | Waits and events | Batched or parallel |
|---|---|---|---|---|---|
| 1 | **File to packets.** `PacketSource::next_packet` (`gpu_video/src/demux.rs`, `matroska.rs`), unchanged. | `T_dec`, host | one packet | file read | The look-ahead (stage 6) is the read-ahead: `T_dec` runs up to 8 frames ahead of `T_trk`, so a slow read does not stall tracking. A reader thread (NVDEC guide 4.4 names three threads: demux, parse and decode, map) is added only if the stage timer shows demux above 5 % of `T_dec`. |
| 2 | **Decode.** `Parser::parse`, `cuvidDecodePicture`, `cuvidMapVideoFrame` (`gpu_video/src/session.rs`), unchanged. | `T_dec`; NVDEC hardware; the decoder's stream for the post-processing | NVDEC's decode surfaces (`min_num_decode_surfaces`) and one output surface, as today | the map blocks until the picture is decoded (guide 4.2.4); then one sync of the decoder's stream (the `NvDecoder` pattern) | NVDEC is its own engine and costs no SM time. Sessions of all videos decode in parallel on the card's NVDEC engines. `ulMaxDisplayDelay` stays 0 by default (section 2.5). |
| 3 | **Convert into the ring** (inside the sink). `nv12_to_rgb` or `p016_to_rgb` writes the shown frame (crop and turn applied, interleaved RGB) into a free ring slot, after `S_prep` has waited on the slot's last-use events (stage 10). Same pixels as today. | `T_dec` in the display callback, `S_prep` | a ring slot from `FramePool` (6.2 MB at 1080p) | one sync of `S_prep`, then the sink queues the ticket, returns, and the session unmaps the surface | The frame is now ours: nothing later depends on NVDEC's surface. |
| 4 | **Detector inputs** (detector frames only, every `DETECTOR_INTERVAL + 1`-th frame; after `parse` returns). One kernel launch writes the object detector's input and the face detector's input from the ring slot, padding included (section 3, K4). | `T_dec`, `S_prep` | two slots of `InputArena` (0.74 MB each at 640 x 384) | no host wait: `S_prep.record()`, `Handoff::of(event)`, both calls submitted through A1's owned-input entry; the model's own stream waits on the event on the card | The two detectors overlap only once each session has its own stream (B2); on today's shared stream a late hand-off would stall every model on the card, photos included. Calls of all videos and of this video's next detector frames share batches. |
| 5 | **Still** (only on a frame the schedule marks; about one per second of media). nvJPEG from the ring slot, on one of the card's two shared encoders. | `T_dec`, the encoder's stream | the encoder's own buffers (27 MiB each, per card) | the encode's own sync; the slot's last-use event recorded on the encoder's stream | Runs while earlier frames are being tracked. The schedule depends only on media time, the detector-frame flag and earlier outcomes (`StillSchedule::due`), so `T_dec` decides it, and `WindowBuilder` takes the outcome: one owner, because `closed` (after a refusal or the final window) is known only on the window side today (`video/sampling.rs`). |
| 6 | **Ticket.** Frame time, geometry, ring slot, the two pending answers, the still. | `T_dec` to `T_trk` | | `T_dec` blocks when its look-ahead window is full (the ring has no free slot): this is the back-pressure | Window size, section 2.5. |
| 7 | **Detector answers.** `T_trk` takes the two answers of a detector frame and settles them on the host as today (`detect::settle`, `faces::settle`). | `T_trk`; the answers come from the runners | 7.2 kB per image for the object rows; the face rows shrink from 1.0 MB to at most 16 kB per image (K3) | at most one wait per detector frame, usually none because the frame was submitted several frames ago | |
| 8 | **Tracker.** `SortTracker::step_with` / `step_predict_only_with` on the ring slot: localize, associate on the host, learn (`gpu_track`). Unchanged rules. | `T_trk`, `S_trk` | filter state (6 MiB), one staging block | after E1, **one** blocking read per frame (peaks and response maps in one copy); learn is not waited for: the next frame's read on the same stream orders it | Per video, concurrent across videos on their own streams. Frame t+1's localize needs frame t's learn, so this chain is one host round trip per frame by construction (CSR-DCF: localize, then update). |
| 9 | **Windows and send.** `WindowBuilder::add_frame`, events to the gRPC stream. Unchanged. | `T_trk` | | the bounded event channel (`EVENT_QUEUE`), as today | A slow client stops `T_trk`, the ring fills, `T_dec` stops after `parse` returns (never inside the callback): back-pressure reaches the decoder without a new rule. |
| 10 | **Release by events.** Each use of a slot records the slot's last-use event on its stream (`S_prep` for the inputs, `S_trk` for the tracker, the encoder's stream for a still); the host returns the slot to the free list when the track stage is done with it, and `S_prep` waits on those events on the card before converting into it again. Host order alone is not trusted. | `T_trk`, `T_dec` | | waits on the card only | |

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
"After" is this plan's arithmetic; each lane measures its own row (section 5). Recomputed by the fix pass: the
"further 8 % from larger batches" of the first version is dropped. With one detector frame in flight per video at 4
or more videos, a batch holds at most the number of videos, and a zero-delay call to an idle runner leaves as a batch
of 1, so batches do not grow by design; the budget is kept at today's batch sizes and A1's rows-per-batch histogram
replaces that assumption with a measurement.

| Part | Today [E] | After | Lane | Arithmetic |
|---|---|---|---|---|
| Tile convolutions, both detectors | 1.35 ms | 0.81 ms [P] | D2, F1 | A 1920 x 1080 frame fits 640 x 360 of the 640 x 640 input: 44 % of the input is padding. A 640 x 384 input has 60 % of the pixels, so about 60 % of the convolution work. Whether the rect shapes' tiles run as well as the square's is [U] (D2 adds their tile rows). |
| First layer | 0.32 ms | 0.02 ms [P] | B1, F1 | One thread per output pixel instead of per output element: 32 times fewer byte loads, no division (table), same sums. Then 60 % of the pixels. |
| Top-k and arg-max | 0.17 ms | 0.02 ms [P] | B1 | 300 serial rounds become eight counting passes and one small sort. |
| Tracker kernels | 0.16 ms | 0.12 ms [P] | A2, E1 | `track_features_f32` alone is 0.12 ms because it runs twice per frame; one call when the learn region equals the localize region is a later, measured step. |
| Convert and detector inputs | 0.06 ms | 0.04 ms [P] | B1, E2 | Four launches (fill, fill, `resample_h`, `resample_v` twice) become one. |
| NVDEC post-processing, nvJPEG, input copies | 0.02 ms | 0.02 ms | | |
| **Total** | **2.08 ms** | **about 1.03 ms [P]** | | |

At 1.03 ms per frame the card can carry about 970 frames/s. The design target of 600 needs it 62 % busy; the owner's
450 needs 46 %. If the rectangular input (F1) were refused on a truth row, the total would be about 1.58 ms: 600
frames/s would need a 95 % busy card, so the design target would not hold, and the pass line of 450 would hold at
71 %. K3 (face rows) changes host time, not this table (section 3.4).

What makes the card busy is the staging (A1, B2, D1), not a kernel. Expected, in the order of 06a. A frames/s row is
only as good as the busy share it assumes, so each says what it rests on:

| After | GPU per frame | 6 videos, frames/s | One video, frames/s | Rests on |
|---|---|---|---|---|
| today | 2.08 ms [E] | 286 [E] | [U] (92 was measured before the tracker merge; W0) | |
| A1 per-call delay, per-video keys | 2.08 ms or more [U]: smaller batches cost more per image | at most about 370 [I] | [U] | the configured 5 ms wait, twice per detector frame (10 ms of a 40 ms cycle at 6 videos); the real wait is W0's queue time, so this is an upper bound |
| B1 kernels | 1.64 ms [P] | not claimed on frames/s: the card is not yet the limit | | claimed on kernel time only (section 5.3) |
| B2 per-session streams | unchanged | [U] | [U] | the two detectors overlap; reads no longer wait for the other model's graph |
| D1 staged pipeline | 1.64 ms [P] | about 520 to 550 [P] | design target 300 [U] | the card the limit at 85 to 90 % busy; one video batches its own future frames |
| D2 + F1 rectangular input, E1, E2, E3 | about 1.03 ms [P] | about 580 to 870 [P] | bound by its decoder and one tracker round trip per frame [U] | 60 to 90 % busy |

Every figure assumes FP16 detectors on sm_80 and newer (plan 05 D1 decides the object detector's default). On sm_75
the tensor-core path does not exist, both detectors run the FP32 kernels, and the video targets are not claimed there.

### 2.5 Parallelism, batching, fairness, the look-ahead

**What runs in parallel.** The NVDEC decode of frame t+8, the detector graphs of frames t+2 to t+8 of this and
other videos (the two models on their own streams after B2), the tracker kernels of frame t, the host association of
frame t, and a still encode. Today these run one after the other on one thread, and all model graphs on one stream.

**How batches form.** `BatcherCore` keeps Triton's semantics for photo calls. A submission gains rows and an
optional delay of its own (06a A1; `None` means the model's `max_queue_delay`). A group's due time is the earliest of
its items' due times; the runner takes every queued item of the same shape, up to the cap in rows. While the runner
is busy with one batch the next calls queue, so batches grow with load. The dynamic batcher's default is not to delay
("will not delay when forming batches"; raise the delay only while it helps, Triton user guide, "Delayed Batching"
and "Recommended Configuration Process"), and that is how the video's delay is set: a measured value between 0 and
1 ms, chosen from the rows per batch and the queue time at 1 and 6 videos, not zero by decree.

**Photo batches under video load.** Groups are keyed by shape (`gpu_sched/src/batcher.rs`, `ready_groups`), and a
batch takes items of every fairness key of that shape. While video uses the square input (until F1), a video item
that is due sends the photo items queued with it before their own delay, so photo batches get smaller under video
load. A1's wave measures photo rows per batch with video running; if they fall, the group key gains the delay class
until F1 gives video its own shapes.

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
one video batch. **Growth is optional.** A video reserves its base 3 slots when it is admitted; when W rises (other
videos end) the ring grows only if the pool grants the slots, and a refusal keeps the smaller W. It is never an
error and never ends the video.

**Fairness with photos.** Today every video call and every photo call use `Class::Ingest` and the one default
`FairnessKey` (`Queueing::default()`, `frame_engine/src/models/in_process.rs`). Each video gets its own key (from its
`video_ref`). `ClassQueue` rotates over keys (`gpu_sched/src/queue.rs`: a key served moves to the back), so a photo
key gets the next turn after a video batch, and videos take turns among themselves. Classes are strict
(`Interactive > Ingest > Background`), so a steady interactive load can starve every video; owner question 2.

**Busy means queue, never fail.** A full input arena, a frame-pool cap refusal or `CallError::Overload` makes the
stage wait and retry within a bound (the hint the error carries, at most 30 s in all), then end the call with
`UNAVAILABLE` and the resume time, as a drain does. Never `INTERNAL` (e2e review item 2). The wait happens on
`T_dec` after `parse` returns, never inside NVDEC's callback (2.3).

**The decoder.** `ulMaxDisplayDelay` stays 0 and the surfaces stay at the minimum. With `T_dec` running ahead, the
decode is already off the tracker's path; a display delay would only close the short gap between two pictures
inside `T_dec`, and costs decode surfaces (guide 4.1.1: "better pipelining but increases GPU memory consumption").
It is measured as an option for the one-video case (06a C2) and adopted only by the rule of section 5.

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
| Shown frames | one, 5 to 6 MiB | a ring of 3 (18.6 MB, 17.7 MiB); 5 slots with 2 or 3 videos active, 9 with one |
| Tracker state (150 targets, level 2) | 6 MiB | the same, plus one small staging block |
| Resample weight cache (`WEIGHT_CACHE_BYTES`), streams | up to 2 MiB | the same, plus two streams and pinned staging |
| Detector inputs in the shared arena | one arena slot per call | `W` calls per model per video: at W 1, 1.4 MiB (two 640 x 384 inputs), 2.3 MiB (two square), 2.2 MiB with a 960 x 544 face input |
| **Slope** | 69 MiB measured from 1 to 6 videos (rig) | **about 44 to 47 MiB** from 6 to 16 videos |

**The slope has no margin:** its upper end is over the 45 MiB bar. The parts are measured on the real engine, today's
in W0 and the new ones after B2 and D1, before any lane is judged on memory. If the slope fails, the look-ahead
slots hold NV12 with one RGB frame converted just before it is read: that is the planned fallback F3, carded now, not
a later card.

The 69 MiB measured between one and six videos is not all per-video memory: the second still encoder (27 MiB) falls
in that range. Whether larger batches also touch new arena pages is [U]: an arena from `cuMemAlloc` is committed when
it is allocated, so pages are not "touched later" unless the arena comes from a stream-ordered pool. The bar is the
slope from 6 to 16 videos, with both encoders and full batches already present.

**4K.** A shown frame is 24.9 MB, so a ring of 3 is 71 MiB; NVDEC's surfaces are 12.4 MB (NV12) or 24.9 MB (P016)
each, times the minimum count; with the tracker, about 150 to 280 MiB per 4K video, 2.4 to 4.4 GiB at 16 [P].
**Admission counts bytes per resolution:** a video that would pass the budget waits or is answered `UNAVAILABLE` with
the resume time; a 16th 4K video never faults. 4K is reported beside the 1080p bar; F3 is the planned fallback.

**Base, video-only configuration** [P]: the CUDA context and libraries, two detectors' weights, the session arenas,
the graphs, two still encoders, a frame pool and an input arena sized from the slots. Today the arena of each
session is planned for the config's `max_batch_size` (32 and 64) in FP32, and a graph is captured for every size
from 1 to that maximum at load, in both precisions (96 captures per precision). B2 plans the arena for the session's
precision (FP16 on sm_80 and newer, FP32 on sm_75), reruns only the overflowing images in FP32 eagerly in chunks that
fit, and captures at load only the sizes the config can form. Whether the two detector configs' `max_batch_size`
drops to 16 is owner question 4 (32 captures per precision). None of the base parts is measured yet: W0 measures them
one by one on the real engine before any target tighter than 1,500 MiB is set.

The memory rows are measured on the real engine process with the video service on (`video/wiring.rs`), not on the
test rig, whose pool and arena sizes are its own (plan 05 review, finding 13).

### 2.7 Faces: what the face-recall lane found

Lane v8-face-recall (plan 05 FR0 and FR7) changed what the face rows mean for this plan [E, that lane]:

- **The truth's clock.** The judged truth was timed on a clock that did not match the frames the engine reports;
  the lane re-timed it to the container clock (`scripts/research/video/clock_correction.json`, commit
  `82984aab25`). On that clock the native face coverage at 40 px, aligned, is 0.858.
- **Where the misses are.** Of the 188 aligned misses, 181 are in the tracker's lifecycle: the detector found the face
  on the judged or nearest detector frame, and no track reported it (probation, early termination, shadow targets
  not reported). The detector-miss share is small.
- **More truth.** Round 3 of the judging added 91 real faces the first proposals missed: the extended truth has 1,725
  faces.

So: the face gap is owned by the lifecycle work (the face-recall lane and plan 05 L-s, which is 06a's C1), not by
this plan's speed lanes. A larger face input (06a F1, arms R2 and R3) can only recover the detector-miss share, and
it is measured after the lifecycle fixes. `MAX_FACES` 300 has one owner, C1. Every truth row is reported on both
clocks and on both truths, and D1's "91-clip rows equal" is checked on the corrected clock.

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
- **Why bit identity is possible.** The present PTX (`gpu_kernels_ptx_sm80/ptx/convmma.sm80.ptx`, entry
  `convmma_first_u8_f16`) already contracts each tap into `fma.rn.f32`, folds `byte * 2 - 255` into one `fma` and
  divides with `div.rn.f32` (correctly rounded), so explicit fused multiply-adds over a table of correctly rounded
  quotients reproduce it.
- **Parity.** Class `exact`: the new kernel equals the old one bit for bit. Old and new keep the same entry names,
  so they cannot run in one build: **before** the change, the lane commits golden outputs of today's kernel (both
  modes, odd sizes, strides 1 and 2, 28 and 32 output channels, batch 1 and 8) as fixtures, and the new kernel must
  equal them byte for byte. Red first: (1) an exhaustive device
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
- **Architectures.** Integer work and shared memory only: every tier. A 24,000-key row (192 KB of keys) does not
  fit shared memory on sm_75, so there the histogram passes stream the keys from global memory. The bitonic stage
  holds at most 512 keys, so k is bounded by 512 and a larger k is refused when the plan is built. One block per row
  is 8 blocks on 84 SMs at batch 8: low occupancy, accepted because the bar is under 60 us.
- **Parity.** Class `exact` against `gpu_nn/src/reference/select.rs` and against the old kernels on the device:
  planted ties, all-equal rows, k equal to n, n not a multiple of the block, NaN and negative scores as the present
  key builder orders them, -0.0 against +0.0 (folded to one key in `sort_key`, `norm/select.rs`, while the merge
  re-reads the input bits), and rows with fewer than k selectable keys (padded with `(u32::MAX, -inf)`). Red first:
  the new entry points are missing; then a planted off-by-one in the k-th key must fail the tie cases.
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
  is read in full, as today. The floor is a field of the model's manifest (`decode_score_floor`). **No caller is
  ever refused:** a pass whose threshold is at or above the floor reads compact rows; a pass below it reads the full
  grid, as today. Photo face calls take the same path.
- **The compact decode is its own entry.** Today's `decode` (`branches/faces/scrfd.rs`) refuses outputs that are not
  the full anchor grid. A new `decode_rows(row_ids, values, net_h, net_w)` uses the same arithmetic: the stride from
  the row range, the anchor centre from the index; the host orders the rows by row id, so ties at equal scores keep
  today's order.
- **Why it is exact.** Today's decode drops every anchor under the threshold before NMS. The kernel applies the
  same comparison to the same stored score, so the rows that reach NMS are the same rows.
- **Architectures.** Atomics and global memory only: every tier. FP16 sessions cast the head to FP32 before the
  output today; the kernel reads that FP32 buffer.
- **Parity.** `exact`: on the SCRFD fixtures and 64 captured frames, the detections of the compact path equal the
  full path's, box for box and score for score, FP32 and FP16; a crowd fixture above the cap takes the full path
  and is equal too; a caller below the floor gets the full read. `decode_rows` equals `decode` on the full grid,
  including ties at equal scores and NaN scores. Red first: a test that asks the session for compact rows fails to
  compile; then `decode_rows` is missing.
- **Gain and proof: host CPU, not the copy.** D2H bytes per frame fall from 0.58 MB to about 0.02 MB, but the copy
  itself is small: the copy engine spends 0.065 ms per frame on all D2H, and an SCRFD image reads in 57 to 120 us
  [E, Profile B]. The runners' 3.4 ms in `cuMemcpyDtoHAsync` is the pageable read waiting for the other model on the
  shared stream (2.1), which B2 fixes. What K3 removes is the host's work: the split, the copy into `OutputTensor`
  and the decode over 16,800 anchors per image, three passes over 1 MB per image, off the video's thread [P].
  Measured as the host time of split, copy and decode per image, before and after (06a E3).

### 3.5 K4: the video prep area `vprep` (new, Rust)

- **K4a `vprep_nv12_rgb_u8`, `vprep_p016_rgb_u8`.** A port of `video.cu`, with the arithmetic of
  `frame_engine/src/video/convert.rs` (`to_rgb_host` stays the reference, line for line). One change: for a frame
  turned by 90 or 270 degrees the launch grid is transposed, so the threads of a warp read along a source row
  instead of 32 different rows (e2e review item 19; portrait phone video is the common case).
  - *Parity, reconciled with lane A3 (pending).* The first version asked for `exact` against `to_rgb_host` **and**
    equality with the old cubin. These can contradict each other: `video.cu` was never compared with `to_rgb_host`
    (e2e item 27), nvcc contracts multiply-adds by default (`-fmad=true`), and cuda-oxide's LLVM path may choose
    differently. Lane A3 runs that comparison first (turns 0 to 3, NV12 and P016, odd crops). If they agree, K4a
    must equal both. If they differ, the **old cubin is the reference** (the truth rows were measured on it):
    `to_rgb_host` is corrected in 06a E2, and K4a writes its fused multiply-adds to match the cubin's; if that
    cannot be made exact, K4a is an input change judged on truth (section 5.3).
- **K4b `vprep_letterbox_u8`.** One launch writes up to eight planar `u8` canvases from the interleaved RGB shown
  frame. Each canvas has a descriptor: destination address, height, width, row stride, the image window inside it,
  the fill value, and its weight tables (`xmin`, `xcnt`, `wx`, `ymin`, `ycnt`, `wy`: the tables `PrepKernels`
  already builds and caches for `resample_h` and `resample_v`). A thread owns one destination pixel: outside the
  window it writes the fill; inside it adds the row sums of the at most `kmax` source rows, then the column sum,
  in the order of `resample_h_body` and `resample_v_body` with explicit fused multiply-adds, rounds half to even
  and clamps, as `out_level` does; NaN goes to 0, as `fmaxf(rintf(NaN), 0)` does in `prep.cu`. K4b covers the
  `resample_h` and `resample_v` filters only; the sRGB-linear variants (`resample_h_linear`, `resample_v_linear`)
  stay in `prep.cu` for the photo path. The video uses two canvases (objects: centred, fill 114, bilinear; faces: top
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
| One tracker launch set for all videos (plan 05 V4b) | Tracker kernels are 0.16 ms per frame, 8 % of GPU time, and run on per-video streams at the same time. The cost that hurts is on the host, and A2 and E1 remove it without a cross-video batch. | Not now; plan 05's own bar (tracker at most 15 % of GPU time at 16 videos) decides after E1. |
| `spectra` fusion (features and FFT in one block) or the tracker chain as a captured graph | Would cut 12 launches per frame to 5, or to 2. At about 22 us a launch that is 0.15 to 0.2 ms of host time per frame. | After E1, only if launches are still above 10 % of `T_trk`'s frame time. |

## 4. Lanes and their order

The lanes, their files, start conditions, cards and wave runs are in
[06a_video_lanes_and_order.md](06a_video_lanes_and_order.md), the one ordered list of the video speed work (waves A
to F). It also says which plan 05 lanes remain. In this file a lane is named by its 06a code (A1 to F3).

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
- **Stages on the host:** D1's stage timers and NVTX ranges (plan 05 L-m's, carried by D1, behind the feature
  `nvtx`, named after the same stages). NVTX is required, not optional: without the ranges the stage timers cannot
  be lined up with nsys's kernel timeline.
- **Host stalls:** `nsys --trace=cuda,osrt` on a quiet host, for the driver-call tails of 2.1 (W0).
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

- **A lane that only reorders work** (A1, A2, B2, C2 at delay 0, D1, E1, E2, F2, F3) must give identical boxes,
  ids, stills and windows on the capture clips. That is a test, not a measurement. Until B2 makes the FP16 overflow
  rerun per image, a batch with one overflowing image goes to FP32 whole, so output depends on batch-mates: the
  reorder tests then assert that no overflow occurred, or run in FP32. After B2, output is batch-independent.
- **A lane that replaces a kernel with an exact one** (B1: K1, K2, K3, K4, K5; E3) must pass its `exact` rows. K4a's
  reference is set by A3's result (3.5).
- **A lane that changes detector inputs** (F1, and v8-video-robust's deinterlacing on interlaced clips) must keep
  every truth row not worse: the 95 % bootstrap interval of (new minus old) must not lie wholly on the worse side, on
  purity, coverage and tracks per appearance, at 40 px and at 96 px, on both clocks and both truths (2.7); COCO
  mAP50-95 within 0.3. The rectangular input is such a change: YOLO26's attention is global over the feature map
  (400 tokens at 640 x 640, 240 at 640 x 384; `AttnShape.tokens`, `gpu_nn/src/shape.rs`) and every convolution near
  the border sees different fill, so every output changes; only the truth rows can say "not worse".
- **Speed.** The same-arm spread of this host has reached 10 %. So:
  - a gain is claimed on frames/s only when both B passes beat both A passes and the gain is more than twice the
    larger same-arm spread;
  - a smaller gain is claimed only on a measure that does not move with host load: GPU kernel time per frame,
    CUDA calls per frame, bytes copied per frame, or MiB. Driver-call time is not such a measure (2.1). Kernel time
    is expected to repeat within about 2 % between profiles of the same binary [U]; W0 profiles A twice on a quiet
    host to confirm it;
  - a change with neither is not adopted.
- **Tolerances** are never widened to pass. A truth row that gets worse stops the lane's change; the arm table of
  F1 (06a) says which smaller change is tried next.

### 5.4 The waves

The wave runs (correctness untimed on GPU 2, then a booked timed hold) are listed per wave in 06a section 6. The gate
against DeepStream (plan 05 section 3.4) runs after wave F, privately.

## 6. Plan 05 and the two reviews, item by item

Lane codes are 06a's. Which plan 05 lanes remain, merge or are not built is 06a section 3.

### 6.1 Plan 05 (video sections)

| Plan 05 | This plan | Why |
|---|---|---|
| Targets 450 / 200 frames/s, 45 MiB, 1,500 MiB (3.2) | kept as the pass line; design targets 600 / 300 | Profile B: the card is 61 % busy at 301 frames/s, and 1.05 ms of the 2.08 ms per frame has a named fix (2.4) |
| Budget in GPU ms per frame (3.2) | **agree**, and used as the adoption measure | kernel time does not move with host load; driver-call time does (2.1) |
| VS1 measure first, then order the steps | **partly done here** (Profile B); the rest is W0 (start time, queue time, one video, base parts) | the measurement changed the picture: the card is no longer the limit |
| VS2a, a scratch repository with delay 0 and no preferred sizes | **replaced** by a delay per call (A1), set by measurement | the photo path keeps its config; no second copy of a model's settings |
| VS2b, a cross-video batch former on the `nvstreammux` pattern | **not built** | The per-model batcher already merges calls of all videos; with a short delay and a look-ahead it fills without a second batching layer. DeepStream needs the mux because its elements exchange batch buffers; this engine has a queue per model. The plan 05 review's finding 2 shows what the former would drag in. |
| Video detectors as their own sessions under a derived id (L-e2) | **not built** | a second arena and graph set for the same weights; the per-call delay does the job, and B2 gives each session its stream |
| VS3, decode thread and event hand-offs, "adopted at +10 % on one video" | **agree, and it is the core** (D1); VS3's small steps stay separate, measured commits inside D1, after B2 | it is what makes the card busy |
| Look-ahead within one video, capped at 4 (3.2) | **agree**; made a rule that follows the number of active videos; growth optional | the same cap; the ring's size follows from it |
| VS4a tracker kernels and allocations | done by lane v8-track-speed | |
| VS4b one tracker launch set for all videos; L-c phases, L-d batch backend | **not now** | tracker kernels are 8 % of GPU time; the host cost is the per-call tracked slice and the reads, fixed in A2 and E1 with no change to `SortTracker`; plan 05's own 15 % bar decides after E1 |
| VS4c no conversion when no target is live and no detector ran | **agree**, falls out of D1 (the track stage asks for no kernel then; the convert stays because a later frame's still or tracker may need the slot: 0.02 ms) | |
| VS4d preallocated pinned read-backs | **agree** (A2, E1 with K5) | |
| VS5 fixed tracker resolution | **later, 4K only**, after F3, judged on truth | it changes the tracker's input. Our v0.7.0 pipeline left `tracker-width` and `tracker-height` at the plugin's defaults, so DeepStream's tracker did read a scaled frame; a fact for the private comparison, not a reason to copy it blind |
| VS5b detector input and still straight from NV12 | **mostly no** (3.7); the NV12 ring is the planned fallback F3 | 0.02 ms per frame; the RGB frame is needed by the tracker anyway |
| VS7 FP16 detectors | **agree**; a prerequisite | |
| VS8 interval, VS9 SORT against NvDCF | unchanged, plan 05's (C1 = L-s) | after e2e item 4 is fixed |
| VS10, VS11 memory attribution, video-only base | **agree**; W0 measures today's parts on the real engine; B2 plans arenas for the session's precision and captures only formable sizes at load | the 180 s start and the per-size graphs were not in plan 05 |
| Decoder: minimum surfaces, no display delay by default | **agree**; the delay is a measured option (C2) | |
| Stream layout: one prep stream and one tracker stream per card | **differ**: `S_prep` and `S_trk` per video, and a stream per model session (B2) | per-video streams let videos overlap on the card and keep each video's order by stream order alone |
| Face options FR1 (input scale) and FR2 (tiles) | FR1 becomes F1's arms R2 and R3, after the lifecycle rows (2.7); FR2 stays plan 05's, and K4b writes its canvases in the same launch | |
| L-m's NVTX ranges and its `video.cu` device test | **kept**: NVTX in D1, the device test is A3 | |
| L-h's slot reservation in the pool | **kept** (plan 05 L-h); D1 reserves a video's base slots at admission | |
| Adoption at +3 % frames/s | **differ** (5.3) | below the 10 % spread the same plan allows; the plan 05 review's finding 5 |
| Not in plan 05 at all | the shared model stream; rectangular inputs; the first-layer and top-k kernels (23 % of GPU time); the face rows' host cost; stills decided in the decode stage; a fairness key per video; the per-size captures at load | found in Profile B and in the code |

### 6.2 The independent review of plan 05 (`.claude/tmp/v8_plan05_review.md`)

| Finding | This plan |
|---|---|
| 1 DeepStream-derived figures in tracked files | agree; this plan carries none, and its base target is the owner's, with the parts to be measured natively (2.6) |
| 2, 3, 10 the former lane and the batched tracker are not executable as carded and not disjoint | agree; this plan removes both from the video path |
| 5 adoption below the noise floor | agree; section 5.3 |
| 6 kernel lanes must not run the builder; generated files must be listed; FP16 tolerance lane | agree; B1 and E2 say so; v8-fp16-tol has merged (`310f1c4120`) |
| 7 no instrumentation for the first measurement | agree; the first measurement was made with nsys alone (2.1); D1 adds stage timers and NVTX |
| 13 rig against product for memory | agree; 2.1 and 2.6 |
| 16 timing card inconsistent | lanes run no GPU; correctness runs are the coordinator's waves on GPU 2; timed holds are booked, on one card for both arms |
| 18 no `gst-inspect` of DeepStream plugins | agree; nothing here needs it |
| 20 colliding step names | lanes are named for what they do; codes are 06a's A1 to F3 |
| 4, 8, 9, 11, 12, 14, 15, 17, 19, 21 to 31 | about plan 05's photo, benchmark and settings lanes; not changed by this plan. Note for 14: A1 adds the rows histogram, so batch sizes are read in rows |

### 6.3 The end-to-end code review (`.claude/tmp/v8_video_e2e_review.md`)

| Item | This plan |
|---|---|
| 1, 7, 13, 20, 26 presentation clock and demuxer | v8-video-robust's (plan 05 L-v); no stage of this plan changes a frame's time |
| 2 busy engine ends a video; shared queue | agree; A1 (key, seam), D1 (wait, retry, `UNAVAILABLE`), plan 05 L-h (pool reservation) |
| 3 panic reported as `video_corrupt` | v8-video-robust for the decoder; D1 for a panic in either stage thread |
| 4 expiry against the interval; 10 lost targets on skipped frames | C1 (plan 05 L-s); before any interval arm |
| 5 frame reuse depends on the tracker's final sync | solved by structure: frames live in ring slots released by events (D1); E1 removes the sync only after D1 |
| 6 same-size sequence with more surfaces; 8 decode errors; 9 interlaced; 25 B-frame order test | v8-video-robust; D1 fills `FrameObs::decode_errors` from its count |
| 11 4K downscale without antialias | an arm of F1; K4b takes either table |
| 12 face cap 100 | C1, the one owner |
| 14 two batcher waits per detector frame | agree; the card is 39 % idle; A1 and D1 |
| 15 about 10 host waits per detector frame | counted as 6.2 blocking calls per frame plus about 100 event calls; A2, D1 and E1 |
| 16 a display delay of 2 to 4 as the cheaper decode-ahead | **differ in part**: it pipelines NVDEC but leaves the analysis serial behind it, and costs surfaces per video; kept as a measured option (C2) |
| 17 complex response maps read back | K5 (B1), read in E1. Computing the similarities on the card is not taken: the detections are on the host |
| 18 allocations per frame in the tracker | done by lane v8-track-speed; the remaining tracked slice per call is A2 |
| 19 rotated frames read uncoalesced | K4a (B1), switched in E2 |
| 21, 22 status precision, colour siting and `colr` | not this plan's; P7.5, and colour siting as an input change after F3 |
| 23 still failures silent; a panic loses an encoder; 24 the fill writes the whole slot | D1; K4b writes each byte once |
| 27 no device test of `video.cu` | A3 |
| 28 tests for items 2 to 9 | with each item's lane |

## 7. Risks and owner questions

| Risk | Response |
|---|---|
| All model sessions share one stream (2.1) | B2 before D1: a stream per session, pinned reads; until then no hand-off wait goes on the shared stream, because one late prep would stall every model on the card |
| A capture during traffic breaks cudakit's contract | captures stay at load (B2); none during traffic |
| A video's result depends on its batch-mates | per-image FP16 overflow rerun (B2); a video's shape from its own geometry only (D2) |
| The rectangular input changes a truth row | it is an input change: every output moves (global attention, border fill), so arms R0 and R1 on the truth decide (5.3); if R1 fails, the square input stays and the pass line of 450 holds at a 71 % busy card (2.4) |
| The staged pipeline is a concurrency change to the service | no stage work inside NVDEC's callback; slots released by events; stub-tested stages with bit-identity against the present path; bounded ring; the 18 service tests kept; a design note and an Opus review before coding |
| The gains of section 2.4 are arithmetic from one profile on a shared host | rows marked [E], [P], [I] and [U]; each lane has its own measured row; W0 replaces the inferred ones; kernel time per frame repeats where frames/s do not |
| A fixed shape set costs programs and graphs | three shapes per model, all captured at load; counted in the base memory row |
| `T_dec` and `T_trk` double the threads per video | 32 threads at 16 videos, all blocking; W0 confirms they do not spin |
| A wider face input (R2) raises GPU time and cannot recover lifecycle misses | measured only after the lifecycle fixes; adopted only if the 6-video row still meets the design target; otherwise R1 |
| The first-layer table differs from the device's division in some byte | the exhaustive test of K1 finds it; the table is then filled on the device once at load |
| K4a cannot equal both `to_rgb_host` and the old cubin | A3 decides first; the old cubin is the reference (3.5) |
| GPU 2 is shared | lanes run no GPU; correctness in the coordinator's waves on GPU 2; timing in booked holds only |
| The memory slope (44 to 47 MiB) has no margin under 45 | the parts are measured on the real engine (W0, then after B2 and D1); if the slope fails, F3 (NV12 look-ahead slots) |
| 4K videos exhaust the card | admission by bytes per resolution: wait or `UNAVAILABLE`, never a fault (2.6) |
| sm_89 and sm_120 cards are not on this host | the cubins are built; running them stays a release item, as in plan 05 |

Owner questions (the recommendation is first; the plan proceeds on it):

1. **Design targets of 600 frames/s at 6 videos and 300 for one video**, with 450 and 200 kept as the pass line.
   *Recommended: yes.*
2. **Backlog videos against photo ingest.** *Recommended: the same class as photos (`Class::Ingest`), one
   fairness key per video, so photo and video batches take turns and each video's look-ahead bounds its share.*
   Classes are strict today (`gpu_sched/src/queue.rs`), so a steady `Interactive` load can starve videos as well
   as photo ingest. The other choice is `Class::Background` for backlog videos; that needs the minimum share for
   lower classes that the sibling's queue has and ours dropped, ported first.
3. **Rectangular detector inputs for video**, adopted if the truth rows are not worse. *Recommended: yes.* The
   photo path keeps its square canvas until plan 05's detector rows ask the same question for photos.
4. **`max_batch_size` 16 for the two video detectors' configs** (32 and 64 today), if plan 05's photo rows show no
   loss. *Recommended: yes; it bounds the arenas and the base memory, and cuts the captures at load from 96 to 32
   per precision.*
5. **A face input of 960 x 544** if arm R2, run after the lifecycle fixes, gains coverage and the speed target
   still holds. *Recommended: yes.*
6. **4K memory**: report it beside the 1080p bar now, admit 4K videos by bytes, and build F3 (the NV12 ring) if the
   1080p slope fails or 4K libraries need more slots than admission gives. *Recommended: yes.*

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
  (unverified in the paper; 06a D2's rung-3 test is the proof).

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
- cudakit 0.3.0, `src/graph.rs` (a capture synchronizes the stream, then pauses cudarc's event tracking on the
  context object, `EventTrackingPause`; its safety contract: every buffer touched is used on one stream only);
  cudarc 0.19.10 as `cudakit::cudarc`, `src/driver/safe/core.rs` (`enable_event_tracking`: slices "record usages
  using CudaEvent"; `disable_event_tracking` is unsafe and context-wide; `CudaContext::new` returns a new context
  object, with its own tracking flag, for the same primary context; `upgrade_device_ptr` creates two events and
  `leak` waits on and destroys them; `record_event`, `wait`, `join`).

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
