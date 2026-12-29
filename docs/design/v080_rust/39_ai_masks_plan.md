# Plan 39: AI masks from clicks, boxes and words, on a picture and over a video

> **Status:** plan and lane cards, 28 Dec 2026. **Nothing was built, compiled, run or measured for this plan.**
> Code was read in this repository, in the service lanes of [plan 38](38_shared_service_in_080_cards.md) that were
> not merged yet, and in the source of the crate sam3rs 0.4.0. No independent review has been done.
> **Owner's decision, 28 Dec 2026:** AI masks are built now, end to end, and served to other apps as well as to this
> product. They join 0.8.0 only if they are green before its last full test round, and they do not hold the release.

Short paths: `FE/` = `engine/crates/frame_engine/src/`, `PROTO/` = `engine/crates/op_vision_proto/`,
`SRV/` = `engine/crates/op_vision_server/src/`, `FAKE/` = `engine/crates/op_vision_fake/src/`,
`KITC/` = `engine/crates/op_vision_conformance/src/`, `SEG/` = `engine/crates/op_segment/src/`,
`SGR/` = `engine/crates/op_segmenter/src/`.
Marks: **(read)** = read in code or in an official page, **[WD]** = a working decision of this plan,
**[I]** = arithmetic, not a measurement. Section L lists what was not checked.

## A. The user's job, and what works when this is done

**The job.** An existing detector finds the objects in a photo. The user labels them in their own classes, cluster by
cluster, then trains a model ([vision and goals](../../VISION_AND_GOALS.md)). A mask is the exact shape of an object,
not only the box around it.

**What masks give that user.** A click on an object gives a tight box and an outline. That mends a loose detector box
without dragging four edges, adds an object the detector missed, and is the raw material of a segmentation dataset.
This is card `msk-label`, optional, on top of the same engine call.

**What masks give another app.** The first outside caller is a video editor. It needs:

| Need | Where it is answered |
|---|---|
| One picture: include points, exclude points and a box, up to 4 objects; score, box and mask at the picture's own size, in about a second | `SegmentPrompt`, stage 1 |
| A range of a video: objects with prompts at given times, followed forward, back or both, one event per frame | `TrackMasks`, stage 2 |
| A later call with more points corrects the result; the caller sends all prompts again | stage 2 for more points at the same time; stage 3 for points at other times |
| A fast and a better mode | the model name of the call (B4). One model at first; stage 5 adds the second |
| Run lengths at frame size, not a coarse grid | `MaskRuns` (B2) |
| Media times, every frame of the range, coordinates of the picture as displayed, a clear answer when a result is cut short, retry when busy, cancel, bounded memory | the rules of `AnalyzeVideo` reused, plus `TrackStop` (B4) |

**Acceptance list.** Each line is a test or a command of section H.

1. A box, one include point, and three points with one exclude point each give one object with a score, a box and a
   mask whose height and width are the displayed picture's, for a JPEG with an orientation tag too.
2. pycocotools decodes our run lengths to exactly the mask the segmenter made.
3. The masks agree with the official implementation of the same model within the bars of section G.
4. With the model loaded, one picture with 4 objects is answered in at most 1 second at p95 on the card it is
   installed on.
5. A call that arrives while the model is not loaded gets `MODEL_LOADING` with a retry hint, and the retry succeeds.
6. A track answers every frame of its range once, with the time the file states, upright, and ends with how it ended.
7. A caller that cancels frees the decoder, the track and its card memory within one frame. The next call is served.
8. A still from an interactive caller is answered while a track runs. It waits for at most one frame step.
9. The segmenter down, not installed or too large for the free memory gives a stated reason, never a hang. Every
   other method goes on.
10. The curation cascade and the open-vocabulary pass answer as before.
11. The fake engine and the kit cover both methods. Another app can build against the fake before a card is free.

**Stages.** Each is useful alone.

| Stage | What works | Cards |
|---|---|---|
| **1 One picture** | Points, box, words; masks as run lengths; the installer; the proof | `msk-contract`, `msk-crate`, `msk-segmenter`, `msk-front`, `msk-proof-still` |
| **2 A range of a video** | Prompts at one time; forward, back, both | `msk-frames`, `msk-track`, `msk-track-front`, `msk-proof-video` |
| **3 Corrections at other times** | Prompts at up to 4 times | `msk-correct` |
| **4 The product's own screens** (optional) | Click to box and outline while labelling | `msk-label` |
| **5 A second model** (optional) | A faster model, or one under Apache-2.0 | `msk-second-model`, a spike first |

**The least worth shipping is stage 1.** It serves the editor's single frame, and the box and outline the labelling
user needs. Stage 2 alone does not make sense without it. If time runs out, stage 1 ships and `TrackMasks` is listed
as not served, `TASK_NOT_BUILT`.

## B. The contract

All of it lands in one card, `msk-contract`, before 0.8.0 freezes the released copy. `TrackMasks` is then listed as
not served until its engine cards merge, as `Oriented` and `Plates` are today. So the released contract does not
change when stage 2 comes later, and the fake engine serves both from the first day.

The package is `op.vision.v1beta1`, unreleased. **No existing field changes its number or meaning.** Three rules
change in words: a prompt may be something else than words, what `PromptCandidate.score` means, and a new method.

### B1. A prompt with points and a box

```proto
// What to find: words, or one object that is pointed at. Exactly one of the two: `text` is set, or at
// least one of `include` and `box`. REQUEST_MALFORMED: both, neither, or `exclude` alone.
message Prompt {
  string text = 1; // max 512 bytes
  // With words: the most objects. With points or a box a prompt has at most one candidate: 0 or 1.
  optional int32 max_candidates = 2; // 1 to 128
  optional float score_min = 3; // 0.0 to 1.0
  // Points on the object. One point alone can mean a part or the whole; a second one, or a box, settles it.
  repeated Point include = 4;
  // Points that are not on the object.
  repeated Point exclude = 5;
  // A box around the object. It means this one object, never "all that look like it".
  Box box = 6;
}
```

- `include` and `exclude` together hold at most **14** points, `MAX_PROMPT_POINTS`. The model's prompt encoder takes 16
  tokens, and a box is two of them (read: SAM 2's `add_new_points_or_box` puts the two corners first with labels 2 and
  3; sam3rs drops the middle of a list longer than its `MAX_CLICKS`). We refuse a 15th point. We never drop one
  silently.
- A point outside 0.0 to 1.0, or not finite, is `REQUEST_MALFORMED`. So is a box with no area.
- `SegmentPromptRequest` gains `bool want_masks = 5` and `string model = 6` (empty: the engine's default).
  `want_outlines` stays.
- `PromptCandidate` gains `MaskRuns mask = 4`, set with `want_masks`.
- `PromptCandidate.score`: for words, how sure the detector is, never below 0.5 because the model gives none lower.
  For points or a box, the model's own estimate of how well the mask fits (predicted overlap). The two are not
  comparable. The comment says so.

### B2. The mask

```proto
// A mask as run lengths, the uncompressed form of COCO ({"size": [height_px, width_px], "counts": runs}):
// the pixels are read down each column, columns from left to right, and the runs alternate, the first
// one background (0 when the first pixel is in the mask). The runs add up to height_px * width_px.
// pycocotools reads it with `mask.frPyObjects(...)`.
message MaskRuns {
  // The size of the displayed picture or frame, equal to its ImageInfo.
  int32 height_px = 1;
  int32 width_px = 2;
  repeated uint32 runs = 3; // max 262144
}
```

- **One order and one first value, stated in the comment and not in a field [WD].** The caller asked that both are
  stated. A field that can hold only one value would be a branch in every client that nobody can test. The form is
  the one the COCO tools read (read: `cocoapi`, `PythonAPI/pycocotools/mask.py`), so nobody needs our code to decode.
- **How fine it is, said honestly.** The model draws its mask on a grid of 288x288 cells over the whole picture and
  the result is scaled up smoothly to the picture's size (read: sam3rs `output.rs`; the official code does the same).
  An edge in a 1920-pixel-wide frame is placed to a few pixels, not to one. SAM 2.1 draws on 256x256. Run lengths at
  frame size remove the stair steps of a coarse grid. They do not add detail the model never saw. The guide says this.
- Above 262,144 runs the item fails with `MESSAGE_TOO_LARGE`. One answer holds at most 2,097,152 runs over all its
  masks, so it stays below the 16 MiB message limit. A prompt whose masks pass it fails alone, with the same reason.
- `MaskGrid` of `Segment` stays as it is: that is another model, with a finished format of
  [plan 34](34_engine_families_and_kernels_plan.md).

### B3. What a client needs to know first

`Limits` gains (numbers after the last one used, 15):

| Field | Live value at first | Ceiling in `PROTO/src/limits.rs` |
|---|---|---|
| `max_prompt_points = 16` | 14 | 14 |
| `max_track_objects = 17` | 4 | 16 |
| `max_track_prompt_times = 18` | 1 in stage 2, 4 in stage 3 | 4 |
| `max_track_frames = 19` | 1,800 (60 s at 30 frames a second) | 1,800 |

`max_track_prompt_times` is what keeps stage 2 honest: the method is served whole, with a stated limit that a client
reads. The model is listed as `sam3`, executor `EXECUTOR_SIDECAR`, with its real load state.

### B4. A mask over a range of a video

```proto
enum Task { /* ... */ TASK_TRACK_MASKS = 16; }

// Follow objects that the caller points at through a range of a video, a mask for each on every frame.
// Requests: one start, then the chunks of an uploaded clip, then one end (as AnalyzeVideo). Responses: a
// frame at a time, then `done`. Nothing is kept: to correct a result, call again with every prompt.
rpc TrackMasks(stream TrackMasksRequest) returns (stream TrackMasksResponse);

message TrackMasksRequest {
  oneof event { TrackStart start = 1; VideoChunk chunk = 2; VideoEnd end = 3; }
}

enum TrackDirection {
  TRACK_DIRECTION_UNSPECIFIED = 0; // as FORWARD
  // From the first prompt time to the end of the range.
  TRACK_DIRECTION_FORWARD = 1;
  // From the last prompt time back to the start of the range, times falling.
  TRACK_DIRECTION_BACKWARD = 2;
  // FORWARD, then from just before the first prompt time back to the start of the range.
  TRACK_DIRECTION_BOTH = 3;
}

message TrackStart {
  string client_ref = 1;
  oneof source { FileKey key = 2; ClipUpload upload = 3; }
  // The range: start_offset <= t < end_offset. Unset: the video's start and end. Every frame shown in it
  // that the direction reaches is answered once.
  google.protobuf.Duration start_offset = 4;
  google.protobuf.Duration end_offset = 5;
  TrackDirection direction = 6;
  repeated TimedPrompt prompts = 7; // 1 to max_track_objects * max_track_prompt_times
  string model = 8;
}

message TimedPrompt {
  int32 object = 1; // the caller's number for the object, 1 to max_track_objects
  google.protobuf.Duration offset = 2; // means the frame shown then; inside the range
  repeated Point include = 3; // together with exclude max 14
  repeated Point exclude = 4;
  Box box = 5;
}

message TrackedMask {
  int32 object = 1;
  float score = 2; // how sure the model is that the object is in the frame, 0.0 to 1.0
  bool visible = 3; // false: hidden or out of the picture; no box and no mask then
  Box box = 4; // the smallest box around the mask
  MaskRuns mask = 5;
}

message TrackedFrame {
  google.protobuf.Duration offset = 1; // the frame's own time (the rule on times)
  ImageInfo image = 2;
  repeated TrackedMask objects = 3; // one per object of the call, by number
}

enum TrackStop {
  TRACK_STOP_UNSPECIFIED = 0;
  TRACK_STOP_COMPLETE = 1; // every frame that was asked for
  TRACK_STOP_MAX_FRAMES = 2; // max_track_frames were answered
  TRACK_STOP_DEADLINE = 3; // the engine stopped before the call's deadline, to be able to say so
  TRACK_STOP_SOURCE_CUT = 4; // the file stopped decoding; cut_short says where
}

message TrackDone {
  TrackStop stop = 1;
  int32 frames_answered_count = 2;
  // The time of the first frame that was asked for and not answered. Set unless COMPLETE.
  google.protobuf.Duration next_offset = 3;
  google.protobuf.Duration media_duration = 4;
  CutShort cut_short = 5;
  ModelRef model = 6;
}

message TrackMasksResponse { oneof event { TrackedFrame frame = 1; TrackDone done = 2; } }
```

Rules that go in the comments:

- **A result that is cut short is an answer, not an error.** The engine stops itself at the deadline minus the
  service's run margin and sends `done` with `TRACK_STOP_DEADLINE`. So a caller that allows 60 s gets the frames that
  fit into 60 s, and the time to go on from. In `BOTH`, a stop in the backward part has a `next_offset` before the
  first prompt time, which tells which part it was.
- Going on in a new call starts without the memory of the first. The caller prompts with a box of the last good frame.
- **No mode field.** The fast and the better mode are two models, and the contract already names a model by `model`.
  An enum with one served value would promise what is not there.
- Prompts for one object at one time are one `TimedPrompt`. A second one for the same object and frame is
  `REQUEST_MALFORMED`. So is an object number that skips, a time outside the range, or more prompt times than the limit.
- Busy is `QUEUE_FULL` or `CLIENT_IN_FLIGHT_LIMIT` with `RetryInfo`, as everywhere. No new reason is needed.

## C. Which model: three options

Figures are as published by their authors on their hardware. **None is ours.** The papers' speeds are on other cards
than the crate's, so rows cannot be compared across that line.

| | **A. SAM 3 tracker, crate sam3rs 0.4.0, in our segmenter** | **B. SAM 2.1, NVIDIA's ONNX graphs on the engine's TensorRT executor** | **C. SAM 2.1 or SAM 3 in PyTorch (Transformers), a Python side-car** |
|---|---|---|---|
| Licence of the code | Apache-2.0 | Apache-2.0 (Meta's code, NVIDIA's export scripts) | Apache-2.0 (SAM 2.1, Transformers) |
| Licence of the weights | SAM License, gated download | Apache-2.0, open download | as the model |
| Points and a box, one picture | points yes; a box for one object needs a small crate change (the weights of the corner labels are already loaded) | yes; no refinement from an earlier mask: the export fixes `mask_inputs=None` | yes |
| Words | yes, as today | no | SAM 3 only |
| Following through video | yes, from clicks on the first frame, forward; back by feeding the frames in reverse | the four networks only. **No host code for the memory bank is given** (read: the repository's README and export script) | complete |
| Prompts at several times | no; needs a crate change (section D4) | no: the export takes the distance to one prompted frame (`cond_frame_id_diff` is a scalar), so the export changes too | yes |
| Accuracy, clicks, mean IoU after 1, 3, 5 clicks (SA-37, SAM 3 paper table 6) | 66.1, 81.3, 85.1 | 66.4, 80.3, 84.3 (large) | as the model |
| Accuracy, video, J&F on SA-V val and test (SAM 3 paper table 5) | 83.5, 84.4 | 77.9, 78.4 (large) | as the model |
| Memory, as published | 3.4 to 3.7 GB peak at 720p, one RTX 5090 | not published for this route | 5.6 to 6.0 GB for SAM 3, by the crate's author |
| Speed, as published | 31 ms to encode a picture, 1.5 ms a click; 35 ms a frame with 1 object, 44 ms with 3; one RTX 5090 | 64.1 frames a second for base+, 39.5 for large; A100, PyTorch compiled, not this route | as the paper |
| What it adds to our build | nothing new: image, weights, licence display and callers ship today | 4 engines per card, the export image, a memory bank of our own, all of its tests | a PyTorch serving image, which 0.8.0 removed on purpose |
| Work | **least** | about double A [I] | medium, and against the 0.8.0 rule |

**Recommendation: A.** The model, its weights, its licence step and its image are already installed by the profile
`segmenter`. It has the better published accuracy. The engine work (door, clips, frames, masks) is the same for every
option, so it is not lost if the model changes: the segmenter holds the model behind a trait (D2).

**What would change this:**

1. The owner does not accept the SAM License for what the other apps do. Then B, for all but words.
2. The crate change cannot be shipped (question 2, section K), or it fails the parity bars. Then stage 1 still works
   with points, B is taken for video.
3. A track does not fit beside what a 12 GB install needs even alone on the card, or one frame takes so long that
   60 s of deadline gives less than a few seconds of video.

**Not chosen, and why.** SAM 3.1 (March 2026) follows many objects faster and scores a little higher, but no
maintained runtime without PyTorch that we found has it. EdgeTAM (Apache-2.0) is made for phones. The Rust crates and community
ONNX files we found for SAM 2 video are a GPL-3.0-only crate with a few hundred downloads and a model page with none.
NVIDIA's DeepStream mask tracker is a closed plugin that takes its objects from a detector, not from a person's click.

### C1. The licences, in their own words

**SAM 3** ([LICENSE](https://github.com/facebookresearch/sam3/blob/main/LICENSE), "Last Updated: November 19, 2025").
The text is the same as `docker/segmenter/LICENSE.SAM`, compared for this plan.

- 1.a: "You are granted a non-exclusive, worldwide, non-transferable and royalty-free limited license … to use,
  reproduce, distribute, copy, create derivative works of, and make modifications to the SAM Materials."
- 1.b.i: "If you distribute or make the SAM Materials, or any derivative works thereof, available to a third party, you
  may only do so under the terms of this Agreement and you shall provide a copy of this Agreement with any such SAM
  Materials."
- 1.b.v: "You agree not to use, or permit others to use, SAM Materials for any activities subject to the International
  Traffic in Arms Regulations (ITAR) or end uses prohibited by Trade Controls, including those related to military or
  warfare purposes, nuclear industries or applications, espionage, or the development or use of guns or illegal
  weapons."
- 8: "Meta may modify this Agreement from time to time; provided that they are similar in spirit to the current version
  of the Agreement, but may differ in detail to address new problems or concerns. All such changes will be effective
  immediately. Your continued use of the SAM Materials after any modification to this Agreement constitutes your
  agreement to such modification."

**The owner must accept** (question 1): 1.b.v now reaches every app that calls the engine, and clause 8 lets the terms
change later, within that limit. We ship no weights: each install downloads its own copy under its own account, as today.

**SAM 2.1** ([README, License](https://github.com/facebookresearch/sam2#license)): "The SAM 2 model checkpoints, SAM 2
demo code (front-end and back-end), and SAM 2 training code are licensed under Apache 2.0". Nothing to accept.

## D. How it is built

### D1. Where the model runs: in the segmenter service, reached through the engine

```text
other app ---> frame-engine: sign-in, bounds, class, deadline, decode, rotation, times
                    |  squares of 1008x1008 RGB (3 MB) + prompts        ^ run lengths, boxes, scores
                    v  gRPC on the compose network, no published port   |
               segmenter: SAM 3 on one model thread, loaded on demand
```

Why not inside the engine:

- sam3rs brings its own CUDA wrapper and cuBLAS. The engine uses another build of the same wrapper, and plan 00 says
  one binary never links both. `scripts/codegen/check_layering.py` forbids the dependency until its phase 8.
- Its memory pool never shrinks while the model is loaded (read: release threshold `u64::MAX`), and CUDA state after a
  panic is unknown. In its own process both end with the process.
- The segmenter already runs, ships and is called by curation. One copy of the weights on the card serves both.

Why other apps do not call the segmenter: it has no sign-in, no classes, no clip handling, and it does not turn
pictures upright. The engine has all four.

**What crosses the line is a square of 1008x1008 RGB8, 3,048,192 bytes, for a photo and for a video frame.** That is
exactly what the model takes: it squeezes every picture to that square (read: sam3rs `cuda/image.rs`). The engine
decodes and scales on the card, so a 100-megapixel photo and a 4K frame cost the same 3 MB, and HEIC and RAW work. The
display size travels beside it, and the mask comes back at that size.

### D2. The segmenter

- A new crate `engine/crates/op_segment_proto` (package `op.segment.v1`, internal, never in the published client):
  `Load`, `State`, `Masks` (unary), `Track` (bidirectional stream). Built with tonic and prost as the other protos.
- `op_segmenter` serves it on a second port, `SEGMENTER_GRPC_PORT` 8001, beside the HTTP port. No compose file
  publishes it. The HTTP routes and their answers do not change.
- `SEG/segmenter.rs`: the job becomes an enum: `Job::Words` (today's), `Job::Shapes { square, display, shapes }`,
  `Job::TrackBegin`, `Job::TrackStep`, `Job::TrackEnd`. `trait Engine` gains `shapes`, `begin`, `step`, `end`. A second
  model is a second implementation of that trait.
- **Order of work.** Two bounded queues in front of the one model thread, 16 places each: `live` and `interactive`
  first, `bulk` and `backfill` (and the HTTP callers) after. The thread takes one job at a time, and a track gives one
  frame step per job, so a still waits for at most one step. After 8 jobs of the first queue one of the second is
  taken, so bulk work goes on.
- **One track at a time** (`MAX_TRACKS` = 1 **[WD]**). A second is refused `QUEUE_FULL` with a hint. The number is
  raised when the card run shows the memory.
- `TrackStep` is skipped and the track ended when its stream is gone. Its memory frames go back to the pool at once.
- Memory per object is bounded by the model: at most 4 prompted frames, 6 recent ones and 16 pointers.

### D3. Loading, unloading and card memory

| | Figure | Source |
|---|---|---|
| The library's start set on a 12 GB card | 6,762 MiB | measured, [GPU sizing](../../../docs-site/docs/deployment/gpu-sizing.mdx) |
| Free beside it after reserve and margin | 2,881 MiB | same page |
| SAM 3 weights in bf16 | about 1,650 MiB | [I], 857 million values of 2 bytes, from the crate's weight list |
| The segmenter, all together | "about 2 GB" | our sizing page; how it was measured is not known |
| Peak while following a video | 3.4 to 3.7 GB | the crate's author, one RTX 5090 |

So on 12 GB **one picture may fit beside the library's start set, a track probably does not**. The engine alone, with
no model loaded, holds 350 MiB on that card, so an install of only the engine has room.

- **Load.** `SEGMENTER_LOAD` = `start` (default, today's behaviour) or `on_demand`. The installer writes `on_demand`
  for the footprints `tiny` and `small` and for `--tiers engine`.
- **Unload.** `SEGMENTER_IDLE_UNLOAD_S`, default 0 = never, and 300 where the installer writes `on_demand`, the same
  numbers as `OP_MODEL_IDLE_UNLOAD_S`. Dropping the model destroys its pool, which gives the memory back to the driver
  (read: `Drop for Device` in sam3rs `cuda/gpu.rs`; to be confirmed on a card, H row 14).
- **Before a load** the segmenter reads the card's free memory (`nvml-wrapper`, already in the workspace) and refuses
  when less than `SEGMENTER_NEED_MIB` plus 1,024 is free: `MEMORY_BUDGET` with a hint. The engine reads the same real
  number before its own loads, so neither relies on the other's bookkeeping. This is what plan 35 calls booking it.
- **The wait.** A call waits for a load for at most 10 s or until its deadline, then `MODEL_LOADING` with a hint of 5 s;
  the load goes on. Our own gate run saw 18.5 s from container start to a loaded model, so the first call after an
  unload is normally refused once.
- **Health.** An unloaded `on_demand` segmenter is healthy: `GET /health` answers `"loaded": false,
  "status": "idle"`, and `SGR/probe.rs` takes `idle` as good. The HTTP routes start a load and answer 503 with
  `Retry-After`, which the curation callers already retry.
- **Card.** `SEGMENTER_GPU_ID` may name another card than the engine's. Nothing here needs the same one, because the
  squares travel through host memory.

### D4. The crate change

sam3rs is another author's crate (Apache-2.0, last release 0.4.0). Our rule: a change goes on a branch of the crate's
own repository, in its author's style and with tests, to be offered upstream, and never as a copy in this tree. The
branch starts at the 0.4.0 release:

| Change | Where | Stage |
|---|---|---|
| `Prompt box`: corner tokens with labels 2 and 3 ahead of the points. The four rows of `prompt_encoder.point_embed.weight` are loaded already | `prompt.rs`, `cuda/point.rs` `sparse_tokens`, `cuda/pipeline.rs`, `cuda/video.rs` | 1 |
| `RgbImage::with_display_size(w, h)`: points are read and masks written at that size, the pixels stay as they are | `image.rs`, `cuda/pipeline.rs`, `cuda/video.rs` | 1 |
| Several prompted frames: all are encoded first, then the rest is followed; the nearest 4 by distance count, with a signed distance for the pointers. Today `selection()` takes the last 4 and computes `t - f.frame` on an unsigned number | `cuda/video.rs` | 3 |

`engine/Cargo.toml` gets one marked `[patch.crates-io]` entry with an exact git revision, and `engine/deny.toml` names
that one URL under `allow-git`. The entry goes when upstream releases the change.

### D5. The engine's side

- **A picture.** `FE/front/vision/masks/still.rs` runs one photo with one branch, `square`, that writes the frame
  into a 1008 slice of the input region and reads it back to the host. It is a round-1 input like every other. The
  recipe is the one that matches the crate's own scaling (bilinear with antialiasing): `msk-front` finds out first
  which of the contract's `frame_recipes` does, and adds none if one does.
- **A video.** `FE/video/squares.rs` gives a stream of `(time, square)` for a list of frame times, rising or falling,
  from the video service's decoder, its colour conversion and its rotation.
- **Falling times.** A decoder only runs forward. So: seek to the key frame at or before the wanted window
  (`PacketSource::seek`), decode up to it, keep the last `MAX_HELD_SQUARES` = 128 frames in host memory (390 MB),
  hand them out in reverse, then take the window before. A group of pictures longer than 128 frames is decoded once per
  window. Memory is bounded whatever the file is.
- **Shared, not copied, from card `svc-clips`:** the scratch file (`spool.rs`), the upload checks, the frame list
  (`frames.rs`), the video slots, the limit of one hour of media, the setting `OP_FRAME_ENGINE_CLIPS`, and the rule
  that a caller which stops reading is ended after 60 s. `msk-track-front` moves what both need up into
  `FE/front/vision/clips/`. It does not write a second one.
- **The order of refusals** is plan 38's: signed in, bounds, mount, names, task on, model installed, cap, load. A
  mask call holds one place of the caller's cap for its whole length.
- **The task is on** when `OP_FRAME_ENGINE_SEGMENTER` holds an address (`segmenter:8001`; empty is off). No answer from
  it within 2 s: `MODEL_NOT_INSTALLED` if it was never seen, else the retryable reason of an engine that is not ready.
- One gRPC channel, one call timeout equal to what is left of the deadline, no retry inside the engine.

### D6. The two forms of a mask, in one place

`mask_outline` is the leaf crate that plan 34 card `fam-route-segment` (J6) moves `mask_polygon` into. **Whichever of
the two cards lands first creates it.** This plan adds a module to it:

| | Class-based masks (plan 34) | Masks from prompts (this plan) |
|---|---|---|
| Model and kernel | `yolo_mask_grid_u8`, 160x160 in the box, inside the engine | SAM 3, in the segmenter |
| On the wire | `Segment`, `MaskGrid` | `SegmentPrompt` and `TrackMasks`, `MaskRuns` |
| Outline | `mask_outline::polygon` | the same function |
| Run lengths | not needed; if wanted later, `mask_outline::runs` | `mask_outline::runs` |
| Storage and screen | `detections.mask_polygon`, drawn by `CropSourceContext.svelte` | the same column and screen (card `msk-label`) |

## E. The cards

Rules of every card: those of plan 38 (patches from an uncommitted worktree, one cargo command at a time, one lane per
file set, host checks only; the coordinator runs the card). Sizes: S below 400 changed lines, M below 900, L below
1,400, tests included, generated files not. **Before any card: `svc-clips` is merged.** It edits the same proto,
`capabilities.rs` and `service.rs`.

```text
msk-contract --+-> msk-front ------+-> msk-proof-still    (stage 1 done)
msk-crate -> msk-segmenter --------+
                                   +-> msk-track --+
msk-frames ------------------------------------------> msk-track-front -> msk-proof-video   (stage 2 done)
                                                       msk-correct (stage 3), msk-label, msk-second-model
```

`msk-contract`, `msk-crate` and `msk-frames` touch different files and can run at the same time.

### msk-contract (M)

- **Files.** `PROTO/proto/op/vision/v1beta1/vision.proto`, `PROTO/src/limits.rs`; `SRV/bounds.rs` and its tests;
  `FAKE/{bounds,validate,answers,replies,capabilities,models,service}.rs`, new `FAKE/masks.rs`, `FAKE/track.rs`;
  `KITC/wire.rs`, new `KITC/checks/masks.rs`, `KITC/checks/track.rs`, the skip list of
  `tests/native/test_native_vision_kit.py`; the client's generated stubs and new
  `clients/python/src/openprocessor_vision/masks.py`; new crate `engine/crates/mask_outline` with `src/runs.rs` (and
  `polygon.rs` moved from `SEG/polygon.rs` if J6 has not done so); `docs-site/docs/reference/vision-methods.mdx`.
- **Types.** `mask_outline::runs::{encode(mask: &[u8], width: usize, height: usize) -> Vec<u32>, bounds(...) ->
  Option<PixelBox>}`: a row-ordered byte mask in, COCO runs out. In Python: `mask_to_coco(mask) -> dict` (the dict
  pycocotools takes) and `mask_to_array(mask)` (numpy as an extra, not a new hard dependency).
- **The fake** answers an ellipse in the box, or around the first include point, minus a disc at each exclude point. So
  a client sees its points matter. In a track the shape moves with the time. A caller's hidden frame comes from the
  existing steering words.
- **Kit checks.** `X1` a box answers one candidate inside a margin of the box, a mask whose size is `ImageInfo` and whose
  runs add up. `X2` an exclude point changes the answer. `X3` words and a box together, exclude alone, 15 points: each
  `REQUEST_MALFORMED`. `X4` the mask's bounds equal `box`. `T1` every frame of the range once with the file's times.
  `T2` falling times for back, forward then back for both. `T3` a hidden object has no box and no mask. `T4` a small
  deadline ends with `done` and a `next_offset`. `T5` a cancel, then the next call is served.
- **Seen red.** Each kit check against a planted fault of the fake (`KITC/../tests/seen_red.rs` has the pattern): row
  order instead of column order; first run foreground; size of the coded and not of the displayed picture; an exclude
  point ignored; one frame twice; a hidden object with a mask; no `done`.
- **Checks.** fmt, clippy, nextest of the five crates, `buf lint` and `buf breaking`, the client's tests, the docs check.

### msk-crate (S)

- **Files.** The first two rows of D4 in the crate's own repository, its tests, its changelog; here `engine/Cargo.toml`,
  `engine/Cargo.lock`, `engine/deny.toml`, `ATTRIBUTION.md`.
- **Tests, in the crate's own style.** Host: the token list of a box and two points equals a fixture written by the
  official code (corners first, labels 2 and 3, the padding token last). On a card: its parity suite with a box prompt
  added; a picture given as a 1008 square with a display size equals the same picture given whole, within the crate's
  bar for masks.
- **Plants.** Labels 2 and 3 swapped; corners after the points; display size ignored.
- **Needs the owner:** question 2 before anything is pushed. Until then the branch is used locally and the card
  cannot merge, because an image build must be able to fetch the revision.

### msk-segmenter (L)

- **Files.** New crate `engine/crates/op_segment_proto`; `SEG/{segmenter,model,candidate}.rs`, new `SEG/{shapes,queue,
  residency}.rs`; `SGR/{settings,serve,probe,main,routes}.rs`, new `SGR/grpc.rs`; `docker/segmenter/`, the layering
  table in `scripts/codegen/check_layering.py` (one row for each new crate).
- **Types.** `Residency { Off, Loading, Ready, Idle, Failed(String) }` replaces the start-only `Status`; `Queues` with
  the 8 to 1 rule; `Shape { include: Vec<(f32, f32)>, exclude: Vec<(f32, f32)>, corners: Option<[f32; 4]> }`. At most 16
  shapes go to one call of the crate.
- **Limits.** gRPC message 8 MiB, 16 places per queue, 32 shapes, squares of exactly 3,048,192 bytes, a display side of
  1 to 16,384.
- **Seen red, all on the stub engine of the crate's tests.** A first-queue job passes eight waiting ones of the second,
  and the ninth of the second is not starved. An idle model is dropped after the set time and never during a job. Two
  calls that arrive during a load cause one load. Too little free memory is refused before the load starts. A caller
  that left is skipped. A panic marks the service failed and answers the job. Today's HTTP answers are byte-equal to
  their fixtures.
- **Plants.** The idle clock not reset by a job; one queue; the free-memory test after the load.

### msk-front (L)

- **Files.** New `FE/front/vision/masks/{mod,still,remote,settings}.rs`, new `FE/stub_masks.rs`;
  `FE/front/vision/{mod,service,capabilities}.rs`; the photo branch: `FE/wire/plan.rs`, `FE/photo/region.rs`,
  `FE/photo/mod.rs`, `FE/engine/gpu.rs`, `FE/photo/fake.rs`; `src/config/env_catalog.toml`, `docker-compose.yml`,
  `deploy/compose/docker-compose.engine-only.yml`, `deploy/helm/openprocessor/`, `scripts/lib/engine_tier.sh`,
  `scripts/lib/footprint.sh`, the installer's tier list; the docs of section I.
- **Types.** `trait Masks: Send + Sync { async fn shapes(&self, ask: MaskAsk) -> Result<Vec<MaskAnswer>, Refusal>; async
  fn track(&self, ask: TrackAsk) -> Result<TrackEvents, Refusal>; async fn state(&self) -> MaskState; }`: the seam that
  the stub fills, as `Clips` is for videos.
- **Words too.** With this card `SegmentPrompt` is served whole: words, points and boxes, mixed in one call, one encode
  of the picture.
- **Seen red.** The kit on the stub engine, where `TASK_SEGMENT_PROMPT` leaves the list of methods not served. The
  square of a photo with each of the 8 orientations against a host reference, to one grey level. The segmenter down,
  slow or dying in the middle: the stated reason inside the deadline, and `Detect` served meanwhile. The caller leaves:
  the segmenter's job is dropped. No log line with a point, a word or a reference.
- **Plants.** The orientation left out; points scaled by the coded size; no timeout on the channel.
- **Installer.** `--tiers engine,segmenter` is new: the engine alone plus the segmenter. An upgrade writes no new line
  for an install without the segmenter.

### msk-proof-still (S, then a card run)

`scripts/validation/mask_accuracy.py` with the modes `reference` and `check` (section G), its host test on 3 stored
answers, and one live test in `tests/live/test_vision_masks.py`.

### msk-frames (M)

- **Files.** New `FE/video/squares.rs` and `squares/tests.rs`; small openings in `FE/video/{clip,device,kernel}.rs`. No
  front file.
- **Types.** `SquareAsk { times: Vec<i64>, falling: bool }`; `Square { at_us: i64, display: (u32, u32), rgb: Bytes }`;
  `fn squares(...) -> impl Stream<Item = Result<Square, VideoError>>`, at most 4 ready ahead of the reader.
- **Seen red, with a stub decoder on the host.** The falling list of a file with B-frames and uneven frame times is the
  rising list reversed. A group of pictures of 300 frames is never held beyond 128. Dropping the stream stops the decode
  within a frame. A file that breaks off gives the frames before the break. On a card: the squares of a rotated clip
  against a reference decode, to the tolerance that the video goldens use.
- **Plants.** Decode order taken for display order; the window one frame short at its edge; the rotation after the
  squeeze and not before.

### msk-track (M)

- **Files.** `SEG/track.rs`, `SEG/model.rs`, `SGR/grpc.rs`, the `Track` call of `op_segment_proto`.
- **Rules.** The number of frames is known before the start, because the crate needs the true count. `BOTH` is two runs
  from the same prompted square, held once. The score is the logistic of the crate's object score; `visible` is a score
  above 0.5, which is the crate's own rule of a logit above 0.
- **Seen red, on the stub.** A still between two steps. A second track refused. A stream that ends or breaks frees the
  track. The two halves of `BOTH` do not share memory frames.

### msk-track-front (L)

- **Files.** New `FE/front/vision/masks/track.rs`; what moves out of `FE/front/vision/clips/call.rs` to be shared;
  `service.rs`, `capabilities.rs`, `FE/stub_masks.rs`.
- **Seen red.** The kit's `T1` to `T5` on the stub, where `TASK_TRACK_MASKS` leaves the not-served list. The clip file
  is gone after each kind of end: normal, refused, cancelled, deadline, stop of the engine. A caller that reads slowly
  holds at most 4 squares and 4 answers.
- **Plants.** `done` sent after the deadline; a frame of the range missing after a window change; the scratch file kept
  by the reader.

### msk-proof-video (S, then a card run)

The video mode of `mask_accuracy.py` and `tests/live/test_vision_track_masks.py`.

### msk-correct (M in the crate, S here)

The third row of D4, then `max_track_prompt_times` = 4 and the rules for several prompted frames. Host test: which
frames are remembered at each step, against a table written by the official code, also when a prompted frame lies
ahead. Kit check `T6`: a second prompt at a later time changes the frames near it. Plant: the last four instead of the
nearest four.

### msk-label (M, optional, the product's own screens)

- **What the user does.** In the item's detail, "Mask from a click": click the object, click again to add, click with
  the modifier key to leave a part out. The outline and the tight box appear, then **Use this box**.
- **How.** One new curation route asks the engine through the Rust engine client and answers the outline and box.
  Saving goes through the existing box edit: a claim of the person, so the lock rule holds. The outline goes into
  `detections.mask_polygon`. No migration is expected. If one is, it takes the next free number at merge.
- **Not in it:** a segmentation dataset export and training on masks. They belong to plan 34's segment family.
- **Checks.** Contracts regenerated, component tests, an e2e step with the fake, the page looked at in a browser.

### msk-second-model (spike first, optional, after 0.8.0 unless question 1 is answered no)

SAM 2.1 small or base+ through option B. The spike has a fixed end and answers two things on the host and one
card: does NVIDIA's export give the masks of the official code for a box and for clicks, and what does the memory bank
take. It adds an export, so it lands in the one export batch before a round (F), never between rounds.

## F. Weights, install and the round

- **No new download.** The tracker's weights are in the file that `scripts/lib/segmenter_weights.sh` installs today
  (`facebook/sam3` at a pinned revision, 3.4 GB, checked by SHA-256). It needs the person's Hugging Face token and
  acceptance, or `OP_SEGMENTER_WEIGHTS_SOURCE`. The model cache is not touched by stages 1 to 4.
- **No export changes** in stages 1 to 4, so no engine is rebuilt. Two images change: `segmenter` and `frame-engine`.
- **When it joins.** Stage 1 merges into the release branch before the last full round starts, with stage 2 if that is
  green by then. After the round has started nothing of this plan merges.

## G. How accuracy is proven

The reference is the official implementation of the same weights, run once in a throwaway PyTorch container on the
same inputs and prompts. Its answers are kept outside the repository with the image list and the commands.

| | One picture | A video |
|---|---|---|
| Public data | COCO val2017, 500 objects by a fixed seed, at least 32x32 pixels, no crowds | SA-V val (CC BY 4.0): 155 videos, 293 objects; 30 videos in the round, all of them once |
| Prompts | the true box; 1 click at the point farthest from the edge; 3 clicks, each next one in the largest error | the true box on the first annotated frame; then 3 clicks |
| Measure | mean IoU with the truth; IoU with the reference mask | J&F by the dataset's own `sav_evaluator.py` |
| Bar | not more than 0.005 below the reference; median IoU with the reference at least 0.98 | not more than 0.5 points below the reference |

- **The published video figures are no bar for us.** That protocol starts from the true mask of the first frame. We
  start from a box or clicks. Only the reference run on our prompts can be compared.
- DAVIS is not used: its site states a non-commercial licence.
- A second reference run gives the noise. If the noise is wider than a bar, the bar becomes the noise, written down.
- One look by a person: 20 masks drawn over their pictures, among them hair, wheels with spokes and glass.

## H. The tests, and what only each proves

| # | Test | Tier | What no other test proves |
|---|---|---|---|
| 1 | `mask_outline::runs` against vectors made by pycocotools | rust-host | the form is COCO's, empty and full masks too |
| 2 | Bounds of the new fields in the server and in the fake | rust-host | the ceilings hold; the table covers each new field |
| 3 | Each kit check against its planted fault | rust-host | the kit can see the fault |
| 4 | The kit on the fake | rust-host | the fake keeps the contract |
| 5 | The kit on the stub engine | py-native | door, order of refusals, streams and cancel of the real front |
| 6 | The segmenter's queues, residency, idle and panic on a stub model | rust-host | the scheduling rules, with a held clock |
| 7 | Today's HTTP answers of the segmenter | rust-host | curation sees no change |
| 8 | Falling frame lists with a stub decoder | rust-host | order and bounded memory going backward |
| 9 | Squares of the 8 orientations and of a rotated clip | rust-gpu-device | the pixels the model gets are upright and scaled as it expects |
| 10 | The Python client's mask helpers and a call on the fake | py-offline | another app's code path |
| 11 | Compose, chart and installer rows for the new settings | py-offline | off by default, no published port, an upgrade needs no step |
| 12 | `tests/live/test_vision_masks.py`: box, clicks, words; the segmenter stopped and started | py-gpu | the whole path with the real model; recovery |
| 13 | `tests/live/test_vision_track_masks.py`: both directions, cancel, a still during a track | py-gpu | the whole path for a video |
| 14 | Card memory before a load, at the peak, after the unload | vram-table | what D3 only estimates |
| 15 | `mask_accuracy.py check` | the coordinator's card run, once per change of the model or crate | accuracy |

No new tier. Rows 12 and 13 use the images and the stack that `py-gpu` already starts. The segmenter is added to that
stack with the installed weights. **Without weights rows 12 to 15 fail and say so. They do not skip.** Rows 5 and 12
overlap on the answers' form on purpose: 5 runs on every push, 12 only with a card.

## I. Security, settings and docs

**Security.** The table of plan 38 section F holds. New here:

| Danger | What holds it |
|---|---|
| A caller fills the card | 4 objects, 14 points, 1 track, 1,800 frames, a deadline of at most 300 s; the segmenter's bounded queues |
| A caller fills the host's memory | 3 MB a frame, 128 held frames, 4 ahead, the runs' ceilings |
| A huge or damaged file | the existing decode limits; the segmenter never sees a file, only pixels |
| Another container calls the segmenter | the port is not published and only on the product's own network, not on the network other apps join; the chart's network policy lets only the engine and the curation workers in |
| Words or points in a log | refused by the log test of row 5 |
| The crate's git source | one URL, one exact revision, in `deny.toml` |

**Settings** (each in `src/config/env_catalog.toml`, and nowhere else by hand): `OP_FRAME_ENGINE_SEGMENTER` (empty),
`SEGMENTER_GRPC_PORT` (8001), `SEGMENTER_LOAD` (`start`), `SEGMENTER_IDLE_UNLOAD_S` (0), `SEGMENTER_NEED_MIB` (set
from row 14). The installer writes the first when the tier `segmenter` is on.

**Chart.** The segmenter has no template today. `msk-front` adds one, off by default, with a claim for the weights and
one replica.

**Docs.** `vision-methods.mdx` (both methods, the meaning of the scores, the grid of 288);
`use-the-engine-from-another-app.mdx` (a click to a mask in ten lines of Python, how to correct, how to go on after a
stop, the licence sentence); `gpu-sizing.mdx` (measured numbers in place of "about 2 GB"); `INSTALLATION.md` (the tier);
`docker/segmenter/README.md`; `CHANGELOG.md`; `ATTRIBUTION.md`.

## J. What can go wrong, and what is cut first

| Risk | Sign | What then |
|---|---|---|
| The crate change may not be published | question 2 | stage 1 with points only. The box prompt is refused in the capability's words, the picture is sent whole. No approximation of a box by "all that look like it" |
| A track does not fit on 12 GB | row 14 | the guide says so; `MEMORY_BUDGET` with the reason; a second card or the engine alone |
| The unload does not give the memory back | row 14 | the segmenter ends its process when idle and compose starts it again |
| Following is slow on the installed cards | the first card run | the number is published as it is; every second frame is not offered as every frame |
| One author maintains the crate | an unanswered request | the model trait, then option B |
| `svc-clips` is late | not merged | stage 1 does not need it except for the shared files; stage 2 waits |

**Cut order when time runs out:** `msk-second-model`, `msk-label`, `msk-correct`, then all of stage 2. Never cut:
`msk-proof-still`, the kit checks, the refusals.

## K. Questions for the owner, each with the default this plan takes

1. **Do you accept the SAM License for what your other apps do with it** (C1: no military, weapons or espionage use, and
   terms that Meta can change)? Default: **yes**, since the product already installs this model under it. No means
   option B and no video masks in 0.8.0.
2. **May the changed copy of sam3rs be pushed to a public fork, and offered to its author as a pull request?** Default:
   **not until you say yes**, because both are public. Without the fork there is no box prompt in 0.8.0.
3. **Does stage 2 have to be in 0.8.0?** Default: **no**. Stage 1 joins if it is green, stage 2 if it is green in time,
   and the release waits for neither.
4. **On a 12 GB card beside the photo library, may masks be refused when the memory is taken?** Default: **yes**, with a
   reason and a retry hint. The library's own models are never pushed out for them.
5. **The labelling screen (`msk-label`) in 0.8.0?** Default: **no, right after it**.
6. **Is SA-V, 24 frames a second and CC BY 4.0, fine as the test set on this machine?** Default: **yes**, on the
   dataset store, with the attribution in the report.

## L. Not verified

- No line of this was compiled or run. Our own speed and memory for clicks and video are unknown. The published ones
  are from one other card.
- That dropping the model returns all of its memory, and that a second load in one process works.
- That an engine scaling recipe equals the crate's. The parity bar decides.
- The size and form of the unmerged service lanes: names in `FE/front/vision/` were read in worktrees that were
  still changing.
- The licence of the DAVIS data was read from the page's metadata only.
- SAM 3.1 was judged from Meta's release note. No runtime for it was tried.
- Whether the crate's author takes changes. All past issues and requests are closed.

## M. Pages and sources read, 28 Dec 2026

- SAM 2: [repository, licence, predictors](https://github.com/facebookresearch/sam2),
  [paper](https://arxiv.org/abs/2408.00714), [SA-V dataset and evaluator](https://github.com/facebookresearch/sam2/tree/main/sav_dataset),
  [weights, base+](https://huggingface.co/facebook/sam2.1-hiera-base-plus)
- SAM 3: [repository and licence](https://github.com/facebookresearch/sam3), [paper](https://arxiv.org/abs/2511.16719),
  [weights](https://huggingface.co/facebook/sam3)
- sam3rs 0.4.0: [repository](https://github.com/avencera/sam3rs), [documentation](https://docs.rs/sam3rs/0.4.0), the
  released source
- NVIDIA: [SAM 2 export for ONNX and TensorRT](https://github.com/NVIDIA-AI-IOT/deepstream_tools/tree/main/sam2-onnx-tensorrt),
  [DeepStream mask tracker sample](https://github.com/NVIDIA-AI-IOT/deepstream_reference_apps),
  [Isaac ROS image segmentation](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_image_segmentation)
- Transformers: [SAM 2 video](https://huggingface.co/docs/transformers/model_doc/sam2_video),
  [SAM 3 tracker video](https://huggingface.co/docs/transformers/model_doc/sam3_tracker_video)
- [EdgeTAM](https://github.com/facebookresearch/EdgeTAM), [COCO mask API](https://github.com/cocodataset/cocoapi),
  [DAVIS](https://davischallenge.org)
