# Plan 39: AI masks from clicks, boxes and words, on a picture and over a video

> **Status:** plan and lane cards, 28 Dec 2026, corrected the same day after an independent review (section N lists
> each finding and what was done). **Nothing was built, compiled, run or measured for this plan.** Code was read in
> this repository, in the service lanes of [plan 38](38_shared_service_in_080_cards.md) that were not merged yet, and
> in the source of the crate sam3rs 0.4.0.
> **Owner's decision, 28 Dec 2026:** AI masks are built now, end to end, and served to other apps as well as to this
> product. They join 0.8.0 only if they are green before its last full test round, and they do not hold the release.
> **Owner's decisions, later the same day:** the model is **SAM 3**, because it is easier and faster to build. It must
> work end to end on this engine first, to prove it. SAM 2.1 comes later, as a second model that a caller can pick. A
> public fork of the crate is not approved, so there is no box prompt yet (question 2).
> **What can start now:** card `msk-crate` (section E). It needs no other card, no fork and no GPU.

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
| One picture: include points, exclude points and a box, up to 4 objects; score, box and mask at the picture's own size, in about a second | `SegmentPrompt`, stage 1. The box needs the owner's yes to a public fork (question 2); points do not |
| A range of a video: objects with prompts at given times, followed forward, back or both, one event per frame | `TrackMasks`, stage 2 |
| A later call with more points corrects the result; the caller sends all prompts again | stage 2 for more points at the same time; points at other times need the fork (`msk-correct`) |
| A fast and a better mode | the model name of the call (B4). One model at first, so one mode; `msk-second-model` adds the second |
| Run lengths at frame size, not a coarse grid | `MaskRuns` (B2) |
| Media times, every frame of the range, coordinates of the picture as displayed, a clear answer when a result is cut short, retry when busy, cancel, bounded memory | the rules of `AnalyzeVideo` reused, plus `TrackStop` (B4) |

**Acceptance list.** Each line is a test or a command of section H. Lines 1 to 9 are stage 1, lines 10 to 13 stage 2.

1. One include point, and three points with one exclude point, each give one object with a score, a box and a mask
   whose height and width are the displayed picture's, for a JPEG with an orientation tag too. An exclude point in a
   small gap stays outside the mask. A box does the same once `msk-box` is in; before that it is refused with
   `PROMPT_NOT_SUPPORTED`, and `Capabilities` says so.
2. pycocotools decodes our run lengths to exactly the mask that the 288x288 values give at the picture's size.
3. The masks agree with the official implementation of the same model within the bars of section G.
4. With the model loaded, one 12-megapixel picture with 4 objects is answered in at most 1 second at p95, on the 12 GB
   card and with nothing else running.
5. One call holds a fixed amount of memory in the segmenter, whatever the picture's size: a 100-megapixel picture is
   answered as a small one is.
6. A call that arrives while the model is not loaded gets `MODEL_LOADING` with a retry hint, and the retry succeeds.
   The segmenter never takes card memory that the engine has promised to its own work.
7. The segmenter down, not installed or refused the memory gives a stated reason, never a hang. Every other method
   goes on.
8. The curation cascade and the open-vocabulary pass answer as before, also when they start on an idle segmenter. No
   page says that an idle segmenter is down.
9. The fake engine and the kit cover the call. Another app can build against the fake before a card is free.
10. A track answers every frame of its range once, with the time the file states, upright, and ends with how it ended.
11. A caller that cancels frees the decoder, the track and its card memory within one frame. The next call is served.
12. A still from an interactive caller is answered while a track runs. It waits for at most one frame step, or for one
    running bulk job.
13. The fake and the kit cover `TrackMasks`.

**The first goal is one real answer, as early as possible.** A caller signs in, sends a photo and a click, and
separately a word. The engine answers with masks, and they are checked against public ground truth on a real card.
That is one test: `test_a_click_and_a_word_match_the_ground_truth` in `tests/live/test_vision_masks.py`, in the tier
`py-gpu`, made by card `msk-first-proof`. Everything that this path does not need comes after it.

**Stages.** Each is useful alone.

| Stage | What works | Cards |
|---|---|---|
| **1a The first proof** | Sign in, a photo, clicks or words, masks as run lengths, on a card where the segmenter is loaded at its start | `msk-crate`, `msk-segmenter`, `msk-square`, `msk-contract`, `msk-front`, `msk-first-proof` |
| **1b Fit to ship** | A fair queue, loading on demand, the memory ledger, curation beside it, the installer, the full accuracy run | `msk-queue`, `msk-load`, `msk-ledger`, `msk-install`, `msk-proof-still` |
| **2 A range of a video** | Prompts at one time; forward, back, both | `msk-contract-track`, `msk-frames`, `msk-track`, `msk-track-front`, `msk-proof-video` |
| **Later, any order** | A second model a caller can pick (SAM 2.1), with a box prompt; the labelling screen; finer edges | `msk-second-model`, `msk-label`, `msk-window` |
| **Only with a public fork** | A box for SAM 3; prompts at up to 4 times | `msk-box`, `msk-correct` |

**The least worth shipping is 1a and 1b together.** 1a may be merged alone, because the feature is off until
`OP_FRAME_ENGINE_SEGMENTER` is set, and nothing sets it before `msk-install`. `TrackMasks` is not in the contract
before stage 2. It is added then as a new method, which breaks no client.

## B. The contract

The package is `op.vision.v1beta1`, unreleased. Stage 1 adds fields only: `msk-contract` is one picture and nothing
else. Stage 2 adds one method in its own card. Its shape has never been tried against an engine, so it is not frozen
early. **No existing field changes its number or meaning.** Two rules change in words: a prompt may be something else
than words, and what `PromptCandidate.score` means.

### B1. A prompt with points and a box

```proto
// What to find: words, or one object that is pointed at. Exactly one of the two: `text` is set, or at
// least one of `include` and `box`. REQUEST_MALFORMED: both, neither, or `exclude` alone.
message Prompt {
  string text = 1; // max 512 bytes
  // With words: the most objects. With points or a box: unset or 1, there is at most one candidate.
  optional int32 max_candidates = 2; // 1 to 128
  // Unset: 0.5 with words, 0.0 with points or a box.
  optional float score_min = 3; // 0.0 to 1.0
  // Points on the object. One point alone can mean a part or the whole; a second one, or a box, settles it.
  repeated Point include = 4;
  // Points that are not on the object.
  repeated Point exclude = 5;
  // A box around the object. It means this one object, never "all that look like it". A model that
  // takes no box refuses the call: PROMPT_NOT_SUPPORTED. See Limits.max_prompt_boxes.
  Box box = 6;
}
```

- `include` and `exclude` together hold at most **14** points, `MAX_PROMPT_POINTS`. Following an object through a
  video takes 16 points at most in this model, and a box counts as two of them (read: `MAX_CLICKS` in sam3rs
  `cuda/video.rs` drops the middle of a longer list). A single picture has no such cap in the model. We keep 14 for
  both, so that prompts which work on a picture work on a video. We refuse a 15th point. We never drop one silently.
- A point or a box corner outside 0.0 to 1.0, or not finite, is `REQUEST_MALFORMED`. So is a box with no area.
- Points that contradict each other (an exclude on an include, an include outside the box) are legal. The model
  decides.
- The shapes of one call are independent objects. Their masks may overlap.
- **A box, today.** The whole call is refused with the new reason `PROMPT_NOT_SUPPORTED` (`FAILED_PRECONDITION`, not
  to be retried). The message says "the model sam3 takes points and words, not a box" and names the field
  `prompts[i].box`. We do not turn a box
  into points and we do not send it to the words path: there it means "find all that look like this".
- `SegmentPromptRequest` gains `bool want_masks = 5` and `string model = 6`. `want_outlines` stays.
- **The model is named by the call.** Empty is the engine's default, `sam3`. A name that is not served is refused with
  the existing reason `MODEL_UNKNOWN`, and the message lists the names that are. `Capabilities` lists them too, in the
  task's `models`. So a second model later changes no message, no fake and no client.
- `PromptCandidate` gains `MaskRuns mask = 4`, set with `want_masks`.
- `PromptCandidate.score`: for words, how sure the detector is, never below 0.5 because the model gives none lower.
  For points or a box, the model's own estimate of how well the mask fits (predicted overlap). The two are not
  comparable. The comment says so.
- `PromptCandidate.box`: for points or a box, the smallest box around the mask. For words, the detector's own box,
  which can differ from the mask's edge by a few pixels.
- **No candidate** when the model says the object is not there, when the mask is empty, or when the score is below
  `score_min`. That is an answer, not an error.

### B1a. Which mask comes back, and what an exclude point is worth

**As built (29 Dec 2026), after a measurement.** Two ways to answer clicks were compared on 200 COCO val2017 objects,
chosen by rule before the run, each way with its own correction clicks (the deepest point of the larger error):

| Clicks | Mean overlap, the crate's picture call (two passes, best of three) | Mean overlap, the rule below (one pass) | Under half overlap |
|---|---|---|---|
| 1 | 0.584 | **0.674** | 80 / **55** |
| 2 | **0.805** | 0.760 | **20** / 30 |
| 3 | **0.823** | 0.747 | **19** / 37 |
| 5 | **0.863** | 0.826 | **7** / 17 |

- **One click alone** goes through the one-frame call and follows the rule below. All such objects of a request share
  one encode.
- **Two points or more** go the way of the crate's author (`Sam3::segment_points_batch`): encoded once, kept, every
  further click answered from it in about 5 ms on the card. That call fills holes up to 256 cells; an object whose
  exclude point was filled over is asked again through the one-frame call.
- A video (stage 2) follows the rule below on its first frame, because the crate's tracker does. The difference above
  is then a known cost of a first frame of several clicks.

The model draws four masks for each prompt: one "single" mask and three for an ambiguous prompt. **The rule of the
model's own video predictor:**

| Prompt | Mask returned |
|---|---|
| One include point and nothing else | the best of the three, by the model's predicted overlap |
| A box, or two points or more | the single mask; the best of the three instead when the single one is unstable (below 0.98 when its threshold moves by 0.05) |

- **Published practice (read).** `sam3/model_builder.py` builds the tracker with `multimask_max_pt_num=1`,
  `dynamic_multimask_via_stability` with 0.05 and 0.98, and says that a box counts as two points. The picture
  predictor's own text says of several prompts together that `multimask_output=False` can give better results.
- **One pass, not two.** The picture path of the crate runs a second pass over its own first mask. The tracker does
  not. With one rule a picture and frame 1 of a video answer the same clicks with the same mask.
- **No hole filling.** The crate's picture path, and the official picture predictor, fill every hole of up to 256
  cells of the 288x288 grid. That is 0.31 % of the picture, about 80x80 pixels of a 1920x1080 frame [I]. An exclude
  point in the gap between an arm and a body would be obeyed by the model and then painted over. The official tracker
  is built with `fill_hole_area=0`, and the crate's one-frame call fills nothing. So we fill nothing and say so in
  the comment. A client that wants no small holes fills them itself: the runs hold all it needs.
- **How a test proves that an exclude point works:** row 13 of section H. A picture with a small gap, the same call
  with and without the exclude point. With it, the pixel at the point is outside the mask. Without it, the pixel is
  inside, otherwise the picture proves nothing and the test fails.

### B2. The mask

```proto
// A mask as run lengths, the uncompressed form of COCO ({"size": [height_px, width_px], "counts": runs}):
// the pixels are read down each column, columns from left to right, and the runs alternate, the first
// one background (0 when the first pixel is in the mask); no other run is 0. The runs add up to height_px * width_px.
// pycocotools reads it with `mask.frPyObjects(...)`.
//
// How exact an edge is: the model draws on a grid of 288 x 288 cells over the whole picture, and the mask
// is that grid scaled up smoothly. One cell is width_px / 288 by height_px / 288 pixels: 6.7 x 3.8 at
// 1920x1080, 13.3 x 7.5 at 3840x2160, 13.9 x 10.4 at 4000x3000. Expect an edge to be off by up to about one
// cell, and a detail smaller than a cell to be missing. For a small object send a crop around it.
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
- **Written by us, not by a library.** The crate `hotcoco` (MIT) has COCO masks, but it encodes a full-size mask,
  which is what we must not make (D6), and it brings `rayon`, `png` and `quick-xml`. The writer is a few dozen lines,
  tested against pycocotools itself.
- **Finer edges later:** card `msk-window`, named and not built. The request would gain an optional `Box look_in = 7`,
  and the model would look at that part of the picture alone, as SAM 2's own mask generator does with its image crops
  (`crop_n_layers`). An added field, so it can come after 0.8.0. Until then a caller sends its own crop.
- Above 262,144 runs the item fails with `MESSAGE_TOO_LARGE`. One answer holds at most 2,097,152 runs over all its
  masks, so it stays below the 16 MiB message limit. A prompt whose masks pass it fails alone, with the same reason.
- A picture with a side above 16,384 pixels is refused `IMAGE_TOO_LARGE` when masks are asked for. The engine itself
  takes larger ones for other tasks.
- `MaskGrid` of `Segment` stays as it is: that is another model, with a finished format of
  [plan 34](34_engine_families_and_kernels_plan.md).

### B3. What a client needs to know first

`Limits` gains (numbers after the last one used, 15):

| Field | Live value at first | Ceiling in `PROTO/src/limits.rs` | Card |
|---|---|---|---|
| `max_prompt_points = 16` | 14 | 14 | `msk-contract` |
| `max_prompt_boxes = 17` | 0; 1 as soon as one served model takes a box | 1 | `msk-contract` |
| `max_track_objects = 18` | 4 | 16 | `msk-contract-track` |
| `max_track_prompt_times = 19` | 1 in stage 2, 4 with `msk-correct` | 4 | `msk-contract-track` |
| `max_track_frames = 20` | 3,600 (60 s at 60 frames a second) | 3,600 | `msk-contract-track` |

`max_prompt_boxes` is about the engine, not about one model: with 0 no model takes a box. It is the one limit whose
zero has a meaning. The kit's rule that every limit is above zero (`KITC/checks/capabilities.rs`, `limits`) names it
as the exception.

The model is listed as `sam3`, executor `EXECUTOR_SIDECAR`, with its real load state.

**Why a call is refused:**

| State | Reason | Retry |
|---|---|---|
| No segmenter in this install (the setting is empty) | `TASK_DISABLED` | no |
| The segmenter answers that its weights are missing | `MODEL_NOT_INSTALLED` | no |
| An address is set and nothing answers there (it may start later than the engine) | `ENGINE_NOT_READY` | hint 5 s |
| The model is loading, or was asked to load by this call | `MODEL_LOADING` | hint 5 s |
| The ledger has no room for it now | `MEMORY_BUDGET` | hint 30 s |
| Its queue is full | `QUEUE_FULL` | hint |
| A box, for a model that takes none | `PROMPT_NOT_SUPPORTED` (new) | no |
| A model name that is not served | `MODEL_UNKNOWN`, with the served names | no |

### B4. A mask over a range of a video (stage 2, card `msk-contract-track`)

A draft: the card may change a name when the first engine answers it. It is built before any client of it ships.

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
- Going on in a new call starts without the memory of the first. The caller prompts with points on the last good
  frame, or with its box when boxes are served.
- **No mode field.** The fast and the better mode are two models, and the contract already names a model by `model`.
  An enum with one served value would promise what is not there.
- Prompts for one object at one time are one `TimedPrompt`. A second one for the same object and frame is
  `REQUEST_MALFORMED`. So is an object number that skips, a time outside the range, or more prompt times than the
  limit.
- A box is refused as in B1 by a model that takes none.
- Busy is `QUEUE_FULL` or `CLIENT_IN_FLIGHT_LIMIT` with `RetryInfo`, as everywhere.

### B5. The first caller's shapes beside ours

The first caller has written down what it sends and expects. Its adapter translates; nothing past the adapter sees our
form. **What fits as it is:** the displayed picture after rotation, coordinates from 0 to 1, a box as two corners; the
mask in every point (COCO's uncompressed runs, by columns, background first, plain numbers, no zero but the first,
the picture's own size in every frame); a side of at most 16,384; 4 objects; a range that holds its start and not its
end; a time that means the frame shown then, counted from the start of the file; every frame, none left out; a hidden
object that keeps its number; `done` at the end, and the time of the first missing frame when it is cut short; busy
with a time to come back; closing the stream cancels.

| Where it differs | Theirs | Ours | Why, and who bridges it |
|---|---|---|---|
| Transport | JSON over HTTP, multipart, one JSON line a frame, no key | gRPC with a sign-in | one contract and one door for every app of this engine; its adapter (the Python or a generated Rust client) |
| Order of a follow back or both | always in the order of the media | as computed: back falls, both goes forward and then back | an answer at once and no store of masks in the engine. The adapter keeps the run lengths of the backward part and turns them round |
| Clicks in a prompt | 64 | 14, a 15th is refused | the model takes 16 and drops the middle of a longer list without a word. The adapter says so to the person |
| Words | 200 characters | 512 bytes | the same for Latin text; 200 characters of some scripts are more than 512 bytes. The adapter checks the bytes |
| Words together with clicks for one object | allowed | one or the other in a prompt, both kinds in a call | the model has no such prompt. The adapter asks with the word, then with clicks on what came back |
| Words in a follow | allowed | not in stage 2 | the adapter asks one frame with the word and follows from a point inside the mask it got |
| A box | allowed | refused, and stated in the capabilities | question 2, or the second model |
| Prompts of one object at several times | up to 64 | 1 in stage 2 | the released crate prompts the first frame only. The adapter follows from the corrected frame on and keeps the part before it |
| Fast and better | a word | the model's name | one model now; the capabilities list one, so the caller offers one |
| Hidden or not found | `seen` is null | a follow: `visible` false; one picture: no candidate | the same meaning |
| Errors | four codes | reasons | one table in the adapter: malformed and too large are "bad request"; not installed, unknown and not supported are "not able"; queue, loading and memory are "busy"; the rest is "internal" |

## C. The model: SAM 3

**Decided by the owner, 28 Dec 2026.** SAM 3 runs through the crate sam3rs 0.4.0 in the segmenter that we ship today:
the weights, the licence step, the image and the callers exist, and it takes words as well as points. SAM 2.1
(Apache-2.0 for code and weights) was considered: it needs a new export and has no words. It comes later as a second
model (`msk-second-model`).

As published by the crate's author, on one RTX 5090: 31 ms to encode a picture, 1.5 ms a click, 35 ms a video frame
with 1 object and 44 ms with 3. Ours, for words only: 0.19 s for the first call on an RTX A6000 (the health check of
`docker-compose.yml`).

### C1. The licences, in their own words

**SAM 3** ([LICENSE](https://github.com/facebookresearch/sam3/blob/main/LICENSE), "Last Updated: November 19, 2025").
The file is byte-equal to `docker/segmenter/LICENSE.SAM` (SHA-256 `4dea99bf...`), compared for this plan and again by
its reviewer. **This is what the owner accepts by using it for other apps (question 1), clause by clause:**

| Clause | Its words | What it means here |
|---|---|---|
| Opening | "By using or distributing any portion or element of the SAM Materials, you agree to be bound by this Agreement." | Whoever installs is bound by using it. That holds with `OP_SEGMENTER_WEIGHTS_SOURCE` too, where nobody clicks "accept" at Hugging Face |
| 1.a | "You are granted a non-exclusive, worldwide, non-transferable and royalty-free limited license … to use, reproduce, distribute, copy, create derivative works of, and make modifications to the SAM Materials." | The grant. Commercial use is not excluded |
| 1.b.i | "If you distribute or make the SAM Materials, or any derivative works thereof, available to a third party, you may only do so under the terms of this Agreement and you shall provide a copy of this Agreement with any such SAM Materials." | We ship no weights. The image carries the text, as today |
| 1.b.iii | "Your use of the SAM Materials must comply with applicable laws and regulations, including Trade Control Laws and applicable privacy and data protection laws." | Masks of people are personal data in many places |
| 1.b.iv | "Your use of the SAM Materials will not involve or encourage others to reverse engineer, decompile or discover the underlying components of the SAM Materials." | Taking the model apart is not allowed |
| 1.b.v | "You agree not to use, or permit others to use, SAM Materials for any activities subject to the International Traffic in Arms Regulations (ITAR) or end uses prohibited by Trade Controls, including those related to military or warfare purposes, nuclear industries or applications, espionage, or the development or use of guns or illegal weapons." | "Permit others": who runs the engine answers for every app that calls it |
| 5.b | "If you institute litigation or other proceedings against Meta or any entity (including a cross-claim or counterclaim in a lawsuit) alleging that the SAM Materials, outputs or results, or any portion of any of the foregoing, constitutes infringement of intellectual property or other rights owned or licensable by you, then any licenses granted to you under this Agreement shall terminate as of the date such litigation or claim is filed or instituted." | The licence ends if the owner sues over the model or its results |
| 5.b | "You will indemnify and hold harmless Meta from and against any claim by any third party arising out of or related to your use or distribution of the SAM Materials." | The owner carries the cost of such a claim |
| 6 | "Meta may terminate this Agreement if you are in breach of any term or condition of this Agreement. Upon termination of this Agreement, you shall delete and cease use of the SAM Materials." | The feature can end. Everything else in the engine goes on without it |
| 8 | "Meta may modify this Agreement from time to time; provided that they are similar in spirit to the current version of the Agreement, but may differ in detail to address new problems or concerns. All such changes will be effective immediately. Your continued use of the SAM Materials after any modification to this Agreement constitutes your agreement to such modification." | The terms can change later, within that limit |

- **Each person who installs accepts for themselves.** The installer already shows a notice and records it
  (`sam3_licence_notice` in `scripts/lib/segmenter_weights.sh`, `record_segmenter_licence`). `msk-install` adds one
  sentence:
  "This also covers what the apps that call your engine do with it."
- This is a reading, not legal advice.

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
  panic is unknown. In its own process the first ends with the unload and the second with the process (D2).
- The segmenter already runs, ships and is called by curation. One copy of the weights on the card serves both.

Why other apps do not call the segmenter: it has no sign-in, no classes, no clip handling, and it does not turn
pictures upright. The engine has all four.

**What crosses the line is a square of 1008x1008 RGB8, 3,048,192 bytes, for a photo and for a video frame.** That is
exactly what the model takes: it squeezes every picture to that square (read: sam3rs `cuda/image.rs`, `preprocess`).
The engine decodes and scales on the card, and HEIC and RAW work. The display size travels beside the square as two
numbers. **The segmenter never makes a mask at that size**: it holds the 288x288 values and writes the runs from them
(D6). So a 100-megapixel photo costs it what a small one does, on the wire, on the card and on the host.

### D2. The segmenter

- A new crate `engine/crates/op_segment_proto` (package `op.segment.v1`, internal, never in the published client):
  `State`, `Load`, `Unload`, `Masks` (unary); `Track` (bidirectional stream) comes with stage 2. Built with tonic and
  prost as the other protos. `op_segment` stays free of all three, as the layering check wants.
- `op_segmenter` serves it on a second port, `SEGMENTER_GRPC_PORT` 8001, beside the HTTP port. No compose file
  publishes it. The HTTP routes and their answers do not change.
- **Order of work.** Two bounded queues in front of the one model thread, 16 places each: `live` and `interactive`
  first, `bulk` and `backfill` (and the HTTP callers) after. After 8 jobs of the first queue one of the second is
  taken, so bulk work goes on. A job runs to its end: an HTTP words job may hold 32 prompts, so a still waits for at
  most one running job.
- **A mask call with words and shapes** encodes the picture once for all of them, and the last encoding is kept for the
  next call on the same square. Only an object whose exclude point was filled over costs one encode more (B1a).
- **After a panic** the service answers the job with an error and the process exits with a failure. Compose starts it
  again (`restart: unless-stopped`; compose does not restart a container for being unhealthy). Today the thread ends
  and the service stays up, dead (`SEG/model.rs`, `run_jobs`).
- **One track at a time** (`MAX_TRACKS` = 1 **[WD]**, stage 2). A second is refused `QUEUE_FULL` with a hint. The
  number is raised when the card run shows the memory. Memory per object is bounded by the model: at most 4 prompted
  frames, 6 recent ones and 16 pointers.

### D3. Loading, unloading and card memory

| A 12 GB card | Figure | Source |
|---|---|---|
| The card as the engine sees it | 12,203 MiB | [GPU sizing](../../../docs-site/docs/deployment/gpu-sizing.mdx) |
| The library's start set | 6,762 MiB | measured, same page |
| **Looks free** beside it | 5,441 MiB | the difference |
| **Safe to use** beside it, after the engine's reserve of 1,024 and a margin of 1,536 | 2,881 MiB | same page |
| SAM 3 weights in bf16 | about 1,650 MiB | [I], 857 million values of 2 bytes, from the crate's weight list |
| The segmenter, all together | "about 2 GB" on the sizing page, "~4GB" in the settings catalog | ours; how either was measured is not known. Row 15 of section H replaces both |
| Peak while following a video | 3.4 to 3.7 GB | the crate's author, one RTX 5090 |

So on 12 GB **one picture may fit beside the library's start set, a track probably does not**. The engine alone, with
no model loaded, holds 350 MiB on that card, so an install of only the engine has room.

**Free memory is not the engine's to give away by looking.** The 5,441 MiB hold what the engine has leased and not
filled yet, its frame pool among it. So the engine's ledger decides (`engine/crates/gpu_runtime/src/governor.rs`,
`EvictingGovernor`, read). It is what [plan 35](35_shared_engine_service_plan.md) asks for: the side-car "books its
memory with the engine's ledger".

- **The engine polls** the segmenter's `State` every 2 s in the background, with a limit of 1 s a call (`msk-front`).
  `Capabilities` and every refusal read the last answer. They never wait for the segmenter.
- **The lease** (card `msk-ledger`). Before `Load` the engine calls `lease_workspace` for the model name `segmenter`
  with the bytes that `State` names (`SEGMENTER_NEED_MIB`). Refused: `MEMORY_BUDGET`, and no load. Granted: `Load`.
  While the load runs, the ledger counts these bytes as promised. When `State` says ready, `settle`: from then on the
  driver's free memory shows them, and they stay on the books. No byte counts twice: the ledger's other way to see
  foreign memory, `observe_external`, has no caller in the frame engine today (read). A card that adds one must
  subtract this lease.
- **Found loaded without a lease** (the engine was restarted, or the segmenter loads at its start): `adopt`, which
  books what is already held without asking.
- **Given back** when `State` says idle, or when the segmenter has not answered for 10 s.
- **Who asks for a load.** A mask call through the engine, or an HTTP job of curation. The second sets `load_wanted`
  in `State`, and the engine answers with `Load` or, in its next poll, `load_refused`. So a load for curation goes
  through the ledger too.
- **The second guard is in the segmenter.** It reads the card's free memory (`nvml-wrapper`, already in the workspace)
  and refuses a load that leaves less than 1,024 MiB. It alone decides when no engine has polled for 10 s, and when it
  runs on another card than the engine: `State` carries the card's UUID, and the engine leases only for its own card.
- **The library's own models come first (question 4).** When the ledger refuses a load of the engine's own and the
  segmenter is loaded on demand and has no job, the engine sends `Unload`, waits at most 5 s, drops the lease and
  tries its load once more. A busy segmenter is not interrupted.
- **Load mode.** `SEGMENTER_LOAD` = `start` (default, today's behaviour, never unloaded) or `on_demand`. The installer
  writes `on_demand` for the footprints `tiny` and `small` and for `--tiers engine,segmenter`.
- **Idle.** `SEGMENTER_IDLE_UNLOAD_S`, default 0 = never, and 300 where the installer writes `on_demand`, the same
  numbers as `OP_MODEL_IDLE_UNLOAD_S`. Dropping the model destroys its pool, which gives the memory back to the driver
  (read: `Drop for Device` in sam3rs `cuda/gpu.rs`; to be confirmed on a card, row 15).
- **The wait.** A mask call waits for a load for at most 10 s or until its deadline, then `MODEL_LOADING`; the load
  goes on. Our own gate run saw 18.5 s from container start to a loaded model. A card whose kernels the crate does
  not ship compiles them once, so its first load is longer. The first call after an unload is normally refused once.

**What curation sees.** "Not loaded" means "broken" in the Python code today: `segmenter_health.py` answers
`unavailable` for any `loaded: false`, and the models page, the profile checks and the stall banner follow it.
`segmenter_http.py` raises on every answer that is not 2xx, and the open-vocabulary pass counts each as an outage and
stops after three. So:

- `GET /health` gains the status word `idle` (an unloaded `on_demand` segmenter) and `waiting_for_memory` (its last
  load was refused). `loaded` stays `false` in both. `SGR/probe.rs` and `segmenter_health.py` read the word: `idle` is
  **ready**; `waiting_for_memory` is **busy**, with the words "The segmenter is waiting for memory on the graphics
  card." Neither is ever "down".
- An HTTP job on an idle segmenter starts the load and waits for it up to 20 s. Then 503 with `Retry-After: 5`, as for
  every busy answer. Not longer: the Python callers give up at 30 s.
- A 503 **with** `Retry-After` is "busy", not an outage: `_post_json` waits and asks again, for at most 180 s in all.
  The open-vocabulary pass uses that and does not count it. A 503 without the header stays an outage. The region
  worker's client (`scripts/curation/worker/client.py`) gets the same rule, so a load does not open its circuit
  breaker.

- **Card.** `SEGMENTER_GPU_ID` may name another card than the engine's. Nothing here needs the same one, because the
  squares travel through host memory.

### D4. What the released crate gives, and what needs a fork

sam3rs is another author's crate (Apache-2.0, last release 0.4.0). **Points need no change to it**, for a picture or
a video: `Sam3::track(&square, &clicks, 1)` is public, takes a "video" of one frame, and answers each object's
288x288 values, its presence score and the predicted overlap of each mask (read: `cuda/video.rs`, `output.rs`,
`TrackedObject`). That call follows the rule of B1a and fills no holes. In the square's own size it also makes one
byte mask of 1 MB per object, which is a fixed cost.

| Wanted | Released crate | Card |
|---|---|---|
| Points on one picture | `encode` and `segment_points_batch`; `track(square, clicks, 1)` where an exclude point was filled over | `msk-crate`, `msk-segmenter` |
| Words on one picture | `encode` and `detect` on the square; byte masks of 1008x1008 | `msk-crate`, `msk-segmenter` |
| Points at one time in a video, forward and back | `track` and `next` | `msk-track` |
| A box for one object | **no**, see below | `msk-box`, fork |
| Prompts at several times | **no**: `selection()` takes the last 4 prompted frames and an unsigned distance | `msk-correct`, fork |

**A box without a fork: looked for once more, and there is none.** The whole public list is `Sam3`, `Embedding`,
`VideoTracker`, `BoxPrompt`, `PointPrompt` and the answer types (`lib.rs`, the `pub use` lines 418 to 434).

- The two calls that answer for one object take points only: `segment_points`, `segment_points_batch`, `track`. A
  point holds a yes or a no, and the prompt encoder turns it into the label with `let label = p.positive() as usize;`
  (`cuda/point.rs`, line 189). So only labels 0 and 1 can be reached. The corners of a box are labels 2 and 3. Their
  weights are loaded, and nothing public leads to them. The encoder is `pub(crate)`.
- `detect(&embedding, VISUAL_PROMPT, &[box])` is the only call that takes a box (`cuda/pipeline.rs`, line 162):
  "Detects every instance matching `text` and the box prompts". It answers all things that look like what is in the
  box. One could keep the one that overlaps the box most. That is another question to the model: it answers nothing
  when no instance scores above 0.5, it cannot take clicks as well, and its score means something else. We do not
  offer it as a box prompt.

**Words have a second bound.** The crate gives no 288x288 values for them. It builds the byte masks of all instances
it keeps, at most 200, at the size of the picture we hand it. We hand it the square: 200 MB on the host and about 1
GB on the card at the very worst [I], and the usual few instances cost a few MB. Handing it the full picture is what
the HTTP callers do today; that does not change here.

**The fork, only if the owner says yes. It is not approved.** A change goes on a branch of the crate's own
repository, in its author's style and with tests, to be offered upstream, and never as a copy in this tree. The
branch starts at the 0.4.0 release. `engine/Cargo.toml` gets one marked `[patch.crates-io]` entry with an exact git
revision, and `engine/deny.toml` names that one URL under `allow-git`. The entry goes when upstream releases the
change.

**The image build must work in both cases.** The segmenter's Dockerfile copies the crate's LICENSE and NOTICE from a
registry path with the version in it. A git source lies elsewhere, so the build would stop. `msk-crate` mends that
now: the folder is asked of `cargo metadata`, which names the source that was really built.

### D5. The engine's side

- **The square.** No word of the contract's `frame_recipes` fits: `whole_frame` and `whole_frame_bilinear` both cut
  out the centre square (read: `FE/branches/embed.rs`, `whole_square_geometry`), which would drop the sides of every
  picture and shift every mask. The square is one call of the kernel that exists: `Resample` with the region of the
  whole frame, `size` [1008, 1008], `window` [0, 0, 1008, 1008], antialiased bilinear (`FE/kernels.rs`), the crate's
  own scaling. No new kernel, no new recipe word.
- **Back to the host.** The kernel writes three planes into a slice of the input region. `trait Device`
  (`FE/photo/device.rs`) has `upload` and no reverse. It gains `read_back(slice)`. The planes are interleaved on the
  host, because the crate wants rows of RGB.
- **It is internal.** The branch `square` belongs to the task layer. It is not a word of
  `contracts/json/frame_engine_v1.json`, and a plan that names it is refused as any unknown word is.
- **A picture.** `FE/front/vision/masks/still.rs` runs one photo with that one branch and sends the square on.
- **`Analyze` is not made of masks.** `fill_analyze` in `FE/front/vision/capabilities.rs` takes the models of every
  served task but three. `SegmentPrompt` (and later `TrackMasks`) joins those exceptions. Otherwise an engine with a
  segmenter and no other model would offer `Analyze`.
- **A video (stage 2).** `FE/video/squares.rs` gives a stream of `(time, square)` for a list of frame times, rising or
  falling, from the video service's decoder, its colour conversion and its rotation.
- **Falling times.** A decoder only runs forward. So: seek to the key frame at or before the wanted window
  (`PacketSource::seek`), decode up to it, keep the last `MAX_HELD_SQUARES` = 128 frames in host memory (390 MB),
  hand them out in reverse, then take the window before. A group of pictures longer than 128 frames is decoded once
  per window. Memory is bounded whatever the file is.
- **Shared, not copied, from card `svc-clips`:** the scratch file (`spool.rs`), the upload checks, the frame list
  (`frames.rs`), the video slots, the limit of one hour of media, the setting `OP_FRAME_ENGINE_CLIPS`, and the rule
  that a caller which stops reading is ended after 60 s. `msk-track-front` moves what both need up into
  `FE/front/vision/clips/`. It does not write a second one.
- **The order of refusals** is plan 38's: signed in, bounds, mount, names, task on, model installed, cap, load. A
  mask call holds one place of the caller's cap for its whole length.
- **The task is on** when `OP_FRAME_ENGINE_SEGMENTER` holds an address (`segmenter:8001`; empty is off). The reasons
  are in the table of B3.
- One gRPC channel, one call timeout equal to what is left of the deadline, no retry inside the engine.

### D6. The two forms of a mask, in one place

`mask_outline` is the leaf crate that plan 34 card `fam-route-segment` (J6) wants to move `mask_polygon` into.
**`msk-crate` creates it**, with the function moved unchanged. J6 then only uses it (a line in J6 says so). J6's
half-cell rule stays in J6.

| | Class-based masks (plan 34) | Masks from prompts (this plan) |
|---|---|---|
| Model and kernel | `yolo_mask_grid_u8`, 160x160 in the box, inside the engine | SAM 3, in the segmenter |
| On the wire | `Segment`, `MaskGrid` | `SegmentPrompt` and `TrackMasks`, `MaskRuns` |
| Outline | `mask_outline::polygon` | the same function, on the 1008x1008 mask |
| Run lengths | not needed; if wanted later, `mask_outline::runs` | `mask_outline::runs` |
| Storage and screen | `detections.mask_polygon`, drawn by `CropSourceContext.svelte` | the same column and screen (card `msk-label`) |

**How the runs are written without the mask.** The rule is the official one: bilinear with `align_corners=False`,
foreground above 0. A pixel's place on the grid is `(x + 0.5) * 288 / width - 0.5`, held inside the grid. Column by
column: first the 288 values of that column are mixed from two grid columns. Between two grid rows the value is then
linear in y, so its sign changes at most once: the place is computed, and the pixels beside it are tested with the
same formula, so that rounding cannot move an edge. The runs go straight into the list. **The memory is one column of
288 values and the list, for any picture**, and the work grows with the width and not with the area. The caller gives
the most runs it will take, and the writer stops there.

## E. The cards

Rules of every card: those of plan 38 (patches from an uncommitted worktree, one cargo command at a time, one lane per
file set, host checks only; the coordinator runs the card). Sizes: S below 400 changed lines, M below 900, L below
1,400, tests included, generated files not. No card is above L.

```text
now                          msk-crate --> msk-segmenter --------+
after svc-plates             msk-square -------------------------+--> msk-front --> msk-first-proof   (1a: it works)
after svc-plates, svc-clips  msk-contract -----------------------+                        |
                                                                                          v
1b:  msk-queue --> msk-load --+--> msk-install --> msk-proof-still   (fit to ship)
                  msk-ledger -+
2:   msk-contract-track, msk-frames, msk-track --> msk-track-front --> msk-proof-video
```

| Order | Card | Size | Starts when |
|---|---|---|---|
| 1 | `msk-crate` | M | **now** |
| 2 | `msk-segmenter` | M | 1 is merged |
| 3 | `msk-square` | M | `svc-plates` is merged; beside 1 and 2 |
| 4 | `msk-contract` | M | `svc-plates` and `svc-clips` are merged; beside 1 to 3 |
| 5 | `msk-front` | L | 2, 3 and 4 are merged |
| 6 | `msk-first-proof` | S | 5 is merged. **The first real answer** |
| 7 | `msk-queue` | S | 6 is green |
| 8 | `msk-load` | M | 7 is merged |
| 9 | `msk-ledger` | M | 8 is merged |
| 10 | `msk-install` | M | 9 is merged |
| 11 | `msk-proof-still` | M | 10 is merged. **Stage 1 may ship** |
| 12 | `msk-contract-track` | M | 11 is green |
| 13 | `msk-frames` | M | `svc-clips` is merged (`FE/video/clip.rs` exists only there) |
| 14 | `msk-track` | M | 8 is merged |
| 15 | `msk-track-front` | L | 12, 13 and 14 are merged |
| 16 | `msk-proof-video` | S | 15 is merged |
| later | `msk-second-model` | L for one picture | 11 is green, and before an export batch |
| later | `msk-label` M, `msk-window` | | 11 is green |
| not approved | `msk-box` M, `msk-correct` M | | the owner's yes to question 2 |

**Why `msk-contract` waits for both.** Both lanes have changes, not merged, in the files it edits: `svc-plates` in the
fake, the kit, `capabilities.rs`, `test_native_vision_kit.py` and `vision-methods.mdx`; `svc-clips` in
`capabilities.rs`, `service.rs` and `test_native_vision_kit.py`.

### msk-crate (M), starts now

**This card is complete. It needs sections B1a, B2, D4 and D6 of this plan and nothing else.** It adds no field, no
port, no setting, no fork and no new dependency. Nothing calls the new code yet except its tests; `msk-segmenter`
does.

**Goal.** Given a 1008x1008 picture, some clicks and a display size, `op_segment` answers for each object: score, box,
run lengths at the display size and an outline, in fixed memory. And the segmenter's image builds whether the crate
comes from the registry or from git.

**Files.**

| File | What |
|---|---|
| `engine/crates/mask_outline/{Cargo.toml,src/lib.rs}` | new leaf crate; depends on `image` and `imageproc` (moved from `op_segment`) and `thiserror` |
| `engine/crates/mask_outline/src/polygon.rs` | `SEG/polygon.rs`, moved with `git mv` and unchanged |
| `engine/crates/mask_outline/src/runs.rs`, `tests/runs.rs` | the run writer and its tests |
| `SEG/shapes.rs`, `engine/crates/op_segment/tests/shapes.rs` | clicks to masks |
| `SEG/error.rs` | new variant `TooManyRuns`; its HTTP status in `SGR/routes.rs` if the match there is closed |
| `SEG/lib.rs`, `SEG/candidate.rs`, `engine/crates/op_segment/Cargo.toml` | use `mask_outline::polygon`; `op_segment` goes on exporting `mask_polygon` and `MAX_POINTS`, so its golden test is untouched |
| `engine/Cargo.toml`, `engine/Cargo.lock` | the workspace member |
| `scripts/codegen/check_layering.py` | row `'mask_outline': frozenset()`; `mask_outline` in the row of `op_segment`; its place in the crate lists near lines 260 to 280 |
| `scripts/codegen/mask_run_goldens.py`, `tests/fixtures/vision/mask_runs.json` | writes the vectors with numpy, proves them with pycocotools; `--check` like `vision_mapping_goldens.py`, added to the same pre-commit hook |
| `docker/segmenter/crate_source.sh`, `docker/segmenter/Dockerfile`, `tests/test_segmenter_dockerfile.py` | the licence lookup |
| `ATTRIBUTION.md` | `imageproc` is now used in `mask_outline` |

**Shared with the running lanes.** `svc-rust`, `svc-plates` and `svc-clips` also change `engine/Cargo.toml`,
`engine/Cargo.lock`, `scripts/codegen/check_layering.py`, `.pre-commit-config.yaml` and `ATTRIBUTION.md`. This card adds
a few lines to each, so the merge is by hand and small; make `Cargo.lock` again there, do not merge it. None of them
touches `op_segment`, `op_segmenter` or `docker/segmenter/`. The lane branches from `int/svc`.

**Types of `mask_outline::runs`.**

```rust
pub const MAX_SIDE: u32 = 16_384;

/// Values over the whole picture, row by row; above 0 is the object.
pub struct Grid<'a> { pub values: &'a [f32], pub width: usize, pub height: usize }

pub struct Runs {
    /// COCO order: down each column, columns left to right, background first.
    pub counts: Vec<u32>,
    /// The smallest box of the foreground in pixels, `[x0, y0, x1, y1)`; `None` for an empty mask.
    pub bounds: Option<[u32; 4]>,
}

pub enum RunsError {
    /// `values.len()` is not `width * height`, or a side is 0.
    GridShape,
    /// A display side is 0 or above MAX_SIDE.
    DisplaySide(u32),
    /// More than `max_runs`.
    TooManyRuns { max_runs: usize },
    /// A value is not finite.
    NotFinite,
}

/// Memory: one column of `grid.height` values and the runs. The arithmetic is f64.
pub fn from_grid(grid: Grid<'_>, width: u32, height: u32, max_runs: usize) -> Result<Runs, RunsError>;
```

**Types of `op_segment::shapes`.**

```rust
pub const SQUARE_SIDE: usize = 1008;
pub const LOW_RES_SIDE: usize = 288;
pub const MAX_SHAPES: usize = 32;           // of one job
pub const SHAPES_PER_CALL: usize = 16;      // of one call of the crate
pub const MAX_SHAPE_POINTS: usize = 14;     // include and exclude together
pub const MAX_RUNS_PER_MASK: usize = 262_144;
pub const MAX_RUNS_PER_JOB: usize = 2_097_152;

/// Points are 0.0 to 1.0 of the displayed picture.
pub struct Shape { pub include: Vec<[f32; 2]>, pub exclude: Vec<[f32; 2]> }

pub struct ShapeJob {
    pub square: Vec<u8>,            // exactly 1008 * 1008 * 3, rows of RGB
    pub display: (u32, u32),        // width, height
    pub shapes: Vec<Shape>,
    pub want_runs: bool,
    pub want_outline: bool,
}

pub struct ShapeMask {
    pub score: f32,                 // predicted overlap of the mask kept, held to 0.0 to 1.0
    pub bbox_norm: [f64; 4],        // from Runs::bounds
    pub runs: Option<Vec<u32>>,
    pub outline: Option<Vec<[f64; 2]>>,
}
/// `None`: the object is not in the picture, or its mask is empty.
pub type ShapeOutcome = Result<Option<ShapeMask>, SegmentError>;

/// What one object's clicks gave on one frame.
pub struct RawMask {
    pub present: bool,
    pub overlap: f32,
    pub low_res: Vec<f32>,          // 288 * 288, for the runs
    pub mask: Vec<u8>,              // 1008 * 1008, for the outline only
}

/// One picture, the clicks of up to SHAPES_PER_CALL objects. `sam3rs::Sam3` implements it, and the tests' stub.
pub trait FrameDecoder {
    fn one_frame(&self, square: &RgbImage, objects: &[Vec<PointPrompt>]) -> Result<Vec<RawMask>, String>;
}

pub fn run_shapes(decoder: &impl FrameDecoder, job: ShapeJob) -> Result<Vec<ShapeOutcome>, SegmentError>;
```

**Rules.**

1. Clicks are given to the crate as `x * 1008`, `y * 1008`, the include points first, then the exclude points.
2. `impl FrameDecoder for Sam3` is `self.track(square, objects, 1)`; the tracker is dropped at once. `present` is
   `score > 0`. `overlap` is `ious[chosen]`.
3. Refused before any call of the decoder, with `SegmentError::BadPrompt`: no include point, more than 14 points, a
   value outside 0 to 1 or not finite, no shape, more than 32, a square of another length, a display side of 0 or
   above 16,384. **The messages hold the shape's number and never a coordinate.** Errors of the crate can hold them
   (`prompt.rs`: "point ({x}, {y})"), so they become "the model failed on this picture" and the text of the crate is
   dropped, not logged.
4. More than 16 shapes go in chunks. A chunk that fails fails the job.
5. A mask with too many runs fails in its own slot with `SegmentError::TooManyRuns`. When the sum over the job passes
   `MAX_RUNS_PER_JOB`, that shape and the rest fail in their slots.
6. Runs are written one mask after the other, and a `RawMask` is dropped as soon as its answer exists.
7. The outline is `mask_polygon(&mask, 1008, 1008)` of the crate's own byte mask, and only when it is wanted. A mask
   too thin for a polygon has `outline: None` and is still answered.

**The licence lookup.** `docker/segmenter/crate_source.sh <crate> <manifest>` prints the folder of the source that
was built, from `cargo metadata --locked --format-version 1`, taking the package's `manifest_path`. The build image
has no `jq`: cut the line with `tr` and `sed`. Not exactly one hit is an error. It works for
`/usr/local/cargo/registry/src/<index>/sam3rs-0.4.0` and for
`/usr/local/cargo/git/checkouts/sam3rs-<hash>/<revision>`. The Dockerfile uses it in place of the `ls -d`, and gets a
second cache mount for `/usr/local/cargo/git`. It copies LICENSE and NOTICE with `install`, so a missing file stops
the build. The test that wanted the version in the Dockerfile is replaced by one that runs the script with a fake
`cargo` on the path, for both kinds of source, for no hit and for two.

**Tests seen red first.**

- `from_grid` equals a plain reference (every pixel by the formula, in the test) on random grids and display sizes:
  larger, smaller than the grid, 1 pixel wide, 1 pixel high.
- `from_grid` equals the pycocotools vectors: empty (one run), full (0, then all), a shape at each edge, a hole.
  No run but the first is ever 0.
- A display of 10,000 x 10,000: the answer is right against the reference on 50 columns, and the bytes the writer
  holds are checked by its own capacity (one column and the list), not by a clock.
- `TooManyRuns` on a chessboard grid, before the list passes the limit.
- `run_shapes` on a stub: the clicks reach it in squares' pixels, include first; 17 shapes make two calls; an absent
  object and an empty mask give `None`; the box equals the bounds of the runs; each refusal of rule 3; no error text
  holds a digit of a coordinate.
- The polygon golden test passes unchanged after the move.

**Plants (each must turn a test red, then is taken out).** Rows read before columns. The first run foreground.
`align_corners=True`. The edge test left out after the computed crossing. Exclude points given as include. Points
scaled by the display size. The runs of all masks kept as byte masks. The script printing the first of two hits.

**Checks.** `cargo fmt`, `clippy`, `cargo nextest run -p mask_outline -p op_segment -p op_segmenter`, `cargo deny
check`, `check_layering.py --crates`, `pytest tests/test_segmenter_dockerfile.py`, the goldens script with `--check`,
shellcheck, the docs check. **For the coordinator, after the merge:** one build of the segmenter image, and one click
on one public picture on a card, by an `#[ignore]`d test `tests/shapes_device.rs` that reads the weights' folder from
`OP_SEGMENT_TEST_MODEL_DIR`. It proves that a video of one frame works with the real model. `msk-proof-still` lists
it in the tier `rust-gpu-device`.

### msk-square (M)

- **Files.** New `FE/branches/square.rs` with its tests; `FE/branches/mod.rs`;
  `FE/photo/{device,rounds,phases,clock,mod,fake}.rs`; the real device behind `trait Device` in `FE/engine/gpu.rs`.
  **Not** `FE/photo/region.rs`: that is the detector inside given boxes.
- **Types.** `Device::read_back(&self, slice: Self::Input, bytes: usize, cancel: &CancelToken) -> JobResult<(Vec<u8>,
  Self::Input)>`, on the pool as `upload` is. `square::interleave(planes: &[u8]) -> Vec<u8>`.
  `Pipeline::square(photo, cancel) -> Result<Square, PhotoError>` with `Square { rgb: Bytes, display: (u32, u32) }`.
- **Seen red.** On the fake device: a 3:1 picture with a mark in its left and right edge keeps both. Planes to rows.
  The slice is given back after an error and after a cancel. A photo plan that names `square` is refused. On a card
  (tier `rust-gpu-device`): the square of a picture with each of the 8 orientations against a host reference, to one
  grey level.
- **Plants.** The recipe `whole_frame_bilinear` in its place; the orientation left out; width and height swapped.

### msk-contract (M)

One picture only. It changes no method, so the table of methods and the count of 15 tasks stay.

- **Files, the closed tables too.**
  - The contract: `PROTO/proto/op/vision/v1beta1/vision.proto` (the fields of B1 to B3 and the reason in the comment
    list), `PROTO/src/{limits,reason}.rs`, `PROTO/tests/contract.rs` (it compares the reasons and ceilings with the
    proto).
  - The server: `SRV/bounds.rs`, `SRV/bounds_tests.rs`.
  - The fake: `FAKE/{bounds,bounds_tests,validate,answers,replies,capabilities,models,service}.rs`, new
    `FAKE/masks.rs`, `engine/crates/op_vision_fake/tests/fake.rs`.
  - The kit: `KITC/{lib,wire}.rs`, `KITC/checks/{mod,capabilities}.rs`, new `KITC/checks/masks.rs`,
    `engine/crates/op_vision_conformance/tests/{seen_red,self_test}.rs`.
  - The engine, so that it compiles and says the truth: `FE/front/vision/capabilities.rs` (the `Limits` literal names
    every field; `max_prompt_boxes` 0; `SegmentPrompt` joins the exceptions of `fill_analyze`),
    `engine/crates/frame_engine/tests/vision_service/capabilities.rs`. `SegmentPrompt` stays `TASK_NOT_BUILT` until
    `msk-front`.
  - Python: the generated stubs, new `clients/python/src/openprocessor_vision/masks.py`, its tests,
    `tests/native/test_native_vision_kit.py` (the kit's list of checks).
  - `engine/Cargo.toml`, `engine/Cargo.lock` and the crates' `Cargo.toml` where `mask_outline` becomes a dependency
    (the fake writes its runs with it); `scripts/codegen/check_layering.py` (those rows).
  - `docs-site/docs/reference/vision-methods.mdx`.
  - **Not touched:** `FE/front/door/methods.rs` and `FE/front/vision/service.rs`. They change in `msk-contract-track`.
- **Python.** `mask_to_coco(mask) -> dict` (the dict pycocotools takes) and `mask_to_array(mask)` (numpy as an extra,
  not a new hard dependency).
- **The fake** answers an ellipse around the first include point, or in the box, minus a disc at each exclude point.
  So a client sees that its points matter. It can be started with boxes on or off (`max_prompt_boxes`), so that a
  client tests both.
- **Kit checks.** `X1` one include point answers at most one candidate, a mask whose size is `ImageInfo` and whose
  runs add up. `X2` an exclude point changes the answer. `X3` words and points together, exclude alone, 15 points, a
  point at 1.2, `max_candidates` 2 with points: each `REQUEST_MALFORMED`. `X4` with points or a box, the mask's
  bounds equal `box`. `X5` a box: served when `max_prompt_boxes` is 1, else `PROMPT_NOT_SUPPORTED`. `X6` a
  model name that is not served: `MODEL_UNKNOWN`, and every name of `Capabilities` stands in the message.
- **Seen red.** Each kit check against a planted fault of the fake (`seen_red.rs` has the pattern): row order instead
  of column order; first run foreground; size of the coded and not of the displayed picture; an exclude point
  ignored; a box silently answered while the limit says 0. And: `Analyze` is not served when the segmenter is the
  only model.
- **Checks.** fmt, clippy, nextest of the six crates, `buf lint` and `buf breaking`, the client's tests, the docs
  check.

### msk-segmenter (M)

- **Files.** New crate `engine/crates/op_segment_proto`; `SEG/{lib,segmenter,model}.rs`,
  `engine/crates/op_segment/tests/model.rs`; `SGR/{lib,settings,serve,main}.rs`, new `SGR/grpc.rs`,
  `engine/crates/op_segmenter/tests/service.rs` (its stub), new `tests/grpc.rs`; `docker/segmenter/Dockerfile` (the
  port); `docker-compose.yml` (the setting; the port is published nowhere); `scripts/codegen/check_layering.py` (rows
  `op_segment_proto`, `op_segmenter`); `src/config/env_catalog.toml` (`SEGMENTER_GRPC_PORT`).
- **The proto, only what this card serves.** `State` answers `model` (`sam3`), `residency` (`LOADING`, `READY`,
  `FAILED`) and `reason`. `Masks` takes `square` (3,048,192 bytes), `display_width_px`, `display_height_px`, prompts
  (words or a shape), `want_runs`, `want_outlines`, and answers for each prompt its candidates or its error. The
  proto is internal and ships with both ends, so later cards add to it.
- **Types.** The message of the model thread becomes `Work::Words(Job)` or `Work::Shapes(ShapeJob)`. `trait Engine`
  gains `fn shapes(&mut self, job: ShapeJob) -> Result<Vec<ShapeOutcome>, SegmentError>`, and `trait Segmenter` a
  `submit_shapes`. The queue stays today's. Words of a `Masks` call run on the square, and their runs come from
  `from_grid` over the 1008x1008 mask as values of -0.5 and 0.5.
- **Limits.** gRPC message 8 MiB in, 16 MiB out, 32 prompts, squares of exactly 3,048,192 bytes, a display side of 1
  to 16,384.
- **Seen red, all on the stub engine of the crate's tests.** Words and shapes of one call come back in the order of
  the prompts. A caller that left is skipped. Today's HTTP answers are byte-equal to their fixtures. 32 masks for a
  display of 10,000 x 10,000 hold no more than those for 100 x 100. **No log line holds a word, a point or a box**,
  with a crate error that has them in its text.
- **Plants.** The crate's error text logged; the display size given to the crate; words and shapes answered in two
  groups.

### msk-queue (S)

- **Files.** New `SEG/queue.rs`; `SEG/{model,segmenter}.rs`, `SGR/{grpc,routes,main}.rs`, `op_segment_proto`
  (`priority`, `busy`), `engine/crates/op_segment/tests/model.rs`, `engine/crates/op_segmenter/tests/process.rs`.
- **Rules.** The two queues of D2 with 16 places each and the 8 to 1 rule. After a panic the process exits.
- **Seen red.** A first-queue job passes eight waiting ones of the second, and the ninth of the second is not
  starved. A panic answers its job and the process ends with a failure.
- **Plants.** One queue; the panic kept as today.

### msk-load (M): the segmenter's side and curation

- **Files.** New `SEG/residency.rs`; `SEG/model.rs`; `SGR/{settings,routes,probe,grpc,wire}.rs`, new `SGR/card.rs`
  (free memory and the UUID, `nvml-wrapper`); their tests;
  `src/services/detection/{segmenter_health,segmenter_http}.py`, `src/services/curation/reprocess_open_vocab.py`,
  `scripts/curation/worker/client.py`, the words of the status pages (`_segmenter_status.py`,
  `region_dependency_health.py`, `src/services/curation/model_status_words.py` or where `rg "unavailable"` leads);
  `tests/curation/test_{models_status_segmenter,segmenter_http,segmenter_words,segmenter_client_crop_payload}.py`;
  `src/config/env_catalog.toml` (`SEGMENTER_LOAD`, `SEGMENTER_IDLE_UNLOAD_S`, `SEGMENTER_NEED_MIB`).
- **The proto** gains `Load`, `Unload`, the residency `IDLE`, `load_wanted`, `need_bytes` and `gpu_uuid` in the
  state, and `load_refused` in its request. Until `msk-ledger` sends `Load`, the segmenter loads by its own guard.
- **Rules.** Those of D3. The clock is a parameter in the tests.
- **Seen red.** An idle model is dropped after the set time and never during a job or with one waiting. Two calls that
  arrive during a load cause one load. A job of an HTTP caller sets `load_wanted`; with an engine that polls, nothing
  loads before its `Load`; without one for 10 s the own guard decides. Too little free memory is refused before the
  load starts. Python: **an idle segmenter validates a profile and shows as ready**; `waiting_for_memory` is busy and
  not down; **an open-vocabulary pass that starts on an idle segmenter answers every photo**; a 503 without
  `Retry-After` still counts as an outage and stops the pass after three; the wait ends at 180 s.
- **Plants.** The idle clock not reset by a job; the free-memory test after the load; `idle` mapped to `unavailable`;
  a busy answer counted as an outage.

### msk-ledger (M): the engine's side

- **Files.** New `FE/engine/sidecar_lease.rs` with its tests; `FE/engine/{mod,native}.rs` (the governor's `Arc` is
  handed to it); `FE/repository/native.rs` (one try again after memory was given back);
  `FE/front/vision/masks/remote.rs` (it asks for the lease before `Load`), `FE/main.rs`; `FE/metrics.rs` (one gauge:
  the bytes leased for the segmenter).
- **Types.** `SideCarLease::new(governor, card_uuid)` with `on_state(&SideCarState)` (the poller of `msk-front` calls
  it) and `ask(bytes) -> Result<(), Refusal>`. `trait GiveBack { fn give_back(&self) -> bool; }`, which the
  repository calls when `FamilyError::Registry` holds a refusal of the ledger.
- **Seen red, with a stub segmenter over gRPC and a fake probe.** **The frame pool leased and not filled, and free
  memory that looks enough: the load is refused.** Granted, loading, ready: the bytes are counted once at each step.
  An engine that starts beside a loaded segmenter adopts. A segmenter that dies gives the lease back after 10 s and
  not after one missed poll. A model of the engine that does not fit: an idle segmenter is unloaded and the model
  loads; a busy one is left alone. Another card's UUID: no lease. `Capabilities` answers while the segmenter hangs.
- **Plants.** The free memory asked in place of the ledger; `settle` left out; the lease kept after `IDLE`; two tries.

### msk-front (L)

- **Files.** New `FE/front/vision/masks/{mod,still,answer,remote}.rs`, new `FE/stub_masks.rs`;
  `FE/front/vision/{mod,service,capabilities,plan}.rs`, `FE/front/mod.rs`, `FE/main.rs`, `FE/stub.rs`;
  `engine/crates/frame_engine/tests/vision_service/{main,host,log,capabilities}.rs`, new `masks.rs` there;
  `tests/native/test_native_vision_kit.py` (`TASK_SEGMENT_PROMPT` leaves the not-served list);
  `engine/crates/frame_engine/Cargo.toml`, `scripts/codegen/check_layering.py` (`op_segment_proto` for
  `frame_engine`; it still may not depend on `op_segment`); `src/config/env_catalog.toml` and `docker-compose.yml`
  (`OP_FRAME_ENGINE_SEGMENTER`, empty); `docs-site/docs/reference/vision-methods.mdx`.
- **Types.** `trait Masks: Send + Sync { async fn shapes(&self, ask: MaskAsk) -> Result<Vec<MaskAnswer>, Refusal>; fn
  state(&self) -> MaskState; }`: the seam that the stub fills, as `Clips` is for videos. The real one is
  `remote.rs`: one channel, the poll of every 2 s, one call. `track` is added by stage 2.
- **The model's name** comes from the segmenter's state. Any other name is `MODEL_UNKNOWN` with the served names. No
  table of models is built for one entry.
- **Memory, until `msk-ledger`.** The segmenter loads at its start, so nothing asks for a load yet. `MODEL_LOADING` is
  answered while it does.
- **Words too.** With this card `SegmentPrompt` is served: words and points, mixed in one call.
- **Seen red.** The kit on the stub engine. Each row of the reasons table in B3 (`MEMORY_BUDGET` comes with
  `msk-ledger`). The segmenter slow or dying in the
  middle: the stated reason inside the deadline, and `Detect` served meanwhile. The caller leaves: the segmenter's
  job is dropped. A box: `PROMPT_NOT_SUPPORTED` before the picture is decoded. A picture with a side of 20,000:
  `IMAGE_TOO_LARGE`, and `Detect` still takes it. No log line with a point, a word or a reference.
- **Plants.** Points scaled by the coded size; no timeout on the channel; `state()` that calls out; `Analyze` listed
  because of the segmenter.

### msk-first-proof (S, then a card run): the first real answer

- **The test.** `tests/live/test_vision_masks.py`, `test_a_click_and_a_word_match_the_ground_truth`, tier `py-gpu`,
  through the published client only:
  1. A call without the secret is refused. The caller signs in.
  2. 10 photos of COCO val2017, one object in each. The rule that picks them is in the test's list file, with the
     image numbers and not the pictures: at least 96x96 pixels, no crowd, one of its class in the photo.
  3. **A click** at the point of the true mask that is farthest from its edge. The answer has one mask of the photo's
     size, and pycocotools decodes it. The overlap (IoU) with the true mask: median at least 0.80 **[WD]**.
  4. **A word**: the class name. The best candidate against the same true mask: median at least 0.80 **[WD]**.
  5. **A box** is refused with `PROMPT_NOT_SUPPORTED`, and a model name that is not served with `MODEL_UNKNOWN` and
     the list.
- **The bars are fixed before the first run.** A miss is looked into, not lowered. The test is seen red once with the
  runs read by rows, on the same card.
- **Files.** The test and its list; `docker/test/compose.real-engine.yml` (the real segmenter in place of
  `fake-segmenter`), `scripts/test/tiers.toml`, `scripts/test/tier_inputs.toml`,
  `scripts/test/test_inputs.env.example` (the weights' folder; the COCO folder is `OP_PARITY_COCO`, there already; the true masks of the 10 objects are in the
  list file as run lengths, with COCO's credit, CC BY 4.0),
  the round's preflight.
- **Memory.** The ledger does not know the segmenter yet. So this run gives it a card of its own
  (`SEGMENTER_GPU_ID`), which needs nothing new. The 12 GB card comes in `msk-proof-still`.
- **Said in the report:** the time of each call and the segmenter's memory, as first numbers of our own.

### msk-install (M)

`--tiers engine,segmenter` is new: the engine alone plus the segmenter. Today `engine` is refused beside any other
tier.

- **Files.** `setup-openprocessor.sh` (the tier rule near `tiers_validate`, the licence sentence of C1, the summary),
  `scripts/lib/engine_tier.sh` (`engine_tier_installed` compares with `engine` exactly: it must hold for both forms;
  the allowed commands, the wait and the health list know a second service), `scripts/lib/footprint.sh` (`on_demand`
  for `tiny` and `small`), `docker-compose.yml`, `deploy/compose/docker-compose.engine-only.yml`,
  `deploy/helm/openprocessor/`, `env.template`, the generated settings pages, the docs of section I, their tests in
  `tests/compose/`, `tests/deploy/` and the installer's.
- **Rules.** The gRPC port is published nowhere. **In the engine tier the HTTP port is not published either**: it has
  no sign-in, and nothing of the product is there to call it. The installer writes `OP_FRAME_ENGINE_SEGMENTER` when
  the segmenter is on. An upgrade writes no new line for an install without it, and needs no step.
- **Chart.** A template for the segmenter, off by default, with a claim for the weights and one replica. The release's
  network policy lets every pod reach every other, and policies only add. So the segmenter is **left out of its
  `podSelector`** and gets a policy of its own: in from the engine and the curation workers, nothing else.
- **Seen red.** `engine,segmenter` is no product install for each command that asks; `restart segmenter` works and
  `restart api` is refused; no published port in the rendered compose file of that tier; the rendered policy.

### msk-proof-still (M, then a card run)

- **Files.** `scripts/validation/mask_accuracy.py` with the modes `reference` and `check` (section G) and its host
  test on 3 stored answers; more tests in `tests/live/test_vision_masks.py` (rows 13 and 14 of H); the tool of the
  tier `vram-table` (one row for a process that is not the engine); `tests/shapes_device.rs` in the tier
  `rust-gpu-device`.
- **The 12 GB card.** The stack of `py-gpu` holds nine models. The segmenter now runs there `on_demand`: the mask
  tests come last, they first unload what they do not need over the repository calls, and the ledger decides as in an
  install. A refusal for memory there is a finding, not a skip.

### msk-box (M), not approved: only after the owner's yes to a public fork

- **Where.** In the crate: `prompt.rs`, `cuda/{point,pipeline,video}.rs` and the same in `metal/`, tests, changelog.
  The crate has two backends. If the Metal half is not written, it answers "not on Metal", never a mask that ignored
  the box. Here: `engine/Cargo.toml` (`[patch.crates-io]`), `engine/Cargo.lock`, `engine/deny.toml`, `ATTRIBUTION.md`
  and `docker/segmenter/NOTICE` (**the crate is modified, and how**: Apache-2.0 section 4b), `SEG/shapes.rs` (`Shape`
  gains `corners`), `op_segment_proto` and `SGR/grpc.rs` (the corners, and in the state that boxes are taken),
  `FE/front/vision/capabilities.rs` (`max_prompt_boxes` from the state).
- **The change.** The two corners go in front of the points with labels 2 and 3, the padding token last. The four
  rows of `prompt_encoder.point_embed.weight` are loaded already. A box counts as two points for the rule of B1a.
- **Seen red.** The token list equals a fixture written by the official code. **In one batch: a box alone, two clicks
  and one click**, each equal to its answer alone (the crate groups by the number of clicks). The kit's `X5` with
  boxes on.
- **Plants.** Labels 2 and 3 swapped; corners after the points; a box counted as one point.
- **The card cannot merge** before the revision is public, because an image build must be able to fetch it.

### msk-contract-track (M, stage 2)

- **Files.** The proto of B4; `PROTO/src/limits.rs`, `PROTO/tests/contract.rs`; `SRV/bounds.rs` and its tests; the
  fake (new `FAKE/track.rs`), the kit (new `KITC/checks/track.rs`), the client. **The closed tables:**
  `FE/front/door/methods.rs` (`METHODS`, 30 entries today), `FE/front/vision/service.rs` (the method, answering
  `TASK_NOT_BUILT`), `FE/front/vision/capabilities.rs` (16 tasks, three limits, the exceptions of `fill_analyze`),
  `engine/crates/frame_engine/tests/vision_service/capabilities.rs`, the not-served list of
  `tests/native/test_native_vision_kit.py`, `vision-methods.mdx`.
- **Kit checks.** `T1` every frame of the range once with the file's times. `T2` falling times for back, forward then
  back for both. `T3` a hidden object has no box and no mask. `T4` a small deadline ends with `done` and a
  `next_offset`. `T5` a cancel, then the next call is served.
- **Seen red.** One frame twice; a hidden object with a mask; no `done`; a method with no row in the sign-in table.

### msk-frames (M, stage 2)

- **Files.** New `FE/video/squares.rs` and `squares/tests.rs`; small openings in `FE/video/{clip,device,kernel}.rs`.
  No front file.
- **Types.** `SquareAsk { times: Vec<i64>, falling: bool }`; `Square { at_us: i64, display: (u32, u32), rgb: Bytes }`;
  `fn squares(...) -> impl Stream<Item = Result<Square, VideoError>>`, at most 4 ready ahead of the reader.
- **Seen red, with a stub decoder on the host.** The falling list of a file with B-frames and uneven frame times is
  the rising list reversed. A group of pictures of 300 frames is never held beyond 128. Dropping the stream stops the
  decode within a frame. A file that breaks off gives the frames before the break. On a card: the squares of a
  rotated clip against a reference decode, to the tolerance that the video goldens use.
- **Plants.** Decode order taken for display order; the window one frame short at its edge; the rotation after the
  squeeze and not before.

### msk-track (M, stage 2)

- **Files.** New `SEG/track.rs`; `SEG/{model,queue}.rs`, `SGR/grpc.rs`, the `Track` call of `op_segment_proto`.
- **How the thread runs it.** The crate's tracker borrows the model (`VideoTracker<'a>` holds `&'a Sam3`), so an
  engine that owned both would borrow from itself. A track is therefore **a loop on the model thread**: take a frame,
  step, then run at most one waiting job of the queues with the same borrowed model, then the next frame. It ends
  when its stream is gone, and its memory frames go back to the pool at once. An unload waits for its end.
- **Rules.** The number of frames is known before the start, because the crate needs the true count. `BOTH` is two
  runs from the same prompted square, held once. The score is the logistic of the crate's object score; `visible` is
  a score above 0.5, which is the crate's own rule of a value above 0. The masks are written by `from_grid`, as for a
  picture.
- **Seen red, on the stub.** A still between two steps. A second track refused. A stream that ends or breaks frees
  the track. The two halves of `BOTH` do not share memory frames. An `Unload` during a track waits. A reader that
  stops does not hold the thread: other jobs go on.

### msk-track-front (L, stage 2)

- **Files.** New `FE/front/vision/masks/track.rs`; what moves out of `FE/front/vision/clips/call.rs` to be shared;
  `service.rs`, `capabilities.rs`, `FE/stub_masks.rs`.
- **Seen red.** The kit's `T1` to `T5` on the stub, where `TASK_TRACK_MASKS` leaves the not-served list. The clip file
  is gone after each kind of end: normal, refused, cancelled, deadline, stop of the engine. A caller that reads slowly
  holds at most 4 squares and 4 answers.
- **Plants.** `done` sent after the deadline; a frame of the range missing after a window change; the scratch file
  kept by the reader.

### msk-proof-video (S, then a card run, stage 2)

The video mode of `mask_accuracy.py` and `tests/live/test_vision_track_masks.py`.

### msk-correct (M in the crate, S here, not approved: needs the fork)

Several prompted frames in the crate: all are encoded first, then the rest is followed; the nearest 4 by distance
count, with a signed distance for the pointers. Then `max_track_prompt_times` = 4. Host test: which frames are
remembered at each step, against a table written by the official code, also when a prompted frame lies ahead. Kit
check `T6`: a second prompt at a later time changes the frames near it. Plant: the last four instead of the nearest
four.

### msk-label (M, optional, the product's own screens)

- **What the user does.** In the item's detail, "Mask from a click": click the object, click again to add, click with
  the modifier key to leave a part out. The outline and the tight box appear, then **Use this box**.
- **How.** One new curation route asks the engine through the Rust engine client and answers the outline and box.
  Saving goes through the existing box edit: a claim of the person, so the lock rule holds. The outline goes into
  `detections.mask_polygon`. No migration is expected. If one is, it takes the next free number at merge.
- **Not in it:** a segmentation dataset export and training on masks. They belong to plan 34's segment family.
- **Checks.** Contracts regenerated, component tests, an e2e step with the fake, the page looked at in a browser.

### msk-window (named, not built)

Finer edges for a small object: `Box look_in = 7` of the request (B2). The engine cuts that part from the decoded
frame with the same `Resample` (its region), the segmenter sees only it, and the runs are placed back at the
picture's size. One cell is then 1/288 of the window. Its proof is the boundary measure of section G.

### msk-second-model (later, not in stage 1): SAM 2.1 as a second model to pick

- **What it adds.** A model under Apache-2.0, code and weights, that anyone may download without an account; and **a
  box prompt without a fork**, because we export its prompt decoder ourselves. It has no words. Its grid is 256x256,
  so an edge is a little coarser: 7.5 x 4.2 pixels at 1920x1080.
- **What does not change:** the contract, the fake, the kit and the client, because the call names the model.
  `Capabilities` lists a second name with its own load state. `max_prompt_boxes` becomes 1. `sam3` goes on refusing a
  box, and its message then names the model that takes one.
- **One picture is the small half.** Two networks: the image encoder, and the prompt encoder with the mask decoder.
  Read in NVIDIA's export: the decoder takes points and labels in any number, and a box is two of them. There is no
  memory to keep. The video half needs two more networks and a memory bank of our own, for which no host code is
  given. It is a card of its own, planned after the first half has passed the bars of section G.
- **Files, one picture.** `export/model_sources.py` (the pinned source), a recipe under `export/trt/`, two folders
  under `models/`, the installer's model list, `ATTRIBUTION.md`; new `FE/branches/prompt_masks.rs` (the two calls on
  the engine's TensorRT executor), `FE/branches/square.rs` (a side of 1024), new `FE/front/vision/masks/local.rs`
  (the second implementation of `trait Masks`), `FE/front/vision/masks/mod.rs` (picks by name),
  `FE/front/vision/capabilities.rs`; `mask_outline` for `frame_engine` in `check_layering.py`. The runs come from the
  same `from_grid`.
- **It is loaded, leased and unloaded as every model of the engine is.** No side-car.
- **It needs a download and an export.** The model cache is frozen between release rounds, so both land in the one
  export batch before the next full round, never between rounds.
- **Nothing is prepared for it now:** no switch, no list of models, no empty implementation.

## F. Weights, install and the round

- **No new download.** The tracker's weights are in the file that `scripts/lib/segmenter_weights.sh` installs today
  (`facebook/sam3` at a pinned revision, 3.4 GB, checked by SHA-256). It needs the person's Hugging Face token and
  acceptance, or `OP_SEGMENTER_WEIGHTS_SOURCE`. The model cache is not touched before `msk-second-model`.
- **No export changes** before `msk-second-model`, so no engine is rebuilt. Two images change: `segmenter` and
  `frame-engine`.
- **When it joins.** Stage 1 (1a and 1b) merges into the release branch before the last full round starts, with stage
  2 if that is green by then. After the round has started nothing of this plan merges. `msk-crate` alone may be in
  the release: it changes no answer.

## G. How accuracy is proven

The reference is the official implementation of the same weights, run once in a throwaway PyTorch container on the
same inputs and prompts. Its answers are kept outside the repository with the image list and the commands.

**The reference call, so that nobody compares two different rules.** For points and boxes: the tracker predictor as
`sam3/model_builder.py` builds it (`Sam3TrackerPredictor`), a video of one frame made from the picture,
`add_new_points_or_box` with all points of the object in one call. The builder's own settings stay:
`multimask_output_in_sam=True`, `multimask_max_pt_num=1`, stability 0.05 and 0.98, **`fill_hole_area=0`**, one pass.
**Not** the picture predictor (`sam1_task_predictor.py`): its default fills holes up to 256 cells, and its caller
chooses `multimask_output`. That is a different product. The mask is taken at the picture's size from the same
288x288 values. For words: the official image model with its own defaults.

| | One picture | A video |
|---|---|---|
| Public data | COCO val2017, 500 objects by a fixed seed, at least 32x32 pixels, no crowds; **and 200 objects from SA-V frames at least 1,920 pixels wide**, because a COCO picture is about 640 wide and cannot show the edges a video editor will see | SA-V val (CC BY 4.0): 155 videos, 293 objects; 30 videos in the round, all of them once |
| Prompts | 1 click at the point farthest from the edge; 3 clicks, each next one in the largest error, exclude points among them; with `msk-box` the true box | 3 clicks on the first annotated frame; with `msk-box` the true box |
| Measure | mean IoU with the truth; IoU with the reference mask; boundary F-measure as DAVIS defines it | J&F by the dataset's own `sav_evaluator.py` |
| Bar | mean IoU not more than 0.005 below the reference; median IoU with the reference at least 0.98; **at most 2 % of the objects below 0.90 with the reference** | not more than 0.5 points below the reference |
| Reported, no bar | all of it by object size (below 32x32 cells of the grid and above); the boundary measure at the picture's size | by the length of the clip |

- **The published video figures are no bar for us.** That protocol starts from the true mask of the first frame. We
  start from clicks or a box. Only the reference run on our prompts can be compared.
- The DAVIS data is not used: its site states a non-commercial licence. Its measure is a published formula.
- A second reference run gives the noise. If the noise is wider than a bar, the bar becomes the noise, written down.
- One look by a person: 20 masks drawn over their pictures, among them hair, wheels with spokes and glass, and 5 with
  an exclude point in a gap.

## H. The tests, and what only each proves

| # | Test | Tier | What no other test proves |
|---|---|---|---|
| 1 | `mask_outline::runs` against vectors made by pycocotools | rust-host | the form is COCO's, empty and full masks too |
| 2 | The runs of a 100-megapixel display, against a reference on some columns, with the writer's own memory counted | rust-host | no full-size mask is ever made |
| 3 | Clicks to masks on a stub decoder | rust-host | order and scale of the points, chunks of 16, absent objects |
| 4 | Bounds of the new fields in the server and in the fake | rust-host | the ceilings hold; the table covers each new field |
| 5 | Each kit check against its planted fault; the kit on the fake, boxes on and off | rust-host | the kit can see the fault; the fake keeps the contract |
| 6 | The kit on the stub engine | py-native | door, order of refusals and the reasons of the real front; `Analyze` is not offered because of the segmenter |
| 7 | The segmenter's queues, residency, idle and panic on a stub model; its log | rust-host | the scheduling rules, with a held clock; no prompt in a log |
| 8 | Today's HTTP answers of the segmenter | rust-host | curation sees no change |
| 9 | **The ledger with the frame pool leased and not filled**, a segmenter that asks, dies, is idle | rust-host | the segmenter cannot take memory that was promised |
| 10 | Curation on an idle segmenter: the profile check, the models page, a whole open-vocabulary pass | py-offline | idle is never "down"; a load ends no pass |
| 11 | Compose, chart and installer rows; the licence lookup for both kinds of source | py-offline | off by default, no published port, an upgrade needs no step; the image builds with and without a fork |
| 12 | Squares of the 8 orientations (and of a rotated clip in stage 2) | rust-gpu-device | the pixels the model gets are whole, upright and scaled as it expects |
| **0** | **`test_a_click_and_a_word_match_the_ground_truth`** (`msk-first-proof`) | py-gpu | **the whole path works with the real model: sign-in, photo, click or word, mask, against public truth** |
| 13 | The same file: **an exclude point in a small gap with and without**; the segmenter stopped and started | py-gpu | an exclude point is obeyed by the real model; recovery |
| 14 | In the same file: 50 calls with 4 objects on a 12-megapixel picture, warm, p95 at most 1 s | py-gpu | acceptance line 4, on the 12 GB card |
| 15 | Card memory of the segmenter before a load, after it, at the peak with 32 shapes, after the unload | vram-table | what D3 only estimates; sets `SEGMENTER_NEED_MIB` |
| 16 | `mask_accuracy.py check` | the coordinator's card run, once per change of the model or crate | accuracy |
| 17 | The Python client's mask helpers and a call on the fake | py-offline | another app's code path |
| 18 | Falling frame lists with a stub decoder (stage 2) | rust-host | order and bounded memory going backward |
| 19 | `tests/live/test_vision_track_masks.py`: both directions, cancel, a still during a track (stage 2) | py-gpu | the whole path for a video |
| 20 | *Not approved.* One batch with a box alone, two clicks and one click (`msk-box`) | the crate's own suite, then row 13 | prompts of different length do not disturb each other |

No new tier. Rows 13, 14 and 19 use the stack that `py-gpu` already starts, with the real segmenter in place of the
fake one. **Without weights rows 0, 13 to 16 and 19 fail and say so. They do not skip.** Rows 6 and 13 overlap on the
answers' form on purpose: 6 runs on every push, 13 only with a card.

## I. Security, settings and docs

**Security.** The table of plan 38 section F holds. New here:

| Danger | What holds it |
|---|---|
| A caller fills the card | 32 prompts, 14 points each, 1 track, 3,600 frames, a deadline of at most 300 s; the segmenter's bounded queues; the engine's ledger |
| A caller fills the host's memory | 3 MB a picture, one column of values a mask, 262,144 runs a mask and 2,097,152 an answer; for words at most 200 byte masks of 1 MB; 128 held frames |
| A huge or damaged file | the existing decode limits; the segmenter never sees a file, only pixels |
| Another container calls the segmenter | no sign-in stands between the engine and the segmenter. Its ports are not published in the engine tier, and the gRPC port nowhere. It is on the product's own network, not on the network other apps join. In a chart its own policy lets only the engine and the curation workers in. **Any container of the product can call it: `SECURITY.md` says so** |
| Words or points in a log | the log tests of rows 6 and 7. The crate's error texts can hold them, so they are dropped |
| The crate's git source (only with `msk-box`) | one URL, one exact revision, in `deny.toml` |

**Settings** (each in `src/config/env_catalog.toml`, and nowhere else by hand):

| Name | Default | Card |
|---|---|---|
| `OP_FRAME_ENGINE_SEGMENTER` | empty; the installer writes it when the tier `segmenter` is on | `msk-front` |
| `SEGMENTER_GRPC_PORT` | 8001 | `msk-segmenter` |
| `SEGMENTER_LOAD` | `start` | `msk-load` |
| `SEGMENTER_IDLE_UNLOAD_S` | 0 | `msk-load` |
| `SEGMENTER_NEED_MIB` | 3,096, measured on card 0 on 29 Dec (row 15): 2,514 loaded, 2,936 after a word, 3,096 after 32 words; 3,448 with 16 shapes in one call of the model, so a call takes 8 | `msk-load` |

**Docs.** `vision-methods.mdx` (the method, the meaning of the scores, which mask comes back, the edge error with its
three examples, no hole filling); `use-the-engine-from-another-app.mdx` (a click to a mask in ten lines of Python,
how to correct, how to send a crop for finer edges, the licence sentence; with stage 2 how to go on after a stop);
`gpu-sizing.mdx` (measured numbers in place of "about 2 GB", the same number in `src/config/env_catalog.toml`);
`INSTALLATION.md` (the tier); `docker/segmenter/README.md`; `SECURITY.md`; `CHANGELOG.md`; `ATTRIBUTION.md`.

## J. What can go wrong, and what is cut first

| Risk | Sign | What then |
|---|---|---|
| The fork may not be public | question 2 | no box, refused with its own reason; points, words and video at one prompt time are complete. No approximation of a box by "all that look like it" |
| The one-frame call behaves differently from the crate's picture path in the real model | the one click after `msk-crate`, row 16 | the crate's picture path with a bound on the display size is the way back; it fills holes, so B1a would change in words |
| A track does not fit on 12 GB | row 15 | the guide says so; `MEMORY_BUDGET` with the reason; a second card or the engine alone |
| The unload does not give the memory back | row 15 | the segmenter ends its process when idle and compose starts it again, unloaded |
| The edges are too coarse for the editor | its author's look at row 16's pictures | `msk-window` |
| Following is slow on the installed cards | the first card run of stage 2 | the number is published as it is; every second frame is not offered as every frame |
| One author maintains the crate | an unanswered request | `msk-second-model` |
| `svc-plates` or `svc-clips` is late | not merged | `msk-crate` and `msk-segmenter` need neither; `msk-square` needs only `svc-plates` |

**Cut order when time runs out:** everything marked later, then all of stage 2. Never cut: `msk-first-proof`,
`msk-proof-still`, `msk-ledger`, the kit checks, the refusals.

## K. Questions for the owner, each with the default this plan takes

1. **You chose SAM 3. Do you also accept its licence for what your other apps do with it?** The table in C1 lists
   every clause: no military, nuclear, weapons or espionage use, by you or by an app you let in; privacy and trade
   laws apply to the use; no reverse engineering; you carry the cost if a third party sues Meta over your use; the
   licence ends if you sue over the model or break the terms, and then the model must be deleted; Meta can change the
   terms. **Answered 28 Dec 2026: yes**, for the product and the owner's other apps.
2. **May a changed copy of sam3rs be pushed to a public fork, and offered to its author as a pull request?** This is
   only about the **box** (and prompts at several times). Today: **not approved**, and nothing waits for it. The
   other way to a box is `msk-second-model`.
3. **Does stage 2 have to be in 0.8.0?** Default: **no**. Stage 1 joins if it is green, stage 2 if it is green in
   time, and the release waits for neither.
4. **On a 12 GB card beside the photo library, may masks be refused when the memory is taken?** Default: **yes**,
   with a reason and a retry hint. The library's own models are never pushed out for them.
5. **The labelling screen (`msk-label`) in 0.8.0?** Default: **no, right after it**.
6. **Is SA-V, 24 frames a second and CC BY 4.0, fine as the test set on this machine?** Default: **yes**, on the
   dataset store, with the attribution in the report.

## L. Not verified

- No line of this was compiled or run. Our own speed and memory for clicks and video are unknown. The published ones
  are from one other card. The one figure of ours is for words.
- That a video of one frame gives good masks with the real model: read in the crate, first tried right after
  `msk-crate`, proven by `msk-first-proof`.
- That dropping the model returns all of its memory, and that a second load in one process works.
- That `lease_workspace`, `settle` and `adopt` fit a side-car as D3 uses them: read, not tried. They were written for
  models of the engine's own.
- That NVML in the segmenter's container names the card the engine sees by the same UUID.
- That the kernel's scaling equals the crate's to one grey level. Row 12 and the parity bar decide.
- The service lanes were read in worktrees that were still changing. Line numbers will move; the names in the cards
  are to be looked up again when a card starts.
- The licence of the DAVIS data was read from the page's metadata only.
- The files of `msk-second-model` are a first list. Its exports were read about, not made.
- Whether the crate's author takes changes. All past issues and requests are closed.

## M. Pages and sources read, 28 Dec 2026

- SAM 2: [repository, licence, predictors](https://github.com/facebookresearch/sam2),
  [paper](https://arxiv.org/abs/2408.00714), [SA-V dataset and
  evaluator](https://github.com/facebookresearch/sam2/tree/main/sav_dataset), [weights,
  base+](https://huggingface.co/facebook/sam2.1-hiera-base-plus)
- SAM 3: [repository and licence](https://github.com/facebookresearch/sam3),
  [paper](https://arxiv.org/abs/2511.16719), [weights](https://huggingface.co/facebook/sam3)
- sam3rs 0.4.0: [repository](https://github.com/avencera/sam3rs), [documentation](https://docs.rs/sam3rs/0.4.0), the
  released source
- NVIDIA: [SAM 2 export for ONNX and TensorRT](https://github.com/NVIDIA-AI-IOT/deepstream_tools/tree/main/sam2-onnx-tensorrt)
- [COCO mask API](https://github.com/cocodataset/cocoapi), [DAVIS](https://davischallenge.org)

## N. The review of 28 Dec 2026, and what was done

Each finding was checked against the code before it was applied. All seven HIGH ones held. None was rejected whole;
where the correction differs from the one proposed, the line says why.

| Finding | Done | Where |
|---|---|---|
| H1 `msk-contract` does not compile as listed, and collides with two lanes | applied: the closed tables are listed, it waits for both lanes, it adds no method | E, `msk-contract`, `msk-contract-track` |
| H2 No recipe gives the whole picture as a square; wrong files | applied, as its own card | D5, `msk-square` |
| H3 No memory bound on full-size masks | applied for points and boxes without a change of the crate, whose one-frame call gives the 288x288 values. Words differ: the released crate gives no such values for them, so their bound is the square of 1008x1008 | D4, D6, `msk-crate` |
| H4 The load can take promised memory | applied. `lease_workspace`, `settle` and `adopt` fit; `ExternalLease` does not, it watches an allocator inside the process. The feared double count cannot happen today: nothing in the frame engine calls `observe_external` | D3, `msk-ledger` |
| H5 Idle reads as broken in curation | applied, both ways and not one: the wait inside the request is 20 s, because the Python callers give up at 30 s, and the pass asks again | D3, `msk-load` |
| H6 The fork breaks the image build; two backends | applied; the lookup is mended before any fork | D4, `msk-crate`, `msk-box` |
| H7 Which mask, and the exclude point | applied, but with **one pass** and **no hole filling at all**, in place of two passes and "no hole that holds an exclude point": this is how the model's own video predictor is built, and it needs no fork | B1a, G |
| M1 Edge error understated; crops | applied | B2, `msk-window` |
| M2 `Analyze` served because of the segmenter | applied | D5, `msk-contract` |
| M3 Wrong reason while the segmenter starts | applied | B3 |
| M4 `Capabilities` must not call out | applied | D3 |
| M5 A panic leaves a dead service | applied | D2, `msk-queue` |
| M6 Open cases of the contract | applied | B1 |
| M7 A still waits for a bulk job | applied: the acceptance line says so; the job is not split, because no caller has asked for it | A line 12, D2 |
| M8 The tier is a card of its own | applied | `msk-install` |
| M9 The network policy cannot narrow | applied: left out of the first selector | `msk-install` |
| M10 The proof is weaker than it reads | applied | G, H row 14 |
| M11 The live rows have no card | applied | `msk-first-proof`, `msk-proof-still` |
| M12 The way without a fork | applied, and made the main way | D4 |
| M13 `TrackMasks` out of stage 1 | applied | B, `msk-contract-track` |
| M14 Licence clauses missing | applied, all quoted | C1, question 1 |
| M15 The track borrows the model | applied | `msk-track` |
| L1 Sizes | applied; `msk-front` is now four cards and `msk-segmenter` three (`msk-segmenter`, `msk-queue`, `msk-load`) | E |
| L2 A library for run lengths | applied | B2 |
| L3 Who creates `mask_outline` | applied, but it is `msk-crate` and not `msk-contract`, because it can start now | D6, plan 34 J6 |
| L4 Log test in the segmenter | applied | `msk-crate` rule 3, `msk-segmenter` |
| L5 No sign-in behind the engine | applied | I |
| L6 Our own figures | applied | C, D3 |
| L7 The first load is longer | applied | D3 |
| Six planted faults | each has a test | H rows 2, 6, 9, 10, 13, 20 |
