# Plan 37: phase 0 of the shared engine service: the contract, the kit, the fake, the lease design

> **Status:** plan and cards, 25 Dec 2026. Side branch `int/engine-speed`. Nothing here is in a release and
> nothing enters the frozen 0.8.0 scope. **Nothing was built, compiled, run or measured for this plan.** Names
> were read in the code at `fa2c0d18cf`. It carries out phase 0 of
> [plan 35](35_shared_engine_service_plan.md) (section M: "the `op.vision.v1` proto and task catalogue as a
> reviewed draft, the conformance kit and a fake engine"). The draft text itself is
> [plan 37a](37a_op_vision_v1_draft.md). An independent reviewer reads both before any card starts
> (section K).

Short paths: `FE/` = `engine/crates/frame_engine/src/`, `GS/` = `engine/crates/gpu_sched/src/`,
`RT/` = `engine/crates/gpu_runtime/src/`, `OC/` = `engine/crates/op_engine_client/`,
`KIT/` = `scripts/bench/engine_speed/`.
Marks: **(read)** read in code or in an official page on 25 Dec 2026, **[WD]** a working decision of this plan,
open to change, **not verified** said wherever something was not checked.

## A. Purpose

**The user's job.** An existing detector finds the objects in a photo. The user labels them in his own
classes, cluster by cluster, then trains a model. The engine decodes each photo once on the card and runs
every model from that frame.

**The wider goal.** The same engine becomes a model-server-like image and video backend that other
applications on the home lab call too: a video editor app, a documents app, a camera-clip detector. They
share one card with a separate audio engine and a separate document engine. What counts is wall time from a
media file going in to rows in the database. One combined engine is a later requirement: nothing can be
combined that is not finished, so today each engine is its own process.

**What phase 0 delivers.** No behaviour of the running engine changes. Phase 0 gives the other apps something
to build against before the engine serves it:

1. the contract `op.vision.v1` as a draft that can be reviewed line by line (plan 37a, and sections B to D here),
2. the task catalogue (section F),
3. four lane cards: the contract crate, the fake engine, the conformance kit, the drift guard (section G),
4. the design of the card lease, which phase 4 codes (sections H to J),
5. a checklist for the reviewer (section K).

## B. The contract's rules

### B1. Package, file and versions

- Package `op.vision.v1`. One service, `Vision`. One file,
  `engine/crates/op_vision_proto/proto/op/vision/v1/vision.proto` (planned). The folder matches the package and
  the file name is snake case **(read: [AIP-191])**.
- **Where it lives [WD].** With the engine, in its own crate, never under `contracts/`: that folder's README
  says every file there is generated. Consumers vendor a pinned copy of the one file and record the commit, the
  way `contracts/README.md` already describes for the generated files. This is plan 35's decision; this plan
  only names the crate.
- **Inside `v1` a change only adds** a field, a method or an enum value **(read: [AIP-180])**. A field is never
  renumbered, retyped, renamed, moved into or out of a `oneof`, or removed. A removed idea keeps its number
  under `reserved` **(read: [PB-DD])**. An input ceiling never rises (AIP-180).
- **The major version is in the package and nowhere else on the wire (read: [AIP-185]).** The capabilities
  answer adds `contract_minor`, a count of additions, so that a client can ask "does this engine have method X"
  without a trial call. AIP-185 forbids a minor version in the package name, not in an answer.
- **Draft or stable [WD].** AIP-185 and [AIP-181] offer an alpha or beta package (`v1alpha`) for a contract that
  may still break. Plan 35 fixed the package as `op.vision.v1`, and a rename at freeze would itself be a
  breaking change for every vendored copy. So the package is `v1` from the start and the answer carries
  `contract_stage`: `DRAFT` until the waiting apps accept the draft (phase 0's exit check), `STABLE` after. A
  client must refuse to ship against `DRAFT`. The guard of card P0-4 enforces "only adds" from the freeze on.
- **Two majors side by side** for one release is plan 35's decision Q8. Nothing is built for it now.

### B2. Layer 1: tensors

Layer 1 is the Open Inference Protocol over gRPC, the service `inference.GRPCInferenceService` that the engine
answers today from `engine/crates/gpu_frame/proto/grpc_service.proto` **(read: [OIP])**. It is **not** declared
again in `op.vision.v1` **[WD]**: a second tensor message set would be a copy of a standard. What the contract
states about it:

| Point | Rule |
|---|---|
| Calls | `ServerLive`, `ServerReady`, `ModelReady`, `ModelMetadata`, `ModelInfer`. The repository calls (`RepositoryIndex`, `RepositoryModelLoad`, `RepositoryModelUnload`, `ModelConfig`, `ModelStatistics`) only for a caller marked operator |
| Named models | the tensor models of `tensor_models` in `contracts/json/frame_engine_v1.json` (the encoders, the face and text networks). The model `frame_engine` (the plan call) is layer 3 and is not offered to other apps |
| Typed tensors | the protocol's datatypes. Every input travels in `raw_input_contents`, row-major, little-endian, in the order of `inputs` (today's rule `raw_contents_count`). FP16 can only travel raw (OIP) |
| Shapes | as `ModelMetadata` answers. `-1` is a free dimension (OIP). The first dimension is the batch |
| Batching | a request carries 1 to `max_batch_size` rows of the model. Rows of different callers join one batch inside the engine (`GS/batcher.rs`). The protocol itself says nothing about server-side batching (OIP) |
| Errors, identity, deadline, sizes | sections B4 to B6 and C apply unchanged. Today's message texts of `tensor_request_rules` stay |

A layer 1 caller prepares its own inputs and decodes its own outputs. Class numbers do appear in layer 1
tensors: they are the model's raw output, and joining the name is the caller's work there. That is why other
apps are pointed at layer 2.

### B3. Layer 2: tasks

Sixteen methods (plan 37a). The rules that hold for all of them:

- **Coordinates** are normalized 0.0 to 1.0 on the **displayed** image (after the orientation tag), x right, y
  down. A box is `x1, y1, x2, y2` with `x1 <= x2`, `y1 <= y2`. This is the product's convention
  (`src/schemas/detection.py`, `src/schemas/analyze.py`).
- **Class identity is the name.** No field of the contract is a class number. The engine joins the name from
  the answering model's own list, and the capabilities answer publishes that list per model.
- **A vector travels with its space**: name, dimension, model and revision. Two vectors compare only when name
  and revision are equal.
- **Nothing is stored.** So every method is a pure function of its request and the loaded models.
- **One image per call, except three [WD].** `Text`, `EmbedText` and `Score` take a batch because plan 35 gives
  them one. Every other method takes one image: the engine already joins rows of different callers into a
  batch, so a client gets batching by sending calls side by side on one connection, as a model server's dynamic
  batcher does it **(read: [TRITON-B])**. A batch method answers per item with an `ItemStatus`, so one bad page
  does not fail fifteen good ones. [AIP-193] advises against partial errors. The product's `/ocr/batch` already
  answers per image, and the documents app sends pages in bulk, so the per-item form is kept and the conflict
  is on the reviewer's list.
- **`Analyze`** runs a chosen set of tasks on one decode. Each task has an outcome: ok, skipped (its condition
  did not hold), disabled (its model is off or not installed) or failed. A disabled task is never an empty
  result. The `…Spec` and `…Result` messages are the same ones the single-task methods use.
- **`AnalyzeVideo`** is one two-way stream. A video by key is one `start` message. A clip as bytes is `start`,
  then chunks of at most 1 MiB in order, then `end`. The engine writes the chunks to its scratch as they
  arrive and removes the file after the call. One request message never holds a clip **(read: [PB-TQ]:
  "Protobuf is not designed to handle large messages", with one megabyte named as the point to think again)**.
  gRPC's flow control makes the sender wait when the engine reads slowly **(read: [GRPC-FC])**.

### B4. Who is calling: identity and queue class

Sent as gRPC metadata on every call of both layers **[WD]**. Metadata, not message fields, because the layer 1
messages are a standard we do not edit, and because the check runs once in an interceptor before any handler
**(read: [GRPC-AUTH]: a token travels as per-call credentials in the Authorization header and is checked in a
server interceptor)**.

| Key | Value | Missing or wrong |
|---|---|---|
| `authorization` | `Bearer <secret>`, the secret of the client's secret file | `UNAUTHENTICATED`, reason `CREDENTIALS_REFUSED` |
| `op-client` | the client's name from the clients file | the same answer. The reason does not say which of the two was wrong |
| `op-queue-class` | `live`, `interactive`, `bulk` or `backfill`. Absent means `bulk` | an unknown word: `INVALID_ARGUMENT`, `QUEUE_CLASS_UNKNOWN`. Above the client's `max_class`: `PERMISSION_DENIED`, `QUEUE_CLASS_NOT_ALLOWED` |

Keys are lowercase and do not start with `grpc-`, which is reserved **(read: [GRPC-MD])**. The secret is never
logged and is never a metric label. Sign-in itself is phase 1 of plan 35. Phase 0 fixes the keys so that the
fake and the kit already use them. Outside the compose network the channel is TLS (plan 35, section D).

### B5. Deadlines

- **A client sets a deadline on every call (read: [GRPC-DL]: "you should always explicitly set a realistic
  deadline in your clients"; gRPC sets none by default).**
- A call with no deadline gets the engine's `limits.default_deadline`. A longer one than `limits.max_deadline`
  is cut to it. The server library applies the shorter of the header and the server's own limit **(read:
  [TONIC-SRV])**.
- At the deadline the engine stops the work it started for the call (gRPC's deadline guide puts that duty on
  the server application) and answers `DEADLINE_EXCEEDED` with the stage the call was in, as the front does
  today (`FE/front/mod.rs`). The client library normally reports the same code first from its own clock.
- A stream: the deadline covers the whole `AnalyzeVideo` call. The server library's timer covers only the
  handler, not each message **(read: [TONIC-SRV])**, so the engine keeps its own clock for the stream. This
  must be a test (card P0-3, check V5).
- `DEADLINE_EXCEEDED` may be answered although the work completed (gRPC status guide). Nothing is stored, so
  that is harmless.

### B6. Sizes and bounds

Every repeated field and every byte field has a ceiling in the proto's comments (plan 37a). The live limits of
an install are in the capabilities answer and are never above the ceilings.

| What | Ceiling in the contract | Starting value of an install | Comes from |
|---|---|---|---|
| A whole message | none above the 2 GiB of the format **(read: [PB-LIM])** | the engine's `OP_FRAME_ENGINE_MAX_MESSAGE_MIB` | exists today. The server library's own default is 4 MB to decode **(read: [TONIC])**, so engine and client both set the limit on the generated types |
| One encoded image | the message limit | the same, less the envelope | today's `too_large` status of a read by key |
| Clip as bytes | `limits.max_clip_bytes` | 200 MB (plan 35, section F) | set later from the clips the first calling app sends |
| One chunk | 1 MiB | 1 MiB | [PB-TQ], and today's stream window of 1 MiB (`FE/front/mod.rs`) |
| Boxes, detections, people, objects per image | 1000 | the model's own stored `max_det` (300 in `suppression_max_det`) | `contracts/json/frame_engine_v1.json` |
| Faces per image | 512 | as today (`max_given_faces` 512) | the same file |
| Text images per call | 64 | 16 | to be set from a measured row |
| Text lines per image | 4096 | every line found | plan 35: no cut at a fixed line count, large pages are tiled in the engine |
| Texts per call, bytes per text | 256, 2048 | 64 | the text tower reads a fixed number of tokens and reports `truncated` |
| Images per `Score` call | 64 | 16 | to be set from a measured row |
| Prompts, candidates, outline points | 16, 128, 4096 | the side-car's own (`engine/crates/op_segmenter/src/wire.rs`) | number of prompts not verified |
| Vector length | 4096 | the space's dimension | |
| Mask grid | 256 by 256 cells, 8192 bytes | plan 34's mask form | not verified |
| Class names of one model | 10 000 names of 256 bytes | the model's list | |
| `request_id`, model and space names, a reason | 64, 128, 128, 63 bytes | | [AIP-193] for the reason |

A client must set its own decode limit from `limits.max_message_bytes`: at the ceilings a `Segment` answer can
pass the library's 4 MB default.

**Keepalive.** The engine answers every ping and sends none, as today (`FE/front/mod.rs`). A client that pings
does so no more often than once a minute and not on an idle connection, which is gRPC's guidance **(read:
[GRPC-KA])**. The product's own client pings an idle connection every 30 s today. That is layer 3 and is not
changed here, but it is against the guide and is on the reviewer's list.

### B7. Idempotency and retries

- Every layer 2 method is safe to send again: nothing is stored. So the contract needs no deduplication key
  **[WD]**. [AIP-155] defines `request_id` for requests that change state. Here `request_id` is only echoed
  and logged, and the proto says so.
- **When a client retries.** Only when the answer is `UNAVAILABLE`, or `RESOURCE_EXHAUSTED` **with** a
  `google.rpc.RetryInfo` detail. It waits at least `retry_delay`, stays inside its original deadline, and
  gives up after four attempts. [AIP-194] lists `UNAVAILABLE` as the retryable code and says
  `RESOURCE_EXHAUSTED` "may be retryable" when recovery is quick, which the hint states. `DEADLINE_EXCEEDED`,
  `INTERNAL` and every other code are not retried automatically (AIP-194).
- **A clip upload is not retried by the library.** gRPC can only replay a stream that is still wholly in its
  buffer **(read: [GRPC-A6])**. A client that wants to retry a clip starts the call again from `start`.
- The engine answers a refusal **before** any response message, so it travels as trailers only and stays
  retryable (gRFC A6: a call is committed once response headers arrive).

## C. The error model

A refusal is a gRPC status with a code, a short message for a person, and details
`google.rpc.ErrorInfo` (always) and `google.rpc.RetryInfo` (when a retry can help) **(read: [AIP-193],
[RPC-ERR], [GRPC-ERR])**. `ErrorInfo.domain` is `op.vision`. `ErrorInfo.reason` is one of the words below.
`ErrorInfo.metadata` carries the facts a message would otherwise hide in prose (`model`, `limit`, `stage`). A
client decides on the code and the reason, never on the message text.

gRPC's guide warns that the richer model is not supported alike in every language. The languages the waiting
apps use for gRPC (Rust, Python) support it (`tonic-types` for Rust **(read: [TONIC-TYPES])**). An app in
another language uses the HTTP form of phase 2, where the same reason is a JSON field and the hint is
`Retry-After`.

| Code | Reason | When | `RetryInfo` |
|---|---|---|---|
| `UNAUTHENTICATED` | `CREDENTIALS_REFUSED` | no secret, a wrong one, an unknown client | no |
| `PERMISSION_DENIED` | `QUEUE_CLASS_NOT_ALLOWED`, `MOUNT_NOT_ALLOWED`, `OPERATOR_ONLY` | a class above the client's, a key outside its mounts, a repository call by a non-operator | no |
| `INVALID_ARGUMENT` | `REQUEST_MALFORMED` (with a `BadRequest` detail naming the field), `QUEUE_CLASS_UNKNOWN`, `CLASS_NAME_UNKNOWN`, `IMAGE_CORRUPT`, `IMAGE_FORMAT_UNSUPPORTED`, `IMAGE_TOO_LARGE`, `CLIP_TOO_LARGE`, `CLIP_SEQUENCE`, `CLIP_CHECKSUM`, `VIDEO_UNREADABLE`, `VIDEO_CODEC` | the request is wrong whatever the engine's state. The gRPC guide: "problematic regardless of the state of the system" | no |
| `NOT_FOUND` | `MODEL_UNKNOWN`, `SPACE_UNKNOWN`, `SOURCE_MISSING` | a name the engine does not know, a key with no file | no |
| `FAILED_PRECONDITION` | `TASK_DISABLED`, `MODEL_NOT_INSTALLED`, `SOURCE_CHANGED` | the task's model is off or absent, the file is not the one claimed. The guide: the client "should not retry until the system state has been explicitly fixed" | no |
| `RESOURCE_EXHAUSTED` | `QUEUE_FULL`, `CLIENT_IN_FLIGHT_LIMIT`, `MEMORY_BUDGET` | the engine or the client is at its limit now | **yes** |
| `RESOURCE_EXHAUSTED` | `MESSAGE_TOO_LARGE` | a message above the limit. Kept as today's front answers it | no |
| `UNAVAILABLE` | `ENGINE_NOT_READY`, `ENGINE_DRAINING`, `ENGINE_RESTARTING`, `MODEL_LOADING` | starting, stopping, recovering from a device fault, or an on-demand model still loading past the wait | **yes** |
| `DEADLINE_EXCEEDED` | `DEADLINE` (metadata `stage`) | the call ran out of time | no |
| `UNIMPLEMENTED` | none (the library answers) or `TASK_NOT_BUILT` | this engine build has no such method | no |
| `INTERNAL` | `ENGINE_FAULT` | a defect. Logged with the request id | no |

Reasons inside an answer (`ItemStatus.reason`, `TaskOutcome.reason`) come from the same list:
`IMAGE_CORRUPT`, `IMAGE_FORMAT_UNSUPPORTED`, `IMAGE_TOO_LARGE`, `SOURCE_MISSING`, `SOURCE_CHANGED`,
`TASK_DISABLED`, `MODEL_NOT_INSTALLED`, `MEMORY_BUDGET`, `MODEL_ERROR`, `DEPENDENCY_FAILED`.

Rules: one `(domain, reason)` pair means one thing for ever (AIP-193). A new reason is an addition, so a client
treats an unknown reason by its code alone. `ABORTED`, `ALREADY_EXISTS`, `OUT_OF_RANGE` and `DATA_LOSS` are not
used. Where a caller lacks permission the engine answers that before it says whether the thing exists
(AIP-193).

## D. Where the draft differs from today's internal contract

Today's contract is three things **(read)**: the Open Inference Protocol call `ModelInfer` on the model
`frame_engine` with the plan as a JSON text inside a BYTES tensor (`contracts/json/frame_engine_v1.json`,
`FE/wire/plan.rs`), the same protocol for the tensor models, and `op.video_engine.v1`
(`engine/video_engine/proto/video_engine_v1.proto`).

| # | Today | Draft | Why |
|---|---|---|---|
| 1 | detector boxes in letterboxed input pixels (`FE/branches/detect.rs`), with a `letterbox` tensor to undo | normalized boxes on the displayed image | the product's convention. A caller should not need the letterbox |
| 2 | `det_classes`, `pose_classes`, `region_classes`, `crop_class_ids` are class **numbers** | class names only | class identity is the name. The product's `/detect` still answers `class` as a number (`src/schemas/detection.py`), so a golden compares names joined from the model's list |
| 3 | the plan is a JSON text in a tensor, with its own parser and fault names (`bad_json`, `unknown_field`, …) | typed messages | the wire format then carries the types. One parser fewer |
| 4 | answers are named tensors (`det_boxes`, `face_landmarks` as ten floats, `ocr_quads` as eight) | typed messages (`Detection`, `Face.five_points`, `Quad`) | typed result, the purpose of layer 2 |
| 5 | per-branch state is a JSON text in `branch_status` with `ok`, `not_run`, `error` | `TaskOutcome` with ok, skipped, disabled, failed | "disabled" must be typed (plan 35). `not_run` is split into skipped and disabled |
| 6 | a photo that cannot be decoded is a **successful** answer with `status: corrupt` | a single-image method answers `INVALID_ARGUMENT`, `IMAGE_CORRUPT`. A batch item carries it in `ItemStatus` | a caller of one image wants an error, not a status to remember to read. Ingest keeps today's form in layer 3 |
| 7 | `decode_route`, `letterbox`, `blur_sums`, `box_exposure`, `quality_sums`, `colour_counts`, `sharpness_grid`, `thumbhash`, renditions, inline crop files, the `derived` input that writes files to the store | **not in the draft** | they are the library's storage facts and files, not tasks. See the note below |
| 8 | vectors as bare tensors. The space is known to the caller from its own plan | every vector with `VectorSpace` | another app has no plan to read it from |
| 9 | the text tower is a tensor model fed token numbers by the caller (`mobileclip2_s2_text_encoder` in the contract file) | `EmbedText` takes text | a caller must not need the tokenizer. Whether the engine can tokenize today is not verified (`engine/crates/vit_rs/src/text/` exists) |
| 10 | no caller identity, no class on a call. Every photo runs as ingest | metadata keys of B4 | plan 35, section D |
| 11 | a refusal is a code and a message that starts with a fault name. The retry-hint admission exists and is unused | `ErrorInfo` and `RetryInfo` | the standard places (plan 35, Q14) |
| 12 | video: a path under a mount only. A refusal is an **event** in the stream (`Refusal`). Times are `double` seconds. Counters are unsigned | a key or a clip as chunks. A refusal is a **status**. Times are `Duration`. Signed integers | plan 35 Q14. A status before the first event stays retryable (gRFC A6). [AIP-142], [AIP-141] |
| 13 | video: `Priority` is `FRESH` or `BACKLOG` in the request, and `solo`, `rotation_deg`, `duration_s`, `frame_rate` are facts the caller must supply | the queue class of B4. The engine reads the container's facts itself | one class vocabulary. A caller of bytes has no registered facts. Whether the Rust video path can read rotation and rate itself is not verified |
| 14 | video stills travel as JPEG bytes in every `Still` | no still bytes in the draft | a caller that has the clip can cut its own frame. The product's stills stay in layer 3 |
| 15 | `Status`, `Cancel`, `LoadModel` on the video service | none. Cancel is closing the call. Status is `Capabilities`. Loading is the engine's policy (plan 35, section E) | gRPC cancels a call when the client closes it |
| 16 | the read-by-key claim is `key`, `size`, `imohash` in a JSON text | `FileKey` with `key`, `size_bytes`, `content_hash` | unit in the name ([AIP-141]). Same claim |

**Note on row 7, which touches plan 35's decision Q3.** Q3 says that once ingest calls `Analyze` the old plan
encoding is deleted. With the draft as written, ingest cannot move: its signals, renditions, crop files and
store writes have no place in `Analyze`. Two ways out, and this plan takes the first **[WD]**: (a) layer 3
gets its own typed message set in a second, internal package of the same crate when phase 2 moves ingest, and
`Analyze` stays free of storage; (b) `Analyze` grows the storage fields and stops being "nothing is stored".
The reviewer and plan 35's owner should confirm (a) before phase 2 is carded. Nothing in phase 0 depends on it.

**`embed-v1`.** The wider suite names a text-embedding contract `embed-v1`, served by another engine, for
passages, transcripts and recognised text. It is not written anywhere yet (not verified beyond its name). This
engine keeps only the text tower of its image space, and `EmbedText` is that and nothing more. What the draft
fixes so that a client can treat both alike: a vector is float32, it travels with `VectorSpace` (name,
dimension, model, revision, unit length), a batch answers in request order, and a cut-off text is reported.
The author of `embed-v1` is asked to take the same four points.

## E. Working decisions of this plan

Each is open to change. Plan 35's Q1 to Q14 stand and are not repeated.

| # | Decision | Rests on |
|---|---|---|
| W1 | The proto lives in the crate `op_vision_proto`, at a path that matches its package. Never under `contracts/` | `contracts/README.md`, [AIP-191] |
| W2 | Package `v1` from the start, with `contract_stage` DRAFT or STABLE in the answer. No `v1alpha` package | [AIP-185], [AIP-181], plan 35 section C |
| W3 | Layer 1 is the Open Inference Protocol by reference. No tensor messages in `op.vision.v1` | [OIP] |
| W4 | Identity and queue class are metadata, checked in one interceptor | [GRPC-AUTH], [GRPC-MD] |
| W5 | Errors: a code, `ErrorInfo` with a fixed reason, `RetryInfo` only where a retry helps. A client retries only on `UNAVAILABLE` or on `RESOURCE_EXHAUSTED` with a hint | [AIP-193], [AIP-194], [RPC-ERR], [GRPC-ST] |
| W6 | A disabled model is `FAILED_PRECONDITION` on a single-task method and `TASK_STATE_DISABLED` inside `Analyze` | [GRPC-ST] (the three-way rule for `UNAVAILABLE`, `ABORTED`, `FAILED_PRECONDITION`) |
| W7 | A model still loading past the wait is `UNAVAILABLE` with a hint, not `RESOURCE_EXHAUSTED` | [GRPC-ST]: "the client can retry just the failing call" |
| W8 | One image per call except `Text`, `EmbedText`, `Score`. Batch methods answer per item | [TRITON-B], against [AIP-193]'s advice on partial errors |
| W9 | No deduplication key. `request_id` is an echo | [AIP-155] |
| W10 | Rotated boxes are four corners plus the model's angle. `Box` is a message of four named floats | no standard found. Corners are the only form with one meaning in normalized units |
| W11 | Times are `google.protobuf.Duration`, quantities carry their unit, no unsigned integers | [AIP-142], [AIP-141] |
| W12 | `AnalyzeVideo` is one two-way stream. A refusal is a status, never an event | [GRPC-A6], [PB-TQ], plan 35 Q14 |
| W13 | The HTTP form of phase 2 uses the standard JSON mapping of the messages (a box is an object with `x1` to `y2`). The product's own routes keep their flat lists and convert | a hand-written JSON mapping per message would be code the generator cannot check |
| W14 | Storage facts and files stay out of `Analyze`. Layer 3 gets its own typed messages when ingest moves | section D, note on row 7 |
| W15 | Cards P0-1 to P0-4 are one lane and one merge | every commit under `engine/` runs the cargo hooks, and `check_rust_unused_pub.py` fails a `pub` item with no caller |
| W16 | The additive-only rule is checked by our own small script against a frozen copy. `buf breaking` is the established tool for this. Its page did not load on 25 Dec, so it was not judged | not verified. The reviewer decides (section K, item 9) |

## F. The task catalogue

"Serves it today" names the engine code that does the work now, as an ingest branch or a tensor call. No
layer 2 method exists yet. "Golden" is the test phase 2 owes: the method's answer on the public sample photos
equals the named product route's answer on the same photos, after the stated mapping. The golden files are
planned as `engine/crates/frame_engine/tests/vision_goldens_device.rs` (card tier) and
`tests/live/test_vision_route_parity.py` (live harness). Neither exists.

| Task | Input | Output | Serves it today (read) | Model families | Batch rule | Golden against |
|---|---|---|---|---|---|---|
| `Capabilities` | none | plan 37a, `CapabilitiesResponse` | not built. Parts exist: `RepositoryIndex` (`FE/front/repository.rs`), `GET /models/catalog` | all | none | `GET /models/catalog`: every model there appears with the same state |
| `Detect` | image, model, `BoxFilter` | boxes, class name, score | branch `detect`: `FE/branches/detect.rs`, `settle_detect` in `FE/photo/rounds.rs` | YOLO11, YOLO26, an uploaded detect model | rows of callers join (`GS/batcher.rs`) | `POST /detect`: same boxes within the route's rounding, `class` number mapped to the name |
| `Pose` | image, model | per person a box, named key points, score | branch `pose`: `FE/branches/pose.rs`, `settle_pose` | YOLO26 pose | as detect | none exists as a route. Golden against the stored ingest rows of the same photo |
| `Segment` | image, model | box, class name, score, mask grid | **not built** as a branch (plan 34, J6). The head is in `engine/crates/yolors` | YOLO26 segment | as detect | the route of plan 34 J6 when it lands |
| `Oriented` | image, model | four corners, angle, class name, score | at load: `FE/models/yolo/obb.rs`. As a branch: uncommitted in the lane `fam-route-obb` (`FE/branches/obb.rs`) | YOLO26 oriented | as detect | the route of plan 34 J7 when it lands |
| `Classify` | image, optional boxes, `top_k` | class names with scores per region | branch `classify_crops`: `FE/branches/classify.rs` (boxes only, class numbers) | YOLO26 classify | crops batch per model | the stored classifier opinions of plan 34 J5 |
| `Text` | 1 to 64 images | lines: quad, text, two scores, reading order | branch `ocr`: `FE/branches/ocr/mod.rs` | PP-OCR detector and reader | recognition batches lines (`ocr_max_batch` 16). Tiling of a large page: not built (plan 33 text items) | `POST /ocr/predict` per image: same texts and quads |
| `Plates` | image, optional vehicle boxes | plate box, text, two scores | the `region` branch (`FE/branches/region.rs`, `RegionDetectorSpec`) and the line reader (`LineReaderSpec` in `FE/wire/plan/line_reader.rs`, `FE/models/plate_reader.rs`). How the two join into one plate answer: not verified | the plate detector, the plate reader | region crops batch | no raw route. Golden against the stored plate rows of ingest |
| `Faces` | image, options | box, five points, score, quality, optional identity vector, expressions, mesh | branches `faces`, `face_embed`, `expressions`: `FE/branches/faces/mod.rs`, `FE/branches/faces/embed.rs`, `FE/branches/expressions.rs`. Mesh as an answer: not built | SCRFD, ArcFace, the face landmark and blend-shape networks | faces batch per model | `POST /faces/detect` and `POST /faces/recognize` |
| `EmbedImage` | image, space | one vector with its space | branch `embed_frame`: `FE/branches/embed.rs` | MobileCLIP, PE | rows join | `POST /embed/image` |
| `EmbedBoxes` | image, boxes, space | a vector per box | branch `embed_crops`: `FE/branches/embed.rs` | the same | crops batch | `POST /embed/boxes` |
| `EmbedText` | 1 to 256 texts | a vector per text, image space | tensor call on the text tower (`FE/front/tensor.rs`), fed token numbers. Tokenizing in the engine: not verified | the text towers | the tower's `max_batch_size` | `POST /embed/text` |
| `Score` | images and texts | cosine of each image to each text | not built. Both towers exist | the towers of one space | as the two embed tasks | computed from `POST /embed/image` and `POST /embed/text` vectors |
| `SegmentPrompt` | image, 1 to 16 prompts | per prompt: boxes, scores, outlines | a side-car service, `engine/crates/op_segmenter` (`SegmentRequest`, `PromptsRequest` in `src/wire.rs`), outside the engine and its ledger | the prompt segmentation model | the side-car's | the side-car's own answers through the engine front |
| `Analyze` | image and a set of specs | every chosen result, with outcomes | the plan: `EnginePlan` in `FE/wire/plan.rs`, `round2` and `finish` in `FE/photo/rounds.rs` | all of the above | one decode, each branch by its model | `POST /analyze`: same detections, faces and text. And each result equals the single-task method's (kit check A2) |
| `AnalyzeVideo` | a key or a clip as chunks, sampling, specs | frames in order, tracks, a last `done` | `analyse` in `FE/video/service.rs` (by path only, detect and faces) | detector, faces, tracker, crop encoder | the video analyser's own | the product's video analysis rows for a public clip |

## G. The lane cards

Card format: plan 34 section C (plan 12 section 7 and `01_lane_cards.md`, with the checklist of plan 12).
Stage rules: plan 34 section A. Model for every card: Sonnet, high effort.

**One lane, one merge [WD W15].** Worktree `<repo>/.claude/worktrees/svc-phase0`, branch `lane/svc-phase0`,
cut from `int/engine-speed`. The four cards are written there, in the order P0-1, then P0-2, P0-3 and P0-4 side
by side (they touch different files). **Nothing is compiled and nothing is committed** until the lane's
compile slot: every commit that touches a path under `engine/` runs `cargo-fmt`, `cargo-clippy`, `cargo-doc`,
`cargo-test`, `cargo-deny` and `cargo-shear` (the hooks match `^engine/`). At the slot the coordinator compiles
once, the lane fixes what the compiler finds, and the four cards land as one `--no-ff` merge. The hand-back
lists every file and every test as "pending compile".

**Can it start today?** Yes for all four, after the review of section K. They need no card, no stack, no
running engine, and they touch no file of the running engine.

**Before the lane starts, the coordinator** adds two exact pins to `[workspace.dependencies]` in
`engine/Cargo.toml`, in a commit of its own at a compile slot (a new pin changes `Cargo.lock` and must pass
`cargo-deny`): `tonic-types` and `prost-types`, at the releases that match the pinned `tonic` `=0.14.9` and
`prost` `=0.14.6`. The exact versions are not verified. If no `tonic-types` release pairs with `0.14.9`, the
lane stops and says so. It does not hand-write the status details.

**Files other lanes hold uncommitted (read with `git status --short` on 25 Dec).**

| Lane | Holds | Overlap with these cards |
|---|---|---|
| `fam-route-obb` | 45 files: `FE/branches/`, `FE/photo/`, `FE/wire/`, `FE/stub*.rs`, `FE/front/tests.rs`, `FE/metrics.rs`, `engine/crates/frame_engine/tests/`, `OC/src/`, `OC/tests/engine/`, `engine/crates/frame_engine_loadgen/src/answers.rs`, `scripts/test/test_inputs.env.example`, two docs-site pages | **none.** These cards touch none of them. The catalogue row for `Oriented` names its new `FE/branches/obb.rs` and must be read again when it merges |
| `fam-followup` | `FE/settings.rs`, `engine/crates/gpu_nn/`, `engine/crates/vit_rs/tests/`, `engine/xtask/src/kernels/` | none |
| `fam-k-norm` | `engine/crates/gpu_nn/`, `engine/kernels/` | none |
| `fam-masks-kernel` | `engine/crates/gpu_nn/`, `engine/kernels/` | none |

**Shared files these cards do edit, and the order.** None of the four lanes above holds them, but any lane may
at its own slot: `engine/Cargo.toml` (three lines in `members`), `engine/Cargo.lock` (written by the compile),
`scripts/codegen/check_layering.py` (three rows), `.pre-commit-config.yaml` (one hook, one pattern),
`scripts/codegen/generate_contracts.py`, `contracts/README.md`. Rule: this lane rebases onto
`int/engine-speed` immediately before its slot and takes these six files last. `engine/Cargo.lock` is never
merged by hand: it is written again by the compile.

**Must not touch (all four cards):** anything under `engine/crates/frame_engine/`,
`engine/crates/op_engine_client/`, `engine/crates/frame_engine_loadgen/`, `engine/crates/gpu_*/`,
`engine/kernels/`, `engine/xtask/`, `src/`, `frontend/`, `docs-site/`, and `contracts/json/frame_engine_*`.

### P0-1. The contract crate (`svc-proto`)

- **Goal.** One hand-written source of the contract, with the Rust client and server types generated from it,
  so that no app and no test ever copies a message by hand.
- **Kind.** Tooling. **Size.** S. **Blind.** Safe for the proto and the crate. Risky for `build.rs` (expect one
  real compile pass: the import of the `Duration` type, the lint list of the generated module).
- **Files (all new).**
  - `engine/crates/op_vision_proto/Cargo.toml`: package `op_vision_proto`, `[lints] workspace = true`.
    Dependencies `prost`, `prost-types`, `tonic` (features `codegen`), `tonic-prost`. Build dependencies
    `protox`, `tonic-prost-build`. The same set `OC/Cargo.toml` uses, plus `prost-types`.
  - `engine/crates/op_vision_proto/proto/op/vision/v1/vision.proto`: the fenced block of plan 37a, unchanged.
  - `engine/crates/op_vision_proto/build.rs`: the pattern of `OC/build.rs`. `protox::compile` on the one
    file, then `tonic_prost_build::configure().build_client(true).build_server(true)`, `bytes` for
    `.op.vision.v1.ImageSource.content` and `.op.vision.v1.VideoChunk.data` (slices, not copies),
    `compile_fds`. `cargo:rerun-if-changed=proto`.
  - `engine/crates/op_vision_proto/src/lib.rs`: `#![forbid(unsafe_code)]`, a module doc that links the proto,
    `pub mod v1` holding `tonic::include_proto!("op.vision.v1")` under the same `#![expect(…, reason =
    "generated code")]` list that `FE/proto.rs` uses, and `pub mod limits`.
  - `engine/crates/op_vision_proto/src/limits.rs`: the ceilings of plan 37a as constants, each with its unit in
    the name (`MAX_CHUNK_BYTES`, `MAX_RESULTS_PER_IMAGE`, `MAX_FACES`, `MAX_TEXT_IMAGES`, `MAX_TEXTS`,
    `MAX_TEXT_BYTES`, `MAX_SCORE_IMAGES`, `MAX_VECTOR_LENGTH`, `MAX_MASK_CELLS_PER_SIDE`, `MAX_PROMPTS`,
    `MAX_REASON_BYTES`), and `pub const ERROR_DOMAIN: &str = "op.vision"`. Only constants that card P0-2 or
    P0-3 names are written.
  - `engine/crates/op_vision_proto/src/reason.rs`: `pub enum Reason` with the words of section C,
    `as_str`, `from_str` (unknown gives `None`), and `code(self) -> tonic::Code`, the one table that ties a
    reason to its code.
  - `engine/crates/op_vision_proto/src/metadata.rs`: the three key names of B4 as constants and
    `pub enum QueueClass { Live, Interactive, Bulk, Backfill }` with `as_str` and `parse`.
  - `engine/crates/op_vision_proto/README.md`: how a consumer vendors the file and records the commit, in ten
    lines. (A crate README, not a docs page.)
- **Edits.** `engine/Cargo.toml`: `"crates/op_vision_proto"` in `members`, in alphabetical place.
  `scripts/codegen/check_layering.py`: the row `'op_vision_proto': frozenset()` in `CRATE_DEPENDENCIES`, with a
  one-line comment that it holds a contract and no workspace crate.
- **Not.** No descriptor set is written or exported (nothing reads one). No Python stubs (phase 2, with their
  first caller). No change to `engine/crates/gpu_frame/proto/`.
- **Tests** (in `engine/crates/op_vision_proto/tests/contract.rs`, host, red first).
  1. `every_reason_has_one_code_and_fits_the_error_info_rule`: every `Reason` word matches
     `[A-Z][A-Z0-9_]+[A-Z0-9]` and is at most 63 bytes (AIP-193). Seen red by a lowercase word.
  2. `reason_words_round_trip`: `from_str(as_str(r)) == r` for all, an unknown word is `None`.
  3. `queue_class_words_are_the_four_of_the_contract`: parse of each word, and `ingest` and `background`
     (today's names) are refused. Seen red while the old names parse.
  4. `the_task_enum_and_the_service_agree`: every value of `v1::Task` except `Unspecified` has a method of the
     generated client with the matching name. Written as a table in the test. It fails to compile when a
     method is missing, which is the proof.
  5. `a_request_survives_an_unknown_field`: bytes of a `DetectRequest` with one extra field number decode, and
     the known fields are intact. Proves the "only adds" rule works for an old reader.
- **Standards.** Contract generated, never hand-copied: the generated module is the only definition of a
  message in Rust (review, and `rg 'struct DetectRequest' engine/` finds none outside `OUT_DIR`). No dead
  code: `check_rust_unused_pub.py` at the slot, which is why this card lands with P0-2 and P0-3. Layering:
  `check-crate-layering`, `check-crate-externals` (the crate's name does not start with `gpu_`, so it may
  name `tonic` and `prost`). Naming: `check-naming-leaks`.
- **Answers.** None change.
- **Not determined.** Whether `protox` resolves `google/protobuf/duration.proto` by itself (not verified). If
  not, the lane says so and the coordinator decides between a vendored copy of that one upstream file and
  plain `double` seconds, before the slot.

### P0-2. The fake engine (`svc-fake`)

- **Goal.** An app's own tests, and the kit's self-test, run against something that speaks the whole contract
  with no card and no model, and that always gives the same answer to the same request.
- **Kind.** Tooling. **Size.** M. **Blind.** Safe for the answers. Risky for the stream handler and the
  interceptor (expect a compile pass).
- **Files (all new).** `engine/crates/op_vision_fake/`:
  - `Cargo.toml`: library `op_vision_fake` and binary `op-vision-fake`. Dependencies `op_vision_proto`,
    `tonic` (features `router`, `server`), `tonic-types`, `prost-types`, `tokio`, `tokio-stream`, `sha2`,
    `clap`, `thiserror`. A feature `test-support` with no dependency.
  - `src/lib.rs`: module table, `pub struct FakeConfig` (clients, limits), `pub fn service(config) ->
    VisionServer<Fake>`.
  - `src/answers.rs`: the deterministic answers. Every answer is a pure function of the SHA-256 of the image
    bytes (or of the text) and of the spec. Fixed fake models: `fake-detector` with classes `person`, `car`,
    `dog`; `fake-pose` with five named key points; `fake-space`, dimension 8, unit length. Boxes are built so
    that `0 <= x1 < x2 <= 1`. A vector is eight values from the hash, divided by their length.
  - `src/steer.rs`: an image whose bytes start with `fake:` is a list of `key=value` words, the idiom of the
    engine's own stub (`FE/stub.rs`): `fail=<reason>` (the refusal of section C for that reason, with a
    `RetryInfo` of 250 ms where the table says so), `hold_ms=N` (the call takes that long, so a deadline can be
    tested), `corrupt` (the image fails as `IMAGE_CORRUPT`).
  - `src/errors.rs`: `fn refuse(reason: Reason, retry: Option<Duration>) -> tonic::Status`, built with
    `tonic_types::StatusExt::with_error_details`. The one place a status is made.
  - `src/auth.rs`: the interceptor. Reads the three keys of `op_vision_proto::metadata`, compares the secret
    in constant time, puts the caller into the request's extensions.
  - `src/service.rs`: `impl Vision for Fake`. **Thin handlers:** each is check bounds (`src/bounds.rs`), call
    one function of `answers.rs`, wrap. No handler holds logic of its own.
  - `src/bounds.rs`: one function per request type that checks every ceiling of `op_vision_proto::limits` and
    answers `REQUEST_MALFORMED` with the field's name.
  - `src/video.rs`: the `AnalyzeVideo` stream. It enforces `start` first, chunks in order with no gap, at most
    1 MiB each, the sum equal to `size_bytes`, the SHA-256 at `end`. It answers one `FrameResult` per 64 KiB
    of clip (deterministic), then `done`.
  - `src/capabilities.rs`: the fixed answer: every task served by a fake model, `contract_stage` DRAFT, the
    limits of `FakeConfig`, the caller from the interceptor.
  - `src/defect.rs`, compiled only with `test-support`: `pub enum Defect`, one value per kit check that must be
    seen red (P0-3). A defect changes exactly one behaviour.
  - `src/main.rs`: `op-vision-fake --listen ADDR [--client NAME:SECRET_FILE[:MAX_CLASS]]…`, with a default
    loopback address. It refuses to start with no client and a listen address that is not loopback (fail
    closed).
  - `tests/fake.rs`: the tests below.
- **Edits.** `engine/Cargo.toml` (`members`). `scripts/codegen/check_layering.py`:
  `'op_vision_fake': frozenset({'op_vision_proto'})`.
- **Not.** No dependency on `frame_engine` or `op_engine_client`: the fake must not be able to inherit a defect
  of the engine's wire code. No real decode: the fake never opens an image.
- **Tests** (host, red first).
  1. `the_same_request_gives_the_same_bytes`: two calls of every method with equal requests give equal encoded
     responses. Seen red by seeding an answer from the clock.
  2. `no_secret_no_answer`: every method, with no exception, answers `UNAUTHENTICATED` with reason
     `CREDENTIALS_REFUSED` for a missing secret, a wrong one and an unknown client.
  3. `a_class_above_the_clients_is_refused`: `PERMISSION_DENIED`, `QUEUE_CLASS_NOT_ALLOWED`.
  4. `every_ceiling_is_enforced`: one request per ceiling, one item above it, each answers `INVALID_ARGUMENT`
     with a `BadRequest` detail that names the field. A table in the test lists every bounded field of plan
     37a, and a second test fails when the proto has a `repeated` or `bytes` request field that the table
     does not list. It reads the field list from `contracts/json/vision_v1.json` of card P0-4, embedded at
     build time the way `FE/wire/contract.rs` embeds its contract file. This is the "bounds everywhere"
     gate.
  5. `a_full_queue_carries_a_retry_hint`: `fake:fail=QUEUE_FULL` answers `RESOURCE_EXHAUSTED` with a
     `RetryInfo`. `fake:fail=MESSAGE_TOO_LARGE` answers the same code with none.
  6. `a_held_call_ends_at_its_deadline`: `fake:hold_ms=2000` with a deadline of 200 ms ends within 1 s as
     `DEADLINE_EXCEEDED` or `CANCELLED` on the client. (The server library answers an expired timeout as
     cancelled; the client library reports the deadline itself.)
  7. `a_clip_must_arrive_in_order_and_whole`: a gap, a chunk above 1 MiB, a short clip and a wrong checksum
     each give their reason. A correct clip gives frames, then `done` as the last event.
  8. `the_binary_refuses_an_open_address_without_clients`.
- **Standards.** Thin handlers: review, and no handler body is longer than the three steps. Timeouts and
  bounds: tests 4, 6 and 7. Fail closed: tests 2 and 8. Class identity: `answers.rs` has no integer class
  field to leak (the generated types have none). No dead code: `Defect` exists only under `test-support` and
  is named by P0-3's tests. Secrets: a secret file path on the command line, never the value. `gitleaks`.
- **Answers.** New code only.

### P0-3. The conformance kit (`svc-conformance`)

- **Goal.** One test client that any implementation of the contract must pass: the fake now, the real engine
  front in phase 2, a remote engine in phase 6. An app's session can run it to see that the engine it was
  given is the contract it was written against.
- **Kind.** Tooling. **Size.** M. **Blind.** Safe for the checks. Risky for the streaming checks.
- **What it can and cannot prove.** The kit checks the **form and the rules** of every answer on any engine.
  It cannot check that a detection is right: that is the golden test of each method (section F), which needs
  the real models and is phase 2.
- **Files (all new).** `engine/crates/op_vision_conformance/`:
  - `Cargo.toml`: library `op_vision_conformance` and binary `op-vision-conformance`. Dependencies
    `op_vision_proto`, `tonic` (features `channel`, `codegen`, and the TLS feature the workspace already
    uses), `tonic-types`, `tokio`, `tokio-stream`, `sha2`, `serde`, `serde_json`, `clap`, `thiserror`.
    Dev-dependency `op_vision_fake` with `test-support`.
  - `src/lib.rs`: `pub struct Target` (address, client name, secret, class), `pub struct Inputs` (the image
    files to send), `pub async fn run(target, inputs, only) -> Report`.
  - `src/report.rs`: `Report` with one `CheckResult { id, method, outcome: Passed | Failed(String) |
    NotServed }` per check, written as JSON and as a table. The exit code is 0 only when no check failed.
  - `src/checks/`: one file per group below, each check a function `async fn(&mut Ctx) -> Outcome`.
  - `src/main.rs`: `op-vision-conformance --address URL --client NAME --secret-file PATH --image PATH…
    [--clip PATH] [--only ID] [--json FILE]`.
  - `tests/self_test.rs`: starts the fake in the test process on a loopback port and runs the whole kit.
  - `tests/seen_red.rs`: for every `Defect` of the fake, runs the kit and asserts that **exactly** the named
    check fails.
- **The checks.** `NotServed` is the outcome when the capabilities say a task is not served. It is not a pass
  and not a failure, and the report counts it.

  | Id | Applies to | What must hold |
  |---|---|---|
  | C1 | `Capabilities` | `contract_major` is 1. Every value of `Task` appears once. A served task has a model that is loaded or on demand. Every limit is above zero and at or below its ceiling. The caller's name is the one sent |
  | C2 | every method | a task marked served does not answer `UNIMPLEMENTED`. A task marked not served answers `FAILED_PRECONDITION` or `UNIMPLEMENTED`, never an empty success |
  | I1 | every method | no secret, a wrong secret, an unknown client: `UNAUTHENTICATED` and the one reason |
  | I2 | every method | a class above the caller's: `PERMISSION_DENIED`. An unknown class word: `INVALID_ARGUMENT` |
  | E1 | every refusal seen in any check | it carries an `ErrorInfo` with domain `op.vision` and a reason of the list. A `RetryInfo` is present exactly where section C says |
  | E2 | methods with a model name | an unknown model: `NOT_FOUND`, `MODEL_UNKNOWN` |
  | E3 | image methods | bytes that are no image: `INVALID_ARGUMENT`, `IMAGE_CORRUPT` for a single image, an `ItemStatus` for a batch item while the other items succeed |
  | B1 | every bounded request field | one item above the live limit of the capabilities is refused with `INVALID_ARGUMENT`, and the call returns: nothing hangs |
  | D1 | every unary method | a deadline of 1 ms ends as `DEADLINE_EXCEEDED` (or `CANCELLED`) within one second |
  | R1 | every method | `request_id` is echoed |
  | R2 | every method | the same request twice gives the same answer (a SHA-256 of the encoded response) |
  | G1 | `Detect`, `Pose`, `Segment`, `Oriented`, `Classify`, `Plates`, `Faces`, `Text`, `SegmentPrompt` | every coordinate is within 0.0 and 1.0. `x1 <= x2`, `y1 <= y2`. `ImageInfo` is set and above zero. Counts are at or below the ceilings |
  | N1 | every answer with a class name | the name is in that model's `class_names` of the capabilities. A request filter with a name outside the list is refused `CLASS_NAME_UNKNOWN` |
  | S1 | every answer with a vector | the space is set. The vector's length is the space's dimension. With `unit_length`, its length is 1 within 1e-3. The space is listed in the capabilities |
  | S2 | `EmbedText`, `EmbedImage`, `Score` | the three answer in one space when asked for the same one. `Score` equals the dot products of the two embed answers within 1e-4 |
  | T1 | `Text`, `EmbedText`, `Score` | one answer item per request item, in order |
  | A1 | `Analyze` | one outcome per requested task. A result is set exactly when its outcome is ok |
  | A2 | `Analyze` | each result equals the single-task method's result for the same image and spec |
  | A3 | `Analyze` | a condition on a class the detector did not find gives `SKIPPED`, not a failure |
  | V1 | `AnalyzeVideo` | a clip as chunks: frames arrive in time order and `done` is the last event |
  | V2 | `AnalyzeVideo` | a chunk above 1 MiB, a gap, a short clip and a wrong checksum are each refused with their reason |
  | V3 | `AnalyzeVideo` | a clip above `max_clip_bytes` is refused at `start`, before any chunk is read |
  | V4 | `AnalyzeVideo` | closing the call early ends it. The next call succeeds |
  | V5 | `AnalyzeVideo` | a deadline shorter than the clip's work ends the stream with a status, not with silence |
  | L1 | layer 1, when the engine offers it | `ServerLive` answers without a secret. `ModelInfer` without one is refused. A repository call by a non-operator is `PERMISSION_DENIED` |

- **How a consumer app runs it.** Phase 0: from a checkout of this repository, against the fake or an engine
  address:
  `cargo run --release -p op_vision_fake -- --listen 127.0.0.1:PORT --client test:SECRET_FILE` and
  `cargo run --release -p op_vision_conformance -- --address http://127.0.0.1:PORT --client test
  --secret-file SECRET_FILE --image PHOTO`. An app in another language uses the fake binary as its test
  double and generates its own client from its vendored copy of the proto. Shipping the two binaries as a
  container image is publishing, which stays with the owner, and is not planned here.
- **Edits.** `engine/Cargo.toml` (`members`). `scripts/codegen/check_layering.py`:
  `'op_vision_conformance': frozenset({'op_vision_proto', 'op_vision_fake'})`, with the comment that the fake
  is a dev-dependency (the form the `gpu_parity` rows use).
- **Tests.** `self_test.rs`: the fake passes every check, and no check is `NotServed`. Seen red: remove one
  handler's bound check. `seen_red.rs`: one case per defect, each proving that its check can fail:
  coordinates above 1 (G1), a class name outside the list (N1), a vector of the wrong length (S1), a missing
  retry hint (E1), an id not echoed (R1), a call answered with no secret (I1), an `Analyze` result that
  differs from the single task (A2), a chunk above 1 MiB accepted (V2), an answer that changes between two
  equal calls (R2), an empty success for a task marked not served (C2). A check with no defect case is
  listed in the hand-back as "never seen red".
- **Standards.** Bounds: B1, D1, V2, V3, V5. Class identity: N1. Fail closed: I1, C2. No dead code: every
  check is registered in one table that `run` walks, and a test fails when a file under `src/checks/` defines
  a check the table lacks.
- **Answers.** New code only.

### P0-4. The drift guard (`svc-contract-guard`)

- **Goal.** A change to the proto cannot land without its generated inventory, and after the freeze it cannot
  break a client.
- **Kind.** Tooling, Python. **Size.** S. **Blind.** Safe: it can be run now against the lane's uncommitted
  proto file. It is committed with the lane, because the file it reads is under `engine/`.
- **Files.**
  - New `scripts/codegen/vision_contract.py`. It compiles the proto to a descriptor set with
    `grpc_tools.protoc` (the tool `scripts/codegen/video_engine_stubs.py` already uses, pinned in
    `requirements/requirements-test.txt`) and writes `contracts/json/vision_v1.json`: `generated_by`, the
    package, the SHA-256 of the proto file, every method (name, request, response, which sides stream), every
    message (each field's name, number, type, label and `oneof`), every enum (names and numbers), and the
    task table (each `Task` value with its method). Sorted keys, as the other generators write. Options:
    `--check` (fail when the committed file is stale), `--freeze` (write `contracts/json/vision_v1_frozen.json`
    once, refused when it exists).
  - With a frozen file present, `--check` also fails when a frozen method, message, field or enum value is
    missing, or when a frozen field's number, type or label changed. Additions pass. Before the freeze the
    file is absent and only staleness is checked.
  - New `contracts/json/vision_v1.json` (generated).
  - New `tests/test_vision_contract.py`.
- **Edits.** `scripts/codegen/generate_contracts.py` (one more generator in its list and its header).
  `contracts/README.md` (one table row, the hook's name in the hook list, the generator in the command list).
  `.pre-commit-config.yaml`: a hook `vision-contract-drift` beside `retired-env-contract-drift`, with `files`
  limited to the proto, the two JSON files and the script; and the proto added to the `files` pattern of the
  existing clang-format hook that already formats the video engine's proto, so that both protos are formatted
  by one tool.
- **Not.** No Python stubs. No OpenAPI file (the HTTP form is phase 2). No edit of
  `contracts/json/frame_engine_v1.json`.
- **Tests** (offline tier, red first, each with a small proto written to a temporary folder).
  1. A changed proto with the old JSON fails `--check`.
  2. After `--freeze`: a renumbered field, a retyped field, a removed method and a removed enum value each
     fail. An added field, an added method and an added enum value pass.
  3. `--freeze` refuses to overwrite.
  4. The committed `contracts/json/vision_v1.json` is fresh (the real proto).
  5. Every `Task` value but the zero has a method of the same name, read from the JSON.
- **Standards.** Contract generated from the source: this card. Lean hooks: the hook runs only when one of
  its four files changes. Docs: `scripts/docs/check_docs_vs_code.py --only contracts/README.md`.
- **What this hook proves that no other does.** That the inventory under `contracts/` equals the proto, and
  after the freeze that the proto only grew. The Rust tests of P0-1 prove the generated code compiles and
  agrees with itself, not that it stayed compatible.
- **Not determined.** Whether `buf breaking` should replace the frozen-file compare (W16).

### After the lane: what phase 0 still owes

- The draft goes to the sessions of the waiting apps for review (phase 0's exit check). Their findings are
  applied to the proto while `contract_stage` is DRAFT.
- The three rows of section I, in the heavy wave.
- At the freeze: `vision_contract.py --freeze`, `contract_stage` to STABLE in the fake, and plan 37a reduced
  to a link.

## H. The card lease: design (phase 4 codes it)

Nothing here is coded now. It is written so that phase 4 can be carded without a new design pass, and so that
the three rows of section I are known to be the ones the design waits for.

**A name first.** The code already has two things called lease: `Lease` in `GS/residency.rs` (a call's hold on
a loaded model) and `Lease` in `RT/governor.rs` (a model's hold on memory). The thing designed here is a third
and gets its own word in code and documents: the **card lease**.

### H1. What a card lease is

- **One per engine process per card.** It is granted by a small lease service that runs outside this
  repository, one per machine, and that knows every card (`OP_GPU_LEASE_URL`, planned by plan 35; empty means
  no service and the engine holds the card as today).
- **What it grants.** A memory **floor** (the pinned minimum: the engine's start list always fits), a memory
  **ceiling** (may move with demand), and a **work level**: `all`, or `hold` (start no new `backfill` batch,
  cap `bulk`).
- **It is bounded in time.** A lease has a time to live and is kept by a heartbeat. Starting values, to be
  replaced by measured ones: heartbeat every 2 s, time to live 10 s, a hold lasts 2 s and must be renewed.
- **It is fenced.** Each grant carries a token that grows. An engine that comes back after its lease expired
  must ask again and may not act on the old ceiling.

### H2. The demand report

Sent with every heartbeat. It is the only thing the lease service knows about an engine's work:

| Field | Meaning | Source in this engine |
|---|---|---|
| per queue class: calls waiting | count | `ClassQueue::depth` (`GS/queue.rs`) |
| per queue class: card-seconds waiting | the waiting cost, in the common unit | `WorkUnits` (`GS/class.rs`) through the per-card cost table of plan 35 section D. The table does not exist yet |
| per queue class: age of the oldest call | seconds | the queue's own clock (`GS/clock.rs`) |
| running now | calls in flight | `AdmissionSnapshot` (`GS/admission.rs`) |
| memory held | bytes | `VramSnapshot::leased_bytes` (`RT/governor.rs`), the ledger of `FE/models/ledger.rs` |
| memory floor | bytes of the pinned models | the start list's charges in the same ledger |
| memory it could free now | bytes of idle on-demand models past their minimum residency | the residency state of each model (`GS/residency.rs`). The policy is plan 35 section E |

### H3. How a person's call comes first

- An engine with `live` or `interactive` work waiting or running says so in its report.
- The lease service then gives every **other** engine on that card the work level `hold`.
- **No running batch is stopped.** A batch lasts milliseconds to a few hundred. An engine in `hold` starts no
  new `backfill` batch and lets at most a small fixed number of `bulk` batches run. The class queue already
  dispatches strictly by class (`Class::ALL` in `GS/class.rs`), so the hold is one more gate at dispatch.
- The hold ends by itself when it is not renewed. A lost message can only end a hold early, never keep one.
- Inside one engine nothing changes: its own interactive calls already go first.

### H4. Giving memory back

- **By itself:** an idle on-demand model is unloaded after the idle time of plan 35 section E (900 s to
  start), not before its minimum residency (120 s).
- **On request:** when another engine cannot load what its queue needs, the lease service lowers this engine's
  ceiling. The engine then unloads idle on-demand models, least recently used first, through the bounded drain
  that exists (`Residency::begin_unload` with its grace, `advance_unload`, `finish_unload`). It reports the new
  figure in its next heartbeat. **Stated time: within 10 s of the request**, a starting value that row 5 and
  phase 4's test confirm or replace.
- A model with calls in flight and a pinned model are never unloaded for a lease.
- If both engines have work and both model sets do not fit, the service alternates the ceiling in slices no
  shorter than the minimum residency, so that loads do not thrash.

### H5. When something dies

| Event | What happens |
|---|---|
| An engine process dies | Its heartbeat stops and its lease expires at the time to live. The driver frees a dead process's memory (separate processes have separate contexts). The service raises nobody's ceiling until the lease has expired |
| An engine hangs but lives | The same expiry. Its memory is **not** free. So every load is still checked against the card's real free memory, as today (`VramProbe`, `EvictingGovernor::available_bytes`, `VramSnapshot::held_by_others_bytes` in `RT/governor.rs`). A grant is a permission, never a promise |
| The lease service dies | Each engine keeps its floor. When its lease expires its ceiling falls to the floor. Loads are still checked against free memory. Work level goes back to `all` because no hold is renewed |
| An engine restarts after a device fault | It asks for a new lease with a new token and loads its start list inside the floor |

**Never over-commit** is therefore held twice: by the grant and by the probe.

### H6. Why separate processes and not the vendor's sharing service

What the vendor's pages say **(read)**:

- Without the sharing service, contexts of different processes take turns: "only one of these contexts can
  execute work at any given moment on that GPU; contexts sharing the same GPU are time-sliced" [CUDA-BPG]. A
  fault in one process cannot reach another's context. Nothing caps a process's memory.
- The sharing service lets kernels of different processes run at the same time, and the vendor names its case:
  it "is useful when each application process does not generate enough work to saturate the GPU" [MPS-W]. A
  busy engine does saturate the card.
- Its fault containment is limited: a fatal fault "will be reported to all the clients running on the subset
  of GPUs" it touched, "without indicating which client generated the error", and "it is the responsibility of
  the affected clients to exit" [MPS-W]. On one card that is every client. A client killed without the
  service's own command "can leave the MPS server and other MPS clients in an undefined state" [MPS-W].
- Its memory limit is real but counts the service's own allocations too, and the pipe folder must be the same
  for every client and the daemon [MPS-E]. In containers that is one more thing that fails quietly.
- Hardware partitions are not offered on consumer cards: no consumer card is on the supported list [MIG]. Some
  newer workstation cards are, so "never available" would be wrong for every install.
- Time slicing as the cluster documents describe it gives "no memory or fault-isolation between replicas"
  [K8S-TS]. Fault isolation between plain processes comes from their separate contexts, not from the slicing.
- Inside one process, a sticky device error stops everything until the process restarts [TRT-ERR].

So on a home card: separate processes give fault isolation for free and lack a memory cap and fairness. The
card lease supplies those two. The sharing service would add overlap that a busy engine cannot use and would
take the fault isolation away. That is plan 35's decision Q13, restated with its sources.

### H7. How this engine's scheduler and ledger map onto it

| The lease needs | Exists today | Change in phase 4 |
|---|---|---|
| four class names | `Class` with `Interactive`, `Ingest`, `Background` (`GS/class.rs`) | plan 35 section D: rename to `interactive`, `bulk`, `backfill`, add `live`. No old name kept |
| fairness per client | `FairnessKey` (`GS/class.rs`), unused by the product | the key is the client name (phase 1) |
| waiting cost | `WorkUnits`, the caller picks the unit | megapixels and branches, and the cost table per card |
| a refusal with a hint | `Admission::rejection`, `RejectReason`, `Rejection` (`GS/admission.rs`), not wired into the front | wired in phase 1, feeds `RetryInfo` |
| a budget that can move | `VramBudget`, `EvictingGovernor::effective_budget` (`RT/governor.rs`) | the ceiling becomes the lease's. The governor's interface is frozen as a trait first (plan 35 section H) |
| a bounded unload | `Residency` (`GS/residency.rs`), `FE/front/repository.rs` | driven by the engine's own policy (plan 35 section E) |
| idle trimming | `FE/engine/idle_trim.rs` | not read for this plan: whether it trims memory pools or models is not verified |
| a hold at dispatch | none | one gate where a batch is formed (`BatcherCore::poll` in `GS/batcher.rs`) |
| the lease client | none | a new module in the engine, off when `OP_GPU_LEASE_URL` is empty |

## I. The three rows the design waits for, as steps for the heavy wave

Plan 35 section L, rows 5, 6 and 7. The design of section H is **not frozen** until all three are in the
baseline file. Each runs on a **quiet host**, on each kind of card (the 48 GB one and the 12 GB one), from the
repository root, with the kit of `KIT/README.md`. `BIN` is the load client, `$RESULTS` the results folder, as
that README sets them. No row is run on code that is still changing. A figure that pairs TensorRT with our
kernels goes to the private rows folder only.

**Row 5: the memory of one idle engine process with no model.** It says what a second and third engine cost
before they do any work, and so how low a floor can be.

1. Check the card is empty: `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` shows no process.
2. Note the card's use: `nvidia-smi --query-gpu=memory.used --format=csv,noheader -i $BENCH_GPU`.
3. Start one engine with an empty start list:
   `KIT/engine_up.sh up --env OP_FRAME_ENGINE_PRELOAD=`. Whether an empty value is accepted is not verified.
   If it is refused, the step is blocked and that is the finding: the engine needs a way to start with no
   model.
4. Wait for healthy (the script waits). Wait 60 s more. Repeat step 2 and step 1's query for the engine's pid.
5. Record three figures: the card's use before, after, and the process's own. Repeat the whole row three
   times with `KIT/engine_up.sh down` between.
6. Repeat with `--env OP_FRAME_ENGINE_EXECUTOR=rust` and with `=tensorrt`, to see what the vendor library
   costs before any engine is loaded. Those two figures side by side are a paired figure: private folder.

**Row 6: this engine busy beside another busy engine, with one interactive call meanwhile.** It says what
turn-taking costs a person, and so how strong the hold of H3 must be.

1. Start the base engine and run the kit's two-engine test as it is, for the bulk figures:
   `KIT/settings_ab.sh --loadgen BIN --results $RESULTS two-engines coco_0.3mp library_full 16`. It starts a
   second engine on port base plus 10, sends the same plan to both, then to the first alone.
2. Leave the second engine running under bulk load (the same load client command the script uses, at 16 in
   flight, in the background, bounded with `timeout`).
3. Against the **first** engine, send one photo at a time for the row's window: the load client at 1 in
   flight with the single-photo plan. Record its median and its 95th percentile.
4. Stop the second engine's load. Repeat step 3 alone. The difference is the cost of the neighbour.
5. Repeat steps 2 to 4 with the **other** engine being the audio engine of another project under its own bulk
   load, when its session grants the card. That is the real case. The two-frame-engine form is the stand-in.
6. What is missing and must be said in the row: the load client is closed loop, so a slow answer slows the
   sender. A fixed-rate sender is plan 35's phase 1 addition. Until it exists the row is marked "closed loop,
   1 in flight".

**Row 7: from a forced exit to the first answer and to full residency, per executor setting.** It says how long
a fault costs every caller, which decides when a combined engine may be the default and can reverse the tie
rule of plan 35 section J.

1. Start the engine with its normal start list and run bulk load at 32 in flight.
2. Note the time. Kill the engine process hard: `docker kill -s KILL <the engine container>`. The kit's
   container has no restart rule (not verified), so start it again at once with the same `KIT/engine_up.sh up`
   command and note that the row measures a cold start of the process, not the supervisor's delay.
3. First answer: the time of the first successful answer in the load client's log after the kill.
4. Full residency: poll `ModelReady` for every model of the start list (the engine binary's `health`
   subcommand asks the running engine) once a second, bounded at 300 s. The time when all answer ready.
5. Record both times, the count of calls that failed, and that none hung (the load client's own timeout
   count is zero). Five repeats.
6. Run the row with `OP_FRAME_ENGINE_EXECUTOR=rust`, `=tensorrt` and `=auto`. The paired figures are private.
7. The bar this row is read against is B9 of [00_plan.md](00_plan.md): ready again within 30 s.

## J. Compared honestly with a model server

What a general model server documents, and what the lease does and does not add **(read)**:

| Point | A model server | This design |
|---|---|---|
| Several copies of one model | instance groups: a count per card, "so that multiple inference requests for that model can be handled simultaneously" [TRITON-MC] | one runner per model with sessions. No instance count. Whether a second instance would gain anything on one card is what the baseline's two-engine row answered for whole engines: no |
| Batching | the dynamic batcher, per model: preferred sizes, a queue delay, a queue bound [TRITON-B] | the same design, by intent (`GS/lib.rs` cites that page) |
| Priorities | priority levels inside one model's queue: a higher one "bypass[es]" a lower one. Each level may have a queue policy with a timeout and a size bound [TRITON-B] | queue classes across the engine, strict at dispatch, a fairness key inside a class |
| Across models | a rate limiter with named resources and priorities that "operates across all models loaded" [TRITON-RL] | one admission and one memory ledger across models |
| Stopping a running batch for a person | nothing on the pages read | none either: a batch finishes. The hold acts on the next batch |
| Load and unload | explicit calls. No idle unload or first-use load on the pages read [TRITON-MM] | policy in the engine (plan 35, section E) |
| Sharing a card with a process outside the server | nothing on the pages read | the card lease |
| What its memory figures mean | the rate limiter's page warns that models which allocate while they run "may lead to system going out-of-memory" [TRITON-RL]. Its resources are counts an operator sets | a measured charge per model and a probe of the card's free memory |

**What the model server has that this engine does not, and should not pretend to:** several instances per
model, a second scheduler kind for stateful sequences, ensembles written as configuration, a response cache,
shared-memory tensors for a client on the same machine, and many backends. The lease replaces none of these.
It answers one question the model server's pages do not: how two **different** servers behave on one card.

**What neither gives:** a cap on a process's memory enforced by the driver, and overlap of two busy processes'
kernels. The first is why the probe stays. The second is why two busy engines do not add up, and no lease can
change that: it shares the card fairly, it does not make it larger.

## K. Review checklist: the ten things most likely to be wrong

For the independent reviewer, before any card starts. Each item names where to look.

1. **The proto was never compiled.** Read plan 37a as a compiler would: every message a field refers to
   exists, no field number repeats inside a message, every enum's first value is zero, `optional` is only on
   scalar fields, the `Duration` import resolves. One error here costs the lane its first compile pass.
2. **`Analyze` cannot carry ingest (section D, row 7).** Is W14 right, or must `Analyze` hold the storage
   facts for plan 35's Q3 to be possible at all? This is the largest open design point.
3. **One image per call (W8).** A video editor that wants faces on forty frames sends forty calls. Is the
   claim that side-by-side calls batch as well as one batched call true for this engine's batcher at the
   default queue delay? It is argued from a page, not from a row.
4. **Per-item status in batch methods** goes against [AIP-193]'s advice. Is the documents app better served by
   it, as claimed, or by a failed call?
5. **`IMAGE_CORRUPT` as `INVALID_ARGUMENT`.** Today a corrupt photo is a successful answer with a status. A
   product route that moves onto layer 2 must turn the error back into its own answer. Is that conversion
   acceptable, or is a typed status in the response the better contract?
6. **Coordinates on the displayed image.** Checked against the schemas' words, not against what the engine's
   branches emit after orientation. Read `FE/geometry.rs` and `FE/host/orientation.rs` before trusting it.
   The same doubt holds for the corner order of a text quad and for the five face points' order.
7. **`tonic-types` and `prost-types`.** Two new pins, versions not verified, and `cargo-deny` has not seen
   them. If the richer error model cannot be had at the pinned `tonic`, the whole of section C needs another
   carrier.
8. **The fake's determinism rule** (answers from a hash of the input) makes kit check A2 trivially true on the
   fake. `seen_red.rs` must prove A2 can fail, or the check is worth nothing until phase 2.
9. **The frozen-file compare (W16) is hand-rolled** where an established tool exists. Read `buf breaking`'s
   documentation and decide before P0-4 is written, not after.
10. **The lease's times are guesses** (2 s, 10 s, 10 s), and row 7's step 2 measures a cold start, not a
    supervised restart. Check that section I's steps would really produce the three figures section H waits
    for, on the 12 GB card in particular, and that row 6's stand-in (two frame engines) is not mistaken for
    the real neighbour.

Also worth a look: the keepalive difference of B6, the `Executor` enum naming a vendor library in a public
contract, whether `class_names` belongs in the capabilities answer or in a call of its own, and whether the
names `op-client` and `op-queue-class` should match the audio engine of the other project, whose metadata keys
were not read.

## Sources

Read on 25 Dec 2026. Where a page did not say something, the text above says "nothing on the pages read".

- [OIP] Open Inference Protocol, gRPC: <https://github.com/kserve/open-inference-protocol/blob/main/specification/protocol/inference_grpc.md>
- [GRPC-DL] gRPC, deadlines: <https://grpc.io/docs/guides/deadlines/>
- [GRPC-ST] gRPC, status codes: <https://grpc.io/docs/guides/status-codes/>
- [GRPC-ERR] gRPC, error handling and the richer error model: <https://grpc.io/docs/guides/error/>
- [GRPC-A6] gRPC client retries, when a call is committed, server pushback: <https://github.com/grpc/proposal/blob/master/A6-client-retries.md>
- [GRPC-KA] gRPC, keepalive: <https://grpc.io/docs/guides/keepalive/>
- [GRPC-FC] gRPC, flow control: <https://grpc.io/docs/guides/flow-control/>
- [GRPC-MD] gRPC, metadata: <https://grpc.io/docs/guides/metadata/>
- [GRPC-AUTH] gRPC, authentication: <https://grpc.io/docs/guides/auth/>
- [RPC-ERR] `google.rpc` error details: <https://github.com/googleapis/googleapis/blob/master/google/rpc/error_details.proto>
- [PB-DD] Protocol Buffers, dos and don'ts: <https://protobuf.dev/best-practices/dos-donts/>
- [PB-TQ] Protocol Buffers, techniques, large data: <https://protobuf.dev/programming-guides/techniques/>
- [PB-LIM] Protocol Buffers, limits: <https://protobuf.dev/programming-guides/proto-limits/>
- [AIP-126] enumerations: <https://google.aip.dev/126>. [AIP-141] quantities: <https://google.aip.dev/141>.
  [AIP-142] time and duration: <https://google.aip.dev/142>. [AIP-155] request identification:
  <https://google.aip.dev/155>. [AIP-180] backwards compatibility: <https://google.aip.dev/180>. [AIP-181]
  stability levels: <https://google.aip.dev/181>. [AIP-185] versioning: <https://google.aip.dev/185>.
  [AIP-191] file and directory structure: <https://google.aip.dev/191>. [AIP-193] errors:
  <https://google.aip.dev/193>. [AIP-194] automatic retry: <https://google.aip.dev/194>.
- [TONIC] tonic, message size limits: <https://docs.rs/tonic/latest/tonic/>
- [TONIC-SRV] tonic, the server's timeout and the `grpc-timeout` header: <https://docs.rs/tonic/latest/tonic/transport/server/struct.Server.html>
- [TONIC-TYPES] tonic-types, the richer error model: <https://docs.rs/tonic-types/latest/tonic_types/trait.StatusExt.html>
- [TRITON-MC] Triton, model configuration, instance groups: <https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_configuration.md>
- [TRITON-B] Triton, batchers: <https://github.com/triton-inference-server/server/blob/main/docs/user_guide/batcher.md>
- [TRITON-RL] Triton, rate limiter: <https://github.com/triton-inference-server/server/blob/main/docs/user_guide/rate_limiter.md>
- [TRITON-MM] Triton, model management: <https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_management.md>
- [CUDA-BPG] CUDA C++ Best Practices Guide, multiple contexts: <https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/>
- [MPS-W] Multi-Process Service, when to use it and its limits: <https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html>
- [MPS-E] Multi-Process Service, environment variables: <https://docs.nvidia.com/deploy/mps/latest/appendix-environment-variables.html>
- [MIG] Multi-Instance GPU, supported cards: <https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-gpus.html>
- [K8S-TS] GPU Operator, time-slicing: <https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html>
- [TRT-ERR] TensorRT, how it works, sticky device errors: <https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html>
