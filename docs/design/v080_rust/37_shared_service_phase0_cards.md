# Plan 37: phase 0 of the shared engine service: the contract, the kit, the fake, the lease design

> **Status:** plan and cards, 25 Dec 2026. Side branch `int/engine-speed`. Nothing here is in a release and
> nothing enters the frozen 0.8.0 scope. **Nothing was built, compiled, run or measured for this plan.** Names
> were read in the code at `fa2c0d18cf`. It carries out phase 0 of
> [plan 35](35_shared_engine_service_plan.md) (section M: "the `op.vision.v1` proto and task catalogue as a
> reviewed draft, the conformance kit and a fake engine"). The draft text itself is
> [plan 37a](37a_op_vision_v1_draft.md). **Corrected on 25 Dec 2026 after an independent review** of both
> files: what was settled and what stays open is in section K.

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

1. the contract as a draft that can be reviewed line by line, under the alpha package name `op.vision.v1alpha1`
   (plan 37a, and sections B to D here),
2. the task catalogue (section F),
3. four lane cards: the contract crate, the fake engine, the conformance kit, the breaking-change guard
   (section G),
4. the design of the card lease, which phase 4 codes (sections H to J),
5. the record of the review: what was settled and what is still open (section K).

## B. The contract's rules

### B1. Package, file and versions

- **Package `op.vision.v1alpha1` until the freeze, then `op.vision.v1` [WD W2].** One service, `Vision`. One
  file, `engine/crates/op_vision_proto/proto/op/vision/v1alpha1/vision.proto` (planned). The folder matches the
  package and the file name is snake case **(read: [AIP-191])**.
- **Why an alpha name.** A stable name must not break and an alpha version may **(read: [AIP-185], [AIP-181]:
  "Breaking changes must be both allowed and expected in alpha components")**. With one fixed name an old
  vendored copy would silently misread a field that changed during the draft. With `v1alpha1` a client built on
  an old draft gets `UNIMPLEMENTED` from an engine that has moved on, which is a failure it can see. The first
  version of this plan kept `v1` with a stage field in the answer. The review showed that goes against the
  cited page, and the stage field is removed.
- **The freeze condition.** Both must hold: the conformance kit (card P0-3) passes on the **real** engine front
  (phase 2), and the sessions of the waiting apps accept the draft. A breaking change before that bumps nothing:
  alpha may break, and every consumer re-vendors.
- **What happens at the freeze.** One change: the folder becomes `v1`, the package `op.vision.v1`, the Rust
  module `v1`, and the alpha package is deleted (no engine serves both). The breaking-change guard of card P0-4
  is armed in the same change. **A consumer at the rename:** vendors the file again, records the commit,
  regenerates its client, and changes one import path. Until it does, its calls answer `UNIMPLEMENTED`.
- **Where it lives [WD W1].** With the engine, in its own crate, never under `contracts/`: that folder's README
  says every file there is generated. Consumers vendor a pinned copy of the one file and record the commit, the
  way `contracts/README.md` describes for the generated files.
- **Once it is `v1`, a change only adds** a field, a method or an enum value **(read: [AIP-180])**. A field is
  never renumbered, retyped, renamed, moved into or out of a `oneof`, or removed, and a method keeps its request,
  its response and which sides stream. A removed idea keeps its number under `reserved` **(read: [PB-DD])**.
  These are the rules `buf breaking` checks in its category FILE **(read: [BUF-RULES])**.
- **Ceilings.** AIP-180 says an API "should avoid" raising the upper bound of an input string. This contract
  applies that to every input ceiling, which is stricter than the page. So the ceilings in the proto are
  generous and permanent, and the live limits of an install are low.
- **The major version is in the package and nowhere else on the wire (read: [AIP-185]).** The capabilities
  answer adds `contract_minor`, a count of additions since the freeze (0 in the alpha package), so that a client
  can ask "does this engine have method X" without a trial call.
- **Two majors side by side** for one release is plan 35's decision Q8. Nothing is built for it now.

### B2. Layer 1: tensors

Layer 1 is the Open Inference Protocol over gRPC, the service `inference.GRPCInferenceService` that the engine
answers today from `engine/crates/gpu_frame/proto/grpc_service.proto` **(read: [OIP])**. It is **not** declared
again in this package **[WD]**: a second tensor message set would be a copy of a standard. What the contract
states about it:

| Point | Rule |
|---|---|
| Calls | `ServerLive`, `ServerReady`, `ModelReady`, `ModelMetadata`, `ModelInfer`. The repository calls (`RepositoryIndex`, `RepositoryModelLoad`, `RepositoryModelUnload`, `ModelConfig`, `ModelStatistics`) only for a caller marked operator |
| Named models | the tensor models of `tensor_models` in `contracts/json/frame_engine_v1.json` (the encoders, the face and text networks). The model `frame_engine` (the plan call) is layer 3 and is not offered to other apps |
| Typed tensors | the protocol's datatypes. Every input travels in `raw_input_contents`, row-major, little-endian, in the order of `inputs` (today's rule `raw_contents_count`). FP16 can only travel raw (OIP) |
| Shapes | as `ModelMetadata` answers. `-1` is a free dimension (OIP). The first dimension is the batch |
| Batching | a request carries 1 to `max_batch_size` rows of the model. Rows of different callers join one batch inside the engine (`GS/batcher.rs`). The protocol itself says nothing about server-side batching (OIP) |
| Errors, identity, deadline, sizes | sections B4 to B6 and C apply unchanged, with one exception: `ServerLive` needs no secret (B4). Today's message texts of `tensor_request_rules` stay |

A layer 1 caller prepares its own inputs and decodes its own outputs. Class numbers do appear in layer 1
tensors: they are the model's raw output, and joining the name is the caller's work there. That is why other
apps are pointed at layer 2.

### B3. Layer 2: tasks

Sixteen methods (plan 37a). The rules that hold for all of them:

- **Coordinates** are normalized on the **displayed** image (after the orientation tag), x right, y down: 0.0
  is the left or top edge and 1.0 the right or bottom edge. A box is `x1, y1, x2, y2` with `x1 <= x2`,
  `y1 <= y2`. This is the product's convention (`src/schemas/detection.py`, `src/schemas/analyze.py`).
- **Which coordinates are clamped to 0.0 to 1.0, per field (read in the code, citations in plan 37a's
  notes).**

  | Field | Range | Why |
  |---|---|---|
  | `Box` of a detection, a person, a plate, a text line's quad, a pose key point, a prompt candidate | clamped | as the product's routes answer |
  | `Face.box` | clamped, and a face with no area left is not answered | the engine does not clamp today (`to_source` in `FE/branches/faces/scrfd.rs`); the product does (`src/services/engine_faces.py`). Layer 2 must do it in the engine |
  | `Face.five_points`, `Face.mesh_points` | **not clamped** | a point of a face at the edge lies outside the image. Clamping would bend the alignment |
  | `OrientedBox.corners` | **not clamped** | plan 34: no clamp of the rotated box |
  | `OrientedBox.bounds` | clamped | crops are cut from it |
  | `MaskGrid.grid_box` | **not clamped** | the grid lies over the box before clamping (plan 34, "The mask form") |

  The kit checks the two groups apart (G1, G2).
- **Geometry forms** are fixed by the engine's code, not chosen here: a text quad starts at the upper of the
  two leftmost corners and runs clockwise (image geometry, not reading direction); an oriented box is four
  corners in the engine's order with no angle; a mask is 160 by 160 bits, least significant bit first. The
  exact words are in plan 37a.
- **Class identity is the name.** No field of the contract is a class number. The engine joins the name from
  the answering model's own list, and the capabilities answer publishes that list per model.
- **A vector travels with its space**: name, dimension, model and revision. Two vectors compare only when name
  and revision are equal.
- **Nothing is stored.** So every method is a pure function of its request and the loaded models. The proto says
  so of today's methods only: a later method may keep an upload for a short time that it states.
- **A file key starts with the name of a mount**, one of `Caller.mounts`. A mount is one path part.
- **One image per call, except three [WD W8].** `Text`, `EmbedText` and `Score` take a batch because plan 35
  gives them one. Every other method takes one image: a client gets batching by sending calls side by side on
  one connection. The evidence is this engine's batcher as read, not a page: `GS/batcher.rs` sends at once
  when the model is idle and gathers for a few milliseconds while a batch is in flight, so parallel calls do
  join. No row proves it yet (section I, "forty calls"). Each call takes one in-flight place of the engine
  (128 in the measurement kit's settings), so **a client's own limit is set below the engine's**. A batch
  method answers per item with an `ItemStatus`, so one bad page does not fail fifteen good ones, and an item
  refused for a passing cause carries `retry_delay`. [AIP-193] says partial errors "should not" be used. The
  product's `/ocr/batch` already answers per image, the documents app sends pages in bulk, and a failed call
  would redo good pages, so the per-item form is kept. The review agreed.
- **`Analyze`** runs a chosen set of tasks on one decode. Each task has an outcome: ok, skipped (its condition
  did not hold), disabled (its model is off or not installed) or failed. A disabled task is never an empty
  result. The `…Spec` and `…Result` messages are the same ones the single-task methods use.
  **Where one task feeds another:** with no boxes given, `classify` and `embed_boxes` take the rows of
  `detect`, then the rows of `pose`, as the engine does today. Each derived row carries a `BoxOrigin` (task
  and index) that points at its source row. `plates` takes the `detect` rows whose class is in
  `vehicle_classes`. Above 1000 derived boxes or 256 vehicles the first, or best, are taken and `truncated`
  is set. A condition with no `detect`, or on a task not asked, is refused `REQUEST_MALFORMED`. A task whose
  source failed is `FAILED` with `DEPENDENCY_FAILED`.
- **`AnalyzeVideo`** is one two-way stream. A video by key is one `start` message. A clip as bytes is `start`,
  then chunks of at most 1 MiB in order, then `end`. The engine writes the chunks to its scratch as they
  arrive and removes the file after the call. One request message never holds a clip **(read: [PB-TQ]:
  "Protobuf is not designed to handle large messages", with one megabyte named as the point to think again)**.
  gRPC's flow control makes the sender wait when the engine reads slowly **(read: [GRPC-FC])**.
  Two rules the handler must keep: **no event is sent before `end` has arrived and the checksum holds**
  (otherwise `CLIP_CHECKSUM` would arrive after results), and **the handler reads `start` before it returns
  the response**, so that a refusal at `start` is trailers only (B7).
  **Times and sampling** (after the first outside review; the proto is the text that counts). A time is the
  frame's presentation time minus the container's start time, with edit lists applied. The sample times are
  `start_offset + k * every`, before `end_offset`, and each picks the frame shown then. `every` set to zero
  answers every frame. A call that stops at `max_frames` answers `truncated` and `next_offset`. A file that
  stops decoding part way answers `cut_short`, not a refusal.
- **Not built.** `EmbedText` and `Score` are in the contract and the real engine cannot serve them yet: it
  has no tokenizer (W18). They answer `UNIMPLEMENTED`, `TASK_NOT_BUILT`, and the capabilities mark them not
  served.

### B4. Who is calling: identity and queue class

Sent as gRPC metadata on every call of both layers, with one exception below **[WD W4]**. Metadata, not message fields, because the layer 1
messages are a standard we do not edit, and because the check runs once in an interceptor before any handler
**(read: [GRPC-AUTH]: a token travels as per-call credentials in the Authorization header and is checked in a
server interceptor)**.

| Key | Value | Missing or wrong |
|---|---|---|
| `authorization` | `Bearer <secret>`, the secret of the client's secret file | `UNAUTHENTICATED`, reason `CREDENTIALS_REFUSED` |
| `op-client` | the client's name from the clients file | the same answer. The reason does not say which of the two was wrong |
| `op-queue-class` | `live`, `interactive`, `bulk` or `backfill`. Absent means `bulk` | an unknown word: `INVALID_ARGUMENT`, `QUEUE_CLASS_UNKNOWN`. Above the client's `max_class`: `PERMISSION_DENIED`, `QUEUE_CLASS_NOT_ALLOWED` |

**The one exception:** `ServerLive` of layer 1 answers without a secret, so that a container health probe
needs none. It says only that the process is up. Every other call, `ServerReady` included, needs the secret.

Keys are lowercase and do not start with `grpc-`, which is reserved **(read: [GRPC-MD])**. The secret is never
logged and is never a metric label. Sign-in itself is phase 1 of plan 35. Phase 0 fixes the keys so that the
fake and the kit already use them. Outside the compose network the channel is TLS (plan 35, section D).

### B5. Deadlines

- **A client sets a deadline on every call (read: [GRPC-DL]: "you should always explicitly set a realistic
  deadline in your clients"; gRPC sets none by default).**
- A call with no deadline gets the engine's `limits.default_deadline`. A longer one than `limits.max_deadline`
  is cut to it. The server library applies the shorter of the header and the server's own limit **(read in
  the pinned library's source, `src/transport/service/grpc_timeout.rs` of tonic 0.14.9; the documentation page
  does not say it)**.
- At the deadline the engine stops the work it started for the call (gRPC's deadline guide puts that duty on
  the server application) and answers `DEADLINE_EXCEEDED` with the stage the call was in, as the front does
  today (`FE/front/mod.rs`). The client library normally reports the same code first from its own clock.
- **The library's own timer is not the contract's answer.** When it fires, the library answers `CANCELLED`
  "Timeout expired", not `DEADLINE_EXCEEDED` (C2). So the engine's own clock is set a little before the
  library's, and the library's timer is only the last line.
- A stream: the deadline covers the whole `AnalyzeVideo` call. The server library's timer covers only the
  handler, not each message **(read in the same source file)**, so the engine keeps its own clock for the stream. This
  must be a test (card P0-3, check V5).
- `DEADLINE_EXCEEDED` may be answered although the work completed (gRPC status guide). Nothing is stored, so
  that is harmless.

### B6. Sizes and bounds

Every repeated field, string and byte field has a ceiling: beside the field, or by the header rule of plan 37a
(a string with no bound holds at most 128 bytes, a response list has its request list's length). The live limits of
an install are in the capabilities answer and are never above the ceilings.

| What | Ceiling in the contract | Starting value of an install | Comes from |
|---|---|---|---|
| A whole message | none above the 2 GiB of the format **(read: [PB-LIM])** | the engine's `OP_FRAME_ENGINE_MAX_MESSAGE_MIB` | exists today. The server library's own default is 4 MB to decode **(read: [TONIC])**, so engine and client both set the limit on the generated types. A message above it is answered `RESOURCE_EXHAUSTED`, `MESSAGE_TOO_LARGE` through the mapping of C2 |
| One encoded image | the message limit | the same, less the envelope | today's `too_large` status of a read by key |
| Clip as bytes | `limits.max_clip_bytes` | 200 MB (plan 35, section F) | set later from the clips the first calling app sends |
| One chunk | 1 MiB | 1 MiB | [PB-TQ], and today's stream window of 1 MiB (`FE/front/mod.rs`) |
| Boxes, detections, people, objects per image | 1000 | the model's own stored `max_det` (300 in `suppression_max_det`) | `contracts/json/frame_engine_v1.json` |
| Faces per image | 512 | as today (`max_given_faces` 512) | the same file |
| Text images per call | 64 | 16 | to be set from a measured row |
| Text lines per image | 4096 | every line found | plan 35: no cut at a fixed line count, large pages are tiled in the engine |
| Texts per call, bytes per text | 256, 2048 | 64 | the text tower reads a fixed number of tokens and reports `truncated` |
| Images per `Score` call | 64 | 16 | to be set from a measured row |
| Prompts, candidates, outline points | 32, 128, 4096 | the side-car's own: 32 prompts (`MAX_PROMPTS` in `engine/crates/op_segmenter/src/wire.rs`), at most 256 outline points today | read by the review |
| Vector length | 4096 | the space's dimension | |
| Mask grid | 256 by 256 cells, 8192 bytes | 160 by 160, 3,200 bytes | plan 34, "The mask form" |
| Class names of one model | 10 000 names of 256 bytes | the model's list | |
| `client_ref`, model and space names, a reason | 64, 128, 128, 63 bytes | | [AIP-193] for the reason |

A client must set its own decode limit from `limits.max_message_bytes`: at the ceilings a `Segment` answer can
pass the library's 4 MB default.

**Keepalive.** The engine answers every ping and sends none, as today (`FE/front/mod.rs`). A client that pings
does so no more often than once a minute and not on an idle connection, which is gRPC's guidance **(read:
[GRPC-KA])**. The product's own client pings an idle connection every 30 s today. That is layer 3 and is not
changed here, but it is against the guide (section K, item 8).

### B7. Idempotency and retries

- Every layer 2 method is safe to send again: nothing is stored. So the contract needs no deduplication key
  **[WD W9]**. [AIP-155] says a `request_id` "must guarantee idempotency". The contract's echo field promises
  none, so it is named `client_ref`, not `request_id`.
- **When a client retries.** Three cases:
  1. `UNAVAILABLE`.
  2. `RESOURCE_EXHAUSTED` **with** a `google.rpc.RetryInfo` detail.
  3. `INTERNAL` or `UNKNOWN` **without** an `ErrorInfo`: the transport made it (a connection reset in the
     middle of a call), not the engine. Today's product client sends such a call again (`_lost_in_transit` in
     `src/clients/frame_engine.py`), and the rule keeps that. An `INTERNAL` **with** an `ErrorInfo` is the
     engine's and is not retried.

  It waits at least `retry_delay`, and stays inside its original deadline. An `interactive` or `live` caller
  gives up after four attempts. A `bulk` or `backfill` caller may keep waiting until its deadline, as today's
  ingest client waits out a busy engine. [AIP-194] lists `UNAVAILABLE` as the retryable code and says
  `RESOURCE_EXHAUSTED` "may be retryable" when recovery is quick, which the hint states. `DEADLINE_EXCEEDED`
  and every other code are not retried automatically (AIP-194).
- **Inside a batch answer** the same hint is `ItemStatus.retry_delay` (and `TaskOutcome.retry_delay` in
  `Analyze`): the client sends only those items again.
- **A clip upload is not retried by the library.** gRPC can only replay a stream that is still wholly in its
  buffer **(read: [GRPC-A6])**. A client that wants to retry a clip starts the call again from `start`.
- The engine answers a refusal **before** any response message, so it travels as trailers only and stays
  retryable (gRFC A6: a call is committed once response headers arrive). For `AnalyzeVideo` this holds only
  because the handler reads `start` first (B3).

## C. The error model

A refusal made by the engine is a gRPC status with a code, a short message for a person, and details
`google.rpc.ErrorInfo` (always) and `google.rpc.RetryInfo` (when a retry can help) **(read: [AIP-193],
[RPC-ERR], [GRPC-ERR])**. `ErrorInfo.domain` is `vision.openprocessor`. `ErrorInfo.reason` is one of the words
below. `ErrorInfo.metadata` carries the facts a message would otherwise hide in prose (`model`, `limit`,
`stage`). A client decides on the code and the reason, never on the message text.

gRPC's guide warns that the richer model is not supported alike in every language. The languages the waiting
apps use for gRPC (Rust, Python) support it (`tonic-types` for Rust: `StatusExt::with_error_details`,
`get_details_error_info`, `get_details_retry_info` **(read: [TONIC-TYPES])**). An app in another language uses
the HTTP form of phase 2, where the same reason is a JSON field and the hint is `Retry-After`.

### C1. Refusals the engine makes

| Code | Reason | When | `RetryInfo` |
|---|---|---|---|
| `UNAUTHENTICATED` | `CREDENTIALS_REFUSED` | no secret, a wrong one, an unknown client | no |
| `PERMISSION_DENIED` | `QUEUE_CLASS_NOT_ALLOWED`, `MOUNT_NOT_ALLOWED`, `OPERATOR_ONLY` | a class above the client's, a key that does not begin with one of its mounts, a repository call by a non-operator | no |
| `INVALID_ARGUMENT` | `REQUEST_MALFORMED` (with a `BadRequest` detail naming the field), `QUEUE_CLASS_UNKNOWN`, `CLASS_NAME_UNKNOWN`, `IMAGE_CORRUPT`, `IMAGE_FORMAT_UNSUPPORTED`, `IMAGE_TOO_LARGE`, `CLIP_TOO_LARGE`, `CLIP_SEQUENCE`, `CLIP_CHECKSUM`, `VIDEO_UNREADABLE`, `VIDEO_CODEC` | the request is wrong whatever the engine's state. The gRPC guide: "problematic regardless of the state of the system" | no |
| `NOT_FOUND` | `MODEL_UNKNOWN`, `SPACE_UNKNOWN`, `SOURCE_MISSING` | a name the engine does not know, a key with no file | no |
| `FAILED_PRECONDITION` | `TASK_DISABLED`, `MODEL_NOT_INSTALLED`, `SOURCE_CHANGED`, `SOURCE_UNREADABLE` | the task's model is off or absent, the file is not the one claimed, or it cannot be read where it lies. The guide: the client "should not retry until the system state has been explicitly fixed" | no |
| `RESOURCE_EXHAUSTED` | `QUEUE_FULL`, `CLIENT_IN_FLIGHT_LIMIT`, `MEMORY_BUDGET` | the engine or the client is at its limit now | **yes** |
| `RESOURCE_EXHAUSTED` | `MESSAGE_TOO_LARGE` | a message above the limit (made by the response layer of C2) | no |
| `UNAVAILABLE` | `ENGINE_NOT_READY`, `ENGINE_DRAINING`, `ENGINE_RESTARTING`, `MODEL_LOADING` | starting, stopping, recovering from a device fault, or an on-demand model still loading past the wait | **yes** |
| `DEADLINE_EXCEEDED` | `DEADLINE` (metadata `stage`) | the call ran out of time, by the engine's own clock | no |
| `UNIMPLEMENTED` | `TASK_NOT_BUILT` | the method is in the contract and this engine has not built it | no |
| `INTERNAL` | `MODEL_ERROR` (metadata `model`), `ENGINE_FAULT` | a model call failed, or a defect. Logged with the caller's reference | no |

The proto lists the same reasons with one line of meaning each, for a caller that has only that file. The
test `the_proto_lists_every_reason_and_no_other` holds the list and the enum `Reason` together.
`VIDEO_UNREADABLE` also names a file that stops decoding part way, as the reason of `VideoDone.cut_short`.

Reasons inside an answer (`ItemStatus.reason`, `TaskOutcome.reason`) come from the same list:
`IMAGE_CORRUPT`, `IMAGE_FORMAT_UNSUPPORTED`, `IMAGE_TOO_LARGE`, `SOURCE_MISSING`, `SOURCE_CHANGED`,
`SOURCE_UNREADABLE`, `TASK_DISABLED`, `MODEL_NOT_INSTALLED`, `MEMORY_BUDGET`, `MODEL_ERROR`,
`DEPENDENCY_FAILED`. An item or a task that failed for a passing cause carries `retry_delay`, the hint a whole
call would carry in `RetryInfo`. In `Analyze`, a task whose source task failed has the state `FAILED` with
`DEPENDENCY_FAILED`.

### C2. Statuses the library makes by itself

The server library and the client library answer some calls before any handler runs. These carry no
`ErrorInfo`, and no rule of this contract can make them **(read in the pinned library's source, tonic 0.14.9,
by the review)**.

| Case | What the library answers | What the contract says |
|---|---|---|
| A request message above the decode limit | `OUT_OF_RANGE`, no details (`src/codec/decode.rs`) | **Mapped.** A response layer in front of the service turns it into `RESOURCE_EXHAUSTED` with `ErrorInfo` `MESSAGE_TOO_LARGE`. Today's front already remaps the code (`oversize_as_resource_exhausted` in `FE/front/serve.rs`). The layer also writes the details header. No handler of this contract answers `OUT_OF_RANGE`, so the mapping cannot hide another refusal |
| A method the engine build does not have | `UNIMPLEMENTED` | exempt from the `ErrorInfo` rule |
| A body that does not decode | `INTERNAL` | exempt |
| The server library's own timer runs out | `CANCELLED`, "Timeout expired" (`src/status.rs`), **not** `DEADLINE_EXCEEDED` | exempt. The engine's own clock is set to end the call first with `DEADLINE` (B5), so a client sees this one only if the engine's clock failed |
| The client's own clock runs out, the client cancels, the connection breaks | `DEADLINE_EXCEEDED`, `CANCELLED`, `UNAVAILABLE` made by the client library | exempt |
| `INTERNAL` or `UNKNOWN` with no `ErrorInfo` | the transport | **it may be sent again.** It did not come from the engine. Today's product client does this (`_lost_in_transit` in `src/clients/frame_engine.py`) |

So the rule a client and the kit apply is: **a refusal with an `ErrorInfo` is the engine's and is read by its
reason. A refusal without one is the library's and is read by its code alone.**

### C3. Today's photo statuses, mapped

Today a photo answers a status word in a successful response (`photo_statuses` and `read_by_key` in
`contracts/json/frame_engine_v1.json`). On a single-image method each becomes a refusal. In a batch it is the
item's reason.

| Today's status | Code | Reason | Hint |
|---|---|---|---|
| `corrupt` | `INVALID_ARGUMENT` | `IMAGE_CORRUPT` | no |
| `decoder` | `INVALID_ARGUMENT` | `IMAGE_CORRUPT`, or `IMAGE_FORMAT_UNSUPPORTED` when the host decoder says the format is unsupported (`FE/host/raw.rs`) | no |
| `huge`, `over_budget`, `too_large` | `INVALID_ARGUMENT` | `IMAGE_TOO_LARGE` | no |
| `gpu_memory` | `RESOURCE_EXHAUSTED` | `MEMORY_BUDGET` | **yes**: it passes by itself |
| `missing` | `NOT_FOUND` | `SOURCE_MISSING` | no |
| `changed` | `FAILED_PRECONDITION` | `SOURCE_CHANGED` | no |
| `unreadable` | `FAILED_PRECONDITION` | `SOURCE_UNREADABLE` | no |
| `derived_failed` | none | layer 3 only: layer 2 writes no file | |

Rules: one `(domain, reason)` pair means one thing for ever (AIP-193). A new reason is an addition, so a client
treats an unknown reason by its code alone. `ABORTED`, `ALREADY_EXISTS`, `OUT_OF_RANGE` and `DATA_LOSS` are
never answered by a handler. Where a caller lacks permission the engine answers that before it says whether
the thing exists (AIP-193).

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
| 4 | answers are named tensors (`det_boxes`, `face_landmarks` as ten floats, `ocr_quads` as eight) | typed messages (`Detection`, `Face.five_points`, `Quad`) | typed result, the purpose of layer 2. The corner order of the quad is kept as the engine answers it |
| 5 | per-branch state is a JSON text in `branch_status` with `ok`, `not_run`, `error` | `TaskOutcome` with ok, skipped, disabled, failed | "disabled" must be typed (plan 35). `not_run` is split into skipped and disabled |
| 6 | a photo that cannot be decoded is a **successful** answer with `status: corrupt` | a single-image method answers `INVALID_ARGUMENT`, `IMAGE_CORRUPT`. A batch item carries it in `ItemStatus` | a caller of one image wants an error, not a status to remember to read. Ingest keeps today's form in layer 3 |
| 7 | `decode_route`, `letterbox`, `blur_sums`, `box_exposure`, `quality_sums`, `colour_counts`, `sharpness_grid`, `thumbhash`, renditions, inline crop files, the `derived` input that writes files to the store | **not in the draft** | they are the library's storage facts and files, not tasks. See the note below |
| 8 | vectors as bare tensors. The space is known to the caller from its own plan | every vector with `VectorSpace` | another app has no plan to read it from |
| 9 | the text tower is a tensor model fed token numbers by the caller (`mobileclip2_s2_text_encoder` in the contract file) | `EmbedText` takes text | a caller must not need the tokenizer. **The engine has none today** (`engine/crates/vit_rs/src/text/mod.rs`: "the tokenizer stays where the product keeps it"), so the method is marked not built (W18) |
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
**Confirmed after the review (W14):** (a) stands, and plan 35 is amended (its note of 25 Dec). The review
listed what `Analyze` lacks for ingest: several detectors with their errors, which classes get a vector, the
`region` stage, given faces, the crop classifier's recipe, the signal sums, blur and exposure rows, the hash of
the thumbnail, the decode route, the decoded frame's size, renditions and crop files, the writes to the store,
and tuning. Putting them in would end "nothing is stored". The old plan encoding is deleted when ingest moves
to layer 3's own typed messages. One plan executor serves both.

**`embed-v1`.** The wider suite names a text-embedding contract `embed-v1`, served by another engine, for
passages, transcripts and recognised text. It is not written anywhere yet (not verified beyond its name). This
engine keeps only the text tower of its image space, and `EmbedText` is that and nothing more (and is not
built yet, W18). What the draft
fixes so that a client can treat both alike: a vector is float32, it travels with `VectorSpace` (name,
dimension, model, revision, unit length), a batch answers in request order, and a cut-off text is reported.
The author of `embed-v1` is asked to take the same four points.

## E. Working decisions of this plan

Each is open to change. Plan 35's Q1 to Q14 stand, except where its amendment of 25 Dec says otherwise. W2,
W10, W14, W16, W17 and W18 were settled by the coordinator after the independent review, under the owner's rule
that technical questions are decided on the cited standards.

| # | Decision | Rests on |
|---|---|---|
| W1 | The proto lives in the crate `op_vision_proto`, at a path that matches its package. Never under `contracts/` | `contracts/README.md`, [AIP-191] |
| W2 | **Changed.** The package is `op.vision.v1alpha1` until the freeze, then `op.vision.v1`. No stage field. Freeze when the kit passes on the real engine and the consumer sessions accept the draft | [AIP-185], [AIP-181] |
| W3 | Layer 1 is the Open Inference Protocol by reference. No tensor messages in this package | [OIP] |
| W4 | Identity and queue class are metadata, checked in one interceptor. `ServerLive` is the one call with no secret | [GRPC-AUTH], [GRPC-MD] |
| W5 | Errors: a code, `ErrorInfo` with a fixed reason, `RetryInfo` only where a retry helps. Statuses the library makes are exempt and one is mapped (C2). A client retries on `UNAVAILABLE`, on a hinted `RESOURCE_EXHAUSTED`, and on a transport-made `INTERNAL` or `UNKNOWN` | [AIP-193], [AIP-194], [RPC-ERR], [GRPC-ST], the library's source |
| W6 | A disabled model is `FAILED_PRECONDITION` on a single-task method and `TASK_STATE_DISABLED` inside `Analyze` | [GRPC-ST] (the three-way rule for `UNAVAILABLE`, `ABORTED`, `FAILED_PRECONDITION`) |
| W7 | A model still loading past the wait is `UNAVAILABLE` with a hint, not `RESOURCE_EXHAUSTED` | [GRPC-ST]: "the client can retry just the failing call" |
| W8 | One image per call except `Text`, `EmbedText`, `Score`. Batch methods answer per item, with a hint where a retry helps. To be confirmed by the row of section I, "forty calls" | the engine's batcher as read (`GS/batcher.rs`), against [AIP-193]'s "should not" on partial errors |
| W9 | No deduplication key. The caller's reference is named `client_ref`, not `request_id`, so that nobody reads the idempotency promise of the standard into it | [AIP-155] |
| W10 | **Changed.** A rotated box has its own message: four corners in the engine's order, not clamped, the clamped upright bounds, and no angle. `Quad` is for text only. `Box` is a message of four named floats | the engine's oriented-box branch as read (37a, notes) |
| W11 | Times are `google.protobuf.Duration`, quantities carry their unit, no unsigned integers | [AIP-142], [AIP-141] |
| W12 | `AnalyzeVideo` is one two-way stream. A refusal is a status, never an event. No event before the clip's checksum holds | [GRPC-A6], [PB-TQ], plan 35 Q14 |
| W13 | The HTTP form of phase 2 uses the standard JSON mapping of the messages (a box is an object with `x1` to `y2`). The product's own routes keep their flat lists and convert. An image over HTTP travels as multipart, not as base64 inside JSON (the standard mapping writes bytes as base64 and a 64-bit integer as a string) | a hand-written JSON mapping per message would be code the generator cannot check |
| W14 | **Confirmed.** Storage facts and files stay out of `Analyze`. Layer 3 gets its own typed messages when ingest moves, and the old plan encoding is deleted then. Plan 35 is amended to say so | section D, note on row 7 |
| W15 | Cards P0-1 to P0-4 are one lane and one merge | every commit under `engine/` runs the cargo hooks, and `check_rust_unused_pub.py` fails a `pub` item with no caller in `src/` |
| W16 | **Changed.** The "only adds" rule is checked by `buf breaking`, category FILE, not by a script of our own. The first version's hand-written compare would have missed a field moved into a `oneof` and a changed method signature | [BUF], [BUF-RULES], the project rule against hand-rolling what a maintained tool does |
| W17 | The pins `tonic-types = "=0.14.9"` and `prost-types = "=0.14.6"` are added in the lane's own change set, not in a commit before it: a workspace pin that no member uses does not enter the lock file and `cargo-shear` reports it | the review, read in the lock file |
| W18 | `EmbedText` and `Score` take **text**, as plan 35 states, and are marked **not built**: the engine has no tokenizer (`engine/crates/vit_rs/src/text/mod.rs`: "the tokenizer stays where the product keeps it"). The real engine answers them `TASK_NOT_BUILT` until the tokenizer card of phase 2 lands. The input is not changed to token numbers: a caller would then need the tokenizer and its vocabulary, which is what layer 2 exists to spare it | plan 35 section C ("the text tower of the image space stays in this engine"), section F here |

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
| `Segment` | image, model | box, class name, score, mask grid | **not built** as a branch (plan 34, J6). The head is in `engine/crates/yolors` | YOLO26 segment | as detect | the route of plan 34 J6 when it lands. That route answers a polygon: the golden states the mapping from the grid to it |
| `Oriented` | image, model | four corners (not clamped), clamped upright bounds, class name, score. No angle | at load: `FE/models/yolo/obb.rs`. As a branch: uncommitted in the lane `fam-route-obb` (`FE/branches/obb.rs`) | YOLO26 oriented | as detect | the route of plan 34 J7 when it lands. If that route answers another corner order, the route's front maps from the engine's order. The contract keeps the engine's |
| `Classify` | image, optional boxes, `top_k` | class names with scores per region, each with its `BoxOrigin` | branch `classify_crops`: `FE/branches/classify.rs` (boxes only, class numbers) | YOLO26 classify | crops batch per model | the stored classifier opinions of plan 34 J5 |
| `Text` | 1 to 64 images | lines: quad, text, two scores, reading order | branch `ocr`: `FE/branches/ocr/mod.rs` | PP-OCR detector and reader | recognition batches lines (`ocr_max_batch` 16). Tiling of a large page: not built (plan 33 text items) | `POST /ocr/predict` per image: same texts and quads |
| `Plates` | image, optional vehicle boxes (in `Analyze`: vehicle class names) | plate box, text, two scores | the `region` branch (`FE/branches/region.rs`, `RegionDetectorSpec`) and the line reader (`LineReaderSpec` in `FE/wire/plan/line_reader.rs`, `FE/models/plate_reader.rs`). How the two join into one plate answer: not verified | the plate detector, the plate reader | region crops batch | no raw route. Golden against the stored plate rows of ingest |
| `Faces` | image, options | box, five points, score, quality, optional identity vector, expressions, mesh | branches `faces`, `face_embed`, `expressions`: `FE/branches/faces/mod.rs`, `FE/branches/faces/embed.rs`, `FE/branches/expressions.rs`. Mesh as an answer: not built | SCRFD, ArcFace, the face landmark and blend-shape networks | faces batch per model | `POST /faces/detect` and `POST /faces/recognize`. The box clip, `quality` and `sharpness` are computed by the product outside the engine today (`src/services/engine_faces.py`): phase 2 moves them into the engine. `/faces/recognize` drops faces that were not embedded, so the golden compares only embedded faces |
| `EmbedImage` | image, space | one vector with its space | branch `embed_frame`: `FE/branches/embed.rs` | MobileCLIP, PE | rows join | `POST /embed/image` |
| `EmbedBoxes` | image, boxes, space | a vector per box | branch `embed_crops`: `FE/branches/embed.rs` | the same | crops batch | `POST /embed/boxes` |
| `EmbedText` | 1 to 256 texts | a vector per text, image space | **not built: needs an engine-side tokenizer** (W18). Today: a tensor call on the text tower (`FE/front/tensor.rs`), fed token numbers by the caller | the text towers | the tower's `max_batch_size` | `POST /embed/text` |
| `Score` | images and texts | cosine of each image to each text | **not built: needs the same tokenizer.** Both towers exist | the towers of one space | as the two embed tasks | computed from `POST /embed/image` and `POST /embed/text` vectors |
| `SegmentPrompt` | image, 1 to 32 prompts | per prompt: a status, boxes, scores, outlines | a side-car service, `engine/crates/op_segmenter` (`SegmentRequest`, `PromptsRequest` in `src/wire.rs`), outside the engine and its ledger | the prompt segmentation model | the side-car's | the side-car's own answers through the engine front |
| `Analyze` | image and a set of specs | every chosen result, with outcomes | the plan: `EnginePlan` in `FE/wire/plan.rs`, `round2` and `finish` in `FE/photo/rounds.rs` | all of the above | one decode, each branch by its model | `POST /analyze`: same detections, faces and text. And each result equals the single-task method's (kit check A2) |
| `AnalyzeVideo` | a key or a clip as chunks, sampling, specs | frames in order, tracks, a last `done` | `analyse` in `FE/video/service.rs` (by path only, detect and faces) | detector, faces, tracker, crop encoder | the video analyser's own | the product's video analysis rows for a public clip |

**The card that would make `EmbedText` and `Score` servable (phase 2, not carded here).** A tokenizer inside
the engine for each text tower: the published tokenizer file of the tower's model read with the maintained
`tokenizers` crate (not a hand-written tokenizer), the context length and padding taken from the model's own
record, and a test that the token numbers equal the product's tokenizer
(`src/services/clip_text_encoder.py`, `src/clients/pe_text_backends.py`) on a fixed list of texts. Not
verified: that the crate reads both towers' tokenizer files, and its pin.

## G. The lane cards

Card format: plan 34 section C (plan 12 section 7 and `01_lane_cards.md`, with the checklist of plan 12).
Stage rules: plan 34 section A. Model for every card: Sonnet, high effort. `VP/` below is
`engine/crates/op_vision_proto/`, `VF/` is `engine/crates/op_vision_fake/`, `VC/` is
`engine/crates/op_vision_conformance/`.

**One lane, one merge [WD W15].** Worktree `<repo>/.claude/worktrees/svc-phase0`, branch `lane/svc-phase0`,
cut from `int/engine-speed`. The four cards are written there, P0-1 first, then P0-2, P0-3 and P0-4 side by
side: they touch different files and none reads another's output. **Nothing is compiled and nothing is
committed** until the lane's compile slot: every commit that touches a path under `engine/` runs `cargo-fmt`,
`cargo-clippy`, `cargo-doc`, `cargo-test`, `cargo-deny` and `cargo-shear` (the hooks match `^engine/`). At the
slot the coordinator compiles once, the lane fixes what the compiler finds, and the four cards land as one
`--no-ff` merge. The hand-back lists every file and every test as "pending compile".

**Can it start today?** Yes for all four. They need no card, no stack, no running engine, and they touch no
file of the running engine.

**The two new pins are part of the lane [WD W17].** `tonic-types = "=0.14.9"` and `prost-types = "=0.14.6"` go
into `[workspace.dependencies]` of `engine/Cargo.toml` in the lane's own change set, with the crates that use
them. Both exist and pair with the pinned `tonic` and `prost` (the review read them: `tonic-types` 0.14.9 is
the same release as `tonic`, `prost-types` 0.14.6 is already in `engine/Cargo.lock`). `cargo-deny` has not
seen `tonic-types` yet: that is the slot's first check.

**Hooks every card must be written for** (found by the review, none was named in the first version):

- `cargo-shear`: `prost-types` in `op_vision_proto` is named only by generated code. Add it to `ignored` in
  `[workspace.metadata.cargo-shear]` of `engine/Cargo.toml`, with its reason, beside `prost` and `tonic-prost`.
- `check-duplication` (12 lines, 100 tokens, every `.rs` file): sixteen look-alike handlers, bounds functions
  or checks would hit it. Each crate has **one generic path** and tables, never sixteen copies (see the cards).
- `check-rust-unused-pub`: a use in `tests/` does not count. Every `pub` item needs a caller in some crate's
  `src/`. The cards name the caller of each.
- clippy `should_implement_trait`: a parser is `impl FromStr`, never an inherent `from_str`.
- The lint list of the generated module is **not** copied whole from `FE/proto.rs`: that file also *expects*
  `rustdoc::invalid_html_tags`, which fires only when a message comment holds a bare angle bracket. Keep only
  the expectations that fire at the compile slot, and write no bare angle bracket in a proto comment.

**Files other lanes hold uncommitted (read with `git status --short` on 25 Dec).**

| Lane | Holds | Overlap with these cards |
|---|---|---|
| `fam-route-obb` | 45 files: `FE/branches/`, `FE/photo/`, `FE/wire/`, `FE/stub*.rs`, `FE/front/tests.rs`, `FE/metrics.rs`, `engine/crates/frame_engine/tests/`, `OC/src/`, `OC/tests/engine/`, `engine/crates/frame_engine_loadgen/src/answers.rs`, `scripts/test/test_inputs.env.example`, two docs-site pages | **none.** These cards touch none of them. The oriented-box message of the draft copies that lane's corner order: if the lane changes it before it merges, the proto comment changes with it |
| `fam-followup` | `FE/settings.rs`, `engine/crates/gpu_nn/`, `engine/crates/vit_rs/tests/`, `engine/xtask/src/kernels/` | none |
| `fam-k-norm` | `engine/crates/gpu_nn/`, `engine/kernels/` | none |
| `fam-masks-kernel` | `engine/crates/gpu_nn/`, `engine/kernels/` | none. The mask grid of the draft copies its bit order |

**Shared files these cards do edit, and the order.** None of the four lanes above holds them, but any lane may
at its own slot: `engine/Cargo.toml` (three lines in `members`, two pins, one `ignored` entry),
`engine/Cargo.lock` (written by the compile), `scripts/codegen/check_layering.py` (three rows),
`.pre-commit-config.yaml` (the buf hooks). Rule: this lane rebases onto `int/engine-speed` immediately before
its slot and takes these files last. `engine/Cargo.lock` is never merged by hand: it is written again by the
compile.

**Must not touch (all four cards):** anything under `engine/crates/frame_engine/`,
`engine/crates/op_engine_client/`, `engine/crates/frame_engine_loadgen/`, `engine/crates/gpu_*/`,
`engine/kernels/`, `engine/xtask/`, `src/`, `frontend/`, `docs-site/`, and `contracts/`.

### P0-1. The contract crate (`svc-proto`)

- **Goal.** One hand-written source of the contract, with the Rust client and server types generated from it,
  so that no app and no test ever copies a message by hand.
- **Kind.** Tooling. **Size.** S. **Blind.** Safe for the proto and the crate. Risky for the lint list of the
  generated module (one real compile pass).
- **Files (all new).**
  - `VP/Cargo.toml`: package `op_vision_proto`, `[lints] workspace = true`. Dependencies `prost`,
    `prost-types`, `tonic` (features `codegen`), `tonic-prost`. Build dependencies `protox`,
    `tonic-prost-build`. The same set `OC/Cargo.toml` uses, plus `prost-types`.
  - `VP/proto/op/vision/v1alpha1/vision.proto`: the fenced block of plan 37a, unchanged.
  - `VP/build.rs`: the pattern of `OC/build.rs`. `protox::compile` on the one file, then
    `tonic_prost_build::configure().build_client(true).build_server(true)`, `bytes` for
    `.op.vision.v1alpha1.ImageSource.content` and `.op.vision.v1alpha1.VideoChunk.data` (slices, not
    copies), `compile_fds`. `cargo:rerun-if-changed=proto`. The compiler resolves
    `google/protobuf/duration.proto` by itself (the review read `protox` 0.10.0: `Compiler::new` adds its own
    resolver for the well-known files).
  - `VP/src/lib.rs`: `#![forbid(unsafe_code)]`, a module doc that links the proto, `pub mod v1alpha1` holding
    `tonic::include_proto!("op.vision.v1alpha1")` under an `#![expect(…, reason = "generated code")]` list
    that holds only the lints that fire, and the three modules below.
  - `VP/src/limits.rs`: the ceilings of plan 37a as constants, each with its unit in the name
    (`MAX_CHUNK_BYTES`, `MAX_RESULTS_PER_IMAGE`, `MAX_FACES`, `MAX_TEXT_IMAGES`, `MAX_TEXTS`,
    `MAX_TEXT_BYTES`, `MAX_SCORE_IMAGES`, `MAX_VECTOR_LENGTH`, `MAX_MASK_CELLS_PER_SIDE`, `MAX_PROMPTS`,
    `MAX_REASON_BYTES`, `MAX_CLIENT_REF_BYTES`). **Caller of each:** `VF/src/bounds.rs`. A constant that
    `bounds.rs` does not name is not written.
  - `VP/src/reason.rs`: `pub enum Reason` with the words of section C1, `pub const ALL`, `as_str`,
    `impl FromStr` (an unknown word is an error), `code(self) -> tonic::Code` (the one table that ties a
    reason to its code), `retryable(self) -> bool` (the hint column of C1), and
    `pub const ERROR_DOMAIN: &str = "vision.openprocessor"`. **Callers:** `VF/src/errors.rs` (`as_str`,
    `code`, `retryable`, the domain), `VF/src/steer.rs` (`FromStr`, for `fail=<reason>`),
    `VC/src/checks/errors.rs` (`FromStr`, `code`, `retryable`: a refusal's reason must be of the list and
    must sit on its code).
  - `VP/src/metadata.rs`: the three key names of B4 as constants and
    `pub enum QueueClass { Live, Interactive, Bulk, Backfill }` with `as_str` and `impl FromStr`.
    **Callers:** `VF/src/auth.rs` (the keys, `FromStr`), `VC/src/target.rs` (the keys, `as_str`).
  - `VP/README.md`: how a consumer vendors the file and records the commit, that the package is alpha and
    what happens at the freeze, and one line that `use v1alpha1::*` shadows the standard `Box` with the
    message `Box` (the generated code uses full paths and is safe). Ten to fifteen lines. A crate README,
    not a docs page.
- **Edits.** `engine/Cargo.toml`: `"crates/op_vision_proto"` in `members` in alphabetical place, the two pins,
  `prost-types` in the `cargo-shear` `ignored` list with its reason. `scripts/codegen/check_layering.py`: the
  row `'op_vision_proto': frozenset()` in `CRATE_DEPENDENCIES`, with a one-line comment that it holds a
  contract and no workspace crate.
- **Not.** No descriptor set is exported. No Python stubs (phase 2, with their first caller). No change to
  `engine/crates/gpu_frame/proto/`.
- **Tests** (in `VP/tests/contract.rs`, host, red first).
  1. `every_reason_has_one_code_and_fits_the_error_info_rule`: every `Reason` word matches
     `[A-Z][A-Z0-9_]+[A-Z0-9]` and is at most 63 bytes (AIP-193). Seen red by a lowercase word.
  2. `reason_words_round_trip`: parse of `as_str(r)` is `r` for all of `ALL`, an unknown word is an error.
  3. `queue_class_words_are_the_four_of_the_contract`: parse of each word, and `ingest` and `background`
     (today's names) are refused. Seen red while the old names parse.
  4. `the_task_enum_and_the_service_agree`: every value of `v1alpha1::Task` except the zero has a method of
     the generated client with the matching name. Written as a table in the test. It fails to compile when a
     method is missing, which is the proof.
  5. `a_request_survives_an_unknown_field`: bytes of a `DetectRequest` with one extra field number decode,
     and the known fields are intact. Proves the "only adds" rule works for an old reader.
  6. `hinted_reasons_are_the_ones_of_the_table`: `retryable` is true exactly for `QUEUE_FULL`,
     `CLIENT_IN_FLIGHT_LIMIT`, `MEMORY_BUDGET`, `ENGINE_NOT_READY`, `ENGINE_DRAINING`, `ENGINE_RESTARTING`,
     `MODEL_LOADING`.
- **Standards.** Contract generated, never hand-copied: the generated module is the only definition of a
  message in Rust (review, and `rg 'struct DetectRequest' engine/` finds none outside the build output). No
  dead code: `check_rust_unused_pub.py` at the slot. Layering: `check-crate-layering`,
  `check-crate-externals` (the crate's name does not start with `gpu_`, so it may name `tonic` and `prost`).
  Naming: `check-naming-leaks`.
- **Answers.** None change.

### P0-2. The fake engine (`svc-fake`)

- **Goal.** An app's own tests, and the kit's self-test, run against something that speaks the whole contract
  with no card and no model, and that always gives the same answer to the same request.
- **Kind.** Tooling. **Size.** M. **Blind.** Safe for the answers. Risky for the stream handler, the
  interceptor and the response layer (expect a compile pass).
- **Files (all new).** `VF/`:
  - `Cargo.toml`: library `op_vision_fake` and binary `op-vision-fake`. Dependencies `op_vision_proto`,
    `tonic` (features `router`, `server`), `tonic-types`, `prost`, `prost-types`, `tokio`, `tokio-stream`,
    `tower`, `http`, `sha2`, `clap`, `thiserror`. Dev-dependency `protox`. A feature `test-support` with no
    dependency. A crate named here that the workspace does not pin yet is added as a pin in this lane and
    named in the hand-back.
  - `src/lib.rs`: module table, `pub struct FakeConfig` (clients, limits, the message limit in bytes), and
    **`pub async fn serve(config: FakeConfig, listener: tokio::net::TcpListener, shutdown: impl Future)`**.
    It is the only way to get a running fake, so the three parts below cannot be left out, and no generic
    service type appears in a signature (`VisionServer::with_interceptor` returns an
    `InterceptedService<…>`, which a plain `-> VisionServer<Fake>` could not hold). **Callers:**
    `VF/src/main.rs` and, in its tests, `VC`.
  - How `serve` builds the service, in this order:
    1. `VisionServer::new(fake).max_decoding_message_size(n).max_encoding_message_size(n)` with `n` from the
       config. Without it the library's 4 MiB decode default refuses a normal photo.
    2. wrapped by the interceptor of `src/auth.rs` (`InterceptedService::new(server, auth)`).
    3. behind the response layer of `src/oversize.rs`, added on the server builder with `layer`, as
       `FE/front/serve.rs` adds its own.
  - `src/oversize.rs`: the response layer of C2. A response whose `grpc-status` header is `OUT_OF_RANGE`
    gets `RESOURCE_EXHAUSTED` and a `grpc-status-details-bin` header that holds a status with the
    `ErrorInfo` `MESSAGE_TOO_LARGE`, encoded once at start. The same idea as `oversize_as_resource_exhausted`
    in `FE/front/serve.rs`, which changes the code only. Phase 2 gives the real front this layer.
  - `src/answers.rs`: the deterministic answers. Every answer is a pure function of the SHA-256 of the image
    bytes (or of the text) and of the spec. Fixed fake models: `fake-detector` with classes `person`, `car`,
    `dog`; `fake-pose` with five named key points; `fake-space`, dimension 8, unit length. Boxes are built
    so that `0 <= x1 < x2 <= 1`. A vector is eight values from the hash, divided by their length. An
    oriented box and a mask follow the geometry rules of plan 37a (corner order, bit order, `grid_box`).
  - `src/steer.rs`: an image whose bytes start with `fake:` is a list of `key=value` words, the idiom of the
    engine's own stub (`FE/stub.rs`): `fail=<reason>` (the refusal of C1 for that reason, with a `RetryInfo`
    of 250 ms where `Reason::retryable` says so), `hold_ms=N` (the call takes that long, so a deadline can be
    tested), `corrupt` (the image fails as `IMAGE_CORRUPT`), `cut_ms=N` (the clip stops decoding there).
  - `src/errors.rs`: `fn refuse(reason: Reason, retry: Option<Duration>) -> tonic::Status`, built with
    `tonic_types::StatusExt::with_error_details`. The one place a status is made.
  - `src/auth.rs`: the interceptor. Reads the three keys of `op_vision_proto::metadata`, compares the
    SHA-256 digest of the sent secret with the digest of the stored one (the `sha2` crate the fake already
    has: no new crate for a constant-time compare, and equal-length digests leak no length), puts the caller
    into the request's extensions.
  - `src/service.rs`: `impl Vision for Fake`. **One generic path:** `fn unary<Req, Res>(req, check, answer)`
    does "read the caller, check bounds, answer, wrap". Each of the fifteen unary methods is one line that
    names its `check` and its `answer`. No handler holds logic of its own, and no two handlers look alike
    enough for the duplication hook.
  - `src/bounds.rs`: a table of rules (`field path`, `ceiling`, `how to count`) walked by one function,
    with a small `Bounded` trait each request type implements by listing its fields. It answers
    `REQUEST_MALFORMED` with a `BadRequest` detail that names the field.
  - `src/video.rs`: the `AnalyzeVideo` stream. It reads `start` **before** it returns the response, so a
    refusal at `start` is trailers only (B7). It enforces chunks in order with no gap, at most 1 MiB each,
    the sum equal to `size_bytes`, the SHA-256 at `end`. **No event is sent before `end` is verified.** Then
    the frames the sampling picks, then `done`. It keeps its own clock for the deadline (B5).
  - `src/sampling.rs`: what a clip shows and which frames are answered. A clip lasts one second per 64 KiB
    and shows four frames in each second, at 0, 100, 200 and 600 ms: uneven on purpose, so that a frame
    number times a rate gives a wrong time.
  - `src/capabilities.rs`: the fixed answer: every task served by a fake model, the limits of `FakeConfig`,
    the caller from the interceptor.
  - `src/defect.rs`, compiled only with `test-support`: `pub enum Defect`, one value per kit check that must
    be seen red (P0-3). Each defect documents the set of checks it breaks.
  - `src/main.rs`: `op-vision-fake --listen ADDR [--client NAME:SECRET_FILE[:MAX_CLASS]]…`, with a default
    loopback address. It refuses to start with no client and a listen address that is not loopback (fail
    closed).
  - `tests/fake.rs`: the tests below.
- **Edits.** `engine/Cargo.toml` (`members`). `scripts/codegen/check_layering.py`:
  `'op_vision_fake': frozenset({'op_vision_proto'})`.
- **Not.** No dependency on `frame_engine` or `op_engine_client`: the fake must not be able to inherit a
  defect of the engine's wire code. No real decode: the fake never opens an image. No layer 1 service.
- **Tests** (host, red first).
  1. `the_same_request_gives_the_same_bytes`: two calls of every method with equal requests give equal
     encoded responses. Byte equality is true here and only here. Seen red by seeding an answer from the
     clock.
  2. `no_secret_no_answer`: every method, with no exception, answers `UNAUTHENTICATED` with reason
     `CREDENTIALS_REFUSED` for a missing secret, a wrong one and an unknown client.
  3. `a_class_above_the_clients_is_refused`: `PERMISSION_DENIED`, `QUEUE_CLASS_NOT_ALLOWED`.
  4. `every_ceiling_is_enforced`: one request per rule of `bounds.rs`, one item above it, each answers
     `INVALID_ARGUMENT` with a `BadRequest` detail that names the field. A second test compiles the proto
     with `protox` at test time, walks every request message, and fails when a `repeated`, `string` or
     `bytes` field has no rule in the table. This is the "bounds everywhere" gate, and it needs nothing
     from card P0-4.
  5. `a_full_queue_carries_a_retry_hint`: `fake:fail=QUEUE_FULL` answers `RESOURCE_EXHAUSTED` with a
     `RetryInfo`. A reason that is not retryable carries none.
  6. `a_held_call_ends_at_its_deadline`: `fake:hold_ms=2000` with a deadline of 200 ms ends within 1 s.
  7. `a_clip_must_arrive_in_order_and_whole`: a gap, a chunk above 1 MiB, a short clip and a wrong checksum
     each give their reason, **and no frame event was received before the refusal**. A correct clip gives
     frames, then `done` as the last event.
  8. `the_binary_refuses_an_open_address_without_clients`.
  9. `a_photo_of_five_megabytes_is_accepted_and_one_above_the_limit_is_refused`: 5 MB passes (seen red by
     removing step 1 of `serve`). One byte above the configured limit answers `RESOURCE_EXHAUSTED` with the
     `ErrorInfo` `MESSAGE_TOO_LARGE` (seen red by removing the layer: the answer is then `OUT_OF_RANGE`
     with no details).
  10. `a_refusal_at_start_is_trailers_only`: a clip above `max_clip_bytes` is refused with no response
      headers sent first.
- **Standards.** Thin handlers: the one generic path, and review. Timeouts and bounds: tests 4, 6, 7, 9.
  Fail closed: tests 2 and 8. Class identity: the generated types have no integer class field to leak. No
  dead code: `Defect` exists only under `test-support` and is named by P0-3's tests. Secrets: a secret file
  path on the command line, never the value. `gitleaks`.
- **Answers.** New code only.

### P0-3. The conformance kit (`svc-conformance`)

- **Goal.** One test client that any implementation of the contract must pass: the fake now, the real engine
  front in phase 2, a remote engine in phase 6. An app's session can run it to see that the engine it was
  given is the contract it was written against. Passing it on the real engine is half of the freeze condition
  (B1).
- **Kind.** Tooling. **Size.** M. **Blind.** Safe for the checks. Risky for the streaming checks.
- **What it can and cannot prove.** The kit checks the **form and the rules** of every answer on any engine.
  It cannot check that a detection is right: that is the golden test of each method (section F), which needs
  the real models and is phase 2.
- **Files (all new).** `VC/`:
  - `Cargo.toml`: library `op_vision_conformance` and binary `op-vision-conformance`. Dependencies
    `op_vision_proto`, `tonic` (features `channel`, `codegen`, and the TLS feature the workspace already
    uses), `tonic-types`, `prost`, `tokio`, `tokio-stream`, `serde`, `serde_json`, `clap`, `thiserror`.
    Dev-dependency `op_vision_fake` with `test-support`.
  - `src/lib.rs`: `pub async fn run(target, inputs, options) -> Report`. **Caller:** `src/main.rs`.
  - `src/target.rs`: `Target` (address, client name, secret, class). It builds the generated client with
    `max_decoding_message_size` set from the capabilities' `max_message_bytes`, so a large answer is not
    refused by the kit's own 4 MiB default.
  - `src/report.rs`: `Report` with one `CheckResult { id, method, outcome: Passed | Failed(String) |
    NotServed }` per check, written as JSON and as a table. The exit code is 0 only when no check failed.
  - `src/compare.rs`: the one comparison of two answers (below).
  - `src/checks/`: one file per group of the table. Each check is a row of **one registry table**
    (`id`, `applies to`, `function`) that `run` walks. A per-method check is one generic function over a
    small `Method` trait, not a copy per method.
  - `src/main.rs`: `op-vision-conformance --address URL --client NAME --secret-file PATH --image PATH…
    [--clip PATH] [--key KEY] [--only ID] [--skip-layer-1] [--json FILE]`.
  - `tests/self_test.rs`, `tests/seen_red.rs`: below.
- **How two answers are compared (`compare.rs`).** Names, counts, order, states and reasons must be equal.
  Floats are compared with a tolerance, because a real engine puts a photo in a different batch each time,
  at half precision: a coordinate or a score within 2e-3, two vectors by a cosine of at least 0.999. These
  two figures are starting values, not measured. Phase 2 sets them from the engine's own repeat rows and
  writes them into the report. Byte equality is **not** asked of an engine. It is asked of the fake, in the
  fake's own test 1.
- **The checks: 35.** (The first version had 25. The review asked for K1, Q1 and X1. E4 and G2 are new too.
  P1 came with the plates of a clip, K2 and M1 to M3 after the first outside review.)
  `NotServed` is the outcome when the capabilities say a task is not served. It is not a pass and not a
  failure, and the report counts it.

  | Id | Applies to | What must hold |
  |---|---|---|
  | C1 | `Capabilities` | `contract_major` is 1. Every value of `Task` appears once. A served task has a model that is loaded or on demand. Every limit is above zero and at or below its ceiling. The caller's name is the one sent |
  | C2 | every method | a task marked served does not answer `UNIMPLEMENTED`. A task marked not served answers `FAILED_PRECONDITION` or `UNIMPLEMENTED`, never an empty success |
  | I1 | every method | no secret, a wrong secret, an unknown client: `UNAUTHENTICATED` and the one reason |
  | I2 | every method | a class above the caller's: `PERMISSION_DENIED`. An unknown class word: `INVALID_ARGUMENT` |
  | E1 | every refusal seen in any check | **if** it carries an `ErrorInfo`: the domain is `vision.openprocessor`, the reason is of the list, the reason sits on its code, and a `RetryInfo` is present exactly where C1 says. **If it carries none**: its code is one of the library-made cases of C2 (`UNIMPLEMENTED`, `CANCELLED`, `DEADLINE_EXCEEDED`, `UNAVAILABLE`, `INTERNAL`, `UNKNOWN`), or the check fails |
  | E2 | methods with a model or space name | an unknown model: `NOT_FOUND`, `MODEL_UNKNOWN`. An unknown space: `NOT_FOUND`, `SPACE_UNKNOWN` |
  | E3 | image methods | bytes that are no image: `INVALID_ARGUMENT`, `IMAGE_CORRUPT` for a single image, an `ItemStatus` for a batch item while the other items succeed |
  | E4 | every method that takes an image | a message above `max_message_bytes` answers `RESOURCE_EXHAUSTED` with `MESSAGE_TOO_LARGE` (the mapping of C2), never `OUT_OF_RANGE` |
  | B1 | every bounded request field | one item above the live limit of the capabilities is refused with `INVALID_ARGUMENT` and a `BadRequest` detail that names the field, and the call returns: nothing hangs. For a clip also a negative time and an `end_offset` that is not after `start_offset` |
  | D1 | every unary method | **a server check when the engine can hold a call** (the fake's `hold_ms`): a held call with a deadline of 200 ms is ended within one second, and the next call succeeds. On an engine with no way to hold a call the report marks D1 "client-side only": a 1 ms deadline is then answered by the client's own clock and proves nothing about the server |
  | R1 | every method | `client_ref` is echoed |
  | R2 | every method | the same request twice gives the same answer by `compare.rs` |
  | G1 | `Detect`, `Pose`, `Segment`, `Classify`, `Plates`, `Text`, `SegmentPrompt`, the `box` of `Faces`, the `bounds` of `Oriented` | every clamped coordinate is within 0.0 and 1.0. `x1 <= x2`, `y1 <= y2`. `ImageInfo` is set and above zero. Counts are at or below the ceilings |
  | G2 | `Faces` (five points, mesh), `Oriented` (corners), `Segment` (`grid_box`) | every unclamped coordinate is finite and within -1.0 and 2.0. An oriented box has exactly four corners, its `bounds` is the clamped upright box around them within 1e-4, and corner 0 to corner 1 is not longer than corner 1 to corner 2. A mask's `bits` has exactly `ceil(width_cells * height_cells / 8)` bytes |
  | N1 | every answer with a class name | the name is in that model's `class_names` of the capabilities. A request filter with a name outside the list is refused `CLASS_NAME_UNKNOWN` |
  | S1 | every answer with a vector | the space is set. The vector's length is the space's dimension. With `unit_length`, its length is 1 within 1e-3. The space is listed in the capabilities |
  | S2 | `EmbedText`, `EmbedImage`, `Score` | the three answer in one space when asked for the same one. `Score` equals the dot products of the two embed answers within 2e-3 |
  | T1 | `Text`, `EmbedText`, `Score` | one answer item per request item, in order |
  | X1 | `Classify`, `EmbedBoxes`, `SegmentPrompt` | one region per box in order, at most `top_k` classes per region and best first, one vector per box, one result per prompt |
  | K1 | image methods, with `--key` | a key inside the caller's mounts with the right size answers. A wrong size: `SOURCE_CHANGED`. A key with no file: `SOURCE_MISSING`. A key outside the mounts: `PERMISSION_DENIED`, `MOUNT_NOT_ALLOWED`, and the answer is the same whether the file exists or not. Without `--key` the check is `NotServed` |
  | K2 | image methods, for a caller with mounts | the `--key` begins with a whole one of `Caller.mounts`. Under each mount a key with no file: `SOURCE_MISSING`. A key that goes on where the mount's name ends, or holds the mount further on: `MOUNT_NOT_ALLOWED` |
  | Q1 | any unary method | more calls in flight than the caller's `max_in_flight` of the capabilities: the extra ones answer `RESOURCE_EXHAUSTED`, `CLIENT_IN_FLIGHT_LIMIT`, with a `RetryInfo`. A call sent again after the hint succeeds |
  | A1 | `Analyze` | one outcome per requested task. A result is set exactly when its outcome is ok. A condition with no `detect`, or on a task not asked, is refused |
  | A2 | `Analyze` | each result equals the single-task method's result for the same image and spec, by `compare.rs`. Derived rows carry a `BoxOrigin` that points at the row they came from |
  | A3 | `Analyze` | a condition on a class the detector did not find gives `SKIPPED`, not a failure |
  | V1 | `AnalyzeVideo` | a clip as chunks: frames arrive in time order and `done` is the last event |
  | V2 | `AnalyzeVideo` | a chunk above 1 MiB, a gap, a short clip and a wrong checksum are each refused with their reason, and no frame event came first |
  | V3 | `AnalyzeVideo` | a clip above `max_clip_bytes` is refused at `start`, before any chunk is read |
  | V4 | `AnalyzeVideo` | closing the call early ends it. The next call succeeds |
  | V5 | `AnalyzeVideo` | a deadline shorter than the clip's work ends the stream with a status, not with silence |
  | P1 | `AnalyzeVideo` | a clip asked with `plates` answers one `PLATES` outcome on every frame, with a result exactly when it is ok |
  | M1 | `AnalyzeVideo` | the range is `start <= t < end`, a sample time between two frames picks the one shown then, and the grid starts at `start_offset`. The clip needs four frames |
  | M2 | `AnalyzeVideo` | `every` set to zero answers the same frames as a grid of one millisecond, each once |
  | M3 | `AnalyzeVideo` | `next_offset` is set exactly when `truncated` is, and calls joined there lose and repeat no frame. `media_duration` is after the last frame. `cut_short` never comes with `truncated` |
  | L1 | layer 1 | `ServerLive` answers without a secret. `ModelInfer` without one is refused. A repository call by a non-operator is `PERMISSION_DENIED`. **Rule:** an engine that does not offer layer 1 is run with `--skip-layer-1` and L1 is then `NotServed`. Without the flag a missing layer 1 is a failure |

  Rules still without a check, said plainly so nobody thinks they are covered: `MODEL_LOADING` (needs an
  engine with on-demand models, phase 4), a video by key (the fake reads no file), `cut_short` and the
  engine's own rotation and start time (they need a real file: the tests of card `svc-clips` in plan 38).
- **How a consumer app runs it.** Phase 0: from a checkout of this repository, against the fake or an engine
  address:
  `cargo run --release -p op_vision_fake -- --listen 127.0.0.1:PORT --client test:SECRET_FILE` and
  `cargo run --release -p op_vision_conformance -- --address http://127.0.0.1:PORT --client test
  --secret-file SECRET_FILE --image PHOTO --skip-layer-1`. An app in another language uses the fake binary
  as its test double and generates its own client from its vendored copy of the proto. Shipping the two
  binaries as a container image is publishing, which stays with the owner, and is not planned here.
- **Edits.** `engine/Cargo.toml` (`members`). `scripts/codegen/check_layering.py`:
  `'op_vision_conformance': frozenset({'op_vision_proto', 'op_vision_fake'})`, with the comment that the
  fake is a dev-dependency (the form the `gpu_parity` rows use).
- **Tests.**
  - `self_test.rs`: starts the fake with `op_vision_fake::serve` on a loopback listener and runs the whole
    kit with `--skip-layer-1` and a key the fake pretends to hold. **Expected: no check failed, and the
    checks not served are exactly `[L1]`.** Seen red: remove one rule of the fake's bounds table.
  - `seen_red.rs`: one case per `Defect`. Each defect carries **the set of checks it must break**, and the
    test compares the set of failed checks with that set. It is a set because one defect can break several
    checks:

    | Defect | Checks that must fail |
    |---|---|
    | a box coordinate above 1 | G1 |
    | a face point at 3.0 | G2 |
    | an oriented box whose bounds are not its corners' box | G2 |
    | a class name outside the list | N1 |
    | a vector of the wrong length | S1, S2 |
    | a missing retry hint | E1, Q1 |
    | a reason on the wrong code | E1 |
    | a reference not echoed | R1 |
    | a call answered with no secret | I1 |
    | an `Analyze` result that differs from the single task | A2 |
    | a chunk above 1 MiB accepted | V2 |
    | a frame event before the checksum is verified | V2 |
    | an answer that changes between two equal calls | R2, A2, S2 |
    | an empty success for a task marked not served | C2 |
    | the decode limit answered as `OUT_OF_RANGE` | E1, E4 (the unmapped status carries no `ErrorInfo`) |
    | a held call not ended at its deadline | D1 |
    | one region too few | X1 |

  - A registry test fails when a check of the table has no defect case and is not on a short written list of
    "cannot be seen red on the fake" (C1, K1's mount half, L1), each with its reason. The hand-back copies
    that list.
- **Standards.** Bounds: B1, D1, E4, V2, V3, V5. Class identity: N1. Fail closed: I1, C2, K1, L1's rule. No
  dead code: every check is a row of the one registry table, and a test fails when a file under
  `src/checks/` defines a check the table lacks.
- **Answers.** New code only.

### P0-4. The breaking-change guard (`svc-contract-guard`)

- **Goal.** The proto is linted and formatted by one maintained tool from the first commit, and from the
  freeze on it cannot change in a way that breaks a client.
- **The tool [WD W16].** `buf` **(read: [BUF], [BUF-RULES], [BUF-INSTALL], [BUF-HOOKS])**. `buf breaking`
  "compares the current version of your Protobuf schema against a past version", which can be a git
  repository or an image file. Its category FILE is the strictest and the default. It holds the rules this
  contract needs: `FIELD_NO_DELETE`, `FIELD_SAME_TYPE`, `FIELD_SAME_CARDINALITY`, `FIELD_SAME_NAME`,
  `FIELD_SAME_ONEOF` ("no field moves into or out of a oneof"), `ENUM_VALUE_NO_DELETE`,
  `MESSAGE_NO_DELETE`, `RPC_NO_DELETE`, `RPC_SAME_REQUEST_TYPE`, `RPC_SAME_RESPONSE_TYPE`,
  `RPC_SAME_CLIENT_STREAMING`, `RPC_SAME_SERVER_STREAMING`, `FILE_SAME_PACKAGE`, `FILE_NO_DELETE`. No FILE
  rule flags an added field, enum value or method. The hand-written compare of this plan's first version is
  dropped, and with it `vision_contract.py` and its JSON: nothing reads them (card P0-2's bounds test reads
  the proto through `protox`).
- **Kind.** Tooling, configuration. **Size.** S. **Blind.** Safe for the files. The tool itself is first run
  at the lane's slot.
- **How the tool is installed and pinned.**
  - Through its own pre-commit hooks: `repo: https://github.com/bufbuild/buf`, hooks `buf-lint`,
    `buf-format` and (at the freeze) `buf-breaking`. Upstream declares them `language: golang`,
    `types: [proto]`, `pass_filenames: false`. pre-commit builds the tool once into its own cache, as it
    does for the other hook repositories of `.pre-commit-config.yaml`, and it then runs offline. No account
    and no network at run time. CI runs the same hooks through pre-commit, so there is one pin.
  - **The pin is the commit, not the tag:** `rev:` is the 40-character commit that the tag `v1.76.0` points
    to, with the tag in a comment (a tag can be moved, a commit cannot). The lane reads it with
    `git ls-remote https://github.com/bufbuild/buf refs/tags/v1.76.0` and writes it. It is not written in
    this plan: a hash copied through a summarising reader is not a pin. 1.76.0 is the version the install
    page showed on 25 Dec 2026.
  - For a machine that wants the plain binary (a consumer's CI, or a look by hand): the release file
    `buf-Linux-x86_64` of that version, checked against the release's `sha256.txt`, itself verified with
    `minisign` and the public key printed on the install page. This repository's CI already checks
    downloaded tools with `sha256sum -c` (`.github/workflows/ci.yml`, the Helm and kubeconform steps).
- **When the tool is absent: fail closed.** A pre-commit hook whose environment cannot be built fails the
  commit. It does not skip. The offline test below also fails when the hook entries are missing, so a
  deleted hook cannot pass in silence. No wrapper script with an "if not installed, skip" branch is written.
- **Files.**
  - New `VP/buf.yaml`: the module (`proto`), `lint` and `breaking: use: [FILE]`. The exact keys of the
    configuration file were not on the pages read: the lane writes it from buf's configuration reference.
  - `.pre-commit-config.yaml`: the three hooks, each limited with `files:
    ^engine/crates/op_vision_proto/` and pointed at the module folder by `args`.
    - `buf-lint`, `buf-format`: from the first commit.
    - `buf-breaking`: **added in the freeze change**, with `--against` naming the freeze commit by git
      reference. The page shows the form `--against '.git#branch=main'`. The form for one commit and one
      subfolder is in buf's inputs reference, which was not read: the freeze change confirms it with a
      trial (a deliberately renumbered field must fail).
  - New `tests/test_vision_contract_guard.py` (offline tier, reads files only, runs no tool).
- **Edits.** `contracts/README.md` gets nothing (no generated file is added). The existing clang-format hook
  keeps its own pattern (the video engine's proto): this proto is formatted by `buf format`.
- **Tests** (offline, red first).
  1. The three hook ids of the buf repository are in `.pre-commit-config.yaml`, or the two before the
     freeze, and `rev` is 40 hexadecimal characters. Seen red with a tag as `rev`.
  2. **The freeze rule:** the proto's package ends in `v1alpha1` and no `buf-breaking` hook exists, **or**
     the package is `op.vision.v1` and the `buf-breaking` hook exists with an `--against` argument. Any
     other pairing fails. Seen red by renaming the package in a temporary copy.
  3. The folder of the proto matches its package (`v1alpha1` or `v1`), and exactly one of the two folders
     exists.
- **Not checked, said plainly.** buf's lint rule set has not been run against this proto. Its standard rules
  are likely to ask for a service name that ends in `Service`. The lane reads the lint rules page first and
  either renames the service to `VisionService` (free in alpha: it changes plan 37a and the generated names
  in cards P0-2 and P0-3) or excepts that one rule in `buf.yaml` with its reason. It decides before P0-2 and
  P0-3 write the name.
- **Standards.** No hand-rolled check where a maintained tool exists. Lean hooks: each runs only when a file
  of the crate's proto folder changes. Fail closed: above.
- **What this guard proves that no other does.** After the freeze, that the proto only grew, including
  `oneof` moves and method signatures. The Rust tests of P0-1 prove the generated code compiles and agrees
  with itself, not that it stayed compatible.

### After the lane: what phase 0 still owes

- The draft goes to the sessions of the waiting apps for review. Their findings are applied to the proto
  while the package is alpha. The first caller of `AnalyzeVideo` is asked now what it needs per frame (crop
  vectors of vehicles, plates, similarity to words, chosen time stamps): `VideoStart` has none of these yet.
  They can be added later without a break, so the lane does not wait.
- The rows of section I, in the heavy wave.
- The freeze (B1) is a phase 2 event, not a phase 0 one: it needs the kit green on the real front. Its
  change renames the package and folder to `v1`, adds the `buf-breaking` hook, and reduces plan 37a to a
  link.
- The tokenizer card of phase 2 (W18), without which `EmbedText` and `Score` stay `TASK_NOT_BUILT`.

## H. The card lease: design (phase 4 codes it)

Nothing here is coded now. It is written so that phase 4 can be carded without a new design pass, and so that
the rows of section I are known to be the ones the design waits for. The push design of H1 and H3 replaced
a polled one after the review. Every time in this section is a guess until those rows exist.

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
- **One open stream per engine, both ways.** The engine opens a long-lived stream to the lease service. On it
  the engine **pushes** a change the moment it happens, and the service **pushes** grants and holds the same
  way. The first version of this plan carried demand only in a heartbeat every 2 s. The review showed that a
  hold then reaches the other engine up to about 4 s after the call that caused it, when an interactive call
  is long over. A polled design cannot do this job.
- **The heartbeat only proves life.** It carries the full demand report (H2) as a periodic correction, and a
  missing one expires the lease. It is not how a hold travels.
- **It is bounded in time.** A lease has a time to live. **Every time below is a guess, to be set from the
  rows of section I and from phase 4's own figure:** heartbeat every 2 s, time to live 10 s (five beats), a
  hold lasts at least three beats (6 s) unless a push cancels it earlier.
- **It is fenced.** Each grant carries a token that grows. An engine that comes back after its lease expired
  must ask again and may not act on the old ceiling.
- **If the stream breaks** the engine reconnects with backoff. Its holds run out by themselves and its lease
  expires at the time to live (H5).

### H2. The demand report

The full report travels with every heartbeat. A **change** in the first row's `live` and `interactive` counts
from zero to above zero, or back to zero, is also pushed at once (H3). The report is the only thing the lease
service knows about an engine's work:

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

- **Appeared.** When an engine admits a `live` or `interactive` call and had none, it pushes "interactive
  work appeared" on its stream, at admission, before the call is dispatched.
- The lease service at once pushes the work level `hold` to every **other** engine on that card.
- **Ended.** When the engine's last such call has answered, it pushes "interactive work ended". The service
  pushes `all` to the others. To avoid a flap between two calls of one person, the service waits a short
  time before it lifts the hold (a guess: 250 ms).
- **A lost "ended" cannot hold a card for ever:** a hold runs out by itself after three beats unless the
  service renews it, and the service renews only while the heartbeat's report still shows such work. **A lost
  "appeared" is caught by the next heartbeat**, late but not never.
- **No running batch is stopped.** A batch lasts milliseconds to a few hundred. An engine in `hold` starts no
  new `backfill` batch and lets at most a small fixed number of `bulk` batches run.
- **What the queue does today, corrected.** The class queue is **not** strict by class. Its order is: a class
  that is owed a turn first, then the highest class with work (`Interactive`, `Ingest`, `Background`), then
  round-robin over fairness keys, first in first out inside a key. A starved lower class is owed a turn after
  16 pops of higher classes (`DEFAULT_TURN_AFTER` in `GS/queue.rs`), about one pop in seventeen. That turn is
  right inside one engine and wrong during a hold: it would let `backfill` through while a person waits on
  the neighbour. So **the hold must switch the turn off for `backfill`**. The queue can already be built
  without turns (`ClassQueue::with_turn_after` takes `None`). What phase 4 adds is switching it while the
  queue runs, and a gate where a batch is formed.
- Inside one engine nothing changes: its own interactive calls already go first, with the turn rule above.
- **The figure phase 4 must measure:** the time from the admission of an interactive call in engine A to the
  moment engine B forms no new `backfill` batch. No target is stated here before it is measured. It has to
  be small against one batch, or the hold does nothing for a short call.

### H4. Giving memory back

- **By itself:** an idle on-demand model is unloaded after the idle time of plan 35 section E (900 s to
  start), not before its minimum residency (120 s).
- **On request:** when another engine cannot load what its queue needs, the lease service lowers this engine's
  ceiling. The engine then unloads idle on-demand models, least recently used first, through the bounded drain
  that exists (`Residency::begin_unload` with its grace, `advance_unload`, `finish_unload`). It pushes the new
  figure when the unload has finished. **Within 10 s of the request is a guess**, which row 5 and phase 4's
  test confirm or replace.
- A model with calls in flight and a pinned model are never unloaded for a lease.
- If both engines have work and both model sets do not fit, the service alternates the ceiling in slices no
  shorter than the minimum residency, so that loads do not thrash.

### H5. When something dies

| Event | What happens |
|---|---|
| An engine process dies | Its heartbeat stops and its lease expires at the time to live. The driver frees a dead process's memory (separate processes have separate contexts). The service raises nobody's ceiling until the lease has expired |
| An engine hangs but lives | The same expiry. Its memory is **not** free. So every load is still checked against the card's real free memory, as today (`VramProbe`, `EvictingGovernor::available_bytes`, `VramSnapshot::held_by_others_bytes` in `RT/governor.rs`). A grant is a permission, never a promise |
| The lease service dies | Each engine keeps its floor. When its lease expires its ceiling falls to the floor, which means: **no new load above the floor**. Models already loaded above the floor are **not** unloaded for that. They stay while they are used, and idle on-demand ones leave by the idle rule of H4. Loads are still checked against free memory. Work level goes back to `all` because no hold is renewed. The engine keeps trying to reconnect |
| An engine restarts after a device fault | It asks for a new lease with a new token and loads its start list inside the floor |

**Never over-commit** is therefore held twice: by the grant and by the probe.

### H6. Why separate processes and not the vendor's sharing service

What the vendor's pages say **(read)**:

- Without the sharing service, contexts of different processes take turns: "only one of these contexts can
  execute work at any given moment on that GPU; contexts sharing the same GPU are time-sliced" [CUDA-BPG].
  That a fault in one process cannot reach another's context is **our reading** of separate contexts. None
  of the pages read says it in those words. Nothing caps a process's memory.
- The sharing service lets kernels of different processes run at the same time, and the vendor names its case:
  it "is useful when each application process does not generate enough work to saturate the GPU" [MPS-W]. A
  busy engine does saturate the card.
- Its fault containment is limited: a fatal fault "will be reported to all the clients running on the subset
  of GPUs" it touched, "without indicating which client generated the error", and "it is the responsibility of
  the affected clients to exit" [MPS-W]. On one card that is every client. A client killed without the
  service's own command "can leave the MPS server and other MPS clients in an undefined state" [MPS-W].
- Its memory limit is real but counts "CUDA internal device allocations" too [MPS-W], and the pipe folder must
  be the same for every client and the daemon [MPS-E]. The fault containment text of [MPS-W] is written for
  clients on the newer card generations. In containers that is one more thing that fails quietly.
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
| idle trimming | `FE/engine/idle_trim.rs` trims the frame pool's cached memory after 30 s idle. It does not unload models (read by the review) | none. Model idle unload is the policy of plan 35 section E |
| a hold at dispatch | none. The queue gives a starved lower class a turn after 16 pops (`DEFAULT_TURN_AFTER`, `ClassQueue::with_turn_after` in `GS/queue.rs`) | one gate where a batch is formed (`BatcherCore::poll` in `GS/batcher.rs`), and the turn switched off for `backfill` while a hold lasts |
| the lease client | none | a new module in the engine that holds the one open stream, off when `OP_GPU_LEASE_URL` is empty |
| the push at admission | none | where a call is admitted (`GS/admission.rs`): the first and the last `live` or `interactive` call in flight each send one message |

## I. The rows the design waits for, as steps of the heavy-wave runbook

Plan 35 section L, rows 5, 6 and 7, and one row the review added. **These are steps of the heavy-wave
runbook.** That runbook is plan 36, written by another planner on the integration branch. This section is
the source of the text, and the runbook carries the commands when it takes them over. The design of section H
is **not frozen** until the rows are in the baseline file, and for row 6 not before its step 7 (the real
neighbour) has run.

Each row runs on a **quiet host**, on each kind of card (the 48 GB one and the 12 GB one), from the repository
root, with the kit of `KIT/README.md`. `BIN` is the load client, `$RESULTS` the results folder, as that README
sets them. `NAME` is the kit's container name (`BENCH_NAME`), `BASE` its port base (`BENCH_PORT_BASE`), `LIST`
and `PLAN` the photo list and the plan file that `settings_ab.sh` passes for `coco_0.3mp` and `library_full`.
No row is run on code that is still changing. A figure that pairs TensorRT with our kernels goes to the
private rows folder only. Every long command is bounded with `timeout`.

**Row 5: the memory of one idle engine process with no model.** It says what a second and third engine cost
before they do any work, and so how low a floor can be.

1. Check the card is empty: `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` shows no process.
2. Note the card's use: `nvidia-smi --query-gpu=memory.used --format=csv,noheader -i $BENCH_GPU`.
3. Start one engine with an empty start list: `KIT/engine_up.sh up --env OP_FRAME_ENGINE_PRELOAD=`. An empty
   value is accepted: a blank setting counts as unset (`Env::raw`, read by the review in `FE/settings.rs`),
   and the script's `--env` comes last, so it wins over the kit's own list.
4. Wait for healthy (the script waits). Wait 60 s more: the engine trims its frame pool's cached memory after
   30 s idle (`FE/engine/idle_trim.rs` trims the pool, not models), so 60 s is past it. Repeat step 2 and
   step 1's query for the engine's pid.
5. Record three figures: the card's use before, after, and the process's own. **Record with them that the
   figure includes the kit's settings**: a 4096 MiB frame pool (`OP_FRAME_ENGINE_POOL_MIB`) and a 1024 MiB
   input region (`OP_FRAME_ENGINE_INPUT_MIB`). Repeat the row with both set to the smallest values the engine
   accepts, so that the floor of a small engine is known too. Repeat each form three times with
   `KIT/engine_up.sh down` between.
6. Repeat with `--env OP_FRAME_ENGINE_EXECUTOR=rust` and with `=tensorrt`, to see what the vendor library
   costs before any engine is loaded. Those two figures side by side are a paired figure: private folder.

**Row 6: this engine busy beside another busy engine, with one interactive call meanwhile.** It says what
turn-taking costs a person, and so how strong the hold of H3 must be.

1. **Fit check first.** Two engines each take the pool, the input region and the full start list. With the
   base engine up, read `nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader -i $BENCH_GPU`.
   The second engine fits only if twice the used figure, plus a tenth of the card, is below the total. On the
   12 GB card that is not expected to hold: start **both** engines there with
   `--env OP_FRAME_ENGINE_POOL_MIB=1024 --env OP_FRAME_ENGINE_INPUT_MIB=256` and a start list cut to the
   models the plan uses, and write those settings into the row. The two figures are guesses, not read
   minimums: the runbook's owner checks them against the engine's own settings rules first. If it still does not fit, the row is
   recorded as "does not fit on this card", which is itself the answer for that card.
2. The bulk figures, with the kit's test as it is:
   `KIT/settings_ab.sh --loadgen BIN --results $RESULTS two-engines coco_0.3mp library_full 16`. It starts a
   second engine on port base plus 10, sends the same plan to both, then to the first alone. **It removes the
   second engine when it ends** (its exit trap runs `engine_up.sh down`), so the steps below start their own.
3. Start the second engine by hand: `KIT/engine_up.sh up --name NAME-b --port-base $((BASE + 10))`.
4. Load it in the background, bounded:
   `timeout --foreground 600 BIN engine --url 127.0.0.1:$((BASE + 10)) --list LIST --plan-file PLAN
   --in-flight 16 --warmup-s 8 --window-s 300 --label neighbour_bulk --out $RESULTS/rows/row6.jsonl
   --no-stats --no-gpu --allow-failures &` (the options are the ones `settings_ab.sh` passes).
5. Against the **first** engine, one photo at a time while the neighbour runs: the same command with
   `--url 127.0.0.1:BASE --in-flight 1 --window-s 120 --label one_beside_bulk`. Record its median and its
   95th percentile. Then wait for step 4's command to end, run the same single-photo command again with the
   label `one_alone`, and record the same two figures. The difference is the cost of the neighbour.
6. `BENCH_NAME=NAME-b KIT/engine_up.sh down`. Check with step 1's query that its memory is gone.
7. **The real case, which the freeze waits for:** steps 4 to 5 with the neighbour being the audio engine of
   another project under its own bulk load, when its session grants the card. Two equal frame engines are a
   fair stand-in for turn-taking. They say nothing about a neighbour with long kernels or a different memory
   pattern.
8. What is missing and must be said in the row: the load client is closed loop, so a slow answer slows the
   sender. A fixed-rate sender is plan 35's phase 1 addition. Until it exists the row is marked "closed loop,
   1 in flight".

**Row 7a: cold start after a kill, per executor setting.** It says how long the process itself needs.

1. Start the engine with its normal start list (`KIT/engine_up.sh up`) and run bulk load at 32 in flight in
   the background, bounded, with `--allow-failures`.
2. In a second shell start the probe loop, which prints one line per second with the time and whether one
   photo was answered:
   `while sleep 1; do date -u +%T.%N; timeout 5 BIN engine --url 127.0.0.1:BASE --list ONE --plan-file PLAN
   --in-flight 1 --warmup-s 0 --window-s 1 --label probe --out /dev/null --no-stats --no-gpu && echo answered;
   done` bounded by `timeout 400`. `ONE` is a list of one photo. The load client keeps no time per answer,
   which is why the loop is needed. Not verified: that the client exits non-zero when its one photo fails
   without `--allow-failures`. If it does not, the runbook's owner adds a small option to the load client
   that prints the time of the first good answer, and uses that instead.
3. Note the time. Kill the engine hard: `docker kill -s KILL NAME`. The kit's container has no restart rule
   (read: `docker run -d --name` with no restart option in `KIT/engine_up.sh`), and the killed container
   still exists, so `engine_up.sh up` would fail on the name and `down` would delete the store volume. Start
   it with **`docker start NAME`**.
4. **First answer:** the first "answered" line of the probe loop after the kill.
5. **First answer of each on-demand model.** The start list is loaded before the front answers
   (`FE/engine/native.rs`), so "first answer" and "start list resident" are one moment and are not measured
   apart. What is measured apart is each model that is not on the start list: once the first answer is in,
   send one call that needs that model and time it, and confirm with
   `BIN ready --url 127.0.0.1:BASE --model MODEL_NAME` (it exits 0 when the server and that model answer
   ready). The engine binary's own `health` asks only for the model `frame_engine` and cannot do this.
6. Record the times, the count of calls that failed, and that none hung (the load client's own timeout count
   is zero). Five repeats.
7. Run the row with `OP_FRAME_ENGINE_EXECUTOR=rust`, `=tensorrt` and `=auto`. The paired figures are private.

**Row 7b: the real path after a device fault.** Row 7a leaves out what a real fault adds. After a lost device
context the engine writes a failure record and exits, and its **next start waits first**: 10 s
(`FIRST_DELAY` in `FE/restart.rs`), doubling with each failure in a row, up to 300 s (`CAP`). A `SIGKILL`
writes no record. So:

1. **Measured, where it can be:** run the engine as the compose service (which has a restart rule) on the
   test stack, with a failure record in place, and time from the exit to the first answer with the probe
   loop of 7a. How a failure record is put in place without a real fault was not read: the runbook's owner
   reads `FE/restart.rs` for it, or uses the fault injection the engine's own tests use.
2. **Computed, otherwise, and marked as computed:** row 7a's first answer, plus `FIRST_DELAY` (10 s), plus
   the supervisor's own restart delay.
3. The bar both are read against is B9 of [00_plan.md](00_plan.md): ready again within 30 s. With 10 s gone
   before the process starts, row 7a must come in under 20 s for the bar to hold on the first fault. A
   second fault in a row waits 20 s and cannot meet it. That is to be said next to the bar, not hidden.

**Row "forty calls": one image per call against a client-side batch (decision W8).**

1. The reference: one client, the same 40 photos repeated, 32 in flight:
   the load client's `engine` command with `--in-flight 32` and a list of those 40 photos.
2. The case: 40 calls sent side by side at once, repeatedly (`--in-flight 40`), same photos and plan.
3. Compare photos per second and the 95th percentile. If the two are within the run-to-run spread, W8
   stands. If 40 side by side is clearly worse, the contract gets a small batch form for the image methods
   before the freeze.
4. Note with the row that 40 calls take 40 of the engine's in-flight places (128 in the kit's settings), so a
   client's limit must be set below the engine's.

## J. Compared honestly with a model server

What a general model server documents, and what the lease does and does not add **(read)**:

| Point | A model server | This design |
|---|---|---|
| Several copies of one model | instance groups: a count per card, "so that multiple inference requests for that model can be handled simultaneously" [TRITON-MC] | one runner per model with sessions. No instance count. Whether a second instance would gain anything on one card is what the baseline's two-engine row answered for whole engines: no |
| Batching | the dynamic batcher, per model: preferred sizes, a queue delay, a queue bound [TRITON-B] | the same design, by intent (`GS/lib.rs` cites that page) |
| Priorities | priority levels inside one model's queue: a higher one "bypass[es]" a lower one. Each level may have a queue policy with a timeout and a size bound [TRITON-B] | queue classes across the engine: the highest class with work goes first, a lower class that was passed over 16 times gets one turn, and a fairness key rotates inside a class |
| Across models | a rate limiter with named resources and priorities that "operates across all models loaded" [TRITON-RL] | one admission and one memory ledger across models |
| Stopping a running batch for a person | nothing on the pages read | none either: a batch finishes. The hold acts on the next batch, and only if it arrives in time, which is why it is pushed and not polled |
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

## K. After the review: what was settled and what is still open

The independent review of 25 Dec read the first version of this plan and of plan 37a (10 high, 17 medium, 16
low findings). Every finding was applied or answered. The table of findings is in the hand-back of the
planning lane, not in this file.

**Settled by reading the code or the library's source.**

- The proto's structure was checked by script and by eye: 16 methods, no undefined message, no repeated
  number, every enum starts at zero. The well-known `Duration` file resolves without a vendored copy.
- Geometry: the text quad's order, the oriented box's order and range, the mask's bit order and rectangle,
  and which points are clamped (plan 37a, notes). The five face points' order and "coordinates on the
  displayed image" were right.
- The pins exist and pair with the workspace's.
- The library makes some statuses itself, so "every refusal carries `ErrorInfo`" became the two-part rule
  of C2.

**Still open, for whoever cards phase 2 or runs the heavy wave.**

1. **The proto has still not been through a compiler or through `buf lint`.**
2. **One image per call (W8)** rests on a reading of the batcher (it sends at once when the model is idle
   and gathers for a few milliseconds while a batch is in flight), not on a row. The row "forty calls" of
   section I decides it. Each call also takes one in-flight place, so a client's limit must be set below
   the engine's.
3. **The kit's tolerances** (2e-3, cosine 0.999) are starting values. Phase 2 sets them from repeat rows.
4. **The oriented box and the mask grid copy two lanes that are not merged.** If `fam-route-obb` or
   `fam-masks-kernel` changes its form, plan 37a changes with it.
5. **`Face.sharpness`, `Face.quality` and the face box clip are computed outside the engine today**
   (`src/services/engine_faces.py`). A layer 2 `Faces` method needs them inside. That is phase 2 work.
6. **`EmbedText` and `Score` need a tokenizer in the engine** (W18).
7. **How the `region` branch and the line reader join into one plate answer** was not read.
8. **The keepalive difference of B6**, and whether the metadata keys `op-client` and `op-queue-class` should
   equal those of the audio engine of the other project, whose keys were not read.
9. **`AnalyzeVideo` is served by no engine yet.** Its first outside caller has read the contract, and the
   answers are in it. Card `svc-clips` of plan 38 has to build them.
10. **The card lease's times are guesses** and stay so until the rows of section I and phase 4's own figure
    (the time from a call to a hold) exist. The design is not frozen before the real neighbour of row 6 has
    been measured: two equal frame engines are a fair stand-in for turn-taking and not for the hold.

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
- [TONIC-SRV] tonic, the server's timeout and the `grpc-timeout` header: <https://docs.rs/tonic/latest/tonic/transport/server/struct.Server.html>.
  The page does not say that the shorter timeout wins or that a stream is not covered. Both were read in the
  source of the pinned release (`src/transport/service/grpc_timeout.rs`), as were the library-made statuses of C2
  (`src/codec/decode.rs`, `src/status.rs`)
- [TONIC-TYPES] tonic-types, the richer error model: <https://docs.rs/tonic-types/latest/tonic_types/trait.StatusExt.html>
- [BUF] buf, breaking change detection: <https://buf.build/docs/breaking/>
- [BUF-RULES] buf, the breaking rules and their categories: <https://buf.build/docs/breaking/rules/>
- [BUF-INSTALL] buf, installation and release verification: <https://buf.build/docs/cli/installation/>
- [BUF-HOOKS] buf, its pre-commit hook definitions: <https://github.com/bufbuild/buf/blob/main/.pre-commit-hooks.yaml>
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
