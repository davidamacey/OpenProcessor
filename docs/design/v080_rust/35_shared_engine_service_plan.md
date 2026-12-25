# Plan 35: the frame engine as a shared engine service

> **Status:** plan, 25 Dec 2026. Side branch `int/engine-speed`. Nothing here is in a release and nothing enters
> the frozen 0.8.0 scope. Nothing was built, run or measured for this plan. Names were read in the code at
> `7629ae62fc`. It continues [plan 33](33_engine_speed_plan.md) and [plan 34](34_engine_families_and_kernels_plan.md)
> and replaces neither. A coordinator splits it into lanes phase by phase. No lane card is written here.

Short paths: `FE/` = `engine/crates/frame_engine/src/`, `GS/` = `engine/crates/gpu_sched/src/`,
`RT/` = `engine/crates/gpu_runtime/src/`, `KIT/` = `scripts/bench/engine_speed/`.
Marks: **(read)** read in code or documents, **(measured)** taken on a card, **[R]** this plan's recommendation.

## A. Purpose

**The product's job.** A photo or a video comes in, is decoded once on the card, every model runs from that one
decode, and the result is stored and findable. The user then labels the detected objects in his own classes and
trains a model. That stays the first duty of the engine.

**What the owner asked for on 25 Dec 2026.** The engine should also be a **model server that other apps share**:
asynchronous requests, batching, scaling, model loading and unloading, several models on one card with the
card fully used. It should serve the plate detector and the plate reader, text reading, faces, embeddings, the
whole YOLO26 family including a user's own models, and prompt segmentation. Other apps on the same machine
should use it instead of loading their own copies of the same models: a documents app that needs text with
boxes, a camera clip app that needs detection and vectors on short clips, a video editor that needs faces and
text on frames, and a search portal that needs query vectors. A sibling audio engine built on the same stack
does this for speech today.

**What counts.** Wall time from a media file going in to usable rows coming out, for a detection-only plan and
for the full plan. Model speed alone is not the measure (section I).

**The short finding.** The engine is already a small model server. It lacks the "shared" part: sign-in on its
own front, a caller's identity and priority, a policy of its own for loading and eviction, more than one engine,
and task routes for everything it can run.

## B. What the engine has today, against a model server

Checked against the feature list a general model server documents (model repository, control modes, instance
groups, dynamic batching, priorities and queue policy, rate limiting, ensembles, streaming, protocols, health,
metrics, warm-up, response cache). All rows **(read)**.

| Capability | Today | Where | State |
|---|---|---|---|
| Model repository | `config.pbtxt` per model, verified safetensors and a manifest with a SHA-256 per tensor. A model whose hashes do not match is refused | `FE/repository/config.rs`, `FE/repository/native.rs`, `contracts/json/model_manifest_v1.json` | has |
| Licence in the manifest | none. Licences sit in a separate table | `deploy/cloud/model-licences.tsv` | missing |
| Explicit load and unload | repository calls with a bounded drain | `FE/front/repository.rs`, `GS/residency.rs` | has |
| Load on demand, idle unload, make room | **in the Python app**, not in the engine. "The engine never loads or evicts on its own" | `FE/repository/native.rs`, `src/clients/model_residency.py`, `src/services/models/idle_unload.py` | partial |
| Dynamic batching | preferred sizes, queue delay, queue bound, rows of different callers join | `GS/batcher.rs`, `FE/repository/config.rs` | has |
| Queue classes | interactive, ingest, background exist. Every photo call runs as ingest | `GS/class.rs`, `FE/models/in_process.rs`, `FE/engine/native.rs` | partial |
| Admission | in-flight cap, frame-memory budget with a bounded wait, deadline. A retry-hint admission exists and is not used | `FE/admission.rs`, `GS/admission.rs` | partial |
| Limits per caller | none. The engine never learns who called | `FE/front/mod.rs` | missing |
| One memory ledger | each model leases memory, a load is checked against the card's free memory | `RT/governor.rs`, `FE/models/ledger.rs` | has |
| Pipelines | one decode and a plan of branches with conditions | `FE/wire/plan.rs`, `contracts/json/frame_engine_v1.json` | has |
| Protocol | KServe v2 over gRPC inside the compose network: the plan call, tensor calls for every tensor model, repository calls | `FE/front/mod.rs`, `FE/front/tensor.rs` | partial |
| Sign-in and TLS on the engine | none. The signed-in way is the product API on port 4603 with a key of scope `inference` | `src/routers/_access.py`, `src/domain/access.py` | missing |
| Model listing for an outside app | per model state. No single "what can I ask" answer | `src/routers/models.py`, `src/routers/models_catalog.py` | partial |
| Health, metrics, warm-up | yes. No metrics per caller | `RT/registry.rs` | has |
| Executor choice | `auto`, `rust` or `tensorrt`, also per family. Engines are built per card and refused when stale | `FE/models/executor.rs`, `export/trt/build_engines.py` | has |
| Several engines, several cards | one engine address in the API | `src/config/frame_engine.py` | missing |
| CPU inference | none | | missing |
| Uploads | a YOLO checkpoint, **detect only** | `src/routers/models_export.py`, `src/domain/model_families.py` | partial |
| Video | file paths under mounts, a stream of results per video. No bytes, no live stream | `engine/video_engine/proto/video_engine_v1.proto`, `FE/video` | partial |
| Prompt segmentation | a separate Rust service with its own port, no sign-in, outside the ledger | `engine/crates/op_segmenter`, `docker/segmenter` | partial |

**No versioned public contract exists.** The project guide on the release branch still says most core routes are
also served under `/v1`. No `/v1` twin exists in the router code or in `contracts/openapi/core.json`, and this
branch's vision document records their removal ("one prefix, no `/v1` twins"). So a version that other apps can
pin has to come from the new engine contract of section C, not from the product API.

**What a second app must do today.** Install the whole stack (front, API, PostgreSQL, Valkey, engine, models),
have a person create an API key, and call the product's HTTP routes. The fast way in, the engine's gRPC port,
has no sign-in and lets a caller unload other callers' models. It must not be offered as it is.

## C. The contract in three layers

One contract, named `vision-v1` here. Its proto package is `op.vision.v1`.

### Layer 1: tensors

The Open Inference Protocol calls the engine answers today: server and model metadata, model ready, and
`ModelInfer` for a tensor model. They stay as they are and move behind the named clients of section D. A caller
of layer 1 does its own preparation and decoding. No new work beyond sign-in. The repository calls (load,
unload, index) stay an operator's calls and need a client marked as operator.

### Layer 2: tasks

A typed request gives a typed result. **Nothing is stored.** This is the layer other apps use.

| Task (gRPC method) | HTTP form to add | Input | Result |
|---|---|---|---|
| `Capabilities` | `GET /vision/v1/capabilities` | none | section E |
| `Detect` | `POST /vision/v1/detect` | image, model name, thresholds | boxes, class **name**, score, from that model's own class list |
| `Pose` | `POST /vision/v1/pose` | image | per person a box and named key points with scores |
| `Segment` | `POST /vision/v1/segment` | image, model | per object a box, class name, score and a mask grid over the box |
| `Oriented` | `POST /vision/v1/oriented` | image, model | rotated boxes, class name, score |
| `Classify` | `POST /vision/v1/classify` | image, or image and boxes | top classes by name with scores |
| `Text` | `POST /vision/v1/text` | one image or a batch | lines with a four-point box, text and score, in reading order. A large page is tiled inside the engine |
| `Plates` | `POST /vision/v1/plates` | image, or image and a vehicle box | per plate a box, the text and a score |
| `Faces` | `POST /vision/v1/faces` | image, options | boxes, five points, quality, and on request an identity vector, landmarks and expressions |
| `EmbedImage`, `EmbedBoxes` | `POST /vision/v1/embed/image`, `POST /vision/v1/embed/boxes` | image, boxes | a vector per image or box, with the space name and the model revision |
| `EmbedText` | `POST /vision/v1/embed/text` | text | a vector in the same image space |
| `Score` | `POST /vision/v1/score` | images or frames, and texts | similarity of each image to each text |
| `SegmentPrompt` | `POST /vision/v1/segment/prompt` | image and a text prompt | masks and boxes for what the prompt names |
| `Analyze` | `POST /vision/v1/analyze` | image and a chosen set of the tasks above | every chosen result from one decode |
| `AnalyzeVideo` (server stream) | none at first | a video by key, or a short clip as bytes, a sampling rule, a task set | results per sampled frame, then tracks |

Rules of layer 2:

- Coordinates are normalized to 0 and 1. Class identity is the name. The engine joins the name from the model's
  own list. A class number never crosses the contract.
- A vector always carries its space name and model revision. The text tower of the image space stays in this
  engine, because a text query for image search must use the same weights as the images.
- Input is bytes in the request, or a file key under a mount the client was given (section D). A clip as bytes
  has a stated cap.
- Every call carries a deadline. A full queue answers `RESOURCE_EXHAUSTED` with a retry hint over gRPC and 429
  with `Retry-After` over HTTP. Nothing hangs. Batch sizes are capped and the caps are in the capabilities.
- `Analyze` is the existing plan, published. Its task set maps one to one onto the branches of
  `FE/wire/plan.rs`. A task whose model is off answers a typed "disabled", never an empty result.

**Where layer 2 is written [R].** Once, in the engine's own front, in Rust, beside the KServe front
(`FE/front/`). The proto is the one hand-written source. The HTTP form, its OpenAPI file and a task catalogue
under `contracts/` are generated from it by `make contracts` and held by a drift hook. The product's own routes
(`src/routers/detect.py`, `src/routers/ocr.py`, `src/routers/analyze.py` and the others) then become thin callers
of the same methods through `engine/crates/op_engine_client` and its Python twin. Writing the tasks in the Python
API first and porting them later would be writing them twice, which the project's rules forbid.

**One executor of plans, two wire forms.** The KServe plan call and `Analyze` drive the same plan code. Once the
product's ingest calls `Analyze`, the KServe plan encoding is deleted in the same change (owner decision Q3).

### Layer 3: the product's ingest

Photo in, rows in the library: the decode-once plan, the three commit groups, the region stage, the lock rule.
It stays this repository's own and is not part of the shared contract.

### Versioning

The proto package and the HTTP prefix carry `v1`. Inside `v1` a change may only add a field, a task or an enum
value. A breaking change is `v2`. The capabilities answer states the contract version as `major.minor`.
Whether the engine serves `v1` beside `v2` for one release is owner decision Q8: other apps release on their own
schedule and need the overlap, and this repository's rule is "no compatibility layer".

## D. Named clients and queue classes in the engine front

**Named clients.** A file the engine reads at start lists the callers, in the form the sibling audio engine uses:

| Field | Meaning |
|---|---|
| `name` | the caller, for logs, counters and metrics. Never a person |
| `secret_file` | a file with the caller's secret. Secrets are files, never values in a setting |
| `max_class` | the highest queue class this caller may ask for |
| `max_in_flight` | the caller's own in-flight limit, on top of the engine's |
| `mounts` | the key prefixes this caller may name. Empty means bytes only |
| `operator` | may call load, unload and the repository index |

New settings, each with its catalog row, a settings case and a test for a malformed value (plan 33, section 3):
`OP_FRAME_ENGINE_CLIENTS_FILE`, `OP_FRAME_ENGINE_HTTP_PORT`, `OP_FRAME_ENGINE_TLS_CERT_FILE`,
`OP_FRAME_ENGINE_TLS_KEY_FILE`. `FE/settings.rs` is at 986 lines, so the client settings go in a new file.

Rules:

- A call with no secret or a wrong one is refused on every method except liveness. Fail closed: a missing or
  unreadable clients file refuses the start when the front is published beyond the compose network.
- The product API is one named client. It maps its own API keys (scope `inference`) to a class and passes the
  class on. A key's scope and limits stay the product's business.
- gRPC and HTTP check the same table. TLS is on when the certificate settings are set, and required when the
  engine is published beyond the compose network.
- Metrics gain a `client` label from the fixed set of client names. Logs never carry a file name, a text or a
  vector.

**Queue classes.** The scheduler has interactive, ingest and background (`GS/class.rs`). Today every photo call is
ingest. The change:

| Class | Who | Today's name |
|---|---|---|
| `live` | reserved for streams. Not used at first | none |
| `interactive` | a person waits: a route call, a query vector, one photo | interactive |
| `bulk` | ingest and other apps' batch work | ingest |
| `backfill` | reprocessing and backfills | background |

The two renames align the names with the sibling audio engine, so that a shared core and a common view of
waiting work (section H) need no translation. It is a rename with no old name kept. Dispatch stays strict by
class and first in, first out inside a class, with the fairness key set to the client name, so one client's
bulk run cannot starve another's. The retry-hint admission of `GS/admission.rs` is wired in, with the hint
computed from the queue's cost.

**Cost.** Admission counts photos in flight and frame memory today. It gains a cost per request in megapixels
decoded and branches asked, and a small table per kind of card that turns cost into estimated card-seconds.
The table is filled from measured rows (section I), never guessed.

## E. Load, eviction and the capabilities answer

**The correction first.** The memory governor is already in the engine (`RT/governor.rs`). What lives in Python
is the **policy**: load on first use, idle unload (off by default), least-recently-used "make room". The 0.8.0
plan decided "policy stays in Python" ([00_plan.md](00_plan.md), section 6.3). A caller that reaches the engine
directly gets none of it. So the policy moves, and that decision is reversed (owner decision Q4).

**In the engine after the move:**

- A model is `pinned` (the start list, never evicted by the timer) or `on demand`.
- A call for an on-demand model that is not loaded starts the load and waits up to a stated time. Beyond it the
  call answers "retry after". A second call for the same model joins the first load.
- An idle on-demand model is unloaded after a set time, but not before a minimum residency, so loads do not
  thrash. Unload stays "unload, wait, then load", never a reload in place.
- When a load does not fit, the engine evicts idle on-demand models, lowest class last used first. A model with
  calls in flight is never evicted. If nothing can be freed the call is refused with the reason.
- A promoted model and a model a running region profile needs are never evicted by the timer (today's rule).
- Load and eviction counters and seconds are metrics.

The Python modules above are deleted in the same change. The product keeps only the choice of what is pinned
and what is switched off, which it sends as settings.

**The capabilities answer.** One call, scoped to the caller:

- the contract version,
- the tasks, and for each the models behind it with state (loaded, on demand, off, not installed), executor and
  precision,
- the vector spaces: name, dimension, model and revision,
- the limits: largest image, batch caps, the clip cap, deadlines,
- the queue classes and the in-flight limit of this caller,
- the card: model, memory budget, memory held.

An app reads it at start and shows on its own status page what is served and what is off, with the reason.

## F. Tasks to add

| Item | Today (read) | Work | Depends on |
|---|---|---|---|
| Classify, oriented boxes, segment | the heads are in `engine/crates/yolors`. The engine refuses the tasks (`FE/models/yolo.rs`) | the engine side and the product routes are plan 34, cards J5 to J7. This plan adds the three layer-2 methods on top | plan 34 J5, J7, J6 |
| Pose | runs on our kernels, reachable only as an ingest branch | the `Pose` method | none |
| Uploads for every YOLO26 task | `SERVED_TASKS = ('detect',)` in `src/domain/model_families.py`. Other tasks answer `task_not_served` | the list grows by one task as its route lands. The converter verifies the head, the class list is stored by name, the upload job loads the model | each task's route |
| Plate reading as a task | the plate detector and the reader run at ingest and in the region stage. No raw route | the `Plates` method: detector, crop on the same frame, reader, one typed answer | none |
| Text in batches with boxes | `POST /ocr/batch` returns no boxes. One image is limited in long side and in lines | the `Text` method takes a batch, returns boxes, and tiles a large page in the engine | plan 33 text items |
| Text scoring of frames | the image and text towers exist | the `Score` method | none |
| Faces with landmarks and expressions | the `expressions` branch runs on our kernels at ingest | options of the `Faces` method | none |
| Prompt segmentation | a side-car service on its own port with no sign-in | `SegmentPrompt` in the engine front forwards to the side-car under the caller's name and limits. The side-car loads on first use, unloads when idle and books its memory with the engine's ledger. Moving the model into the engine keeps its start conditions of [00_plan.md](00_plan.md) section 6.9 | section D |
| Clips as bytes | video is named by a path under a mount | `AnalyzeVideo` accepts a short clip in the request up to a cap, written to the engine's scratch and removed after | section D |
| Other model kinds as uploads (text readers, embedders, face models) | refused | not planned here. A row of the design index already lists it as later | none |
| Image-to-image models (upscaling) | none | not planned in this engine. They return pictures, not rows, and are a different kind of service | none |
| Live camera streams, tracking across files | none | not planned. The parked video analytics work would need them | none |

## G. More than one engine, and a machine with no GPU

**Why it is possible.** The engine holds no durable state by design: jobs are rows in PostgreSQL and files are
in the object store. That is a reading of the code, not a test.

**What blocks a second engine today (read).** One engine address (`src/config/frame_engine.py`). A local model
mount. Photos read by key from local mounts. TensorRT engines tied to the card they were built on. No sign-in
or TLS on the engine port. A second-host test overlay exists (`docker/test/compose.second_host.yml`) and is the
place to prove the first step.

| Shape | What it is | What must exist |
|---|---|---|
| One card | one engine, maybe beside other engines (section H) | sections D and E |
| Two or three cards on one host | one engine per card | a list of engine addresses (`OP_FRAME_ENGINE_URLS`), engines built per card for TensorRT families, the capabilities polled by the caller |
| Several hosts | a short static list of engines | sign-in and TLS (section D), the model repository from a shared store, files by object-store key |
| A cluster | engines as replicas behind a router | the above, plus a heartbeat that lists loaded models, scaling on queue wait, and one engine build per card type |

**Routing rule [R].** The caller prefers an engine that already holds the model, then the one with the least
waiting cost. An engine evicts its least recently used on-demand model. This is the documented pattern of
multiplexed model serving, and it needs no new product: the caller's client holds the list. A router process is
added only for the cluster shape.

**No GPU [R].** In this order. First a **remote engine**: the app on the machine with no card calls an engine
on a machine that has one. It needs the sign-in and TLS of section D and costs network time per file. Last, and only
if the owner asks for it, a **CPU service behind the same layer-2 contract**, on an established runtime and the
ONNX files the release already publishes (the same files the engine's parity tests use as their reference).
Never hand-written CPU kernels. Its costs: a third executor to keep in step, the vector parity bar of every
space, and speed far below a card. Until then an app that must run with no card keeps its own CPU path.

## H. One GPU shared with other engines

Other engines may run on the same card: a sibling audio engine, a language model server. The facts **(read,
vendor documentation and our own baseline)**:

- Separate processes on one card take turns. They share no memory pool and no weights, and nothing caps one
  process's memory. The vendor's sharing service lets them overlap but contains faults weakly. Hardware
  partitions are not available on the cards this project targets.
- Two frame engine processes on one card gave no higher total than one, with an uneven split
  ([33_engine_speed_baseline.md](33_engine_speed_baseline.md), "Two engine processes on one card", **measured**
  on a loaded host).
- Inside one process a sticky CUDA error stops every model until the process restarts.

So sharing a card is a question of **memory and fairness**, not of more arithmetic.

**Now and in the near phases: separate engines under a lease.** The engine becomes a tenant of a small lease
service that lives outside this repository (`OP_GPU_LEASE_URL`). With the setting empty the engine holds the
card as today.

1. The engine's memory budget is a lease with a pinned minimum and a ceiling, not a fixed share.
2. It reports its waiting work per class in estimated card-seconds, and what memory it could free now.
3. It gives back the memory of idle on-demand models (section E). Idle unload is on in this mode.
4. While another tenant has interactive work waiting, the engine starts no new `backfill` batch and caps `bulk`.
   The hold is short and ends by itself when it is not renewed.
5. With the lease service unreachable the engine keeps its pinned minimum. Every load is still checked against
   the card's free memory, as today, so the card is never over-committed.

**Later: a combined engine build for one-GPU machines.** One process that hosts this engine's models and the
audio engine's behind the same contracts, with one queue and one governor across both. It is a separate, later
track outside this plan. **No code of it is written here**, and nothing in it may delay this engine's own work.
It can start only when each engine is released on its own, their shared core is extracted, the two CUDA stacks
are shown to live in one process, and two rows are measured: the memory of an idle engine process on each card,
and the throughput of this engine beside another busy engine.

What this repository keeps true so that the later step is cheap **[R]**:

| Item | Today (read) | Kept or changed |
|---|---|---|
| Generic crates know nothing of the product | the rule of [00_plan.md](00_plan.md) section 4.1, held by the layering check | kept |
| CUDA binding | `cudakit`, cudarc only through it, the primary context | kept. One source of the binding in both engines |
| The capture lock | our own crate `engine/crates/gpu_ctx_gate`. The sibling keeps the same rule inside its binding | one lock in both, agreed before any shared process |
| How a thread waits | a flag on the whole context | chosen per event, so that it cannot reach another runtime in the process |
| Queue classes and cost | section D | the same four names and card-seconds |
| The governor's interface | a copy of the sibling's design | frozen as a trait, changed in both or in neither |
| Third-party pins | exact pins | kept equal to the sibling's for every crate both use |
| Library crates | the front and the settings are inside the product crate | a clean public surface, no private names or paths in crate code, a known licence per crate |

## I. The wall-time bar

**The bar [R].** Wall time from the first byte of a file submitted to the last row committed, for two plans:

1. **Detection only:** decode, detect, the item and its boxes stored.
2. **Full:** detect, faces and identity vectors, frame and box vectors, text, plates, all stored and findable.

Per kind of card (a 48 GB card and a 12 GB card), on a **quiet host**, on public photo sets and a public clip
set, in the order A B B A, with a digest of the answers in every row. A faster row with other answers fails. A
caller of layer 2 is measured from request in to typed result out, because its rows are its own.

**How the existing tools measure it.**

| Measure | Tool | State |
|---|---|---|
| The engine alone, per plan and in-flight count | the kit in [`scripts/bench/engine_speed/`](../../../scripts/bench/engine_speed/README.md) and the load client `engine/crates/frame_engine_loadgen` (closed loop, answer digests in its second version) | exists |
| Where a call's time goes | `KIT/thread_time.py`, `KIT/trace_split.py` | exists |
| File in to rows out, through the API and the database | `scripts/bench/baseline_suite.py`, phase `ingest` | exists, to be run on a quiet host |
| One interactive call while another client runs bulk work | a new row: two load clients with different client names and classes | to add in phase 1 |
| Layer 2 from another app's side | the same load client speaking `op.vision.v1` | to add in phase 2 |

**What the baseline already says (measured, loaded host, release branch).** The full plan sat near one figure
whatever the settings. At 20 MP the decode on the CPU sets the pace of the cheap plans, and in the full plan
the text detector's queue does. So wall time is decided around the networks as much as inside them. The quiet
pass is still to run, and the newest engine work has not run on a card.

**Bars are relative.** "Not slower than the 0.8.0 row beyond the run-to-run spread" for sharing itself, and each
phase's own target. No absolute figure is promised from a loaded-host row.

## J. The executor rule (policy only)

Rule BL-1 stands: no tracked file carries a figure that pairs TensorRT with our own kernels. Paired rows stay
in the private rows folder. This section states the policy.

**The rule [R].** Per model family and kind of card, from measured rows:

- our own kernels are the family's default when the **full plan's wall time** with that family on our kernels
  stays within the tolerance of the same plan with that family on TensorRT, and one photo with a person waiting
  is not slower beyond the spread,
- otherwise TensorRT is the default for that family on that card,
- the family's accuracy bars and the agreement of stored vectors hold on both, or nothing switches.

Both executors stay in the engine, and the per-family setting still overrides the default.

**The tolerance is the owner's (decision Q5). Proposed: 10 percent of the full plan's wall time.** What it
trades: a long ingest may take up to a tenth longer. In return a family on our kernels needs no engine build on
the install's card, on a new card or on a new TensorRT version, and it loads at once after a restart.

**How this differs from today.** The standing recommendation is "keep TensorRT for every family until a row
shows ours ahead" (plan 34, section F, decision 7, still open), and the code's table of verdicts holds TensorRT
for every family with no measured row entered
([13_why_tensorrt_is_faster.md](33_engine_speed_review/13_why_tensorrt_is_faster.md), sections 1 and 6). The
owner's words of 25 Dec ask for our kernels where they get **close**. So Q5 changes that decision. It can only
be applied after stage B's executor rows exist.

## K. Standards, tests and gates

**Standards that apply to every lane of this plan.**

| Standard | How it is checked |
|---|---|
| Thin handlers over services | the layer-2 methods only decode, call the plan code and encode. Review, and the layering check for crate edges |
| Timeouts and bounds everywhere | every method has a deadline test and a full-queue test. No unbounded queue, wait or batch |
| Contract generated, never hand-copied | `make contracts`, the contract drift hooks, one new drift hook for the task catalogue |
| No dead code | the Python policy modules and the KServe plan encoding are deleted in the change that replaces them. `check-vulture`, `check-rust-unused-pub` |
| Fail closed | an unknown client, a missing clients file, an unknown task, a stale manifest refuse. A test for each |
| Class identity is the name | a host test that no class number leaves the contract |
| Settings | catalog row, settings case, docs line, malformed-value test per new `OP_*` setting. Hook `env-catalog` |
| Rust | `cargo-fmt`, `cargo-clippy`, `cargo-doc`, `cargo-test`, `cargo-deny`, `cargo-shear`, `check-crate-layering`, `check-crate-externals`. `// SAFETY:` on every `unsafe` |
| Secrets | files only. `gitleaks`. No secret in a log or a metric label |
| Docs | the docs check on routes, settings and links. A docs-site page per phase at its stopping point |

**Tests per phase.** "Card" means `scripts/test/gpu_device_tests.sh` on one card with nothing else on it.

| Phase | Host tests (no card) | Needs a card | Needs the live harness |
|---|---|---|---|
| 0 | none (documents and measurements) | the stage B rows of section L | no |
| 1 | client table parsing, refusal without a secret, class cap, per-client in-flight limit, fairness between two clients on the fake backend, TLS handshake with a generated certificate | one row: an interactive client's latency beside a bulk client | a compose test that the engine port refuses an unknown caller |
| 2 | each method against the stub engine, answer shapes against the generated catalogue, the conformance kit against a fake | goldens of each method equal to the product route's answers on the same photos | the product routes through layer 2, a second app's client end to end |
| 3 | upload refusal and acceptance per task, class names joined | each uploaded task model answers on a card | the upload job with the export worker |
| 4 | the policy state machine on the fake backend: load on demand, joined loads, eviction order, residency | load, evict and reload of real families beside a graph capture (the tests of plan 34, E0a) | idle unload and make room under real ingest. A lease test against a fake lease service |
| 5 | routing choice from capabilities | two engines on two cards, equal answer digests | the second-host overlay |
| 6 | the contract against a remote engine over TLS | none | an app container with no card against a remote engine |

Lanes run light checks only. One test wave per batch runs the card and live tiers on the merged tree, as plans
33 and 34 do. No card row is run on code that is still changing.

## L. What plans 33 and 34 deliver, and what stage B must measure first

**Already on this branch or carded (read).**

| From | Item | What it gives this plan |
|---|---|---|
| Plan 33, wave 1 | the batcher change, the permit shrink and one wait rule, the wait setting | the admission and waiting base that named clients and classes build on |
| Plan 33 | `speed-trt-inflight`, the text path items | the text detector no longer paces the full plan, which the `Text` task for other apps depends on |
| Plan 34, groups 4 and 5, cards J5 to J7 | classify, oriented boxes and segment in the engine and as product routes | the tasks of section F |
| Plan 34, group 8 | the load client with answer digests, the kit's plans, the thread-time sampler, the trace split | the measuring tools of section I |
| Plan 34, E0c and decision 11 | each model's real memory against its charge | a ledger that is true, which leases across engines need |
| Plan 34, M6 and M7 | our times per batch size, the executor rows | the cost table of section D and the rule of section J |

**What stage B must measure before any lane of this plan starts.**

1. The baseline rows again on a **quiet host** with the new load client (plan 34, E0d). Every later bar is
   relative to it.
2. Real memory against the charge for every model (E0c). A wrong charge makes every eviction rule wrong.
3. The executor rows per family (M7), so that section J has rows to judge. Paired rows stay private.
4. The capture tests with real families loading and unloading (E0a). Phase 4 makes loads and unloads far more
   frequent than today.
5. **New row:** the memory of one idle engine process with no model, on each kind of card.
6. **New row:** this engine busy beside another busy engine on one card, with one interactive call meanwhile.
   The kit's two-engine test is the starting point.
7. **New row:** the time from a forced exit to the first answer and to full residency, per executor setting
   (the fault bar of [00_plan.md](00_plan.md), B9). Rows that pair the two executors stay private.

## M. Phases

Each phase is one batch of lanes and one test wave. A phase starts only when the one before it has passed its
exit check. None starts before 0.8.0 is tagged, except phase 0.

| Phase | Work | Exit check |
|---|---|---|
| **0 Contract and rows** | the `op.vision.v1` proto and task catalogue as a reviewed draft, the conformance kit and a fake engine, the stage B rows of section L | the draft is accepted by the sessions of the waiting apps. The fake passes the kit. The rows are in the baseline file |
| **1 The front** | named clients, TLS, the four classes with the client as fairness key, the retry-hint admission, per-client limits and metrics, layer 1 under sign-in, an engine-only install tier | no call passes without a secret. With a bulk client at 32 in flight, an interactive client's p95 for one photo stays within the bar set from the phase 0 row. The product's own rows are not slower beyond the spread |
| **2 Tasks that exist** | `Detect`, `Pose`, `Faces`, `Text` with boxes and batches, `Plates`, the embed methods, `Score`, `Analyze`, the capabilities answer. The product routes call layer 2 | each method's goldens equal the product route's answers. A documents app reads a crowded page in one call. A camera clip app's side-by-side run passes its own bar. Contract hooks green |
| **3 The whole family** | `Classify`, `Oriented`, `Segment` on top of plan 34's routes, uploads for every YOLO26 task, `SegmentPrompt`, `AnalyzeVideo` with clips as bytes | an uploaded model of each task answers by class name on a card. The segmenter's memory is on the ledger |
| **4 Policy in the engine, the lease** | section E, then the lease client and the demand report of section H. The Python policy modules deleted | on the 12 GB card: the product's ingest and a second tenant's bulk work both finish, an interactive call stays within its bar, idle memory is returned within the stated time. No golden moved |
| **5 More than one engine** | the address list, routing by capabilities, a second card, then the second-host overlay | the reference set finishes sooner on two cards with equal answer digests. An engine that goes away loses no job |
| **6 No GPU** | the remote-engine recipe and its docs. The CPU service only on the owner's word | an app container with no card passes the conformance kit against a remote engine |

Not in these phases: the combined engine build (section H), live streams, tracking across files, image-to-image
models, uploads of other model kinds.

## N. Risks

| Risk | Response |
|---|---|
| Sharing slows the photo library | the product API is a client like any other, and the phase 1 exit check measures its rows |
| The contract freezes while the engine still changes | `v1` only adds. The kit and the fake come first. Waiting apps review the draft in phase 0 |
| Policy in the engine evicts a model ingest needs | pinned models, minimum residency, never a model with calls in flight, and the capture tests before the phase |
| A load or unload beside a graph capture gives a wrong answer with no error | the lock and its source test exist. Plan 34's E0a runs the direct case with real families before phase 4 |
| One sticky fault stops every caller | true today inside one engine. The fault bar is measured with several clients connected |
| The memory charge is wrong, so leases are wrong | E0c corrects the charge before phase 4 |
| TensorRT engines per card slow down adding a card | the executor rule may leave families on our kernels. Where TensorRT stays, the engine build is part of adding a card |
| Layer 1 is used to bypass limits | it sits behind the same clients, classes and limits |
| Other apps' vectors are in another space | one image space per engine, named in every answer. A caller re-embeds on a switch |
| The side-car segmenter stays outside the ledger | phase 3 books it. Until then its task is listed as "outside the budget" in the capabilities |

## O. Owner decisions

| # | Decision | Recommendation |
|---|---|---|
| Q1 | The contract in three layers. Other apps use layers 1 and 2 only | Yes |
| Q2 | Layer 2 is written once, in the engine's front in Rust, and the product routes call it | Yes |
| Q3 | Once ingest calls `Analyze`, the KServe plan encoding is deleted | Yes, in the same change |
| Q4 | Load on demand, idle unload and make room move into the engine. This reverses "policy stays in Python" | Yes |
| Q5 | The executor rule of section J and its tolerance | 10 percent of the full plan's wall time, per kind of card, applied only to measured rows |
| Q6 | The wall-time bar of section I as the acceptance measure | Yes |
| Q7 | Named clients with secret files on the engine, with the product API as one client | Yes |
| Q8 | The engine serves two major versions of its contract for one release | Yes, for the engine contract only. The product API keeps "no compatibility layer" |
| Q9 | A machine with no GPU | A remote engine first. A CPU service on an established runtime only if asked for |
| Q10 | Uploads for every YOLO26 task | Yes, each as its route lands |
| Q11 | The queue class names `live`, `interactive`, `bulk`, `backfill` | Yes, renamed with no old name kept |
| Q12 | The order of the phases, with phase 0 allowed during the freeze | As listed |
