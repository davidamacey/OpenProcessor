# OpenProcessor: Vision and Goals

This document is the canonical statement of what OpenProcessor is for, what
each release delivers (v0.8.0 is the current release), and the
standards the codebase is held to.
It exists so that anyone — human or AI agent — working in this repository
can orient quickly: `CLAUDE.md` and `README.md` both link here rather than
restating it.

## The user's job (read this first)

A user loads images and runs an existing detector that finds the objects
(cars, people, products). The detector does not know the classes the user
cares about: make and model, species, defect type. The user labels the data
the way they want, in their own class scheme, and the app makes that fast:

1. Embeddings group similar objects into clusters, so one decision labels
   a whole group instead of one box at a time.
2. The user labels a cluster with a class (new classes are created by
   name), moves or excludes the outliers, and fixes boxes; review queues
   and the map (GPS) help find what is left.
3. Optionally, the assist loop has a VLM label the mini-clusters, and the
   user checks and corrects its output.
4. The labelled dataset is exported and a new model is trained on the
   user's classes, then promoted and served.

Every screen and route is judged by whether it makes this loop faster and
clearer. A feature that does not serve it needs a reason.

## The core mission

OpenProcessor is a public, generic backend for computer-vision dataset
curation and training that works for **any image domain** — vehicles,
medical imaging, biology, wildlife, industrial inspection, or anything
else — not hardcoded to one use case. It is not a demo or a proof of
concept: it is meant to be a professional, production-capable application,
released together with its frontend, **Cropwright**, as a matched pair.

The full pipeline, end to end:

```text
ingest → primary detection → region stage (SAM3 + VLM, one-or-many
boxes per item) → embedding + clustering → human/AI review and labeling
→ import existing labeled datasets → export → train (YOLO26) → bake-off
→ promote back into production
```

Every stage is designed to be reused across domains by *configuring* it
(detection profiles, prompt packs, class registries) rather than by
forking the code per domain.

**Explicit owner scope decision:** the full feature set below was
deliberately *not* trimmed to ship faster. Nothing here is a stretch goal.

## What "done" means

The scope below was set for 0.6.0 and still holds; 0.7.0 added the photo library and moved the record
to PostgreSQL, and 0.8.0 moved the GPU work to a native engine (see "What 0.7.0 delivered" and "What 0.8.0 delivers").

- **Multiple isolated projects.** Each project is its own dataset
  workspace — its own indexes, its own directories, its own class
  registry — with real isolation enforced at the storage layer, not just
  convention.
- **Editable prompt packs.** What the vision-language model is told to
  look for and how to answer is data, not code — editable per project,
  versioned, and revertible.
- **Editable region profiles.** Detection/segmentation configuration
  (which models, thresholds, and heuristics define "a region of interest
  inside this item") is likewise data, not code.
- **One-or-many regions per item.** An item can have zero, one, or many
  detected sub-regions (e.g. a vehicle crop with four wheels, each
  independently found, verified, embedded, clustered, and labeled) — not
  an assumption baked in that every item has exactly one region.
- **Configurable keyboard shortcuts**, per project, for the review UI.
- **Selectable AI labeling model.** Which vision-language model performs
  labeling is a runtime choice (local or remote endpoint), not a
  hardcoded dependency.
- **Import existing labeled datasets** (YOLO, COCO, or this project's own
  prior export format) into a project, with classes mapped **by name,
  never by index** — a dataset's class order is never trusted across a
  boundary.
- **Combine multiple projects** into a new one, preserving source data
  and resolving class-name conflicts explicitly.
- **A one-line installer** that gets a working stack running with no git
  clone, no local image build, and no host Python required.
- **Full documentation** covering every feature above, current as of the
  release — not aspirational.
- **Tested end to end**, including a public, reproducible example (a
  car-photo dataset where the primary detector finds vehicles and the
  region stage finds wheels) that proves the whole pipeline works on data
  anyone can download, not just on private fixtures.

## Why this matters

A fast, correct backend and a genuinely good, domain-agnostic labeling GUI,
released together, is something that does not otherwise exist. The value
of OpenProcessor is that combination — not the backend alone, and not a
generic labeling tool alone. Backend work here is not happening in a
vacuum: every wire contract is frozen and documented specifically so
Cropwright (the frontend) can consume it whenever its own development
session is active, and the whole system is built to be a stable foundation
for the GPU/inference performance optimization work that follows the
release.

## The standards this codebase is held to

- **The backend stands on its own.** It must work correctly as an
  inference engine and API by itself — it does not depend on the frontend
  existing or being complete to be correct, tested, or useful.
- **No skipped or missed bugs, but no wasted scrutiny either.** Every
  change gets the review depth its actual risk warrants: destructive
  operations, concurrency, cross-project isolation, and security-sensitive
  surfaces (secrets, external network calls) get real adversarial review;
  read-only or low-risk surfaces do not need the same weight.
- **No dead code, no duplicate logic, no routes left running in
  parallel with their replacement.** When something is superseded, the
  old version is deleted in the same change, not left "just in case."
  There is no backwards-compatibility layer in this project by design —
  no shims, no migrations, no deprecated-but-still-served endpoints.
- **Class identity is the name, never the raw index**, at every boundary
  a dataset crosses: import, combine, export, train, promote, and
  cross-project model sharing.
- **Fail-closed, not fail-open.** An unbound project, a stale registry, or
  an ambiguous state refuses the operation; it never silently guesses or
  falls back to a default that could leak data across a boundary.
- **Every wave of work is merged incrementally**, with its own gate
  (automated tests, linting, contract-sync checks) and — for anything
  touching data integrity, isolation, or security — an independent review
  before it lands, not batched into one release-day merge.

## What 0.7.0 delivered

0.7.0 turned OpenProcessor into a photo library and a curation workspace on one engine.
`CHANGELOG.md` has the full list.

- **Foundation.** PostgreSQL 18 (pgvector and VectorChord) is the record: projects, classes, items,
  vectors, recognised text, configs, jobs and events. Every long job runs on Celery and Valkey. The
  API is a stateless Rust front on port 4603 in front of the FastAPI app, and runs as N replicas.
  OpenSearch is gone.
- **One engine.** A native Rust frame engine decodes each photo once on the GPU and runs detection,
  faces, OCR and embeddings from that frame.
- **The photo library in Cropwright.** Timeline, albums, map, people, memories, search by meaning,
  video, print products, sharing, accounts and backup, beside the labelling workflow: one Workspace
  over one shared filter, served next steps, label operations with undo, the image editor,
  near-duplicates and training cohorts.
- **The detector's class as a machine label** at ingest, so items are named and still clustered
  and reviewed.

Decided by the owner for this release:

- **No in-place upgrade from 0.6.x.** 0.7.0 is a new build; a 0.6.0 installation moves its work by
  exporting and importing labelled datasets, and the installer refuses to upgrade it.
- **Accounts and sign-in, no internet hardening.** The API asks who is calling on every route
  but the public ones. It still stays unpublished beyond loopback, a LAN or a private network.
- **A trained model is kept when a photo of its training set is erased later,** and so is
  the copy of that photo the model saw; the erase dialog says how many stay and in which
  projects.

## What 0.8.0 delivers

v0.8.0 moves the media path to native Rust: each network runs on a TensorRT engine built on the
install's card or, where none is current, on our own GPU kernels, with no separate model server and no PyTorch in a
serving image. The `video` tier still runs the DeepStream engine. The release notes are
[`releases/v0.8.0.md`](releases/v0.8.0.md); the upgrade from 0.7.0 is
[`releases/upgrade_0.7.0_to_0.8.0.md`](releases/upgrade_0.7.0_to_0.8.0.md). The plan it followed is
[`design/v080_rust/00_plan.md`](design/v080_rust/00_plan.md).

- **One native engine.** Every model except the optional segmenter and VLM (detectors, faces, OCR, embeddings,
  the plate reader) runs inside the engine, FP16 by default, from a frame that stays on the GPU, on TensorRT engines or on
  kernel runtimes of its own.
- **The user's job, with less friction.** A project runs only the stages it needs (processing choice and
  presets), an administrator adds a detector from a page and uses it on photos in a project and the library (videos keep the default detector in 0.8.0),
  and the labelling workspace has box and face filters served by the backend.
- **Settings in the app.** Sign-in, email, phones, video and export settings are server settings, feature
  switches are per project, and `.env` is a short starter file; secrets are files.
- **A clean API.** One prefix, no `/v1` twins, no `GET /health`, no legacy request flags (breaking; listed in
  the upgrade notes).

Left for after the tag: deleting the DeepStream path, the video gate and the tracker default decision, and
following a vehicle across photos and video.

Not shipped in any release:

- **The 1M-image scale step.** The scale ladder is a goal, not a claim.
- **The iPhone and Android apps.** They are in development; the server side of phone backup shipped
  in 0.7.0.
- A technical white paper and additional domain showcases beyond the car-to-wheel example. The white
  paper draft is [`WHITEPAPER.md`](WHITEPAPER.md); its measurements are from the 0.6 architecture.

## Where to look for more detail

- `docs/CURATION.md` — the curation subsystem's user-facing feature guide.
- `docs/ARCHITECTURE.md` — component map and system design.
- `docs/design/curation_design_rationale.md` — why the curation subsystem
  is built the way it is.
- `docs/design/curation_api_contract.md` — the full route and wire-model
  reference.
