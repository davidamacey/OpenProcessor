# CLAUDE.md

This file guides AI coding agents working in this repository: what it is,
where things live, and the commands and rules that matter.

## IMPORTANT: Read the project vision first

Before making design decisions or judgment calls, read
[`docs/VISION_AND_GOALS.md`](docs/VISION_AND_GOALS.md): the user's job the app
serves (an existing detector finds the objects; the user labels them in their own
classes, cluster by cluster, then trains a model), the release scope and where
the next release stands, and the standards the code is held to (no dead code, no
compatibility shims, fail-closed isolation, class identity by name never index,
review depth matched to real risk). For the work still to do, read the plan of
the next release,
[`docs/design/v080_rust/00_plan.md`](docs/design/v080_rust/00_plan.md).

## IMPORTANT: Python Environment

**Call the venv binaries directly. Never `source` the venv.**

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/pre-commit run --all-files
.venv/bin/pre-commit run ruff --all-files
.venv/bin/pre-commit run mypy --all-files
```

- Correct: `.venv/bin/python scripts/validation/render_visual_results.py`
- Wrong: `source .venv/bin/activate && python ...` (some harnesses flag it)
- Wrong: bare `python` or `python3` (system Python, missing dependencies)

A fresh clone sets up in the order of "Set up a development checkout" in CONTRIBUTING.md (system packages, the
venv with CPU torch and `requirements-test.txt`, `npm ci` in `frontend/` and `docs-site/`, the Rust toolchain from
`engine/rust-toolchain.toml` and the cargo tools, `pre-commit install`, then the offline and native checks). Do not add
`requirements.txt` (its `faiss-gpu-cu12` breaks `faiss-cpu`). The offline suite needs no Docker
and no GPU: `.venv/bin/python -m pytest tests/ -q --no-cov -m 'not live and not families and not db and not native and not differential'`.

## Project overview

OpenProcessor is a backend for computer-vision dataset curation and training
with a fast inference API on the native Rust frame engine underneath. Port 4603 is the Rust
front (`api`, `engine/crates/op_server`): it answers `/live` and `/metrics/front` and
forwards every other request to the FastAPI app (`api-py`, not published).

- **Inference API** (`/detect`, `/faces`, `/persons`, `/embed`, `/search`,
  `/ingest`, `/ocr`, `/analyze`, `/query`, `/models`, `/ready`,
  `/jobs`): YOLO11 and YOLO26 detection, SCRFD + ArcFace faces, MobileCLIP
  embeddings, PP-OCRv6.
- **Curation subsystem** (`/curation`): isolated projects,
  ingest, a region stage producing one or many boxes per item, VLM labeling,
  review, dataset import, combine, export, training and promotion. Cropwright
  is the separate frontend.

## Repository layout

| Path | What is there |
|---|---|
| `src/main.py`, `src/app/` | `main.py` builds the `app` that `uvicorn src.main:app` serves; `app/` holds `factory.py` (`create_app`, middleware, router mounting), `lifespan.py`, `resources.py` |
| `src/core/` | App-wide plumbing: CORS, dependencies, error handlers, logging, metrics, request origin, upload limits |
| `src/routers/` | Core routers; `src/routers/curation/` holds the curation routers (thin HTTP adapters) |
| `src/services/` | Logic with no FastAPI dependency: `curation/`, `config_store/`, `projects/`, `labeling/` (VLM), `detection/`, `training/` |
| `src/clients/` | the frame engine, the object store (`storage/`), the task queue, ExifTool, the PE encoder |
| `src/db/` | PostgreSQL control plane: SQLAlchemy models, Alembic migrations (`migrations/versions/`), repositories (`repos/`), the session helpers `project_tx` and `deployment_tx` (`session.py`) |
| `src/tasks/` | Celery app, the task modules (one per job family), the beat schedule and the reaper; routes for them are in `src/config/task_routes/` |
| `src/config/` | `CurationConfig`, `DetectionProfile`, `RegionStatus`, project records and context, job kinds, task routes, retired-env guard |
| `src/domain/` | Pure rules and field vocabularies shared by clients and services (`region_boxes`, `history`, `embedding_state`, `item_text`, `audit_math`, `ingest_class_sources`); imports only `config` and `utils` |
| `src/schemas/` | Wire models (`curation/`, `bakeoff/`, `embed`, `ingest`, ...); routers and services import them, they import neither |
| `engine/` | The Rust and GPU side. `engine/Cargo.toml` is the workspace root (with `Cargo.lock`, `rust-toolchain.toml`, `deny.toml`, `clippy.toml`, `rustfmt.toml`); every Rust crate lives in `engine/crates/<crate>/`; `engine/video_engine/` is the C++ video engine (CMake, built by `docker/video-engine/Dockerfile`, not a Cargo crate). Native frame engine crates: `gpu_frame` (general GPU parts), `frame_engine` (product part); `engine/crates/frame_engine/kernels/*.cu` is the one copy of the CUDA kernel sources, read by this Rust engine. Gates: `cargo fmt/clippy/test/deny` hooks scoped to `^engine/`, CI job `native` |
| `engine/crates/` server crates | The backend in Rust (plan `docs/design/v070_rebuild/18a_backend_rust_port_slices.md`), built slice by slice: `op_config` (the `Env` settings helper, `retired`: the refusal of the variables in `contracts/json/retired_env.json`, the TLS provider install), `op_local_file` (the key rule, the canonical-prefix resolve and the content claim the server and the frame engine share), `op_storage` (the object store over local disk and S3, the derived-file cache), `op_media` (the ExifTool reader), `op_engine_client` (the frame engine's protocol client), `op_ingest` (the upload receiver and the ingest pipeline, mounted in the front by `op_api`; the Rust PostgreSQL client and job runner are parked on the branch `parked/rust-jobs-db`, Celery runs every job), `op_api` (the front on the API port: owned routes in `routes.rs`, `middleware`, `cors`, `errors`, `health`, `metrics`, `forward` to the Python API, `serve`), `op_server` (binary `op-server`: roles `api` and `health`), `op_upload_loadgen`. Allowed dependencies between crates: `CRATE_DEPENDENCIES` in `scripts/codegen/check_layering.py` (`--crates`) |
| `frontend/` | Cropwright, the Svelte 5 web app (the photo library and the project screens); built into the `cropwright` image |
| `scripts/curation/` | Worker entry points, ingest walkers, import client, backfills, `bakeoff/` |
| `scripts/` | `setup.sh`, `lib/` (shell libraries, VLM catalog reader), `release/`, `codegen/`, `datasets/`, `docs/`, `examples/`, `bench/`, `research/`, `validation/` |
| `openprocessor`, `setup-openprocessor.sh` | Management CLI and the one-line installer (both bash) |
| `models/` | Model repository the frame engine mounts read-only at `/models` (`<name>/<version>/model.safetensors` and `model.json`; fetched and verified at install, not committed) |
| `export/` | Model export scripts, see [export/README.md](export/README.md) |
| `docker/` | Side-car images: `segmenter/`, `trainer/`, `test/` (live harness), plus `bench/` and `buildlib/`; the root `Dockerfile` holds the `runtime-base`, `ml-base`, `api`, `export`, `ml` (the bake-off evaluator and the ML workers), `segmenter`, `trainer`, `render` and `weights` targets; `op-server/` builds the Rust server image (service `api`) |
| `clients/python/` | `openprocessor-vision`, the Python client of the image engine's `op.vision.v1beta1` service; its generated stubs come from `scripts/codegen/vision_client_stubs.py`; tests in `tests/vision_client/` |
| `contracts/` | Generated OpenAPI and TypeScript/JSON wire contracts. Do not hand-edit |
| `examples/` | Region profiles, prompt packs, bake-off profiles, the VLM catalog (`vlm/catalog.tsv`) |
| `tests/` | Offline pytest suite; `tests/live/` needs the live harness |
| `docs/`, `docs-site/` | Markdown docs; Docusaurus site |

## Services and compose

`docker-compose.yml` is deploy-safe on its own: no `build:` blocks and no
source mounts. `deploy/compose/docker-compose.dev.yml` adds local builds and hot-reload mounts
for a checkout. The Makefile, `scripts/setup.sh` and the `openprocessor` CLI
add the dev overlay automatically when `src/main.py` exists next to the compose
file. `deploy/compose/docker-compose.gpu-arbiter.yml` is an opt-in overlay that adds the
one-process `gpu-arbiter-worker`, the only service that mounts the Docker
socket (read its header first). `deploy/compose/docker-compose.pgbouncer.yml` is an opt-in
connection pooler for PostgreSQL.

| Service | Profile | Port | Role |
|---|---|---|---|
| `frame-engine` | none | 4613 metrics (gRPC internal) | Decodes each photo once on the GPU and runs every model branch from that frame; mounts the model repository read-only at `/models` and serves every model itself over gRPC 8001 (`engine/crates/frame_engine/`; every model loads on first use; `OP_MODEL_PRELOAD` names what is warm at start; idle unload `OP_MODEL_IDLE_UNLOAD_S`); runs on `FRAME_ENGINE_GPU_ID`; ingest answers 503 `engine_unavailable` while it is down |
| `video-engine-0`, `video-engine-1` | `video`, `video-second-gpu` | 4618, 4619 metrics (gRPC 50051 internal) | Analyses many videos at once on one card (`engine/video_engine/`, C++ on DeepStream 9.2): NVDEC decode, detector and faces on TensorRT, tracker, GPU JPEG stills, gRPC stream per video. Image built locally from a checkout, never pulled or pushed (`docker/video-engine/README.md`); builds its TensorRT engines on first start. Stays until the native video path passes its gate; the frame engine already holds the native video code, not yet the default |
| `api` | none | 4603 | Scale layout: the Rust front (`op-server api`): answers the routes ported to Rust (`/live`, its own metrics on `/metrics/front`; `/metrics` is the Python API's and is forwarded), forwards every other request, bodies and event streams included, to `api-py`. Home layout: the combined container (see "Layouts" below) |
| `api-py` | none (scale) | | Scale layout: the Python FastAPI app behind the front, port 4613 inside the compose network, not published; `docker compose exec`, the CLI's Python commands and the dev source mounts address this service. On home it is a member of `api` (and an alias of it) |
| `postgres`, `valkey` | none | | PostgreSQL 18 (projects, classes, items and vectors, recognised text, configs, jobs, events, spaces, partitions) and the Valkey 9 task broker; internal only, passwords from `secrets/` |
| `db-migrate` | none | | One-shot: Alembic upgrade; `api` and every worker wait for it |
| `phone-ingest-worker` | none | | Celery worker for the `phone_ingest` queue: the `phone_upload_process` job, one drain per library, which analyses the uploads a phone has handed over (the upload hook only keeps the bytes); needs `frame-engine` |
| `jobs-worker`, `interactive-worker`, `periodic-worker`, `open-vocab-worker`, `jobs-beat` | none (scale) | | Celery workers for the `jobs`, `interactive` (label operations a person waits on), `periodic` and `open_vocab` queues, and the beat scheduler (one replica) |
| `library-worker`, `library-scan-worker` | none | | Celery workers for a library's jobs: `library` (memories, people, places, prints, send, erasure) and `library_scan` (source scan, metadata scan, health check, path repair); the scans have their own worker so a long scan never holds the short jobs |
| `media-remux-worker`, `media-transcode-worker`, `media-analyse-worker` | none | | Celery workers for the `media_remux`, `media_transcode` and `media_analyse` queues (concurrency `OP_MEDIA_REMUX_CONCURRENCY`, `OP_MEDIA_TRANSCODE_CONCURRENCY`, `OP_MEDIA_ANALYSE_CONCURRENCY`) |
| `volumes-init` | none | | One-shot: makes the `projects`, `training_runs` and `landing` folders in the state and store volumes before any service mounts them |
| `backup-worker` | none | | The one runner of backups and restores (queue `backup`); its own container on both layouts, the only one that mounts the database owner and superuser passwords and the backup repository secrets |
| `curation-detection-worker`, `curation-vlm-worker` | `curation` (scale) | | Region cascade and VLM loop stream workers; replicas share projects through claims in PostgreSQL |
| `curation-probe-worker` | `curation` | | Celery worker for the `gpu_probe` queue, one task at a time |
| `curation-auto-label-worker`, `curation-assist-loop-worker`, `cluster-worker` | `curation` (scale) | | Celery workers for the `autolabel`, `assist_loop` and `cluster` queues |
| `model-export` | `setup` | | One-shot conversion toolchain (the converters in `export/weights/`, the weight installer, PyTorch and the ONNX tools; ModelOpt only for the DeepStream video tier); `models install`, `export` and the `make` export targets run it; never started by `up` |
| `engine-build` | `setup` | | One-shot, same image as `model-export`: builds the TensorRT engines the frame engine's settings need, on its card, into `models/<name>/<version>/trt/<key>/`; `openprocessor models engines` runs it; never started by `up` |
| `model-export-worker` | `export` | | Celery worker (queue `gpu_export`) that converts the checkpoints (YOLO26, YOLO11, YOLOv8, YOLOv5u and original YOLOv5 `.pt`, or ONNX) the API queues for `POST /models/upload` and `POST /models/{model_name}/export`; the routes answer 503 while it is down |
| `curation-evaluator` | `evaluator` | | Bake-off runner (queue `gpu_eval`), on demand (`./openprocessor curation up curation-evaluator`) |
| `segmenter` | `segmenter` | 4611 | Region proposals from a text prompt |
| `vlm` | `vlm` | 4612 | Local vLLM serving a catalog model |
| `curation-trainer`, `curation-mlflow` | `training` | 4609 (MLflow) | Training jobs (queue `gpu_train`), tracking |
| Prometheus, Grafana, Loki, Alloy, DCGM, node exporter, Valkey exporter, Flower | `monitoring` | 4604, 4605, 4606, 4610, 4615 (Flower) | Opt in: `make up-monitoring` |
| `cropwright` | `cropwright` | 5184 | Static Cropwright frontend (nginx), https when a certificate is mounted |
| `library-render` | `render` | | Celery worker (queue `media_render`) that renders memory slideshows to MP4 (`docker/library-render/`) |
| `s3-local` (with `s3-local-init`, `s3-local-setup`) | `s3local` | 4614 (`S3_LOCAL_PORT`) | Opt in with `--storage local-s3`: the local S3 server that holds the product's own files |

**Tiers.** The installer's `--tiers` (`OP_TIERS`, written to `.env`) picks the compose profiles. The photo
library alone is `core,cropwright,render` (no `curation`, `vlm`, `segmenter`, `trainer`; `cropwright` and
`render` imply `core` only); `curation,vlm,trainer` added by a second installer run turn the project side on
with no re-ingest. `engine` is chosen alone: the image engine with no database, accounts or web page
(`deploy/compose/docker-compose.engine-only.yml`, `scripts/lib/engine_tier.sh`); other apps sign in to it with
a client made by `openprocessor engine-clients` (`scripts/lib/cli_engine_clients.sh`), and
`clients/python` is their Python package ([guide](docs-site/docs/guides/use-the-engine-from-another-app.mdx)).
With the project tiers off a workspace create answers 409 `project_tiers_off`. Model
downloads (hub cache, vLLM cache, source weights) live in `OP_MODEL_CACHE_DIR` (`--model-cache DIR`, default
`./cache`); engines (`./models`) and data stay per install. See "Library, projects, or both" in
[INSTALLATION.md](INSTALLATION.md#library-projects-or-both).

**Layouts.** `OP_LAYOUT` (`--layout auto|home|scale`; a fresh install is `home`; `./openprocessor layout set`
changes it) chooses the packaging; the footprint chooses sizes. `docker-compose.yml` is `scale`: one container
per queue (19 always on with the default tiers). `deploy/compose/docker-compose.home.yml`, added by `compose_file_args` on home,
makes `api` the combined container (8 always on: `postgres`, `valkey`, `backup-verify-db`, `frame-engine`, `api`,
`backup-worker`, `cropwright`, `phone-upload`): the image `openprocessor` under s6-overlay (`entrypoint /init`)
runs the members `front`, `api-py`, `worker`, `worker-fast`, `beat` and, with the curation tier,
`curation-detection` and `curation-vlm` (definitions in `docker/app/s6-rc.d/`). The one-queue workers, `api-py`,
`jobs-beat` and the stream workers move into the profiles `split-workers` and `split-app` and do not start. The
combined container does not mount the database owner or superuser passwords or the backup secrets
(`backup-worker` keeps them). Never name a split service on a command line in CLI or script code: use
`compose_python_service`, `dc_py_exec` and `dc_py_run` (`scripts/lib/compose_files.sh`); a guard test fails on a
literal. PgBouncer is refused on home.

GPU placement comes from `.env` (`FRAME_ENGINE_GPU_ID`, `API_GPU_ID`,
`SEGMENTER_GPU_ID`, `EVALUATOR_GPU_ID`, `VLM_GPU_ID`); the compose files pin no
GPU. The compose project name is `COMPOSE_PROJECT_NAME` (default
`openprocessor`). From a git worktree always pass `-p <name>` so you do not
act on a live stack with the default name. A worktree has no `secrets/`, so Docker would create
root-owned empty folders there: set `OP_SECRETS_DIR` to the main checkout's `secrets` folder
(every compose secret mount reads it; default `./secrets`).

## Commands

```bash
make up                  # core stack (frame engine + API + PostgreSQL)
make up-monitoring       # core plus monitoring
make down
make logs-api            # the front and the Python API
make restart-api         # scale: restarts api-py; route/endpoint changes need it (home: use ./openprocessor reload api-py)
make status              # health of all services
make curation-up         # start the curation workers
make test                # pytest suite
make contracts           # regenerate contracts/ after an API or wire change
make contracts-check
make models-list         # model states
make help                # every target
```

The management CLI works in a checkout (`./openprocessor`, or the shim
`./scripts/openprocessor.sh`) and in an installed directory. Subcommands:
`start`, `stop`, `restart [service]`, `logs [service] [-f]`, `status`,
`health`, `models [status|install [--only GROUP]|repair]`, `export`,
`download`, `profile`, `test`, `curation [up|down|logs|status]`, `network [status|lan [--address IPV4] [--url URL]|local]`, `engine-clients list|add NAME [--class CLASS] [--in-flight N] [--mount PATH]|rotate NAME|remove NAME|check NAME|publish [--address IPV4]|unpublish`, `backup init|now|list|verify|restore|target|recovery-sheet|maintenance`, `faces purge [--dry-run|--yes]`,
`ocr purge [--dry-run|--yes]`, `user list|disable|enable|setup-link|reset-link|service-keys [--rotate] [--service NAME]`, `plate-text purge --project SLUG [--dry-run|--yes]`, `clean`, `update`, `sample coco [--full]`, `config show|image SERVICE TAG|workers [N]`, `gpu plan`,
`vlm list|status|use <id>|apply|probe|key set <slug>`, `train-mode on|off`, `storage move --to s3://<bucket>`, `quarantine on|off|status`,
`upgrade`, `repair`, `uninstall`, `setup`, `version`. `profile`, `test`
and `setup` need a checkout. Benchmarks run through the `make bench-*`
targets. Details:
[INSTALLATION.md](INSTALLATION.md#the-openprocessor-cli).

Python source is mounted into `api-py` (on home, into `api`) in a checkout, so most edits are live;
after route changes restart `api-py`. On home, `./openprocessor reload api-py` (or `worker`, `worker-fast`,
`beat`, `front`, `curation-detection`, `curation-vlm`) restarts only that process inside `api` and applies code
edits, never a changed `.env` or mount; `./openprocessor restart api` recreates the whole container (all members
stop in order, up to 260 s). A task edit needs `reload worker` (or `worker-fast`). Rebuild images only when a Dockerfile or
`requirements.txt` changes.

## Core API shape

Coordinates are normalized `0.0-1.0`. A face `box` is a flat `[x1, y1, x2, y2]`
list and its landmarks a flat list of 10 floats; the embeddings come in a
separate list, one per face (`FaceRecognizeResponse` in
`src/routers/faces.py`):

```json
{
  "num_faces": 1,
  "faces": [
    {
      "box": [0.30, 0.10, 0.50, 0.40],
      "landmarks": [0.35, 0.20, 0.45, 0.20, 0.40, 0.28, 0.36, 0.35, 0.44, 0.35],
      "score": 0.98,
      "quality": 0.91
    }
  ],
  "embeddings": [[0.012, -0.034, ...]],
  "status": "success",
  "total_time_ms": 18.3
}
```

`POST /search/text` takes `text` and `top_k` as query parameters, not a JSON
body. The core route list is in [README.md](README.md#api-endpoints).

## Curation subsystem: rules that matter when editing

- **Projects.** Every curation route is `/curation/projects/{project}/...`.
  A project owns its rows in the record store (PostgreSQL), its directories and
  its class registry; it owns no search index. Code reads names through the
  bound project (`src/config/project_context.py`), never through a constant.
  A script binds a project with
  `--project` (default `$OP_CURATION_PROJECT`, else `default`).
- **Regions are lists.** `region_boxes` is a nested list per item; one region
  is a list of one. Box elements have fixed keys (`box_id`, `bbox_norm`, `state`,
  `score`, `detector`, `text*`, `cluster_*`). Writes go through
  `src/domain/region_boxes.py` and the claim log. Per-box vectors
  live in the vector tables. `tests/test_no_legacy_region_scalars.py`
  guards against single-box scalar fields.
- **Lock rule.** Automated writers never overwrite a human- or
  import-validated class or box, or an item in the frozen test holdout: a
  person's decision is a claim and a machine write is a machine result, so the
  fold keeps the claim (`src/domain/fold_locks.py`; the SQL twin for re-runs is
  `src/db/queries/rerun_locks.py`). Write through the record's repositories, not a blind
  update.
- **A folder file edited in place is the same photo.** Ingest refreshes the present
  photo at the file's key (same `photo_key` and `image_id`, derived data computed
  again) when the file shows an edit; bit rot, a video and two photos on one key are
  refused. Rules in `src/domain/photo_refresh.py`, plan in
  `docs/design/changed_file_same_photo_plan.md`; `scripts/curation/repair_same_path_photos.py`
  repairs legacy duplicates.
- **Jobs and Celery.** A job is a row in the `jobs` table (`src/db/repos/jobs.py`)
  run by a Celery worker; the cross-process claim is the fenced claim of that row
  or a Postgres advisory lock (`src/config/advisory_locks.py`), never a file lock:
  `scripts/codegen/check_file_locks.py` fails on any. Rules for a task:
  routes live in `src/config/task_routes/` and a task decorator never sets `queue=`;
  no I/O in `worker_process_init`; never call `revoke` (cancel and pause are database
  writes that a worker reads when it claims a message); restart the worker after a
  task edit (it keeps the old module); one Alembic head
  (`tests/db/test_migrations.py`); every project query runs inside `project_tx`, which
  sets the row-level-security scope.
- **Everything is in PostgreSQL.** Projects, classes, config documents and
  activations, settings, events, jobs, embedding spaces, cluster partitions,
  near-duplicate groups, the auto-label loop record, items, vectors and
  recognised text are rows. There is no search service. Tables and indexes are
  created and migrated once, by `db-migrate`.
- **Embedding spaces and cluster partitions.** A vector field is named by the
  space registry (`embedding_spaces`), never by a constant. A cluster is a record
  of a versioned partition made by an assigner and carries a stable `cluster_uid`;
  an item or box reads its cluster through the active partition, and a human
  review state on a cluster is never overwritten by a new run.
- **Class identity is the name.** Never carry a raw class index across a
  boundary (import, combine, export, train, promote, model sharing).
- **Config store.** Prompt packs, region profiles and the VLM activation are
  revisioned documents (`src/services/config_store/`). The VLM endpoint
  registry is deployment-wide; activation is per project.
- **Frame engine.** Ingest sends each photo to `frame-engine`, which decodes it once;
  the API never decodes an ingest photo and has no fallback decode. Each photo moves
  on its own to its write, in at most three commit groups; a photo is stored whole or not at
  all; transient failures (`engine_unavailable`, `database_busy`) use no bulk-run attempt.
  A loaded model is unloaded, awaited and then loaded, never reloaded in place.
  Flow, tests and rules: `docs-site/docs/architecture/frame-engine-and-ingest.mdx`.
- **Wire contract.** One serializer (`src/services/curation/wire.py`) maps
  storage to the fixed wire names. After changing a route or model run
  `make contracts` and commit `contracts/` in the same commit; a pre-commit
  hook rejects stale contracts.
- **No dead code or shims.** Delete a superseded route or field in the same
  change. Retired env vars are rejected at startup
  (`src/config/retired_env.py`).
- **Fail closed.** An unbound project, a stale registry or an ambiguous state
  refuses the operation.

## Pre-commit and checks

How code is written here, and which hook runs when:
[`docs/development/code_standards.md`](docs/development/code_standards.md). Read it before you code.

Hooks run on the whole repo, at every handover. A lane runs
`scripts/dev/lane_check.sh [--base <ref>]` (both stages over every file it changed since its base) green before it
hands back. `pre-commit install` sets up four hook types, `pre-merge-commit` included, so `git merge --no-ff` is
checked. The coordinator runs `.venv/bin/pre-commit run --all-files` and
`.venv/bin/pre-commit run --all-files --hook-stage pre-push` on the integration branch after every merge batch and
before any test round; CI runs both on all files. A red whole-repo hook blocks the next wave; never `--no-verify`. Notable
hooks: ruff, mypy (run from the project interpreter), bandit, the ratchets in
`scripts/codegen/` (file size, layering, complexity, broad excepts, process ids,
unused code; baselines in `scripts/codegen/baselines/` only shrink, see
CONTRIBUTING.md), the `noqa` reason check, the naming-leak scan
(`scripts/codegen/check_naming_leaks.py`: no private product or domain names
in the tracked tree) and the contract-drift hooks. Docs are checked against
the code:

```bash
.venv/bin/python scripts/docs/check_docs_vs_code.py            # routes, OP_* vars, links
.venv/bin/python scripts/docs/check_docs_vs_code.py --only README.md
```

Docs may only name routes that exist in `contracts/openapi/curation.json` or
the app, `OP_*` variables read by code, and links that resolve. Plans under
`docs/design/` may name the routes and variables they will add; their links
are still checked.

## Testing

**Hard rule, release testing:** the model cache is frozen from the first release round until the tag. Do not delete
or prune it, do not change models or export-image libraries, and do not edit `export/**` between rounds (it rebuilds
every engine). See [the release checklist](docs/releases/RELEASE_CHECKLIST.md#hard-rule-the-model-cache-does-not-change-during-release-testing).

```bash
.venv/bin/python -m pytest tests/ -q --no-cov -m 'not live and not families and not db and not native and not differential'   # offline suite
.venv/bin/python -m pytest tests/ -q --no-cov -m native   # path-wide; needs the built native engine binary (no GPU)
OP_API=... OP_API_KEY=... OP_TEST_FACE_IMAGES=... .venv/bin/python -m pytest tests/gpu/test_gpu_core_routes.py -q --no-cov -m gpu   # needs the running stack
.venv/bin/python scripts/validation/render_visual_results.py   # annotated images in test_results/
make test-db                                                   # the db tier, -n $(DB_WORKERS) (default 12), then the events_server tests once; needs Docker, no GPU
make gate                                                      # the check of the merged tree (scripts/test/gate.sh); the release runs every tier with scripts/test/round.sh (list: scripts/test/tiers.toml)
make test-seed-server                                          # opt-in: the seed server, in memory (port 4620, compose project op-test-seed); `make test-seed-stop` ends it
make test-seed-warm                                            # build every seed on it, run no test
```

Every test tier, its pytest `-m` expression, its junit file and the CI job that runs it are rows of `scripts/test/tiers.toml`
(the one reader is `scripts/test/tiers.py`); `scripts/test/round.sh` runs each tier once and `scripts/dev/gate_verdict.py` judges the
result. Runners and CI read the expression from there, never copy it.

The seed server (`docker/test/compose.seed.yml`, helper `PYTHONPATH=tests python -m fixtures.seed_server url|status|reset`)
keeps the cached seed databases of the db tier between runs; `make test-db` uses it when it is healthy.
Never run it under the default compose project name. Plan: `docs/design/db_test_speed_plan.md`.

The live write-path harness (`docker/test/compose.yml`, `tests/live/`) runs
under its own compose project name; see
[`docker/test/README.md`](docker/test/README.md). For UI work, open the page in
a browser; type checks do not prove a feature works.

## Configuration

Settings live in `.env` (template `env.template`). The "Curation quick-config"
block lists the keys the curation tiers need. Ports: API 4603,
Prometheus 4604, Grafana 4605, Loki 4606,
MLflow 4609, DCGM 4610, segmenter 4611, VLM 4612, frame engine metrics 4613, local S3 server 4614 (`S3_LOCAL_PORT`), Flower 4615 (`FLOWER_PORT`), docs overlay 4616 (`DOCS_PORT`), phone upload service 4617 (`PHONE_UPLOAD_PORT`), video engine metrics 4618 and 4619 (`VIDEO_ENGINE_0_METRICS_PORT`, `VIDEO_ENGINE_1_METRICS_PORT`), db-tier seed server 4620 (`OP_TEST_SEED_SERVER_PORT`, loopback, opt-in), the engine's signed gRPC port 4620 (`OP_ENGINE_PORT`, off by default; the same default as the seed server), Cropwright 5184. Set `OP_BIND_ADDRESS` to
publish beyond loopback (the installer asks for consent).

Every route except the public ones (probes, docs assets, sign-in) needs a signed-in account
or an API key; see `src/core/auth.py` and `src/routers/_access.py`. This is not hardening for
the open internet: do not expose the API. See [SECURITY.md](SECURITY.md).

## Key documents

- [README.md](README.md), [INSTALLATION.md](INSTALLATION.md)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): components, data model, topology
- [docs/VISION_AND_GOALS.md](docs/VISION_AND_GOALS.md): what the project is for, what 0.7.0 delivered, the standards
- [docs/design/v080_rust/00_plan.md](docs/design/v080_rust/00_plan.md): the plan of the next release, the native Rust media backend (plans, not current behaviour)
- [docs/design/README.md](docs/design/README.md): index of the design docs; the 0.7.0 rebuild plans are in `docs/design/v070_rebuild/`
- [docs/releases/RELEASE_CHECKLIST.md](docs/releases/RELEASE_CHECKLIST.md): how a release is cut, with the local CI parity commands
- [docs/CURATION.md](docs/CURATION.md): curation user guide
- [docs/design/curation_api_contract.md](docs/design/curation_api_contract.md): routes and wire models
- [contracts/README.md](contracts/README.md): generated contracts
- [ATTRIBUTION.md](ATTRIBUTION.md): third-party licensing
