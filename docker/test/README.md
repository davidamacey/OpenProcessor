# Live write-path verification harness

An isolated, disposable Compose stack whose only job is to let the
`tests/live/` suite exercise the curation **write** endpoints against a real
PostgreSQL, a real file protocol, and a real OpenAI-compatible chat endpoint —
without a GPU, without real models, and without being able to touch a production
deployment.

Until this existed, none of the curation write endpoints had ever been run
against a live stack: the offline suite covers them with mocked clients, which
cannot catch a mis-wired env var, a mapping that rejects a real document, a
query that silently matches nothing, or a job file nobody writes.

## Running it

```bash
# From the repo root. (verify-data/ is created and chowned by the
# verify-data-init service; no manual mkdir needed.)
docker compose -p op-live-verify -f docker/test/compose.yml up -d --wait
python -m pytest tests/live -q --no-cov -m live
docker compose -p op-live-verify -f docker/test/compose.yml down -v --remove-orphans
```

The suite wipes and reseeds the harness at the start of every session
(`scripts/curation/seed_live_harness.py --wipe`, run inside the API
container), so runs are repeatable and order-independent across sessions. The
seed writes the record in PostgreSQL; the fixtures count and wait on its rows
through `tests/live/_compose.py:psql` (`psql` as the superuser inside the `postgres`
container: no published port, no password to read). See "Reading the record" in
[tests/live/README.md](../../tests/live/README.md).

The harness database has no volume, but `docker/test/verify-data/store` is a bind mount, so a new
database can meet the project folders of an old one (a project's folder is `store/projects/<lock_key>`
and the key restarts at 1). The seed refuses that: it exits with the stale folder names when
`store/projects` holds files of a project this database does not know. Move `verify-data` aside (or
the named folders) and bring the stack up again; start every harness run on an empty `verify-data`.

`tests/live` is marked `live` and deselected by the default `addopts`, so an
ordinary `pytest tests/` never touches any of this.

## What it starts

| Service | Host port | Role |
|---|---|---|
| `api` | — | this repo's API image, `--workers=1`; no host port (the front is the way in) |
| `front` | 14701 | the Rust front (`op-server api`) in front of `api`: every request of a run crosses the forwarder. It writes the store (`verify-data/store`, the landing folder inside) and reads the sources parent `/data/keys`. Its internal listener (8001, the photo-path calls of Python, `OP_PHOTO_PATH_URL=http://front:8001`) is not published |
| `fake-vlm` | 14704 | ~200-line stdlib OpenAI-compatible chat endpoint |
| `fake-segmenter` | — | stdlib stand-in for the segmenter (`fake_segmenter.py`: fixed wheel-shaped candidates); `OP_SEGMENTER_URL` points every harness process at it, so the harness region profile (no detector, a segmenter prompt) is accepted instead of refused with 422 `no_candidate_source` |
| `frame-engine` | — | the engine's stub pipeline (`engine/crates/frame_engine/src/stub.rs`) on the repository in `verify-data/models`, which `verify-data-init` seeds with the tracked `config.pbtxt` of every model and a promote adds to: it serves the repository calls (index, load, unload, ready, config, statistics) and deterministic tensor answers for every model the tracked configs name (the fused detectors `yolo26_small_trt` and `yolov11_small_trt_end2end` with one box per picture, the PE and MobileCLIP encoders with a vector from the picture's colour layout, `scrfd_10g_bnkps` and `arcface_w600k_r50` with one face, and their uint8 builds); a promoted model answers through the dynamic tensor rules of its `config.pbtxt`. The photo calls follow `docs-site/docs/architecture/frame-engine-and-ingest.mdx` |
| `frame-engine` | — | the native frame engine on its stub pipeline (`op-frame-engine --pipeline stub --stub-decode --stub-mode-file /verify-data/fake_engine_mode`, built from `docker/frame-engine/Dockerfile`), with the API's `OP_FRAME_ENGINE_URL` pointing at it. Its answers follow `engine/crates/frame_engine/src/stub.rs`. A test makes it refuse (`not_ready`, `unavailable`, `overloaded`) and recover with `tests/live/_engine.py` (`engine_refuses`). It proves the protocol, the 503 `engine_unavailable` mapping, the retries and waits of a bulk run, the whole-photo writes, a restart and the write path into PostgreSQL; it does not prove nvJPEG decode, pixels on a GPU, real vectors or the engine's memory budget: those are the GPU tier |
| `jobs-worker`, `periodic-worker`, `backup-worker`, `jobs-beat` | — | the Celery consumers and the one beat (same image, mounts and environment as the API); scale with `--scale jobs-worker=2`. `verify-data-init` writes the two backup secrets an install's `ensure_backup_secrets` makes; the backup place itself is made by `backup init`, which `tests/live/test_live_restore.py` runs in `backup-worker` before it takes its own backup |
| `backup-verify-db` | — | the scratch Postgres a backup verify restores into (same image and command as `postgres`) |
| `export-worker` | — | the `gpu_export` consumer: the export image (the one image with PyTorch and Ultralytics) on the CPU, running `export_consumer.py`. `model_export` is the product's handler whole (restricted load, native conversion verified against PyTorch, placement in `verify-data/models`, load into the engine's stub); `promote` is the real handler with the conversion replaced. It shares `verify-data/pytorch_models` (`/app/pytorch_models`) with `api`, which stages an upload there |
| `assist-loop-worker` | — | the `assist_loop` queue consumer |
| `trainer` | — | the fake `gpu_train` consumer (`fake_trainer.py`) |
| `detection-worker` | — (profile `region-worker`) | the region cascade, bound to one project by a test (`run -d --no-deps detection-worker python -m scripts.curation.worker --continuous --project <slug>`, see `tests/live/test_live_region_text.py`); not in the default stack because it would also work the seeded `default` project's pending items |

Design choices that are not arbitrary:

* **Host ports are in the 147xx band.** Outside 4600–4619 (a real deployment),
  outside the 5xxx band, and outside the ports an older ad-hoc harness used, so
  both can coexist on one machine.
* **The suite refuses a real deployment.** `tests/live/conftest.py`'s first
  fixture refuses to run if the API endpoint is not local or not on a 147xx port.
* **`/var/run/docker.sock` is never mounted.** The GPU arbiter is a no-op in
  this repo and must stay one; `tests/live/test_live_train.py` snapshots
  `docker ps` either side of `POST /train/start` to prove it.
* **`--workers=1`.** Several cancel endpoints and the SSE hub keep in-process
  state; with two workers a cancel POST can land on a different worker than the
  start POST.
* **Everything writable is one bind mount** (`docker/test/verify-data/`, which
  is git-ignored). The registry, exports, job files and state dir are all
  readable from the test process, so assertions check the bytes that were
  actually written rather than the response envelope.

## The front and the folders

The production API port is served by the Rust front (service `api` of the root compose file). The
harness runs the same pair: `front` publishes `VERIFY_API_PORT` (default 14701) and forwards what it does
not answer itself to `api`, which has no host port, so every request crosses the forwarder (streamed
bodies, server-sent events, `x-request-id`). The folder layout is production's: the store is
`verify-data/store` with `landing` inside it (a kept upload is a hard link), read-write in `front` and
`frame-engine` and the whole `verify-data` folder for Python (`OP_STORAGE_URL=file:///verify-data/store`);
`front` and `frame-engine` read `verify-data/images`, `verify-data/archive` and `verify-data/state/projects`
read-only under `/data/keys/source_root`, `/data/keys/archive` and `/data/keys/project_state`.

## The fake VLM

`fake_vlm.py` answers `POST /v1/chat/completions` with a fixed reply chosen by
prompt kind (classification / region verify / region visibility). It exposes a
small control surface for tests: `POST /__control` to change a reply knob,
`GET /__stats` for per-kind call counts, `POST /__reset`.

Two test-only modes serve the auto-label loop's live test (`tests/live/test_live_assist_loop.py`):
`class_cycle` (a list of class names; the n-th image asked about answers the n-th entry, wrapping,
so a sampled cluster shows dissent and fails the loop's gate) and `answers` (`{sha256 of the image
bytes: class name}`; the wire carries no crop id). `GET /__seen` lists the hash of every image
received, so a test can learn the hash the product sends for a crop by asking about that one
crop. `POST /__reset` clears both modes and the counters.

**It proves wiring and persistence, not label quality.** Every answer is a
constant. What the tests verify is that the router builds a well-formed
request, that the labeler's parser understands the reply, and that the parsed
verdict lands in the record and is served under the documented field names.

## The fake trainer

`fake_trainer.py` is a real `gpu_train` queue consumer (the production worker shape from
`src/tasks/runtime`) whose fit is three fake epochs: it claims the `train` job, reports progress
per epoch, honours a cancel request at the next epoch boundary, and stores a run log under the run's
artifact prefix and a manifest in `training_runs`. A finished run also gets `best.pt` and a tiny
valid `best.onnx` (`fake_onnx.py`, the NMS-free `[N, 300, 6]` head) under `verify-data/fake_runs`,
so a promote reaches its success path. It never touches a GPU or loads a real model.

## Explicitly NOT verifiable here (needs a GPU or the real models)

These write endpoints are out of reach of this harness by construction, and
are the only ones that are:

| Endpoint | Why |
|---|---|
| the conversion of `POST {prefix}/train/promote/{job_id}` | needs PyTorch and the checkpoint's modules; the export worker (`export_consumer.py`) runs the real promote handler with only the conversion replaced (the fake trainer's checkpoint is not a model), so placement, rows, config, load and warm-up are exercised in `tests/live/test_live_train_promote.py` |
| `DELETE {prefix}/models/{model_name}` | unloads a model from a live engine |
| `POST {prefix}/pipeline/auto_label` and `/auto_label/start` | run the detector cascade, i.e. real inference |
| the evaluation half of `POST {prefix}/bakeoff/run` | runs a model over an eval dataset |

Everything else on the curation write surface is exercised by `tests/live/`.

## Notes from the live tests

The `uniqueness` and `near_dup` embedding scorers need a trained IVF centroid
store, which only the item-clustering pipeline produces;
`test_embedding_scorers_report_their_missing_prerequisite` asserts that they
say so.

## The docs-screenshot overlay

`compose.docs-shots.yml` adds Cropwright, the documented `/data/source` and
`/var/lib/openprocessor` paths, and fake-VLM defaults (`FAKE_VLM_CLASS`,
`FAKE_VLM_REGION_VISIBLE`, `FAKE_VLM_BOX_VERDICTS`). The capture script seeds it
and captures the docs screenshots; the whole flow is in
[Seeded capture on an isolated stack](../../docs-site/docs/developer-guide/screenshots.mdx#seeded-capture-on-an-isolated-stack).
The host ports are `VERIFY_API_PORT`,
`VERIFY_FAKE_VLM_PORT` and `VERIFY_CROPWRIGHT_PORT` (defaults 14701, 14704
and 14705). Bind-mounted state lives in the git-ignored `verify-data/`; remove it
before starting a stack that must begin empty.

## The S3 overlay

`compose.s3.yml` is a throwaway S3 server (Silo, the maintained MinIO fork, service `minio`) for trying S3 and watched-source ingest. It is an overlay for a stack you may write to, never for a live deployment's default project name; its header has the commands. It is added to the harness base (`-f docker/test/compose.yml -f docker/test/compose.s3.yml`) and gives the front (`front`), the Python API (`api`) and the jobs worker (`jobs-worker`) of the harness the same `OP_S3_*` and `AWS_*` settings: the front reads the objects, Python lists and checks them, the jobs worker runs a bulk ingest. Its credentials are fixed throwaway values (like the harness's database secrets), so there is no file to create. The S3 modules carry the marker `live_s3` (the direct-upload test `live_direct`) and are not skipped: tier `py-live` deselects them (`live and not live_s3 and not live_direct`) and tier `py-live-s3` (`live_s3 or live_direct`) runs them on a stack started with `compose.s3.yml` and `compose.store-s3.yml` and `OP_UPLOAD_DIRECT=true`, with `VERIFY_COMPOSE_OVERLAYS` naming both (below). The tiers and their expressions are in `scripts/test/tiers.toml`; `scripts/test/round.sh` runs each once.

`compose.store-s3.yml` goes with it (`-f docker/test/compose.s3.yml -f docker/test/compose.store-s3.yml`) and puts the product's own store on the bucket `op-store-test` of that same `minio` service: every harness service that carries `OP_STORAGE_URL` gets `OP_STORAGE_URL=s3://op-store-test`, the endpoint `http://minio:9000`, `OP_STORAGE_S3_ALLOW_HTTP=true` and the same fixed `AWS_*` keys (the harness's credential files stay empty, which means the standard AWS chain). It is not the `s3local` profile of `docker-compose.yml`: that profile (service `s3-local`, an application user limited to one bucket, read from `secrets/storage_s3_local/` and `secrets/storage_s3/`) is proven by the installer walk. Set `VERIFY_COMPOSE_OVERLAYS=compose.s3.yml,compose.store-s3.yml` for a stack started with both.

The test process must be told which overlays its stack carries, or the first test that recreates a
container (the API restart check, a scale change) would bring it back without the `OP_S3_*`
settings and the S3 tests would answer `503 s3_not_configured`. Set `VERIFY_COMPOSE_OVERLAYS` (comma
separated file names inside `docker/test`) to the same overlays the stack was started with; every
compose call of `tests/live` and `scripts/dev/live_shards.sh` then carries them, plus a `--profile`
for each profile the overlays' own services declare (`s3test`), the profile the stack was started with:

```bash
export VERIFY_COMPOSE_OVERLAYS=compose.s3.yml
python -m pytest tests/live -q --no-cov -m live
```

## Running a second harness beside the first

Image tags take the `VERIFY_CONTAINER_PREFIX` prefix (no service has a fixed container name)
(default `op-verify`) and the test process takes `VERIFY_COMPOSE_PROJECT`
(default `op-live-verify`), so a second copy can run next to an existing one:

```bash
export VERIFY_COMPOSE_PROJECT=mine VERIFY_CONTAINER_PREFIX=mine-verify
docker compose -p mine -f docker/test/compose.yml up -d --build --wait
python -m pytest tests/live -q --no-cov -m live
```

Without these variables the stack runs as compose project `op-live-verify` and builds
the images `op-verify-api:latest`, `op-verify-fake-vlm:latest` and `op-verify-fake-segmenter:latest`. A `docker compose up
--build` under the default names replaces those images for every checkout that shares
them, so a second checkout or a parallel run sets both variables as above. `-p` must
equal `VERIFY_COMPOSE_PROJECT`: `tests/live/conftest.py` uses it to find the stack's
containers. If the host ports are remapped too (`VERIFY_API_PORT`,
`VERIFY_FAKE_VLM_PORT`), set the matching `VERIFY_API_URL`
and `VERIFY_FAKE_VLM_URL` for the test process.

## Running the live tier as parallel shards

`scripts/dev/live_shards.sh N` (N from 1 to 9) starts N independent stacks (compose projects
`op-live-s0` to `op-live-s<N-1>`, host ports 14700 + 10 x shard + 1, 2, 4, 5, 6, and a data directory each
through `VERIFY_DATA_DIR`), gives each a share of `tests/live` by `pytest-split` (durations in
`tests/live/.live_durations`; refresh with `--store-durations --durations-path` on a full run), and
tears every stack down on exit. Logs are `artifacts_local/live_shards/<i>.log`. The images must
exist under the shared `VERIFY_CONTAINER_PREFIX` first. A test that changes the stack for a whole
module (`test_one_vs_n.py`, `test_sse_across_replicas.py`) repeats that setup on each shard holding
one of its tests; the two share one scaled stack when they run in one session.

## Testing the built images (`compose.built.yml`)

`compose.built.yml` runs the harness on the release images with no `src/`, `scripts/` or
`VERSION` bind mount, so a file missing from the image, a wrong entrypoint or a permission
problem for the non-root user fails here. `OP_TEST_IMAGE_TAG` selects the
`op-local/openprocessor`, `op-local/openprocessor-fake-vlm` and `op-local/openprocessor-fake-segmenter` tag (the api name is the one the release
script and the sweep tag, `op-local/openprocessor:<tag>`); start with `--no-build`:

```bash
export OP_TEST_IMAGE_TAG=b4-9629e5c VERIFY_CONTAINER_PREFIX=op-live-built VERIFY_COMPOSE_PROJECT=op-live-built
docker compose -p op-live-built -f docker/test/compose.yml -f docker/test/compose.built.yml up -d --no-build --wait
```

## GPU tier: decode and prep parity

`tests/gpu/` drives the real frame engine (`engine/crates/frame_engine/`, protocol version 1) from the host venv
(`tritonclient`) and compares its answers with the CPU ingest path on the same bytes, through the
same model endpoint: oriented size, detector letterbox, frame Laplacian variance (the decode check),
whole-frame PE embedding and detections, each with an explicit tolerance named at the top of
`tests/gpu/test_gpu_decode_parity.py`. It is the parity guard the nvImageCodec + CV-CUDA rewrite
(#40) must keep green. The tests carry the `gpu` marker; `tests/gpu/conftest.py` deselects them
unless `-m gpu` is given, and an unreachable model endpoint or engine fails them (they never skip). It is tier `py-gpu` of `scripts/test/tiers.toml` (round track `stack-gpu`, stack `op-r3-gpu`, GPU 1); no CI job runs it, because CI has no card.

Needs a frame engine (GPU 0 or 2, never a project name that is live) with `pe_image_encoder`, `pe_crop_encoder` and
`yolov11_small_trt_end2end` loadable, whose tensor front also serves the reference models (`OP_TEST_MODEL_GRPC`).
`compose.real-engine.yml` publishes the engine's gRPC and metrics ports on loopback, each on a free port
(`docker compose ... port frame-engine 8001`); the engine asks every caller to sign in, so also set
`OP_FRAME_ENGINE_CLIENT_SECRET_FILE` to `<VERIFY_DATA_DIR>/secrets/engine/clients/openprocessor`:

```bash
OP_TEST_MODEL_GRPC=127.0.0.1:<engine port> OP_TEST_FRAME_ENGINE_GRPC=127.0.0.1:<engine port> \
    .venv/bin/python -m pytest tests/gpu -q --no-cov -m gpu
```

The same tier runs `tests/live/test_vision_route_parity.py` and `tests/live/test_vision_large_page.py` (marker
`live_engine`) on the stack it already has: the shared service (`op.vision`) against `ModelInfer` and the product's
routes on the same photos, and a large page read once per line. They build no image and start no other stack.

With `py-gpu` the stack also runs the real segmenter (`compose.real-segmenter.yml`), and
`tests/live/test_vision_masks.py` holds the masks SAM 3 answers to `SegmentPrompt`, for a click and for a word, to
the true masks of ten COCO val2017 objects (`tests/live/vision_mask_objects.json`, made by
`scripts/validation/mask_objects.py`; no photo is in the repository). Inputs: `OP_TEST_SAM3_DIR` (the SAM 3 files)
and `OP_PARITY_COCO` (the val2017 photos). The segmenter has a card of its own, `OP_ROUND_SEGMENTER_CARD` (2 by
default, or 0); on the device card the stack waits for the device tests. Each call's time and overlap and the
segmenter's card memory are properties of the tests in `py-gpu.xml`. To run it, the round brings the stack up:
`scripts/test/round.sh --only py-gpu`.

The `video` profile (`video-engine-0`) mounts the source weights from
`${OP_MODEL_CACHE_DIR:-<checkout>/cache}/pytorch_models/video`, the same variable and folder layout as
`docker-compose.yml`, so the harness and the stack share one model cache.

## The chapter 13 gate stack (accounts): run order

The rows of `scripts/bench/accounts_eval.py` (`--help` prints every bar) run against one throwaway stack, here called
`op-gate34`. Always `-p <name>`; the kit refuses the live project name. Every command below is run from the repo root
of the checkout that holds the kit, with the repo venv's binaries called directly.

### Files and what each is for

| File | Gives the stack |
|---|---|
| `compose.yml` (+ `compose.built.yml` for release images) | the harness: API, front, workers, Postgres, Valkey, and the stub engine. `harness-owner-email` gives the install owner `OP_TEST_OWNER_EMAIL` (default `owner@harness.test`; pass the same address as `--owner-email`) once the migrations ran |
| `compose.py-api.yml` | publishes the Python API (`api`, port 8000) on loopback at `VERIFY_PY_API_PORT` beside the front, so the differential runner (`tests/differential/`, tier `py-differential`) compares the two: the Python API is the reference, the front the candidate, reads only (one database behind both). The round puts it on `op-r3-live` at the stack's base + 3 |
| `compose.media-gpu.yml` | a card for `media-transcode-worker` (`OP_TEST_GPU_ID`, default 0, with the `video` driver capability for NVDEC and NVENC), as the product gives it `MEDIA_GPU_ID`; the video burn-in tests (`tests/live/test_video_burn_*.py`, marker `live_burn`, tier `py-live-burn`) run ffmpeg there. The round puts it on the real-engine stack of GPU 1, before `compose.real-engine.yml` |
| `compose.real-segmenter.yml` | the real segmenter (SAM 3, the built image, the files of `OP_TEST_SAM3_DIR` read-only) on `SEGMENTER_GPU_ID`, a card the engine does not use, and the engine told to answer `SegmentPrompt` from it; no published port, and `fake-segmenter` stays for the curation rows. Goes before `compose.real-engine.yml`; the round adds it when `py-gpu` is selected |
| `compose.real-engine.yml` | the real frame engine (`--pipeline gpu`, the models of `OP_TEST_MODELS` read-only) on `OP_TEST_GPU_ID` (default 0), in place of the stub, on the executor an install runs (`auto`: TensorRT where the card's engine is current, else rust; the stub's `rust` is not inherited); needs the NVIDIA runtime and the built images, and goes last. It preloads `OP_MODEL_PRELOAD` when set (else its own list); `eval "$(scripts/test/lib/card_residency.sh <gpu>)"` sets it to what an install of that card picks (the round does, so GPU 1, 12 GB, runs the `small` footprint), and each `tests/gpu` module loads the other models it calls (`ENGINE_MODELS`) and, at its end, unloads every model that became READY while it ran (its own loads and the API's on-demand ones), so the next module and the next tier get the footprint's card. |
| `compose.scale.yml` | two API processes (`sessions` needs them: a revoke on process 1 is refused on process 2) |
| `compose.mailpit.yml` | Mailpit, the mail server of the sharing email row (the kit sets the account through `PATCH /curation/admin/settings`, Settings, Server settings, Email; the overlay sets no variable) |
| `compose.edge.yml` | the Cropwright nginx on HTTPS under `OP_GATE_HOSTNAME` with HSTS and the gateway sub-paths, the front behind it, a second Docker network (`edge_clients`) with `probe-client`, and `OP_PUBLIC_URL` on the hostname |
| `compose.gateway-upstreams.yml` | stand-ins named `grafana`, `prometheus`, `curation-mlflow` so the owner's 200 on `/grafana/`, `/prometheus/`, `/mlflow/` can be measured (skip this file when the stack runs the real `monitoring` and `training` profiles; the row finds the services by name and says so when they are missing) |
| `compose.oidc.yml` | Dex, the real provider: auto-create, role up and down, owner kept, replayed state, wrong nonce, unbound browser, end-session |
| `compose.oidc-claims.yml` | the test provider `fake_oidc.py`: the quota claim, a foreign issuer, a foreign audience, several audiences without `azp`, another `azp`, an expired token. It replaces `compose.oidc.yml` (one provider at a time) |

### 1. Prepare (once)

```bash
export OP_GATE_HOSTNAME=<the host name on the certificate>            # Q19: a real certificate on a hostname
export OP_GATE_TLS_DIR=<folder with fullchain.pem and privkey.pem>    # readable by uid 101; a public CA's certificate for the HSTS row
export OP_GATE_CROPWRIGHT_IMAGE=op-local/cropwright:<tag>             # built from frontend/, the overlay builds nothing
export OP_GATE_PORT=5438 OP_GATE_BIND=127.0.0.1 OP_GATE_HSTS=true
export OP_GATE_PY_IMAGE=op-local/openprocessor:<tag>              # built stacks; omit on a source-mounted harness
export VERIFY_COMPOSE_PROJECT=op-gate34 VERIFY_CONTAINER_PREFIX=op-gate34
W=.claude/tmp/op-gate34; mkdir -p $W/dex
.venv/bin/python scripts/bench/accounts_eval.py --work $W --print-dex-env > $W/dex.env   # Dex's user hashes and OP_TEST_OIDC_SECRET (secrets, mode 600)
chmod 600 $W/dex.env; cp docker/test/dex/config.yaml $W/dex/config.yaml
```

The host must resolve `$OP_GATE_HOSTNAME` to the edge (`getent hosts $OP_GATE_HOSTNAME`; add it to `/etc/hosts` as
`127.0.0.1` when the name is public and the stack is local), because the headers and passkeys rows drive Chromium on the
host. A certificate from a local CA instead of a public one works for every row except HSTS: set `OP_GATE_HSTS=false`,
pass `--ca-file <ca.pem>` and `--no-hsts`, and the headers row is then not the Q19 evidence
(`scripts/tls/make_self_signed.sh --ca <dir> <out> $OP_GATE_HOSTNAME` makes one).

### 2. Bring the stack up

```bash
F="-f docker/test/compose.yml -f docker/test/compose.scale.yml -f docker/test/compose.mailpit.yml -f docker/test/compose.edge.yml"
# real inference (bootstrap, ingest, analysis rows): also export OP_TEST_IMAGE_TAG and OP_TEST_MODELS, and add
# -f docker/test/compose.real-engine.yml to F as its LAST file
UP="docker compose -p op-gate34 $F -f docker/test/compose.gateway-upstreams.yml -f docker/test/compose.oidc.yml"
set -a; . $W/dex.env; set +a; export OP_TEST_DEX_DIR=$PWD/$W/dex
$UP up -d --wait
```

`docker compose -p op-gate34 ... config --quiet` checks the files without starting anything. The owner of a fresh
install has no password yet; the kit takes the setup link from `--setup-link`:

```bash
LINK=$(docker compose -p op-gate34 $F exec -T api python -m scripts.admin.users setup-link | grep -o 'https\?://[^ ]*/setup/[A-Za-z0-9_-]*')
```

### 3. The rows, in this order

One invocation per line of the list, all with the same arguments `K` (the kit writes `<work>/<row>.json` and prints
`pass`, `fail` or `not_measured`; exit 0 all passed, 1 a bar missed, 8 not measured):

```bash
K="--compose-project op-gate34 --install-dir $PWD --work $W --app-url https://$OP_GATE_HOSTNAME:$OP_GATE_PORT \
   --origin https://$OP_GATE_HOSTNAME:$OP_GATE_PORT --localhost-url http://localhost:14701 --dex-dir $PWD/$W/dex"
A=".venv/bin/python scripts/bench/accounts_eval.py $K"
$A --row bootstrap --setup-link "$LINK" --a-library ek13-a=<public set folder> --b-upload-folder <COCO val folder>
$A --row anonymous --row isolation --row csrf --row sessions --row passwords --row keys
$A --row quota  --b-upload-folder <COCO val folder>
$A --row locked
$A --row audit  --log-service api --log-service front --log-service cropwright
$A --row gateway
$A --row proxy_address --client-service api --client-service probe-client
$A --row headers              # HSTS on; add --no-hsts only with a self-signed certificate
$A --row passkeys             # Chromium on the host, https origin, a virtual authenticator
$A --row oidc                 # Dex; the row first sets the provider through the admin settings route (no OP_OIDC_* variables), rewrites $W/dex/config.yaml and restarts dex; no waits needed (sqlite storage keeps the keys)
$A --row timing               # only when `uptime` shows a load average of 8 or less: the bar is a latency
$A --row jobs --walk-cmd "<the label-and-train walk command>"   # needs the real engine, GPU 0 or 2
$A --row zap --zap-target https://$OP_GATE_HOSTNAME:8080 --zap-exceptions <json>   # 8080: the edge's port inside the network ZAP joins; the json adds to the standing exception (10055, `scripts/bench/_accounts_judge_ops.py`), and the scan never touches `dex:5556`
# swap the provider, then the claims row:
docker compose -p op-gate34 $F -f docker/test/compose.gateway-upstreams.yml -f docker/test/compose.oidc-claims.yml up -d --wait api fake-oidc
$A --row oidc_claims          # sets the test provider through the admin settings route first
$A --row limits               # LAST: it stops Valkey and starts it again before returning
```

* `bootstrap` first: it makes the owner's session, person B and the keys every later row reuses (`<work>/state/people.json`, mode 0600). Run it again on a second stack with a new `--work` folder.
* `gateway`: with the stand-ins the owner's 200 is measured; on a stack with neither the stand-ins nor the real profiles the row is `not_measured` and names the missing service and profile, never a pass.
* `proxy_address`: `api` is on `verify_net`, `probe-client` on `edge_clients`; both reach the edge by its public name and nothing translates their source addresses, so the audit rows and the sessions list must hold two different addresses and ignore a forged `X-Forwarded-For`. A run with both clients on one network fails.
* `limits` includes the PIN cumulative cap: 15 wrong PINs over three windows refuse the right PIN until a step-up. The windows are passed by deleting the limiter's window key from Valkey and the step-up is aged in the database (no route of the product knows a clock).
* `restore`, `upgrade`, `bind_cost` need things this harness does not make: the backup chapter's tools (`--backup-cmd`, `--restore-cmd`, `--fresh-restore-cmd`), a stack installed from the previous tag restored from the chapter 12 dump (`upgrade --walk-cmd ...`, run on that stack before anything else, with `--setup-link`), and the 500,000-photo replica (`bind_cost --bind-read NAME=FILE --bulk-keep-json FILE`, the separate benchmark window).

Tear down when told: `docker compose -p op-gate34 $F -f docker/test/compose.gateway-upstreams.yml -f docker/test/compose.oidc.yml down -v --remove-orphans`.
