# Deployment profiles plan: homelab, cloud box, scale-out (Dec 2026)

Status: **mostly built; three items open** (lane 12 is moot: no model weights are published since `2e34934ae5`, so there are no ONNX release assets to slim) (checked against the code on 14 Dec 2026, `int/v080` at `b426208575`; final pass 16 Dec 2026).
Built: the footprint harness and value table (`scripts/bench/footprint/`, `src/config/footprint.py`,
`scripts/lib/footprint.sh`), idle unload (`src/services/models/idle_unload.py`), GPU profile `micro`, the capability
document (`src/services/system_capabilities.py`), the installer's `--footprint`, the home GPU sequencer
(`src/domain/gpu_arbiter_state.py`), the homelab and cloud pages in `docs-site/docs/deployment/`, the cloud box and
listings (`deploy/cloud/`) and the Helm chart (`deploy/helm/`). Later plans changed its ground: Triton is gone in
0.8.0 (the frame engine is the only model server), and the layouts are in `v080_rust/07_deployment_layouts_plan.md`;
read the Triton parts of sections 1, 6 and 12 as history. Open: lane 11 (the laptop run and
`docs-site/docs/deployment/windows-wsl.mdx`, which does not exist yet: it waits for the laptop run, plan 21 step C2), lane 16 (CPU tier, only on the owner's yes), and the owner steps of
section 14 (AWS account, seller registrations). Planned 5 Dec 2026 from a read-only measurement of the shared install `op-combined` and
a reading of the code on `int/consolidate`. Nothing below has been built yet. An independent review of
5 Dec 2026 found six blocking and twelve should-fix items; this version applies them (readiness with
on-demand models, the VectorChord decision, the licences of the weights in a public image, the S3
template location, the exit code, the `tiny` VRAM budget, and the rest).

**Who this is for.** A fresh implementation agent (or person) with no memory of the planning session.
Every lane in section 12 names its files, the names it adds, the order and the checks. Read sections 1
to 4 for the reasons, then run the lanes in order. Steps marked **OWNER** wait for the owner's answer in
section 14. Another lane (`lane/c-vchord`) is building the VectorChord Postgres image
(`docker/postgres`); this plan builds on it and does not redo it (sections 1.6 and 12).

**Owner decisions of 5 Dec 2026 (answered; they are not questions in section 14).**

- **Postgres.** The app is mainly for local and homelab use. In the cloud we run our own Postgres (our
  vchord image) where no suitable managed service exists; managed Postgres is not a target.
- **Model licences.** The project is open source and free of charge, so shipping the models with their
  licence notices is acceptable and users read the licences and decide. Prebuilt images may carry the
  models, but every image and every first boot shows each model's licence clearly, with links, and the
  docs say so. DeepStream's EULA is still accepted by the user at install; that image is never baked in.
- **Small GPUs.** The goal is to share resources and get the most out of the system without too much
  contention: on the small footprints the big ML features are off, while basic photo processing,
  organizing and some ML stay on. The recommended minimum stays a 6 GB card, with a 4 GB card as
  staged, best effort.

**What the owner asked for (5 Dec 2026, paraphrased).**

1. Make the app homelab-friendly: it runs on a computer with less RAM and one NVIDIA GPU, with fewer
   containers and less memory. Immich runs on low specs and Apple Photos needs little RAM, so deploy
   smartly. Smaller laptops and GPUs are welcome too. Lower throughput is fine.
2. Offer a cloud single-box build (AWS first, generic cloud too) that a user can start in one step.
3. For running it as a service, keep separate containers or processes that scale independently.
4. Offer one-click installs for OpenProcessor and Cropwright, the way Immich does
   (<https://docs.immich.app/install/one-click/>): cloud marketplaces and homelab app stores.
5. **Keep Celery and Valkey.** The queueing model stays as it is. The change is packaging, profiles
   and footprint.

**The app premise (why this matters).** OpenProcessor with Cropwright is a self-hosted photo library
(timeline, people, places, memories, search, video) plus a computer-vision dataset workspace (find
objects, label your own classes by cluster, train, serve). A homelab user mostly wants the library on
one machine with one GPU. A workspace user wants the library plus labeling and training. A service
operator wants each kind of work to scale on its own. All three run one codebase and one set of images.

**Standards that apply** (owner's global rules and [VISION_AND_GOALS.md](../VISION_AND_GOALS.md)).
Each lane names the ones it touches and how they are checked.

- **Docker:** multi-stage builds, slim bases, a non-root user, pinned digests. Checked by
  `tests/compose/test_image_policy.py`, `tests/compose/test_new_service_hardening.py`,
  `scripts/release/image_footprint.py --budgets` and the Trivy gate in
  `scripts/release/build_and_publish.sh`.
- **API:** thin handlers over services, a contract generated from code, frontend types from the
  contract. Checked by `make contracts-check` and the contract-drift hook.
- **Database:** SQL only in repositories, bounded pools, an index and a plan test for each new query.
  This plan adds no new table. The capability route reads settings, not rows.
- **Python and shell:** ruff, mypy and shellcheck run through pre-commit. The ratchets in
  `scripts/codegen/` only shrink.
- **No dead code, no shims.** A retired setting goes into `src/config/retired_env.py` in the same
  change, and overlays it replaces are deleted.
- **Fail closed.** A feature the footprint leaves off answers a named refusal (HTTP 409 with a code). It
  never returns an empty success.
- **Class identity by name** is untouched. No lane carries a class index.
- **Tests that would fail.** Each lane shows its new test red before the fix. Integration and GPU runs
  are wave runs only (section 11).

---

## 1. What runs today (measured 5 Dec 2026, read-only)

Host: 48 CPU threads and 503 GiB RAM, shared with other projects. The GPUs are 2x RTX A6000 48 GB
(indexes 0 and 2) and one RTX 3080 Ti (index 1). GPU 1 belongs to another project; this plan never
touches it. The measurement was one `docker stats --no-stream` pass. `nvidia-smi
--query-compute-apps` was mapped to containers through `/proc/<pid>/cgroup`. Nothing was restarted.
`periodic-worker` and `postgres` were busy during the sample, so their numbers are not idle values.

### 1.1 Memory per container (op-combined, 32 containers, 34.96 GiB in total)

| Container | Image | RAM now | Notes |
|---|---|---|---|
| `api-py` | `openprocessor` | **12.76 GiB** | 32 uvicorn workers (`WEB_CONCURRENCY=32`), about 400 MiB private memory each (section 1.3) |
| `vlm` | `vllm/vllm-openai` | 5.81 GiB | Host side of vLLM |
| `video-engine-0` | `openprocessor-video-engine` (DeepStream, built locally) | private (DeepStream licence) | 16 slots |
| `curation-mlflow` | `mlflow` | 2.42 GiB | 775 threads; MLflow's default worker count |
| `media-analyse-worker` | `openprocessor` | 1.67 GiB | Celery prefork, concurrency 8 |
| `triton-server` | `openprocessor-triton` | 1.50 GiB | |
| `postgres` | `pgvector/pgvector:0.8.7-pg18-trixie` | 977 MiB | `shared_buffers=512MB`, `max_connections=400`, limit 4 GiB |
| `jobs-worker` | `openprocessor` | 832 MiB | concurrency 4, limit 24 GiB, `--max-memory-per-child` 8 GB |
| `periodic-worker`, `media-remux-worker`, `interactive-worker` | `openprocessor`, `openprocessor-media` | 535, 531, 494 MiB | |
| `frame-engine` | `openprocessor-frame-engine` (Rust) | 374 MiB | |
| 12 one-queue Celery workers | `openprocessor`, `-media`, `-ml`, `-export`, `-library-render` | 197 to 348 MiB each, **3.9 GiB together** | `library`, `library_scan`, `cluster`, `open_vocab`, `autolabel`, `assist_loop`, `backup`, `gpu_probe`, `gpu_export`, `gpu_train`, `media_transcode`, `media_render`; most run concurrency 1 |
| `jobs-beat` | `openprocessor` | 301 MiB | |
| `api` (Rust front), `curation-detection-worker`, `curation-vlm-worker` | `openprocessor-server`, `openprocessor` | 230, 208, 156 MiB | |
| `backup-verify-db`, `cropwright`, `phone-upload`, `valkey` | | 62, 49, 18, 6 MiB | |

21 of the 32 containers use less than 400 MiB. Fifteen containers run the same `openprocessor` image.
Each Celery container costs about 300 to 330 MiB at rest: one prefork parent plus children forked from
it. The children share the parent's pages copy-on-write, so `library-worker` (parent and one child)
holds 329 MiB in total, not twice that.

### 1.2 GPU memory per container (GPU 0 and GPU 2 only)

| GPU | Container | MiB |
|---|---|---|
| 2 | `triton-server` (12 models loaded, section 1.4) | 20,652 |
| 2 | `vlm` (`VLM_GPU_MEMORY_UTILIZATION=0.42` of 48 GB, 16,384 context) | 21,644 |
| 2 | `frame-engine` | 586 |
| 0 | `video-engine-0` | private (DeepStream licence) |
| | **Total of this install, the video engine not counted** | **42,882** |

### 1.3 Why `api-py` holds 12.8 GiB

`docker-compose.yml` passes `API_WORKERS` to uvicorn as `WEB_CONCURRENCY`, and the installer writes
`min(nproc, 32)` (`scripts/lib/host_sizing.sh`, `api_workers_for_host`). On this 48-thread host that is
32. Uvicorn starts its workers with the `spawn` method (the command lines read
`multiprocessing.spawn ... --multiprocessing-fork`). Each worker imports the whole app again: scipy,
numpy, SQLAlchemy, Pillow, onnx, tokenizers and all route modules. `smaps_rollup` of one worker reads
486 MiB RSS and 404 MiB private dirty. Nothing is shared, so 32 x about 400 MiB plus the parent gives
the 12.8 GiB. **The worker count is the largest single RAM lever.** Two workers hold about 0.9 GiB. The
pool totals are already split per process (`src/config/api_pools.py`; INSTALLATION.md "API worker
count"), so a smaller count needs no code change.

### 1.4 Triton, vLLM and the video engine

- Triton (26.11, TensorRT 11.5) runs `--model-control-mode=explicit` with this preload list:
  `yolov11_small_trt_end2end`, `scrfd_10g_bnkps`, `scrfd_10g_bnkps_uint8`, `arcface_w600k_r50`,
  `arcface_w600k_r50_uint8`, `mobileclip2_s2_image_encoder`, `mobileclip2_s2_text_encoder`,
  `paddleocr_det_trt_uint8`, `paddleocr_rec_trt_uint8`, `pe_image_encoder`, `pe_crop_encoder`,
  `pe_text_encoder`. All 12 are READY. The face models are loaded twice: the FP32 pair serves `/faces`
  and the uint8 pair serves the frame engine.
- The memory of each model alone is measured in `docs-site/docs/deployment/gpu-sizing.mdx` ("Each model
  alone"). Examples: detector 2,470 MiB, SCRFD uint8 1,508, MobileCLIP image 1,654, OCR recognizer
  1,550, PE image 952, ArcFace uint8 700, and Triton with no model 390. Each figure includes that model's
  share of the TensorRT runtime, so the column sums to more than the models take when loaded together.
- An on-demand load path already exists. `OP_LOAD_PROFILE=ingest` plus
  `docker-compose.ingest-focus.yml` preloads only the ingest models, and
  `src/clients/model_residency.py` loads any other model on its first call. **Nothing unloads an idle
  model.**
- The vLLM catalog (`examples/vlm/catalog.tsv`, column `vram_gb`) budgets 15 to 26 GB for every row.
  The smallest tested row is 17 GB. No catalog VLM fits next to Triton on a card of 12 GB or less.
- The video engine is DeepStream 9.2, built from a checkout and never pulled or pushed (NVIDIA's
  licence, `docs/research/video_engine.md`). The image is 17.3 GB. It holds 1.5 GB of VRAM at 16 slots
  while idle.

### 1.5 Images an install downloads (local `w32c` build)

`openprocessor` 1.91 GB, `openprocessor-media` 1.94 GB, `openprocessor-triton` 7.06 GB,
`openprocessor-export` 13.2 GB (engine builds), `openprocessor-ml` 8.14 GB, `openprocessor-trainer`
8.35 GB, `openprocessor-library-render` 8.31 GB, `openprocessor-segmenter` 8.39 GB,
`openprocessor-frame-engine` 256 MB, `openprocessor-server` 183 MB, `cropwright` 81 MB. A library-only
install needs `openprocessor`, `-media`, `-triton`, `-frame-engine`, `-server`, `cropwright`, Postgres
and Valkey, plus `-export` once for the engine builds.

### 1.6 What already exists and this plan builds on

| Mechanism | Where | Used for |
|---|---|---|
| Tiers (`--tiers core,curation,segmenter,vlm,trainer,cropwright,render,video`) | `setup-openprocessor.sh` `TIER_LIST`, `src/config/installed_tiers.py` (`OP_TIERS`) | Which features are installed; a workspace without its tiers answers 409 `project_tiers_off` |
| GPU profile (`--profile minimal\|small\|standard\|full`, `GPU_PROFILE`) | `config_templates/profiles/*.json`, `scripts/lib/trt_settings.sh`, `scripts/lib/trt_engine_batch.tsv` | Triton instance counts and batch sizes, frame-engine sizes |
| GPU plan (`--gpu-plan`, `./openprocessor gpu plan`) | `setup-openprocessor.sh` (`_triton_need_gb`, `_profile_for_free_gb`), `scripts/lib/cli_gpu.sh` | Places each GPU service from free VRAM; the core tier's floor is 8 GB free |
| Overlays chosen by `.env` | `scripts/lib/compose_files.sh` `compose_file_args` | `ingest-focus`, `faces-off`, `data-dir`, `quarantine`, `source-roots`, local overrides |
| On-demand model load | `src/clients/model_residency.py`, `OP_LOAD_PROFILE` | Loads a model on its first call under the ingest profile |
| Processing plans | `src/domain/processing_plan.py` | Branches an ingest runs: `detect`, `embed_frame`, `embed_crops`, `faces`, `face_embed`, `ocr`, `near_duplicates`, `region`, `signals` |
| API replicas | `OP_API_REPLICAS`, `docker/test/compose.scale.yml`, ARCHITECTURE.md "Scaling notes" | Stateless API; jobs, events and claims live in Postgres |
| Queue declarations | `src/config/queue.py` (`TaskQueues`, `QUEUE_PROFILE`, `declared_queues`) | 19 queues; each is one Redis LIST named after the queue (no key prefix, no priority steps) |
| Queue liveness | `src/tasks/queue_liveness.py` | A worker writes a `worker_capabilities` row for each queue it consumes, so merged workers still report every queue |
| One beat | `src/tasks/beat_lock.py` | Postgres advisory lock; a second beat exits with code 3 |
| GPU claims and the arbiter | `src/tasks/runtime/gpu_claim.py`, `docker-compose.gpu-arbiter.yml` | Train, bake-off and probe jobs reserve cards; the opt-in arbiter stops sibling containers through the Docker socket |
| Bucket storage | `--storage bucket\|local-s3`, `OP_STORAGE_URL=s3://...` | Originals and derived files in a bucket; the machine's role can supply the keys |
| Accounts and sign-in | SECURITY.md, INSTALLATION.md "Sign-in, HTTPS and single sign-on" | The install owner gets a one-time setup link from the server terminal; OIDC is optional |
| Backups | `backup-worker`, backup targets (bucket kind included) | restic-based restore points |
| Footprint tooling | `scripts/bench/scale_run.py` (samples `docker stats` and `nvidia-smi`), `scripts/release/image_footprint.py` and `image_budgets.tsv` | Measurements and image-size bars |
| Release build | `scripts/release/build_and_publish.sh` (Trivy gate), `.github/workflows/security-scan.yml` | Images and scans |

**Note on the vector store (owner decision, 27 Nov 2026, re-confirmed 5 Dec).** The code on this branch
still installs `pgvector` (`src/db/roles.py`, `_REQUIRED_EXTENSIONS`: `pg_trgm`, `btree_gin`, `vector`,
`pg_stat_statements`, `unaccent`) on `pgvector/pgvector:0.8.7-pg18-trixie` (`docker-compose.yml:792`). The
owner decided the vector store becomes VectorChord, the maintained `pgsty/vchord` fork, inside
Postgres, with no migration and no managed-Postgres path. Lane `c-vchord` builds
`docker/postgres/Dockerfile`: our pinned pgvector base plus the fork's checksum-verified `.deb`,
`shared_preload_libraries='vchord.so'`, and a superuser for `CREATE EXTENSION`
(`docs/research/vector_index_vectorchord.md`, section 9 item 5; Immich's standalone-Postgres page says the same:
`vchord.so` preloaded, pgvector as a prerequisite, PostgreSQL 14 up to 19). This plan therefore:

- treats the **vchord image as the Postgres of every layout** (home, cloud box, Kubernetes);
- does **not** offer RDS or another managed Postgres, because a managed service must allow a custom
  preload library and a true superuser, and none was found that lists `vchord`
  (`v070_rebuild/18_backend_rust_port_plan.md` records "rarely offered"). The scale path is
  CloudNativePG, or the compose Postgres, both running our image (section 12, lane 15). **Owner, 5 Dec:
  managed Postgres is not a target** (the app is mainly for local and homelab use; in the cloud we run
  our own Postgres on the vchord image);
- sequences the work behind that lane: every Postgres number in this plan (the settings of section 5.4, the
  image-size budgets, the `backup-verify-db` rows, the index build of 50,000 vectors under
  `OP_PG_MAINTENANCE_WORK_MEM`) is **re-measured on the vchord image** in lane 10, and lane 6 starts only
  after `c-vchord` is merged, so no lane rewrites the other's Postgres `command`.

---

## 2. Container inventory and where each goes

Queues come from `src/config/queue.py` (19: the table lists every one that has a worker; `arbiter` and
`gpu_eval` are the two it would otherwise miss) and the `-Q` flags in `docker-compose.yml`. "Home" means
the home layout of section 5.

| Service | Image | Queue(s) / role | RAM now | GPU | Home layout (tiny / small) | Cloud box | Scale (Kubernetes) |
|---|---|---|---|---|---|---|---|
| `postgres` | vchord (`docker/postgres`, lane `c-vchord`) | database | 977 MiB | | kept, tuned small | kept, on EBS | CloudNativePG on our image (no managed Postgres) |
| `valkey` | valkey | broker, event wake-ups | 6 MiB | | kept | kept | one Valkey, `noeviction`, with a password Secret (a managed Redis-protocol service only if it keeps `noeviction`) |
| `triton-server` | triton | models | 1.5 GiB | yes | kept, small preload list, idle unload | kept | GPU pod, with `frame-engine` in the same pod |
| `frame-engine` | frame-engine | GPU decode and model inputs | 374 MiB | yes | kept, smallest sizes | kept | sidecar in the Triton pod (CUDA IPC needs the same GPU) |
| `api` | server (Rust) | front | 230 MiB | | kept | kept | Deployment, HPA on CPU |
| `api-py` | openprocessor | FastAPI | 12.8 GiB | reservation only | kept, 1 or 2 workers | 2 to 4 workers | Deployment, 1 worker per pod, HPA |
| `jobs-worker` | openprocessor | `jobs` | 832 MiB | | merged into `worker` | merged (small box) or kept | own Deployment, KEDA on `jobs` |
| `library-worker` | openprocessor | `library` | 329 MiB | | merged into `worker` | same | own Deployment, KEDA |
| `library-scan-worker` | openprocessor | `library_scan` | 326 MiB | | merged into `worker` | same | own Deployment, KEDA |
| `open-vocab-worker` | openprocessor | `open_vocab` | 326 MiB | | merged into `worker` | same | own Deployment, KEDA |
| `media-analyse-worker` | openprocessor | `media_analyse` | 1.67 GiB | | merged into `worker` | same | own Deployment, KEDA |
| `media-remux-worker` | media | `media_remux` | 531 MiB | | merged into `worker-fast` (needs ffmpeg, lane 6) | same | own Deployment, KEDA |
| `media-transcode-worker` | media | `media_transcode` | 348 MiB | NVENC | merged into `worker` (GPU device; libx264 when NVENC is absent) | same | own Deployment, GPU or CPU node |
| `backup-worker` | openprocessor | `backup` | 326 MiB | | merged into `worker` | same | own Deployment, 1 replica |
| `cluster-worker` | openprocessor | `cluster` (curation) | 330 MiB | | merged into `worker` when curation is on | same | own Deployment, KEDA |
| `curation-auto-label-worker` | openprocessor | `autolabel` (curation) | 326 MiB | | merged into `worker` | same | own Deployment, KEDA |
| `curation-assist-loop-worker` | openprocessor | `assist_loop` (curation) | 325 MiB | | merged into `worker` | same | own Deployment, KEDA |
| `interactive-worker` | openprocessor | `interactive` | 494 MiB | | merged into `worker-fast` | kept or merged | own Deployment, HPA min 1 |
| `gpu-arbiter-worker` | openprocessor | `arbiter` (Docker socket, opt-in overlay) | | | off; the home GPU sequencer replaces it (section 6.4) | off | off (no Docker socket) |
| `curation-evaluator` | ml | `gpu_eval` (bake-off, profile `evaluator`, on demand) | | yes | off | off | KEDA ScaledJob |
| `periodic-worker` | openprocessor | `periodic` | 535 MiB | | merged into `worker-fast` | same | own Deployment, 1 to 2 replicas |
| `jobs-beat` | openprocessor | beat | 301 MiB | | kept (one) | kept | Deployment, 1 replica (the beat lock enforces it) |
| `curation-detection-worker` | openprocessor | stream worker (not Celery) | 208 MiB | | kept when curation is on | kept | Deployment; replicas share work through `stream_worker_claims` |
| `curation-vlm-worker` | openprocessor | stream worker | 156 MiB | | kept only with a VLM endpoint | kept | Deployment |
| `curation-probe-worker` | ml (PyTorch) | `gpu_probe` | 330 MiB | yes | off on tiny; opt-in on small | opt-in | GPU Deployment, KEDA min 0 |
| `model-export-worker` | export | `gpu_export` | 228 MiB | yes | **off**; builds run one-shot at install and upgrade | off | KEDA ScaledJob, min 0 |
| `curation-trainer` | trainer | `gpu_train` | 197 MiB | yes | opt-in (training tier) with the home GPU sequencer (section 6.4) | opt-in | GPU Deployment, KEDA min 0 |
| `curation-mlflow` | mlflow | tracking | 2.42 GiB | | opt-in, 1 worker | opt-in | Deployment |
| `library-render` | library-render | `media_render` | 333 MiB | yes | opt-in (render tier) | opt-in | GPU Deployment, KEDA min 0 |
| `video-engine-0` | video-engine | video analysis (gRPC) | private (DeepStream licence) | yes | off on tiny; small: opt-in with 2 slots | opt-in | GPU Deployment |
| `vlm` | vLLM | local VLM | 5.8 GiB host, 21.6 GiB VRAM | yes | **off**; a remote endpoint instead | g6e only | GPU Deployment |
| `cropwright` | cropwright | web UI | 49 MiB | | kept (on by default) | kept | Deployment, or a static CDN |
| `phone-upload` | tusd | phone uploads | 18 MiB | | kept when the phone app is used | kept | Deployment |
| `backup-verify-db` | vchord (same as `postgres`) | restore check | 62 MiB | | started only by a restore check | same | Job |
| `volumes-init`, `db-migrate` | openprocessor | one-shot | | | one-shot | one-shot | `db-migrate`: Helm pre-install and pre-upgrade hook Job. `volumes-init` is compose-specific (it fixes bind-mount ownership); the chart uses a PVC init step instead (lane 15) |
| `video-engine-1` (profile `video`), `flower`, `segmenter`, `s3-local*`, the monitoring stack | | | | | **out of scope for the home layout**: left as the standard layout has them, opt-in, never started by `tiny` or `small` | out of scope | out of scope |

---

## 3. How others do it (sources)

All sources were read on 5 Dec 2026. Anything not confirmed in an official page is marked
**unconfirmed**, and a lane re-checks it before relying on it.

**Immich** (the closest product).

- The requirements are 6 GB RAM minimum and 8 GB recommended. With 4 GB, run with machine learning
  off. 2 cores minimum and 4 recommended. If Docker limits are set, Postgres should get at least
  2 GB. The database must sit on a local SSD. <https://docs.immich.app/install/requirements>
- The compose file has 4 services: server, machine-learning, Valkey, and Postgres with VectorChord.
  <https://raw.githubusercontent.com/immich-app/immich/main/docker/docker-compose.yml>
- One server image runs two workers, `api` and `microservices`. `IMMICH_WORKERS_INCLUDE` and
  `IMMICH_WORKERS_EXCLUDE` split them across containers. <https://docs.immich.app/administration/jobs-workers>
- `MACHINE_LEARNING_MODEL_TTL` (default 300 s) unloads idle models. `MACHINE_LEARNING_WORKERS` defaults
  to 1, and the docs advise against raising it because each process duplicates the models.
  <https://docs.immich.app/install/environment-variables>
- CUDA acceleration needs compute capability 5.2 or newer.
  <https://docs.immich.app/features/ml-hardware-acceleration>
- A remote ML server can take Smart Search and Face Detection off the main box.
  <https://docs.immich.app/guides/remote-machine-learning>
- The one-click page lists DigitalOcean and Vultr marketplace apps. The provider sets the price and
  supports the platform, and app issues go to GitHub. <https://docs.immich.app/install/one-click/>
- The first user to register becomes the admin. <https://docs.immich.app/overview/quick-start>

**Paperless-ngx.**

- `PAPERLESS_TASK_WORKERS` defaults to 1, and threads per worker default to cores divided by workers.
  `PAPERLESS_WEBSERVER_WORKERS` defaults to 1 because each web worker loads the whole app.
- The Raspberry Pi guidance is 2 workers x 1 thread, 1 web worker, and SQLite.
  <https://raw.githubusercontent.com/paperless-ngx/paperless-ngx/dev/docs/configuration.md>,
  <https://raw.githubusercontent.com/paperless-ngx/paperless-ngx/dev/docs/setup.md>
- **Unconfirmed:** how its image supervises web, Celery worker and scheduler in one container.

**PhotoPrism.** No RAM minimum is stated. Raspberry Pi guidance is at least 4 GB RAM and 4 GB swap.
Hard memory limits are discouraged; if used, set `GOMEMLIMIT` to about 90 %. Indexing workers default
to the CPU count. <https://docs.photoprism.app/getting-started/faq/>,
<https://docs.photoprism.app/getting-started/config-options/>

**Celery (stable docs).**

- One worker consumes several queues with `-Q a,b,c`.
- `--concurrency` defaults to the CPU count. `--autoscale=MAX,MIN` works with prefork.
- Max tasks per child and max memory per child are prefork only.
  <https://docs.celeryq.dev/en/stable/userguide/workers.html>
- For long tasks the docs advise `worker_prefetch_multiplier=1` with `task_acks_late`, and the tasks
  must be idempotent. <https://docs.celeryq.dev/en/stable/userguide/optimizing.html>
- On Redis, each queue is a LIST named after the queue: LPUSH to publish, BRPOP to consume.
- Received messages move to the `unacked` hash and come back after `visibility_timeout`, which must
  match in every app.
- Priority steps add lists with separator bytes. This app sets none, so a queue's length is the length
  of one list. <https://docs.celeryq.dev/en/stable/getting-started/backends-and-brokers/redis.html>
- Embedding beat in a worker (`-B`) is described as convenient for a single node but not recommended for
  production. <https://docs.celeryq.dev/en/stable/userguide/periodic-tasks.html>

**Triton and TensorRT.**

- Under explicit model control only `--load-model` models load at start. After that, load and unload go
  through the model-control API.
  <https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_management.html>
- An `instance_group` can be `KIND_CPU` or `KIND_GPU`. Warmup holds a model not ready until it is done.
  The rate limiter has per-instance resources.
  <https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html>
- The statistics extension reports `last_inference` per model (milliseconds since the epoch; 0 or absent
  for a model that never ran, so a model that is loaded and never used needs its own "loaded since"
  clock, section 6.2). The model-management page says nothing about in-flight requests when a model is
  unloaded under explicit control, so this plan does not rely on any behaviour there (section 6.2).
  <https://github.com/triton-inference-server/server/blob/main/docs/protocol/extension_statistics.md>
- The 26.11 server here has `--cuda-memory-pool-byte-size` and `--pinned-memory-pool-byte-size`
  (checked with `tritonserver --help` in the running container).
- A TensorRT engine runs only on the kind of device that built it, with the same TensorRT version. The
  repo already records both per engine: `scripts/lib/model_stamps.sh` writes `compute_cap` and the
  TensorRT version into `precision.tsv`.
- Hardware-compatibility mode `kAMPERE_PLUS` lets one engine run on compute capability 8.0 or newer, at
  some speed cost. Turing (T4) cannot use it.
  <https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html>
- TensorRT 11.5 supports compute capability 7.5 and newer, so T4, Ampere, Ada and newer are all in.
  <https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html>

**vLLM.**

- `--gpu-memory-utilization` is the share of the card the instance may take. `--max-model-len` caps the
  context. `--enforce-eager` turns off CUDA graphs. `--cpu-offload-gb` works but is slow.
  <https://docs.vllm.ai/en/stable/configuration/engine_args.html>
- AWQ and GPTQ run on Turing and Ampere. <https://docs.vllm.ai/en/stable/features/quantization/>
- Sleep mode needs `--enable-sleep-mode` **and** `VLLM_SERVER_DEV_MODE=1`: the sleep and wake endpoints
  "are only available when passing `VLLM_SERVER_DEV_MODE=1`" and "should not be exposed to users". Level 1
  offloads the weights to host RAM, so the host needs RAM equal to the weights (15 GB or more here).
  <https://docs.vllm.ai/en/latest/features/sleep_mode.html>
  This plan therefore uses no vLLM sleep on `tiny` or `small` (the VLM is off there, section 6.5).

**PostgreSQL.**

- Start `shared_buffers` at 25 % of RAM, and use less on small systems. `work_mem` (4 MB default) applies
  per sort or hash. `maintenance_work_mem` defaults to 64 MB.
  <https://www.postgresql.org/docs/current/runtime-config-resource.html>
- `effective_cache_size` is a planner hint: 1/2 of RAM is conservative, 3/4 aggressive. A few hundred
  connections are fine; use a pooler for more.
  <https://wiki.postgresql.org/wiki/Tuning_Your_PostgreSQL_Server>
- Immich's standalone-Postgres page: VectorChord needs `vchord.so` in `shared_preload_libraries` and
  pgvector installed first. <https://docs.immich.app/administration/postgres-standalone>

**Web workers.**

- Gunicorn suggests (2 x cores) + 1 and says 4 to 12 workers usually suffice.
  <https://gunicorn.org/design/>
- FastAPI recommends one Uvicorn process per container under cluster replication. Several workers in one
  container is for a single server, and the total must fit in memory.
  <https://fastapi.tiangolo.com/deployment/docker/>

**NVIDIA video.**

- GeForce boards allow 12 concurrent NVENC sessions; NVDEC lists no limit.
  <https://developer.nvidia.com/video-encode-and-decode-gpu-support-matrix-new>
- DeepStream is free to use and distribute under NVIDIA's EULA. The EULA forbids use that would put it
  under an open-source licence, which is why the image is built locally.
  <https://developer.nvidia.com/deepstream-eula>
- DeepStream 9.2 on x86 needs Turing or newer and driver 595.58.03.
  <https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_Installation.html>

**Kubernetes.**

- KEDA's Redis Lists scaler takes `address`, `listName`, `listLength` (default 5),
  `activationListLength` (default 0), `passwordFromEnv`, `enableTLS` and `databaseIndex`. The password
  reaches the scaler through a `TriggerAuthentication` that references a Secret.
  <https://keda.sh/docs/latest/scalers/redis-lists/>
- The list length counts only messages not yet delivered. With `acks_late` a running long task is
  invisible to the scaler, so scale-down needs a termination grace period and a cooldown (lane 15).
- A ScaledObject drives a Deployment: KEDA handles 0 to 1 and the HPA handles 1 to N.
  <https://keda.sh/docs/latest/concepts/scaling-deployments/>
- A ScaledJob starts one Job per event. <https://keda.sh/docs/latest/concepts/scaling-jobs/>
- **Unconfirmed:** an official statement that the scaler works with Valkey. Valkey speaks the Redis
  protocol, and lane 15 proves the pair in a test cluster.
- GPU time-slicing in the GPU Operator gives no memory or fault isolation.
  <https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html>

**AWS.**

| Instance | vCPU | RAM | GPU | On-demand Linux $/h | per 730 h month |
|---|---|---|---|---|---|
| `g4dn.xlarge` | 4 | 16 GiB | T4 16 GB (Turing, 7.5) | 0.526 | about 384 |
| `g6.xlarge` | 4 | 16 GiB | L4 24 GB (Ada, 8.9) | 0.805 | about 588 |
| `g5.xlarge` | 4 | 16 GiB | A10G 24 GB (Ampere, 8.6) | 1.006 | about 734 |
| `g6e.xlarge` | 4 | 32 GiB | L40S 48 GB (Ada, 8.9) | 1.861 | about 1,359 |

- Prices are for us-east-1, read on 5 Dec 2026 from <https://instances.vantage.sh/aws/ec2/g4dn.xlarge>
  (same path for each type). The g4 spec is confirmed at <https://aws.amazon.com/ec2/instance-types/g4/>.
- gp3 includes 3,000 IOPS and 125 MB/s. The example price is $0.08 per GB-month, and snapshots
  $0.05 per GB-month. <https://aws.amazon.com/ebs/pricing/>
- The default quota "Running On-Demand G and VT instances" is 0 on many accounts, and the user must
  request an increase. <https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-quotas.html>
- A CloudFormation quick-create link takes `templateURL`, `stackName` and `param_<Name>`. `templateURL`
  "specifies the URL of the stack template located in an Amazon S3 bucket", so a GitHub release asset
  cannot be the template location (section 9.2).
  <https://docs.aws.amazon.com/AWSCloudFormation/latest/UserGuide/cfn-console-create-stacks-quick-create-links.html>
- AWS Marketplace AMI rules:
  - no critical or high unpatched CVEs;
  - no password authentication for SSH or services, and no built-in secrets or keys;
  - built in us-east-1 and region-agnostic;
  - no encrypted EBS snapshots in the AMI;
  - an AMI no older than two years;
  - a first-login web credential only if it is random per instance and changed at first use.
  <https://docs.aws.amazon.com/marketplace/latest/userguide/product-and-ami-policies.html>

**DigitalOcean and Vultr.**

- DigitalOcean Marketplace images are built with their Packer template on a small Droplet.
  - The image must pass `cleanup.sh` and `img_check.sh`, and needs cloud-init and openssh-server.
  - First-boot scripts go in `/var/lib/cloud/scripts/per-instance`, and passwords are made at boot.
  - Their guidance is to build on the smallest Droplet and disk (a disk cannot shrink later), so a
    first boot that pulls about 25 GB needs a large disk or an attached volume (section 10.5).
  <https://raw.githubusercontent.com/digitalocean/marketplace-partners/master/README.md>
- DigitalOcean GPU Droplets per hour: RTX 4000 $0.76, RTX 6000 $1.57, L40S $1.57, H100 $4.41 (the page
  does not name the architecture). A powered-off GPU Droplet is still billed, so the docs say "destroy".
  <https://docs.digitalocean.com/products/droplets/details/pricing/>
- **Unconfirmed:** whether a 1-Click listing can target GPU Droplets.
- Vultr marketplace apps come from a snapshot or from cloud-init vendor data, which Vultr prefers. The
  design target is a 2 vCPU, 2 GB, 8 GB-disk plan, and the filesystem should be as small as possible.
  <https://docs.vultr.com/platform/marketplace-vendor/build-images/check-the-requirements>
- Vultr Cloud GPU offers fractional A16 and A40 slices and whole L40S cards (<https://www.vultr.com/pricing/>).
  **Unconfirmed:** whether marketplace apps deploy on GPU plans.

**Homelab stores.**

- Immich's Unraid page lists a community Community Applications template and a Compose Manager route.
  <https://docs.immich.app/install/unraid/>
- TrueNAS 24.10 moved its apps to Docker Compose and accepts custom YAML.
- CasaOS apps are compose files with `x-casaos` metadata.
- Umbrel apps are an `umbrel-app.yml` plus a compose file pinned by digest.
- **Unconfirmed:** GPU support in Umbrel and the exact NVIDIA setup in TrueNAS. The only source found
  for TrueNAS is a forum, not vendor docs.

**TLS and CI.**

- Caddy gets and renews Let's Encrypt or ZeroSSL certificates automatically. It needs a public DNS name
  and ports 80 and 443. <https://caddyserver.com/docs/automatic-https>
- `hashicorp/setup-packer` (<https://github.com/hashicorp/setup-packer>) and
  `aquasecurity/trivy-action` (<https://github.com/aquasecurity/trivy-action>) are the CI building blocks.

**Windows laptops.**

- Docker Desktop GPU support needs the WSL2 backend and an NVIDIA driver with WSL2 GPU support.
  <https://docs.docker.com/desktop/features/gpu/>
- WSL2 gets 50 % of Windows RAM by default; `.wslconfig` raises it.
  <https://learn.microsoft.com/en-us/windows/wsl/wsl-config>

**What we take from this.**

1. Immich's floor (6 to 8 GB RAM, 4 containers) comes from one process per role and ML as one optional
   process with idle unload. We copy idle unload, the role split by setting, and the single-ML-process
   rule. Our Triton server already is the single ML process.
2. Paperless and FastAPI agree: few web workers on a small box.
3. Celery already supports one worker over many queues. No queue model changes.
4. TensorRT engines are tied to the GPU model, so engines are built on the target, or prebuilt per GPU
   model when a cloud image knows its GPU.

---

## 4. Three profiles from one codebase

**The name: "footprint".** `--profile` already means the Triton GPU profile
(`minimal|small|standard|full`), and `--tiers` means the features. The new choice is a third axis, so
it gets a new name. Reusing `--profile` would break every existing install command. To keep the two
axes apart, **no footprint and GPU profile share a name**: the footprints are `tiny|small|standard|scale`,
and the one GPU profile this plan adds is called `micro` (not `tiny`). `small` and `standard` exist on
both axes today; the footprint is the host-wide choice and the table below says which GPU profile each
footprint and card pair uses.

| Footprint (`OP_FOOTPRINT`, `--footprint`) | Who | Layout | Typical host |
|---|---|---|---|
| `tiny` | Laptop, small homelab | Home layout (about 9 to 10 containers) | 8 GB RAM for Docker, **6 GB NVIDIA GPU recommended** (RTX 2060 6 GB); a 4 GB card (RTX 3050 Ti) runs staged ingest, best effort, no bar until the laptop run (owner, 5 Dec) |
| `small` | Homelab, small cloud box | Home layout | 16 GB RAM, 8 to 12 GB GPU (RTX 3060 12 GB, RTX 4060 8 GB), or a 4 vCPU / 16 GiB cloud GPU instance |
| `standard` | Workstation, large cloud box | Today's layout (one container per queue) | 32 GB+ RAM, 16 GB+ GPU |
| `scale` | Service operator | Kubernetes (Helm), each worker kind its own Deployment | A cluster with GPU nodes |

**Footprint by card (which GPU profile each pair uses; the footprint wins on RAM, the card wins on
VRAM, and the lower of the two decides).** `_profile_for_free_gb` (`setup-openprocessor.sh`) maps free
VRAM to `minimal` below 12 GB, `small` from 12, `standard` from 16 and `full` from 40; the new rule only
caps it.

| Footprint | Free VRAM of the Triton card | GPU profile written | Notes |
|---|---|---|---|
| `tiny` | 3.2 GiB to under 6 GB | `micro` | staged ingest by default (section 6.3) |
| `tiny` | 6 GB or more | `micro` | a bigger card does not raise the profile: RAM is the limit |
| `small` | under 8 GB | refused unless `--force` | below the `small` plan peak |
| `small` | 8 to under 12 GB | `minimal` | the 8 GB budget row of section 6.3 |
| `small` | 12 GB or more (a 24 GB L4 with 16 GiB RAM lands here) | `small` | the card's extra room is unused; RAM decides |
| `standard` | under 16 GB | `minimal` or `small` by the existing rule | RAM is large, the card is small |
| `standard` | 16 GB or more | `standard`, or `full` at 40 GB and more | today's rule |

`auto` (the default) picks one from the host (section 7.2). The cloud box (P-cloud-box) is packaging
around `small` or `standard`, chosen by instance size. P-scale is the Helm chart; the compose installer
never writes `scale`.

**One line each.**

- **P-home (`tiny`, `small`)**: about 9 to 10 containers on one GPU. Two merged Celery workers serve all
  CPU queues. One or two API workers. A small Triton preload list with idle unload. Video, VLM, export
  and training are opt-in. Every feature that is off says why.
- **P-cloud-box**: a Packer-built AMI with the images pulled and the engines of the default install
  prebuilt (PE, YOLO, PP-OCR and the face models), with every model's licence shown (section 9.2).
  MobileCLIP, an opt-in encoder, is built at first boot only if the user chose it. A CloudFormation "launch stack" link whose template sits
  in a project S3 bucket. Caddy TLS. EBS for the database and engines, S3 for photos. The setup link
  appears in the SSH login banner.
- **P-scale**: a Helm chart with one Deployment per worker kind, each scaled by KEDA on its own Valkey
  list length. Stateless API replicas with one worker per pod. Triton and the frame engine together in
  a GPU pod. Postgres is CloudNativePG (or the compose Postgres) on our own vchord image.

---

## 5. The home layout

### 5.1 Containers

| # | Service | Image | Always | Notes |
|---|---|---|---|---|
| 1 | `postgres` | vchord (`docker/postgres`) | yes | small settings (section 5.4), measured on the vchord image |
| 2 | `valkey` | valkey | yes | `--maxmemory` 128 to 256 MB, policy `noeviction` (section 5.4) |
| 3 | `triton-server` | triton | yes | preload list per footprint (section 6.1) |
| 4 | `frame-engine` | frame-engine | yes | smallest sizes (today's non-`full` sizes) |
| 5 | `api` | server | yes | unchanged |
| 6 | `api-py` | openprocessor | yes | `API_WORKERS` 1 (`tiny`) or 2 (`small`) |
| 7 | `worker` | openprocessor | yes | the bulk queues (section 5.2); the `openprocessor` image carries ffmpeg after lane 6 |
| 8 | `worker-fast` | openprocessor | yes | `interactive`, `periodic`, `media_remux` |
| 9 | `jobs-beat` | openprocessor | yes | kept separate (Celery advises against `-B` in production) |
| 10 | `cropwright` | cropwright | yes (tier `cropwright`, on by default) | |
| (11) | `phone-upload` | tusd | when the phone app is used | 18 MiB |
| opt | `curation-detection-worker` | openprocessor | tier `curation` | |
| opt | `curation-vlm-worker` | openprocessor | tier `curation` with a VLM endpoint | |
| opt | `curation-probe-worker`, `curation-trainer`, `curation-mlflow`, `library-render`, `video-engine-0` | | tiers `curation`, `trainer`, `render`, `video` | `small` only; section 6 |

Result: 10 always-on containers, plus the one-shots `volumes-init` and `db-migrate`, which exit. The
library-only `small` install drops from 32 to 10 containers.

### 5.2 The two merged Celery workers

Both run `celery -A src.tasks.app worker` from the `openprocessor` image. Both use
`--prefetch-multiplier=1`, as the Celery optimizing guide advises for long tasks, and `-E` (events, as
today). Neither is a copy of an old worker with a new name: each service below is written from the
`-Q` line, env set, mounts, healthcheck and `stop_grace_period` of the services it replaces
(`docker-compose.yml`, `jobs-worker` at line 996 and its siblings), and lane 6 lists the env keys per
queue from that file, not from memory.

| Worker | `-Q` | Concurrency (`tiny` / `small`) | Recycling |
|---|---|---|---|
| `worker` | `jobs,library,library_scan,open_vocab,media_analyse,media_transcode,backup` plus `cluster,autolabel,assist_loop` when the `curation` tier is on | `OP_HOME_BULK_CONCURRENCY`: 1 / 3 | `--max-tasks-per-child=20 --max-memory-per-child=${OP_HOME_MAX_MEMORY_PER_CHILD_KB}` (KiB, as `OP_JOBS_MAX_MEMORY_PER_CHILD_KB` is today; Celery configuration reference, `worker_max_memory_per_child`) |
| `worker-fast` | `interactive,periodic,media_remux` | `OP_HOME_FAST_CONCURRENCY`: 3 / 3 | `--max-tasks-per-child=200` |

What each merged service must carry (these are the details that break health checks and tests if
left out):

- **`--hostname`.** `worker@%h` and `worker-fast@%h`. The healthcheck is
  `python /app/scripts/healthcheck/celery_pool_healthcheck.py worker` (and `worker-fast`): the script
  completes the prefix with the container's hostname and asks that node for `inspect stats`, so a
  merged worker without its own `--hostname` would probe a node that does not exist and stay unhealthy.
- **Signals and stop time.** `REMAP_SIGTERM=SIGQUIT` (soft shutdown: running tasks finish) as in
  today's workers. `stop_grace_period` is the largest of the members it replaces: `OP_STOP_GRACE_HOME`,
  default 210 s on `worker` (the `autolabel` and `assist_loop` value), 60 s on `worker-fast`.
- **Concurrency is a deliberate cut, and it is measured** (**OWNER** question 2 confirms where
  `media_remux` goes). Today `jobs` runs 4, `periodic` 2,
  `interactive` 2, `media_remux` 2 and `media_analyse` 8. With `tiny` at 1 on `worker`, one long
  `bulk_ingest_run` (queue `jobs`, `src/config/task_routes/families_c.py:11`) would hold the only slot
  for hours. So:
  - `media_remux` (a person waits for video playback) goes to `worker-fast`, not `worker`;
  - `worker-fast` runs 3 slots on both footprints, because `interactive`, `media_remux` and the 60 s
    `periodic` ticks (the idle unload, the reaper) share one pool, and two slots let one remux and one
    label operation hold the ticks;
  - lane 10 adds a bar: the start lag of the `periodic` tick stays under 30 s at p95 while a remux and
    a label operation run. If it does not, `periodic` gets its own small worker (a third container);
  - `worker` on `tiny` runs 1 slot on purpose: a second slot adds the RAM of a second ingest
    batch, which the 8 GB footprint may not afford. Lane 10 measures the cost of 2.
- **Recycling replaces `--max-tasks-per-child=1`.** `backup` and `library` use 1 today. In the merged
  worker the memory limit does that job. The lane measures the peak of a backup and of a library scan
  (section 11) and sets the limit from those numbers.
- **Env and mounts.** The union of the members' (below), with the `x-media-env` set that
  `media_analyse` and `media_transcode` use, and `OP_JOBS_*` for `jobs`.
- **Queue liveness** works unchanged. `src/tasks/queue_liveness.py` writes one `worker_capabilities` row
  for each queue a worker consumes (`consume_from`). The reaper fails the jobs of a queue whose profile
  never started (`QUEUE_PROFILE`); the merged workers consume every `core` queue. The `evaluator` and
  `overlay` profiles (`gpu_eval`, `arbiter`) have no consumer in the home layout, and the new compose
  test must expect that.

**`media_remux` and `media_transcode` need ffmpeg.** ffmpeg lives only in the `openprocessor-media`
image today. Lane 6 folds the `media` target into the `api` target of the root `Dockerfile`, one image
with ffmpeg, and deletes the `media` target, its `image_budgets.tsv` row and its key in
`scripts/lib/image_keys.sh`. The standard layout's `media-remux-worker` and `media-transcode-worker`
then run the `openprocessor` image too. That is one image fewer. The size budget today is 150 MB of
`media` over `api` (`scripts/release/image_budgets.tsv`); the lane raises the `api` budget by the
measured ffmpeg layer only, never by the 3.0 GB it holds now plus 150 MB, and deletes the `media` row in
the same change. **OWNER** (question 6): the main image's licence label becomes
"AGPL-3.0-or-later AND GPL-3.0-or-later" because of the bundled jellyfin-ffmpeg. The media image already
carries that label today.

**Mounts and secrets.** A merged container gets the union of its members' mounts: the SMTP password
(periodic), the backup secret and backup folder (backup), the library secret (library) and the VLM
keys (jobs). This trades isolation for footprint on a single-owner home host. The standard and scale
layouts keep each secret in its own container. SECURITY.md gets one paragraph that says so.

### 5.3 API workers

`API_WORKERS`: `tiny` 1, `small` 2, `standard` `min(nproc, 8)`. The `standard` cap drops from 32 to 8.
**OWNER** (question 7): today's 32 holds 12.8 GiB for no measured gain on a single host. Lane 10 runs a
UI-latency check at 8 against 32 before the cap ships.

**One writer of `API_WORKERS`.** Today two places write it: `api_workers_for_host` in
`scripts/lib/host_sizing.sh` (lines 8 to 23) and `scripts/lib/config.sh` (lines 274 to 288, which keeps
an existing `.env` value, else calls `api_workers_for_host`), and the compose default is `:-8`
(`docker-compose.yml:575`). The footprint table (`scripts/lib/footprint.sh`, lane 2) becomes the only
source: `api_workers_for_host` reads it, `config.sh` keeps calling it, and a test asserts that the
three places agree for each footprint and that the compose default equals the `standard` value.

`OP_DB_API_CONNECTIONS_TOTAL` goes from 128 to 16 in the home layout, and the per-process share
formula stays. Keep `--limit-concurrency=512` per process.

### 5.4 Postgres, Valkey, MLflow

| Setting | `tiny` | `small` | `standard` (today) |
|---|---|---|---|
| `OP_PG_SHARED_BUFFERS` | 256MB | 512MB | 512MB |
| `OP_PG_MAX_CONNECTIONS` | 60 | 100 | 400 |
| `OP_PG_MEM_LIMIT` | 1g | 2g | 4g |
| `effective_cache_size` (new `-c`, `OP_PG_EFFECTIVE_CACHE_SIZE`) | 2GB | 4GB | 8GB |
| `work_mem` (new `-c`, `OP_PG_WORK_MEM`) | 4MB | 8MB | 16MB |
| `maintenance_work_mem` (new `-c`, `OP_PG_MAINTENANCE_WORK_MEM`) | 64MB | 256MB | 512MB |
| `OP_VALKEY_MAXMEMORY` / `OP_VALKEY_MEM_LIMIT` | 128mb / 256m | 256mb / 512m | 1gb / 2g |

- These follow the PostgreSQL resource guide and the tuning wiki (section 3), scaled to the RAM the
  footprint grants. **They are proposals for the old pgvector image.** The vchord image preloads
  `vchord.so` and builds its index differently (k-means lists, then a rerank), so its resident memory
  and its `maintenance_work_mem` need are different. Lane 10 re-measures every row of this table on the
  vchord image before the values are written into `footprint.sh`'s final form.
- The vector index builds need `maintenance_work_mem`. Lane 10 measures a `vchordrq` index build of
  50,000 vectors at 256MB, on the vchord image, and moves the value if the build spills or fails.
- The connection total must stay under `OP_PG_MAX_CONNECTIONS`: API processes x pool share, plus every
  worker process, plus beat (ARCHITECTURE.md "Scaling notes"). Lane 6 adds a compose test that computes
  it for each footprint.
- **Valkey is `noeviction`** (`docker-compose.yml`, the broker comment): a full broker refuses new
  messages, it does not drop old ones. Lowering it to 128 MB on `tiny` without a measurement could make
  a 50,000-photo enqueue fail. So: lane 10 records the peak `used_memory` of Valkey under the largest
  enqueue plus job events, and the bar is **peak under 50 % of `maxmemory`**; lane 6 adds a refusal
  test that a full broker makes the enqueue fail loudly (an error to the caller and a job marked failed
  with a reason), never a silent loss.
- MLflow, when on, runs with `--workers 1` in the home layout (MLflow CLI reference,
  <https://mlflow.org/docs/latest/api_reference/cli.html>, option `--workers`). Its 2.4 GiB is mostly
  the default worker count.

### 5.5 RAM budget per container (planning figures; lane 10 replaces them with measured peaks)

| Service | `tiny` limit | `small` limit | Expected rest |
|---|---|---|---|
| postgres | 1g | 2g | 0.4 to 1 GiB |
| valkey | 256m | 512m | < 50 MiB |
| triton-server | reservation 1g, no limit | reservation 1.5g, no limit | 1 to 1.5 GiB |
| frame-engine | reservation 512m | reservation 768m | 0.3 to 0.5 GiB |
| api | 256m | 256m | 0.23 GiB |
| api-py | 1g | 1.5g | 0.5 GiB per worker |
| worker | 1.5g | 3g | 0.35 GiB plus the running tasks |
| worker-fast | 1g | 1g | 0.35 to 0.5 GiB (3 slots; media_remux runs ffmpeg) |
| jobs-beat | 384m | 512m | 0.3 GiB |
| cropwright, phone-upload | 64m each | 64m each | < 50 MiB |
| **Sum of limits** | **about 7.0 GiB** | **about 11.2 GiB** | **about 4.5 GiB (`tiny`), 5.5 to 6.5 GiB (`small`)** |

Hard limits go on the Python containers, Postgres and Valkey. An out-of-memory then kills one
container, which compose restarts; the host does not thrash. Triton and the frame engine keep
reservations only, because model servers pin host memory unpredictably
(`docs-site/docs/deployment/sizing-and-storage.mdx`).

---

## 6. One GPU: memory budget and sequencing

### 6.1 One preload list setting instead of overlay copies

Today, changing the Triton model list means copying the whole `command` into an overlay
(`docker-compose.ingest-focus.yml`, `docker-compose.faces-off.yml`), with a test that keeps each copy
in step. A footprint-driven list would add a third and a fourth copy. Lane 3 replaces the copies with
one setting:

- `OP_TRITON_PRELOAD`: a comma list of the models Triton loads at start. The installer and
  `./openprocessor` write it from the footprint table (`footprint.sh`), `OP_FACES_ENABLED`,
  `OP_CORE_ENCODER` and the tiers. The compose default is today's full list.
- A small start script in the Triton image (`docker/triton/start.sh`, copied by `Dockerfile.triton`)
  turns the list into `--load-model=` flags and `exec`s `tritonserver`, so `tritonserver` stays PID 1
  (the CUDA IPC rule in the compose comment) and runs as `triton-server` (uid 1000, the image's `USER`).
  **It does not replace the image's entrypoint.** `Dockerfile.triton` keeps NVIDIA's own `ENTRYPOINT`
  from the base image (`/opt/nvidia/entrypoint.d`: the banner, the driver and shared-memory checks) and
  `CMD ["tritonserver", "--model-store=/models"]`. The compose `command` becomes
  `["/opt/openprocessor/start.sh", <the flags that are not --load-model>]`, so NVIDIA's entrypoint runs
  first and then execs the script. Lane 3 checks the inherited entrypoint with `docker inspect` and
  tests that the script never sets `ENTRYPOINT`, keeps every non-`--load-model` flag of today's command
  and, with an empty list, loads nothing.
- `OP_TRITON_ON_DEMAND` (`true|false`) replaces `OP_LOAD_PROFILE`. `src/clients/model_residency.py`
  `on_demand()` reads it.
- `OP_LOAD_PROFILE` goes into `src/config/retired_env.py`, with a message that names the two new keys.
  Delete `docker-compose.ingest-focus.yml`, `docker-compose.faces-off.yml`, their branches in
  `scripts/lib/compose_files.sh` and their tests
  (`tests/compose/test_ingest_focus_overlay.py`, `tests/compose/test_faces_off_overlay.py`).
- **Every user of the retired setting and of the old command moves in the same lane** (lane 3's file
  list is complete; a test greps for `OP_LOAD_PROFILE` and fails on a leftover):
  `src/services/engine_inference.py` (docstring, line 284), `env.template` (line 887), `CHANGELOG.md`,
  `tests/clients/test_triton_pool_bounds.py`, `tests/test_model_residency.py` (about 12 uses),
  `tests/installer/test_cli_compose_files.py`, `tests/installer/test_compose_file_list.py`,
  the compose tests that read the `command` for `--load-model` (`tests/compose/test_n0_bed.py`,
  `tests/compose/test_mounts_and_env_wiring.py`, `tests/compose/test_triton_service_shape.py`), the
  scripts that name the list (`scripts/lib/export.sh`, `scripts/lib/export_steps.sh`,
  `scripts/lib/setup_services.sh`), the per-card Triton generator `gpu_triton_cards_overlay` in
  `scripts/lib/gpu.sh` (it extends `triton-server`, so it must carry the variable and the start
  script), and the docs (`docs/PERFORMANCE.md`, `docs/WHITEPAPER.md`,
  `docs-site/docs/operations/frame-engine.mdx`, `docs-site/docs/operations/ingest-load-profile.mdx`,
  `docs-site/docs/deployment/gpu-sizing.mdx`, INSTALLATION.md).
- **Memory reservation.** `triton-server` reserves 4 GB of host memory (`deploy.resources.reservations.memory`,
  `docker-compose.yml` line 201) and has `shm_size: 8g`. The home overlay overrides the reservation
  (1g on `tiny`, 1.5g on `small`, section 5.5); `shm_size` is a cap, not an allocation, and stays (it
  matters under an 8 GB WSL VM only if it were used, which lane 10 checks on `tiny`).

### 6.2 Idle unload (Immich's model TTL, for Triton)

- A new beat tick, `op.periodic.model_idle_unload`, runs every 60 s on `periodic`. Beat already runs
  only once (the beat lock). The tick runs only when `OP_TRITON_ON_DEMAND=true`.
- **It acts only on an explicit allow-list**, never on "every model that is READY and not preloaded".
  The list is the base models the installer exports (`scripts/lib/model_groups.sh`: the faces FP32
  pair, OCR, the encoder text towers, the PE crop encoder, the optional base detectors), kept in
  `src/services/models/idle_unload.py`. **Promoted project models and region-detector models that a
  person trained are never on it**, whatever their state: they are served by names the projects own
  (`src/services/models/model_unload_guard.py` explains why unloading them breaks live serving), and a
  test lists a promoted model among the READY ones and asserts the tick leaves it alone. Models in
  `OP_TRITON_PRELOAD` are also never touched.
- **"Idle" has two clocks, not one.** Triton reports `last_inference` per model, but a model that was
  loaded and never used reports none. The tick keeps a "loaded since" marker: the first pass that sees an
  allow-list model READY writes the time into a deployment-settings document
  (`deployment_settings('triton_model_residency')`: model name to first-seen time and the
  `inference_count` seen at the last pass), and removes the entry when the model is unloaded or no longer
  READY. A model's idle time is `now - max(last_inference, loaded_since)`. The write happens only when
  an entry is new or removed, not on every pass. Without the marker the tick would either unload a
  model the moment it was loaded or never unload one that was never called.
- It unloads through the model-control API when the idle time is over `OP_TRITON_IDLE_UNLOAD_S` (default
  300 s, Immich's default; 0 turns the tick off) **and the model's `inference_count` equals the count the
  previous pass recorded** (a quiet-check: a model that served a call since the last pass is kept).
- **The unload race, and which side handles it.** Triton's documentation says nothing about requests in
  flight while a model is unloaded under explicit control, so nothing here relies on it. The frame
  engine is a Rust client that calls Triton directly, so a Python retry inside
  `model_residency.ensure_loaded` does not cover it. The rule: every caller that needs an on-demand model
  calls `ensure_loaded` first (as today), and the **engine call site in Python**
  (`src/services/engine_inference.py` and the ingest path that calls it) retries once, after
  `ensure_loaded`, when the engine answers `UNAVAILABLE` (the frame engine already surfaces that as
  `EngineUnavailableError`, and `src/services/models/model_wait.py` already waits for it in jobs). The
  Rust engine is not changed. Lane 4 starts by reading those call sites and confirms where the answer
  surfaces; if the engine hides it, lane 4 stops and reports. The retry is bounded and a second failure
  fails the call. `model_wait` must treat "an on-demand model that is unloaded" as retryable by
  `ensure_loaded`, not as a fault (section 6.6).
- Files:
  - `src/services/models/idle_unload.py` (logic and the allow-list; the Triton client is injected);
  - `src/tasks/periodic.py` (registration);
  - `src/tasks/beat_schedule.py` (schedule, only when on demand);
  - `src/clients/model_residency.py` and `src/services/engine_inference.py` (the retry);
  - `src/services/models/triton_control.py` (reuses `load_model_safely`'s unload).

### 6.3 GPU budget per footprint

These are planning figures from the "alone" table (which over-counts the shared runtime). Lane 10
replaces them with measured peaks.

| Footprint | Card | Preloaded (resident) | Loaded on demand, unloaded when idle | Frame engine | Planned peak |
|---|---|---|---|---|---|
| `tiny` (staged, the default) | 4 to 6 GB | detector and library encoder (image) at batch 4 | one pass at a time: faces (uint8), then OCR; the encoder text tower; the FP32 face pair | smallest sizes, 1 lane | the largest single pass plus Triton's empty 390 MiB and the engine's 586 MiB; the bar is **peak under 3.2 GiB** on a card held to 3.2 GiB free (below) |
| `tiny` (all-resident, only if measured to fit) | 6 GB | detector, encoder image, faces uint8, OCR | text tower, FP32 faces | smallest sizes, 1 lane | under the card's free memory; decided by lane 10, not assumed |
| `small` (8 GB) | 8 GB | detector, faces uint8, encoder image and text | OCR, FP32 faces, PE crop encoder | smallest sizes | ≤ 7.0 GiB |
| `small` (12 GB) | 10 to 12 GB | detector, faces uint8, encoder, OCR | FP32 faces, PE crop encoder (curation) | smallest sizes | ≤ 10.5 GiB |
| `standard` | 16 GB+ | today's list (or `ingest`) | | profile sizes | today |

**Why `tiny` is staged ingest by default.** From the measured table
(`docs-site/docs/deployment/gpu-sizing.mdx`): detector 2,470 MiB alone, SCRFD uint8 1,508, OCR
recognizer 1,550, PE image 952, Triton empty 390, plus the frame engine's 586 MiB and one CUDA context
per process. Batch 4 shrinks the detector, but detector, encoder, faces and OCR together with those two
fixed costs are well over 3.2 GiB, so an all-resident `tiny` plan is not expected to fit and the table
does not present it as the expectation. A 4 GB card under Windows never has 4.0 GiB free (the desktop
compositor holds some); a 3050 Ti 4 GB usually shows about 3.2 to 3.5 GiB free. So the **test card is
held to 3.2 GiB free**, not 4, and the installer's floor for `tiny` is 3.2 GiB free (section 7.2).

**The honest laptop outcome** (owner, 5 Dec): a 6 GB card is the recommended minimum for `tiny`; a 4 GB
card is "staged, best effort, no bar" until lane 11 measures the laptop, and the docs say so in those
words. The aim on these cards is sharing the one GPU without contention: the heavy ML features (VLM,
video analysis, training, rendering) are off or opt-in, and basic photo processing, organizing and the
core ML (detection, library embeddings, and faces and OCR in their staged passes) stay on.

**Smaller engines for small cards.** Batch size is the lever the gpu-sizing page names. MobileCLIP's
image tower at batch 32 holds high-resolution feature maps. Lane 5 adds a GPU profile `micro` (the
footprint is `tiny`; the GPU profile is `micro`, so the two never share a name):

- one instance per model, max batch 4, preferred batch 4;
- frame-engine smallest sizes;
- a new `config_templates/profiles/micro.json` and rows in `scripts/lib/trt_engine_batch.tsv`;
- `trt_settings.sh` builds with a 1 GB workspace.

`small` footprints use the existing `minimal` or `small` GPU profile (table in section 4).

**The `tiny` default and its check (lane 5 decides the code, lane 10 measures).**

- An ingest plan runs every branch of one photo in one frame-engine call. All the models of the plan
  must be resident at once while it runs. A staged plan splits the branches over passes.
- **Staged ingest is the default for `tiny`.** `OP_STAGED_INGEST=true` is a value of the footprint table
  (lane 2) that `tiny` sets and `small` does not.
  - The ingest plan is `detect,embed_frame` only.
  - A follow-up pass runs `faces,face_embed` and then `ocr` over photos missing those analyses. Each
    pass loads only its models (`ensure_loaded`), and the idle unload frees them afterwards.
  - The follow-up reuses the existing re-analysis path (the analysis ledger that
    `src/domain/photo_refresh.py` refers to, and the job kinds in `src/config/job_kinds/`). Lane 5
    names the exact job after reading that code. If no re-analysis job fits, lane 5 stops and
    reports; it does not invent a second ingest path.
- **The all-resident plan is the exception**, and only the measurement can grant it. In the first GPU
  window of the single wave (section 11.3), the harness measures the all-resident `tiny` plan with
  Triton and the frame engine together on a card held to **3.2 GiB free**. If that peak is under 3.2 GiB
  the footprint table sets `OP_STAGED_INGEST=false` for `tiny` on cards of 6 GB and more; otherwise
  staged stays. The code of lane 6 onward does not wait for this: staged ingest is a runtime choice, and
  the value is one row of the table.
- The decision and the numbers go into this file's section 11 table after the window; nothing waits on
  them.

**Encoders.** PE-Core's two engines take less card memory than MobileCLIP2-S2's in the measured table:
952 + 726 MiB against 1,654 + 746 MiB at batch 32. So `tiny` and `small` default to PE when it fits.
MobileCLIP stays a choice under its licence prompt, as today.

### 6.4 Sequencing GPU jobs on one card, without the Docker socket

On one card, Triton and the frame engine stay resident. Training, the probe, slideshow rendering and
video analysis compete for what is left. Today the GPU arbiter stops sibling containers through the
Docker socket. That is opt-in because it gives a container root-equivalent control of the host
(`docker-compose.gpu-arbiter.yml` header). The home footprints get a **home GPU sequencer** that
works through service APIs only:

1. A GPU job (train, probe, render) takes its card reservation as today (`gpu_reservations`,
   `src/tasks/runtime/gpu_claim.py`).
2. The `model_idle_unload` tick also serves confirmed claims. It holds the bulk queues that feed
   ingest **with its own hold, not the people's pause**. The queues page's pause
   (`pause_queue` and `resume_queue` in `src/services/jobs/queue_controls.py`, one deployment-wide row per
   queue in `src/db/repos/queue_controls.py`, requester `api`) is a person's switch: if the sequencer
   used it, a person pressing "resume" would end the sequencer's hold, and the sequencer would resume a
   queue a person had paused. The sequencer's hold is a second source that the worker claim and the
   reaper read next to the row (a field of the arbiter's own deployment-setting document), and each
   side clears only its own. Lane 9 reads the claim and reaper code and confirms the two readers; a red
   test shows a person's resume leaves the sequencer's hold standing, and the reverse.
   It then unloads every Triton model on the allow-list of section 6.2 that the claim does not need
   (model-control API). It records the claim as confirmed in the same deployment setting the arbiter uses
   (`vlm_paused_for_training`).
3. When the job ends, the tick reloads the preload list and releases its hold.
4. Fail closed as today. A claim that cannot be confirmed within `OP_GPU_CLAIM_WAIT_S` fails the job
   with `gpu_busy`.

**No vLLM sleep in the home footprints.** The VLM is off on `tiny` and `small` (section 6.5), and vLLM's
sleep mode needs `VLLM_SERVER_DEV_MODE=1` (endpoints "should not be exposed to users") and level 1
offloads the weights to host RAM, which a home box does not have to spare (section 3). Any vLLM part of
the sequencer is out of scope until `standard` needs it, and then it states the flag and the RAM.

**How the two arbiters cannot both act.** The Docker-socket arbiter lives on its own `arbiter` queue
and worker and takes the Postgres advisory lock `GPU_ARBITER` (`src/services/periodic/gpu_arbiter.py`,
`src/config/advisory_locks.py`). The home sequencer takes **the same advisory lock** and the same
settings document, so two actors cannot run a pass together even by mistake. In addition the choice is
made once, from `OP_FOOTPRINT`: `tiny` and `small` use the sequencer; `standard` uses the arbiter if its
overlay is on; the installer refuses to start the arbiter overlay with a home footprint (the overlay
gives up the socket for nothing there). A compose test covers the refusal.

The Docker-socket arbiter stays as the standard layout's opt-in. Files: `src/domain/gpu_arbiter_state.py`
(the state rules, extended), `src/services/models/idle_unload.py` (the actions),
`src/db/repos/queue_controls.py` or the arbiter document's repository (the second hold source) and
`src/tasks/runtime/gpu_claim.py` (unchanged wait).

### 6.5 Video, VLM and rendering on small cards

- **Video analysis.** Off on `tiny`. On `small` it is opt-in with `OP_VIDEO_ENGINE_SLOTS=2` and
  `OP_VIDEO_ENGINE_FRESH_SLOTS=1`; lane 10 measures VRAM per slot. The licence prompt stays. Without the
  tier, videos are registered and played but not analysed, as the installer already says.
- **Transcoding.** NVENC when present. GeForce allows 12 concurrent sessions, which is far above the
  home concurrency. libx264 otherwise, as today.
- **VLM.** Off on `tiny` and `small`, because every catalog row needs 15 GB or more. The library works
  without it: memory titles use templates, and the photo lookup answers 409 `vlm_not_configured` with a
  sentence. Users can register a remote OpenAI-compatible endpoint (another machine, or a hosted API
  behind the existing `vlm_external_not_acknowledged` consent).
- **Rendering.** `library-render` (the `render` tier) is opt-in on `small` and runs as a GPU job through
  the sequencer.

### 6.6 Readiness with on-demand models

Without a change here, idle unload turns the stack permanently red. `/ready` answers 503 unless every
required model is READY (`src/routers/health.py`, `_probe_required_models`, built on
`src/services/models/model_readiness.py`, `required_model_names()`), and so do the three other readers
of the same list: the worker model wait (`src/services/models/model_wait.py`), the installer's own
wait (`scripts/lib/api_ready.sh`, which reads the `required` count from the `/ready` body) and the
"Setting up" page (section 10.5), which reads `/ready`. The default required set is the detector, the
face models, the library encoder's image, crop and text engines, and the PE image and crop encoders
when the curation tier is on; the installer writes it as `OP_REQUIRED_MODELS`
(`model_setup_required_models`, `setup-openprocessor.sh`). A `tiny` stack preloads only the detector and
the encoder image, and the tick then unloads the rest, so the first boot and every unload would fail
`/ready`, hold the dependants and keep the setup page up for ever.

The rule (lane 3 writes it and its red test; lane 4 depends on it):

- **When `OP_TRITON_ON_DEMAND=true`, the required set is split.** The models in `OP_TRITON_PRELOAD`
  must be READY, as today. Every other model of the required set must only be **loadable**: present in
  Triton's repository index, with state READY or `UNAVAILABLE` with the reason `unloaded` (Triton's
  repository extension names that reason; lane 3 confirms the wording against
  `extension_model_repository.md`). A model missing from the index, or `UNAVAILABLE` with a load error,
  is still not ready: an engine that was never built keeps failing closed.
- `required_model_names()` applies the split itself, so a stale `OP_REQUIRED_MODELS` written before a
  footprint change cannot hold readiness hostage. `footprint.sh` also writes `OP_REQUIRED_MODELS`
  (the preload list intersected with the install's models), so the file and the code agree.
- `models_not_ready()`, `_probe_required_models` (the response keeps the `required` count and lists the
  on-demand models separately as `loadable`) and `model_wait.retry_while_models_load` use the same split:
  a job that meets an unloaded on-demand model calls `ensure_loaded` and goes on, instead of waiting for a
  state that will never arrive or failing.
- **Tests, red first:** `tests/test_model_readiness.py` ("an unloaded on-demand model does not fail the
  required set; a missing one does"), `tests/test_model_wait.py` (new: an unloaded on-demand model is
  loaded, not waited for) and, pending the wave run, `tests/integration/test_health_endpoints.py` (a live
  `/ready` stays green across an idle unload).
- The capability document (section 8) reads the same split, so a model that is loadable is not shown as
  "not built".

---

## 7. Installer and CLI

### 7.1 Flags and settings

- `setup-openprocessor.sh --footprint auto|tiny|small|standard`, written as `OP_FOOTPRINT` in `.env`.
  `auto` is the default on a fresh install. A re-run keeps the installed value, as the encoder and the
  GPU placement already do.
- `scripts/lib/footprint.sh` (new, sourced by the installer and `openprocessor`) holds the one table of
  values per footprint. **Lane 2 writes it, before the lanes that consume it** (the home layout, the
  capability document, the installer):
  - `API_WORKERS` (the one writer, section 5.3), `OP_HOME_BULK_CONCURRENCY`,
    `OP_HOME_FAST_CONCURRENCY`, `OP_HOME_MAX_MEMORY_PER_CHILD_KB`, `OP_STOP_GRACE_HOME`;
  - the `OP_PG_*` and `OP_VALKEY_*` values of section 5.4;
  - `GPU_PROFILE`, `OP_TRITON_PRELOAD`, `OP_TRITON_ON_DEMAND`, `OP_TRITON_IDLE_UNLOAD_S`,
    `OP_STAGED_INGEST`, and `OP_REQUIRED_MODELS` (section 6.6);
  - `OP_DB_API_CONNECTIONS_TOTAL`, and the default tiers.

  Its first values are the proposals of this plan, marked proposed; lane 10 replaces them with measured
  values, which changes numbers in the table and no code. A test keeps it equal to the Python twin
  (below), the way `pe_crop_mib` is kept equal across files today.
- `src/config/footprint.py` (new, lane 2) is the Python twin. It reads `OP_FOOTPRINT` and refuses an
  unknown value. It is used by the readiness split (section 6.6), the capability route (section 8) and
  the home GPU sequencer.
- `scripts/lib/compose_files.sh`: add `docker-compose.home.yml` when `OP_FOOTPRINT` is `tiny` or
  `small`.
- `docker-compose.home.yml` (new overlay):
  - adds `worker` and `worker-fast` with the commands of section 5.2;
  - moves every one-queue worker it replaces into the profile `split-workers`, so they do not start
    (Compose profiles: <https://docs.docker.com/compose/how-tos/profiles/>);
  - sets the memory limits of section 5.5, and overrides the 4 GB memory reservation of `triton-server`
    (section 6.1);
  - keeps `shm_size: 8g` on Triton and `256m` on Postgres, which are caps, not allocations (a note in
    the overlay says so, for readers on an 8 GB WSL VM).

  The base `docker-compose.yml` stays the standard layout, deploy-safe as before.
- `./openprocessor footprint` (new subcommand in `openprocessor`, implemented in
  `scripts/lib/cli_core.sh`) prints the footprint and the values in force, and what is off and why.
  `./openprocessor footprint set tiny|small|standard` rewrites the values and restarts the stack. It is
  refused while a job holds a GPU claim.

### 7.2 Choosing `auto`

The installer reads three things:

- RAM for Docker: `MemTotal` of `/proc/meminfo`, which inside WSL2 is the WSL VM's limit, not the
  laptop's;
- CPU count: `nproc`;
- the free VRAM of the Triton card: `nvidia-smi`, already read by the GPU plan.

| Rule (first match wins) | Footprint |
|---|---|
| no NVIDIA GPU, or the NVIDIA runtime missing from Docker | refuse, with the sentence of section 10.4 (**exit code 4**, `EXIT_GPU`, "no usable GPU / GPU plan refused"; 9 is `EXIT_CONSENT` and is not used here) |
| RAM < 7 GiB or free VRAM < 3.2 GiB | refuse unless `--force` (named reason, exit code 4) |
| RAM < 14 GiB or free VRAM < 7 GiB | `tiny` |
| RAM < 28 GiB or free VRAM < 14 GiB | `small` |
| otherwise | `standard` |

The GPU profile of the chosen footprint and card then comes from the table in section 4.

**Changes to the plan's refusals (one lane, one change).** Today the core tier needs 8 GB free on the
Triton card (`_triton_need_gb minimal` = 8, floor message "no GPU has at least 8 GB of free VRAM"). That
floor becomes the footprint's planned peak: 3.2 GiB free for `tiny` (the card held to 3.2 GiB free in
the test, section 6.3), 7 GiB for `small` on an 8 GB card. The engine build floor (`export_need_gb`)
gets a `micro` row with the 1 GB workspace. **Lane 8 changes `_triton_need_gb`, `export_need_gb` and
`_profile_for_free_gb` once, and reads the floors from the footprint table** (`footprint.sh`: the
minimum free VRAM and RAM per footprint, the proposals above). Lane 10 measures the real peaks and, if a
floor moves, edits one number in that table, not code. Lane 5 only adds the `micro` profile rows and
does not touch those floors. A `tiny` engine build on a 4 GB card is part of lane 10's
measurement. On WSL2 the free figure is what `nvidia-smi` reports at install time, which already
excludes the desktop's share.

**The printed plan.**

- Add a `FOOT` line, for example
  `FOOT small: 10 containers, API 2 workers, worker 3 + fast 2, Triton preload 6 models, idle unload 300 s`.
- Extend the `OFF` line with the footprint's reasons, for example
  `OFF video (footprint tiny: needs a 6 GB card), vlm (footprint small: catalog models need 15 GB+)`.

### 7.3 Windows (WSL2) hosts

- The installer detects WSL from `/proc/version`. When the WSL VM has less RAM than the chosen
  footprint needs, it prints the `.wslconfig` lines to set (`[wsl2]` `memory=10GB` for `small` on a
  16 GB laptop). The Microsoft default is 50 % of Windows RAM.
- The GPU plan's per-process VRAM reading (`--query-compute-apps`) does not return per-process data
  under WSL2. The plan falls back to the card's used and total memory there. **Unconfirmed**; lane 11
  checks it on the laptop.

---

## 8. Telling the user what is on and off

**One served capability document.** Today each feature reports its own availability:
`LibrarySettings.faces_available`, `lookup_available`, `ReviewTab.available`,
`EmbeddingModelEntry.unavailable_reason`, and the 409 `project_tiers_off`. Lane 7 adds one read-only
route that Cropwright reads once per session:

- `GET /curation/system/capabilities` (new). It returns `footprint`, `tiers`, `gpu`
  (`name`, `memory_mib`, `compute_capability`, `budget_mib`) and `features`: one row per feature with
  `name`, `available` (bool), `reason` (closed vocabulary: `tier_off`, `footprint_off`, `gpu_too_small`,
  `model_not_built`, `endpoint_not_configured`) and `words` (one sentence the screen shows, US English).
- The features are `video_analysis`, `local_vlm`, `photo_lookup`, `training`, `slideshow_render`,
  `workspaces`, `faces`, `copy_text`, `semantic_search`, `phone_upload` and `model_upload`.
- The rows are computed in `src/services/system_capabilities.py` (new) from `installed_tiers()`,
  `src/config/footprint.py`, the serving inventory (`serving_reports`, which uses the loadable-or-ready
  split of section 6.6, so an idle-unloaded model is not shown as "not built") and the VLM activation.
  The handler stays thin and sits in the router family that already serves `{api_prefix}/system/status`
  (`src/routers/curation/global_status.py`). A docs page may name the route only after `make contracts`
  has put it in `contracts/openapi/curation.json` (the docs checker enforces this). The wire model is `src/schemas/curation/system.py`
  (or the module that holds `SystemStatus` today).
- **Fail closed.** A route whose feature is off answers 409 with that feature's reason code and
  sentence. Existing codes (`project_tiers_off`, `vlm_not_configured`) keep their names. New refusals
  use `feature_off` with `reason` in the body, the shape of `project_tiers_off`. Routes that answer 503
  while their worker is down (`POST /models/upload`, `POST /models/{model_name}/export`) answer 409
  `feature_off` with `reason: footprint_off` when the footprint leaves the export worker off, and a
  sentence that names the command that turns it on.
- **Cropwright.**
  - Reads the document into a store (`frontend/src/lib/stores/capabilities.ts`, using the `$stores`
    alias).
  - Hides the entry points of features that are off, keeps one place that lists them with their
    sentence (the admin's System page), and never shows a dead button.
  - The frontend types come from the contract (`make contracts`).
- `make contracts`, and commit `contracts/` in the same commit as the route.

---

## 9. P-cloud-box (AWS first, any cloud second)

### 9.1 What the user does

1. Opens the "Launch stack" link on the docs page. It is a CloudFormation quick-create link whose
   `templateURL` is an **S3 URL** in the project's public template bucket, with a versioned path per
   release (`.../<version>/openprocessor-single.yaml`). AWS accepts only an S3 URL there; a GitHub
   release asset URL does not work (section 3). The bucket belongs to a project AWS account and is an
   owner decision (question 5).
2. Picks the instance type (default `g6.xlarge`), a key pair, the hostname (optional) and the bucket
   choice (new or existing). A parameter `EnableSessionManager` (default yes) adds the SSM managed
   policy to the instance role, so a user without an SSH key can still open a shell and read the
   banner.
3. Waits for the stack. The output shows the address and the SSH command. **The outputs never carry the
   setup link.**
4. Opens a shell (SSH or Session Manager). The login banner shows the owner's one-time setup link,
   and the banner is the only place it is printed (below).
5. Opens the link, sets a password or passkey, and uses the app.

AWS Marketplace accepts a first-login credential that is random per instance and changed at first use.
The one-time setup link meets that rule: it is random, single use, and forces a password.

**The setup link: where, how long, how to get another.**

- **One place.** The banner (`/etc/update-motd.d/90-openprocessor`), shown only while the owner has not
  set up (the same condition `print_owner_setup_link` in `scripts/lib/setup_access.sh` uses). On a
  marketplace or store install the first-boot script runs the installer with its output kept out of
  the cloud-init and system logs, so the link is not written to any log, to the CloudFormation
  outputs, or to the instance user-data. (On someone's own computer the installer prints it to that
  terminal, as today; a terminal is not a log.)
- **Expiry and re-issue.** It is the existing 72-hour link (`scripts/lib/cli_core.sh`, `user
  setup-link`). If nobody opens it, it expires; the person who launched the stack opens a shell and
  runs `./openprocessor user setup-link` for another. Until the owner has set up, the app has no
  account and answers sign-in routes only, so an unclaimed public box exposes the sign-in page and
  nothing else, and the docs page tells the user to claim the box within the hour.
- **The edge starts last.** On a first boot the HTTPS edge starts only after the secrets exist and
  the owner link is made, so nothing answers on the public IP before the box is ready to be claimed.

### 9.2 Pieces (lane 13)

**What is inside a public AMI, and the licences of the weights (owner, 5 Dec).** An AMI with TensorRT
engines redistributes the model weights they were built from. `ATTRIBUTION.md` says the InsightFace
`buffalo_l` weights (SCRFD and ArcFace, which the default library install uses for faces) are
non-commercial research only, and MobileCLIP2's `apple-amlr` weights are research only. The owner's
decision is that the project is free and open source, so the image may carry them with their notices
and users decide. So:

- **The AMI carries the engines of the default install:** PE-Core (Apache-2.0), YOLO (AGPL-3.0, source
  offered), PP-OCR (Apache-2.0) and the InsightFace face engines (non-commercial terms, shown). The
  library encoder stays PE by default. **MobileCLIP is an opt-in encoder with its own typed
  acceptance today (`--encoder mobileclip`), so it is built on the instance only when the user chooses
  it**; the installer's choice is unchanged and no new consent step is added.
- **Every image and every first boot shows each model's licence.** A licence notice screen (the login
  banner, the "Setting up" page and the docs) lists each model in the image with its licence name and
  a link to the licence text, and says plainly that InsightFace's weights are non-commercial research
  use and MobileCLIP's are research only; `ATTRIBUTION.md` carries the same table. The docs page
  and the listing description repeat it. This is the "verify before any commercial deployment" step
  `ATTRIBUTION.md` asks of users.
- **The DeepStream video image is never baked in.** `ATTRIBUTION.md` says it is built locally and never
  pulled or pushed, and NVIDIA's EULA is accepted by the user at install, so the cloud box has video
  analysis off until the user accepts it and builds the image on the instance.
- **Source offer.** The AMI and the listing carry the AGPL and GPL source offer text (OpenProcessor, YOLO
  and the bundled jellyfin-ffmpeg) and the `ATTRIBUTION.md` notices, in `/usr/share/doc/openprocessor/`
  and on the listing page.

| Piece | File (new) | What it does |
|---|---|---|
| Packer template | `deploy/cloud/aws/openprocessor.pkr.hcl` | `amazon-ebs` source on Ubuntu 24.04 with NVIDIA's driver and the NVIDIA Container Toolkit. Installs Docker. Runs `setup-openprocessor.sh --unattended --no-start` with the release's images pulled, then builds the TensorRT engines of the default install's models on the build instance's GPU. **One AMI per GPU family, or one for Ampere and newer (owner question 4):** engines are tied to the device type and the TensorRT version, unless built with TensorRT's hardware-compatibility level `kAMPERE_PLUS`, which makes one engine run on compute capability 8.0 and newer (g5, g6, g6e) at some speed cost and excludes the T4 (Turing, `g4dn`). Candidate set: `t4` on g4dn plus one Ampere-and-newer AMI; the fallback is `t4`, `a10g`, `l4`, `l40s`. Runs the DigitalOcean-style cleanup (no SSH keys, no shell history, no logs), takes **no encrypted EBS snapshot** (AWS policy), keeps no password SSH, and runs **`trivy rootfs /` as the last Packer provisioner**, failing the build on a critical or high finding, so the scan sees the AMI as it will be written. The scan on the CI runner (`trivy-action`, `scan-type: fs`) only covers the repository, not the AMI |
| First boot | `deploy/cloud/first-boot.sh` (cloud-init `per-instance`) | Makes the per-instance secrets (`secrets/`, as the installer does). Writes `OP_FOOTPRINT` from the instance's RAM and VRAM (section 7.2). **Checks the engines with `scripts/lib/model_stamps.sh`**, which already records the compute capability (`_ms_compute_cap`) and the TensorRT version of every engine in `precision.tsv`; it rebuilds only the engines whose stamp differs from this GPU, not by comparing GPU names. Builds MobileCLIP only if the user chose it, shows the licence notices (above) and shows progress (section 10.5). Sets `OP_PUBLIC_URL`, makes the owner link, starts the stack, **then** the edge, and writes the login banner (`/etc/update-motd.d/90-openprocessor`) |
| CloudFormation | `deploy/cloud/aws/openprocessor-single.yaml`, published to the project S3 bucket by the release workflow | One instance from the AMI. Instance role with S3 access limited to the one bucket, plus the SSM policy when `EnableSessionManager` is yes. **IMDSv2 required** (`HttpTokens: required`). Security group with 443 and 80 open to the world, 22 open to a parameter CIDR, nothing else; the Triton, Postgres, Valkey and API ports are not published (`OP_BIND_ADDRESS` stays `127.0.0.1`, a template test asserts it). gp3 root plus a separate gp3 data volume for `OP_DATA_DIR` (Postgres, Valkey) and `models/`, **encrypted** (the AMI snapshot may not be encrypted, the instance volume may). An optional new bucket (private, unversioned, with the lifecycle rule for `incoming/` that INSTALLATION.md requires). An optional Route 53 record. Outputs: the URL and the SSH command, never a credential |
| Terraform (optional, **OWNER** question 10) | `deploy/cloud/aws/terraform/` | The same resources as a module, for people who use Terraform |
| TLS edge | `docker-compose.edge.yml` (profile `edge`) | Caddy with automatic HTTPS in front of Cropwright's port. Needs a DNS name; Caddy gets and renews the certificate. Without a name the edge stays off. Cropwright then serves its local-CA certificate (`scripts/tls/make_self_signed.sh --ca`), and the banner says browsers will warn and passkeys will not work, as INSTALLATION.md already says. `OP_TRUSTED_PROXIES` names the Caddy container's network, as INSTALLATION.md requires for an added proxy. SECURITY.md's "one outer proxy, never two, never the API port" holds |

**Regions and the template bucket.** A Marketplace AMI is built in us-east-1 and must be region-agnostic;
the CloudFormation template maps one AMI id per region, so each release copies the AMI to the supported
regions (a snapshot copy per region per release is a recurring storage cost). The first set is
`us-east-1`, `us-west-2` and `eu-west-1`; the account, bucket and region list are owner question 5.

### 9.3 Storage, backups, cost

- **Photos in S3.** Use `--storage bucket --storage-url s3://<bucket>`. The instance role supplies the
  keys, so INSTALLATION.md's "leave both out to use the machine's role" applies. Storage cannot be
  switched after install (INSTALLATION.md), so the template asks once.
- **Database, Valkey and engines on EBS gp3**, the separate data volume. The database must be on SSD
  (`docs-site/docs/deployment/sizing-and-storage.mdx`).
- **Backups.** The app's own restore points (`backup-worker`, a backup target of the bucket kind)
  go to a second prefix or bucket. Daily EBS snapshots of the data volume (Data Lifecycle Manager)
  are the disaster copy. The app's restore point is the consistent one, because it takes the database
  through its own backup path.
- **Cost example** (us-east-1, on demand, 730 h):

  | Item | Cost |
  |---|---|
  | `g6.xlarge` | about $588 |
  | 100 GB gp3 data volume | about $8 |
  | 30 GB root | about $2.4 |
  | photos in S3 | at the current S3 Standard rate of the region (the docs page links the AWS price page and quotes no figure) |

  The docs page also lists `g4dn.xlarge` (about $384, the cheapest, T4) and a stop-when-idle note: a
  stopped instance still bills its EBS volumes, so the page says "terminate the stack to stop all
  charges" and gives the delete-stack steps.
  **Per-release build cost:** the AMI builds run on GPU instances (about 30 minutes of engine build plus
  the image pulls, about one hour per AMI; four AMIs in the fallback set, two in the candidate set) in a
  build account with G-instance quota, and every release copies the AMIs to the supported regions.
  Lane 14's brief carries the figure and the owner pays it (question 5). The OIDC role that the
  workflow assumes is limited to this repository's tag refs.
- **Quota.** The docs page says first that "Running On-Demand G and VT instances" is often 0 on a new
  account and must be raised before launch (AWS quota page).

### 9.4 Footprint per instance

`g4dn.xlarge`, `g5.xlarge` and `g6.xlarge` have 16 GiB RAM, which gives `small` with the 12 GB-class
GPU budget. The 16 to 24 GB card leaves room, but the RAM decides. `g6e.xlarge` (32 GiB, 48 GB L40S) is
`standard` and can run the local VLM. The template documents the 2xlarge sizes as `standard`.

### 9.5 Security

- The API, Triton, Postgres and Valkey ports are never published. Only Cropwright (behind Caddy) faces
  the internet. The instance requires IMDSv2, SSH password login is off, and the AMI carries no
  authorized keys.
- Sign-in is required on every route (SECURITY.md). SECURITY.md still says "do not expose this
  service to the internet". A public cloud box is exactly that. **OWNER** (question 8): the plan
  recommends shipping the cloud box with these defaults:
  - the edge on, HTTPS only, HSTS on;
  - Cropwright's sign-in rate limits;
  - the owner's link only in the login banner, with the 72-hour expiry and the re-issue command of
    section 9.1;
  - an optional allow-list CIDR parameter that defaults to open.

  SECURITY.md line 3 says "do not expose this service to the internet". **The "Public cloud box"
  section of SECURITY.md (and the changed first line) lands in the same lane and the same commit as the
  template (lane 13), never after it,** with the residual risks: no WAF, and the passkey and password
  policy as today.

---

## 10. One-click installs (marketplaces and homelab stores)

### 10.1 What a listing is

**One listing ships both products.** Cropwright is the web frontend over the OpenProcessor API, so a
listing installs the stack with the `cropwright` tier on. A frontend-only listing makes no sense:

- Cropwright has no backend of its own;
- it would need a reachable OpenProcessor API, which SECURITY.md says never to publish;
- every photo feature runs on the GPU stack.

The listing name is "OpenProcessor (with Cropwright)". The description leads with the photo library
and names the workspace as the second side.

### 10.2 Cloud marketplaces

| Provider | How a listing is built (vendor docs) | GPU plans | Plan |
|---|---|---|---|
| AWS | AMI product; the AMI is scanned (no high CVEs, no built-in credentials, no encrypted snapshot, built in us-east-1, region-agnostic). Or a public AMI plus the CloudFormation link | Yes (G families) | **First.** Public AMIs (section 9.2) plus the "Launch stack" link, with the template in the project's S3 bucket. The AWS Marketplace listing follows once the AMI passes the self-service scan (**OWNER** questions 5 and 9: the AWS account and bucket, and seller registration) |
| DigitalOcean | Marketplace 1-Click from their Packer template (`marketplace-partners`): `cleanup.sh` and `img_check.sh` must pass, cloud-init `per-instance` first boot, secrets made at boot | GPU Droplets exist (RTX 4000, RTX 6000, L40S). **Unconfirmed** whether a 1-Click can target them | **Second.** Lane 14 asks DigitalOcean's vendor portal first. If GPU Droplets are not targetable, there is no listing (section 10.4). Docs then describe a GPU Droplet with the one-line installer instead. A GPU Droplet needs a disk of about 100 GB (the first boot pulls about 25 GB of images and builds engines, and a disk cannot shrink); the docs page says "destroy the Droplet, do not power it off", because a powered-off GPU Droplet still bills |
| Vultr | Snapshot or cloud-init vendor data (preferred); design for the smallest plan, keep the filesystem small | Cloud GPU (fractional A16 and A40, whole L40S). **Unconfirmed** whether marketplace apps deploy on GPU plans | **Third.** Vendor data that runs the one-line installer with `--footprint auto` (Vultr's preferred imageless route; the build plan is `marketplace-2c-2gb`). The smallest filesystem rule makes a snapshot with pulled images a poor fit |

A marketplace image cannot know the GPU model of every size. DigitalOcean's three GPU types are three
different GPUs. So DigitalOcean and Vultr images build the engines at first boot (section 10.5). Only the
AWS AMIs ship prebuilt engines, those of the default install's models (section 9.2).

**Listings on CPU plans.** Both marketplaces build and list on CPU plans (Vultr builds on
`marketplace-2c-2gb`, DigitalOcean advises a $6 build Droplet). An app that installs on a CPU Droplet
and then shows a refusal page is a poor listing and may fail a vendor's "deployable self-service" review.
So until a CPU tier exists a listing is restricted to GPU plans, or held (owner question 1).

### 10.3 Homelab app stores

| Store | Format (vendor docs or precedent) | GPU | Plan |
|---|---|---|---|
| Unraid Community Applications | Single-container XML templates; a compose stack through the Compose Manager plugin (Immich's Unraid page uses both routes) | NVIDIA driver plugin (**unconfirmed** exact setup) | Docs page with the compose route plus `--footprint auto`. No CA template: one template per container would be 10 templates with hand-kept wiring |
| TrueNAS (24.10+) | Docker Compose apps; custom YAML install; catalog via the `truenas/apps` repository | NVIDIA passthrough reported to work (forum, **unconfirmed** officially) | A custom-YAML docs page first. A catalog entry once the home layout is released and a TrueNAS GPU run passes (lane 12) |
| CasaOS | Compose with `x-casaos` metadata | **Unconfirmed** | `deploy/stores/casaos/docker-compose.yml` generated from the home layout. GPU noted as required |
| Umbrel | `umbrel-app.yml` plus compose pinned by digest | **Unconfirmed**; Umbrel hardware is mostly GPU-less | No listing until GPU support is confirmed |

The store facts in this table that are marked unconfirmed stay out of user docs until lane 14 checks them against each store's own documentation.

Store manifests are **generated** from `docker-compose.yml` plus `docker-compose.home.yml` by
`scripts/release/render_store_manifests.py` (new) at release time. They are never hand-kept copies.
A test fails when a generated file is stale, the same way contracts are guarded.

### 10.4 On a machine without an NVIDIA GPU

- Every photo goes through the frame engine on the GPU. The installer's GPU plan refuses without one,
  and there is no CPU decode path today (`engine/crates/frame_engine/src/main.rs`: `GpuPipeline` or the test
  stub).
- So a CPU-only droplet or NAS cannot ingest photos. The honest answer is to refuse clearly:
  - **Installer:** exit code 4 (`EXIT_GPU` in `setup-openprocessor.sh`: "no usable GPU / GPU plan
    refused"; 9 is `EXIT_CONSENT`) with "OpenProcessor needs an NVIDIA GPU with at least 4 GB of memory
    (6 GB recommended). This machine has none (or Docker has no NVIDIA runtime). Resize to a GPU plan, or
    see the CPU option in the docs when it exists."
  - **Marketplace first boot on a CPU size:** the stack is not started. The login banner and a static
    page served by Cropwright's nginx say the same sentence. A user who opens the address sees why,
    not an error page.
- **A CPU tier is possible later** (section 13, **OWNER** question 1). It needs:
  - a CPU decode pipeline in the frame engine, using a maintained Rust decoder and resizer
    (for example `zune-jpeg` or libjpeg-turbo, plus `fast_image_resize`);
  - Triton's ONNX Runtime backend on `KIND_CPU`. The Triton image ships the TensorRT backend only
    today (`Dockerfile.triton`);
  - ONNX models at small batch;
  - a parity test between CPU and GPU vectors for the same weights.

  Immich shows CPU machine learning is usable at low throughput. (Immich's 4 GB mode is "machine
  learning off"; the equivalent here is a library with no ingest, which is not a useful product, so
  there is no such mode.)

### 10.5 First boot: TLS, the owner, models and progress

| Step | AWS AMI (prebuilt) | DigitalOcean / Vultr / store install |
|---|---|---|
| Secrets | made at boot (per instance) | made at boot or install |
| Images | in the AMI | pulled at first boot: about 10 GB for a library-only install plus 13.2 GB for the export image, unless lane 12's slimmer build applies. A GPU Droplet needs about 100 GB of disk for this |
| Engines | in the AMI for the default install's models (PE, YOLO, PP-OCR, faces); first boot compares each engine's stamp (compute capability and TensorRT version, `scripts/lib/model_stamps.sh`) and rebuilds only a mismatch; MobileCLIP is built only if the user chose it | all built on the target GPU. Today's full list takes about 27 minutes on an A6000 (compose comment on `triton-server`); `small` builds fewer engines. Lane 10 measures `tiny` and `small` build times on the A6000 and lane 11 on the laptop |
| TLS | Caddy on the DNS name, or the local CA; the edge starts after the secrets and the owner link exist | same |
| Owner account | the setup link in the login banner (one place, 72 hours, re-issued with `./openprocessor user setup-link`; section 9.1) | same: the first-boot script keeps the installer's output out of the cloud-init logs, and the banner is the one place; a person on their own computer sees it on their own terminal, as today |
| Progress the user sees | the stack is up in about 2 minutes | Cropwright serves a "Setting up" page while the API is not ready. It reads the public `GET /ready` (which, with on-demand models, is green once the preloaded models are READY and the others are loadable; section 6.6) and, once the API answers, `GET /curation/system/status`, whose `models` row lane 13 extends with `engines_built` and `engines_total`. The login banner shows the same counts through `./openprocessor status` |

**Why not "first visitor becomes admin" (Immich's way).** On a public IP, whoever arrives first wins.
The setup link from the terminal (SECURITY.md) is safer and passes the AWS first-login rule. Keep it.

**A smaller first boot (lane 12, decided before lane 13, OWNER question 3).** The 13.2 GB export image
exists only to turn PyTorch weights into ONNX and then engines. If each release published the ONNX files
of the default install's models, each with its licence text beside it (owner, 5 Dec: the project is free
and open source, so publishing with notices is fine), a first boot would need only a TensorRT
builder image (the Triton base plus Polygraphy, about 7 GB, mostly shared with the Triton image) instead
of the PyTorch toolchain. **Lane 12 runs before the first-boot script (lane 13)**, because both change
the engine path of a first boot (build image or export image); deciding it first means the first-boot
script is written once. **Status (6 Dec): the publisher exists and builds the asset set into a local folder (`scripts/release/publish_onnx_assets.py`, which uploads nothing); the owner decides when a release carries it. The export path reads a local folder, a `file://` URL or the release URL (`export/onnx_assets.py`, `OP_ONNX_ASSET_SOURCE`).**

| Model | Weight licence | Shipped in an image or as an ONNX asset? |
|---|---|---|
| PE-Core | Apache-2.0 | yes |
| YOLO11 | AGPL-3.0 | yes, with the source offer |
| PP-OCR | Apache-2.0 | yes |
| SCRFD and ArcFace (InsightFace) | code MIT; the buffalo_l weights carry InsightFace's own non-commercial research terms (`ATTRIBUTION.md`) | yes, with the licence notice shown and linked (owner, 5 Dec) |
| Plate detector (`identity_text_detector`, our own) | AGPL-3.0; trained on Open Images V7 images listed CC BY 2.0 with CC BY 4.0 annotations (Google LLC), base `yolo26n.pt` AGPL-3.0 | yes, as an ONNX asset with its `ATTRIBUTION.csv` and `MODEL_CARD.md` beside it (intended use: reading plates in your own photos; not surveillance, not owner lookup) |
| Plate reader (`identity_text_reader`, fast-plate-ocr weights) | code MIT; **weights licence and training data not stated by the publisher** (the owner accepted the weights as published, 5 Dec; `ATTRIBUTION.md` says so plainly) | not mirrored as an asset (no stated licence to publish under): its export keeps fetching the publisher's release |
| MobileCLIP2 | apple-amlr (research only) | not by default: an opt-in encoder with its own typed acceptance, so it keeps today's download-and-export path on the user's machine when they choose it, and its licence is shown then |
| DeepStream (video engine image) | NVIDIA EULA | never: built locally after the user accepts the EULA at install |

This table is the **licence table of the plan**. It decides what a public AMI and the ONNX assets
contain (section 9.2). The notice screen of every image and first boot is generated from it and from
`ATTRIBUTION.md`, so the two cannot drift (lane 13 adds a test that every model in an image appears in
the screen with a link).

### 10.6 Release pipeline

- `.github/workflows/cloud-images.yml` (new, lane 14), on a release tag (annotated tags only, per the
  owner's rules):
  1. `hashicorp/setup-packer`.
  2. `packer build` for each AMI of the chosen set (section 9.2). Needs a GPU build account with G quota
     and an `aws-actions/configure-aws-credentials` OIDC role limited to this repository's tag refs; no
     stored keys. The Packer template runs **Trivy inside the build** (`trivy rootfs /`, a provisioner
     that fails on critical and high), so the AMI as written is the thing scanned; the CI-runner action
     `trivy-action` with `scan-type: fs` can scan only the checkout and is not used for the AMI.
  3. The DigitalOcean image.
  4. Copy each AMI to the supported regions.
  5. Publish AMI ids to the release notes and to `release-manifest.txt`.
  6. **Upload the CloudFormation template to the project's S3 bucket** under the release's versioned
     path, and print the quick-create link with that `templateURL`. The same template is attached to
     the GitHub release for reading only; the link does not use it.
- **Versioning.** The AMI name is `openprocessor-<version>-<family>-<yyyymmdd>`. The CloudFormation
  template pins the AMI ids per region through a mapping. A new release makes new AMIs; old ones are
  deregistered after two releases (and AWS requires an AMI no older than two years).
- **Updates inside a running box** are the same as any install: `./openprocessor upgrade` takes the
  restore point, migrates and restarts (INSTALLATION.md "Upgrade, repair, rollback, uninstall").
  Watchtower-style auto-pulls are not used. Ubuntu `unattended-upgrades` handles security updates for
  the OS packages only, with the NVIDIA driver held (`apt-mark hold`) so a kernel update cannot
  unload it mid-run.
- **Hooks and gates for `deploy/**`.** `packer validate` (and `packer fmt -check`), `cfn-lint` on
  `deploy/cloud/**/*.yaml`, `actionlint` on the workflows, `kubeconform` on `helm template` output and
  shellcheck on the first-boot scripts are wired as pre-commit hooks (repo ids named in the lane's
  commit, versions pinned in `.pre-commit-config.yaml`; a missing tool fails the hook, it never skips,
  because the offline suite does not skip silently). `scripts/codegen/check_naming_leaks.py` is
  extended to scan `deploy/**` and the new docs pages, and `scripts/docs/check_docs_vs_code.py` runs on
  every new docs page. `tests/deploy/` is created by lane 13 and holds the tests that need no cloud
  (template shape, first-boot logic with fakes).

---

## 11. Acceptance bars and the test plan

### 11.1 Bars per footprint

The bars are proposals. Lane 10 measures, and the coordinator confirms or adjusts each bar once, then
writes it to `scripts/bench/footprint_bars.tsv`.

**The RAM metric (defined once, used by every row).**

- **Stack memory** = the sum over the compose project's containers of the cgroup working set,
  `memory.current` minus the `inactive_file` entry of `memory.stat`. This is what `docker stats` reports
  on cgroup v2 (it subtracts the file cache) and what the kubelet uses, so a bar means the same thing in
  compose and in Kubernetes. Page cache is excluded because the kernel gives it back; RSS sums are not
  used because they count shared copy-on-write pages once per process and would overstate the Celery
  containers (section 1.1).
- **VM floor** (the figure that OOMs a laptop) = `MemAvailable` of `/proc/meminfo` read inside the
  Docker VM (inside WSL2 on Windows), which includes Docker Desktop's own overhead. Every RAM row also
  has a floor: **`MemAvailable` stays above 1 GiB at the peak of the ingest**.
- Both are sampled once per second by `scripts/bench/footprint/sample.py` (section 11.2) and written to
  the result file; a bar compares the stated figure only.

| Bar | `tiny` (8 GB RAM, 6 GB GPU recommended) | `small` (16 GB RAM, 12 GB GPU) | `small` (16 GB, 8 GB GPU) | `standard` |
|---|---|---|---|---|
| Always-on containers | ≤ 10 | ≤ 10 | ≤ 10 | today |
| Stack memory at rest | ≤ 4.5 GiB | ≤ 6.5 GiB | ≤ 6.5 GiB | ≤ 12 GiB with `API_WORKERS=8`. Today's baseline is 34.96 GiB in all (12.76 GiB is `api-py` at 32 workers, about 0.4 GiB each, so 8 workers is about 3.2 GiB); the 12 GiB is a derived proposal, replaced by the number the baseline run (lane 10) measures for `standard` without the VLM |
| Stack memory at peak during ingest | ≤ 6.0 GiB | ≤ 10 GiB | ≤ 10 GiB | report |
| VM floor: `MemAvailable` at peak | ≥ 1 GiB | ≥ 1 GiB | ≥ 1 GiB | report |
| VRAM peak of this install's processes | under 3.2 GiB on a card held to 3.2 GiB free (staged ingest) | ≤ 10.5 GiB | ≤ 7.0 GiB | report |
| Ingest rate, public set (section below) | **report** (a bar is written only after the laptop run, lane 11; an A6000 under ballast is not a 3050 Ti) | ≥ 60 photos/min **on an A6000 held to 12 GB**, stated as such | ≥ 40 photos/min **on an A6000 held to 8 GB**, stated as such | report |
| Library size tested | 10,000 photos | 50,000 photos | 50,000 photos | |
| UI p95: `GET /curation/projects/{project}/library/timeline/photos` | ≤ 500 ms | ≤ 300 ms | ≤ 300 ms | report |
| UI p95: `GET /curation/projects/{project}/library/search` | ≤ 1,500 ms | ≤ 800 ms | ≤ 800 ms | report |
| UI p95: `GET /curation/projects/{project}/library/people` | ≤ 500 ms | ≤ 300 ms | ≤ 300 ms | report |
| Beat tick start lag (`periodic`) while a remux and a label operation run, p95 | ≤ 30 s | ≤ 30 s | ≤ 30 s | report |
| Valkey peak `used_memory` under the largest enqueue plus job events | < 50 % of `maxmemory` | < 50 % | < 50 % | report |
| `/ready` stays green across an idle unload (section 6.6) | yes | yes | yes | yes |
| Engine build time on first install | report | ≤ 30 min | ≤ 30 min | report |
| Zero failed photos in the run | yes | yes | yes | yes |
| Every off feature has a capability row with a reason | yes | yes | yes | yes |

**The public set.** Bars use only public data. The 50,000-photo run is the first 50,000 images of COCO
train2017 in sorted file-name order, plus the 20 MP set the gpu-sizing measurements already use,
and the 10,000-photo run is the first 10,000 of the same list. The list file and its sha256 are
committed next to `footprint_bars.tsv`, and the photos live beside the existing `op-bench-v1` set on
the NVMe (the same layout and `SHA256SUMS` check as `docs/design/storage_layout_plan.md` describes).
Lane 1 builds the list. The latency probes run with the library fully ingested and the queues idle, then
again during an ingest.

### 11.2 The footprint harness (lane 1)

- `scripts/bench/footprint/` (new package):
  - `sample.py`: one sampler. Memory of each container of one compose project, as the working set of
    section 11.1 (cgroup `memory.current` minus `inactive_file`; `docker stats --no-stream`, filtered by
    the label `com.docker.compose.project`, is the cross-check and the fallback where the cgroup files
    are not readable). VRAM of each process mapped to its container through `/proc/<pid>/cgroup`, which
    is the method of section 1. Under WSL2, the card's used memory only. `MemAvailable` (the VM floor)
    and load. Valkey `used_memory` and `maxmemory`. The start lag of the `periodic` tick.
  - `latency.py`: p50/p95/p99 of named GET routes with an API key (`scripts/lib/api_auth.py`), N
    sequential requests.
  - `run.py`: start sampling, drive a bulk ingest through `scale_run.drive`, run the latency probes,
    and write JSON plus a Markdown table.
  - `gate.py`: compare a run with `footprint_bars.tsv` and exit non-zero on a miss.
- `scripts/bench/scale_run.py` drops its own `docker stats` and `nvidia-smi` sampling and imports
  `footprint.sample`, so the sampling exists once. `tests/test_scale_run.py` imports it today and is
  changed first, red, in the same commit.
- `scripts/bench/vram_ballast.py` (new): holds a fixed amount of VRAM on one card so the stack sees only
  the footprint's budget free. Run it inside the `openprocessor-ml` image, which has PyTorch, with
  `CUDA_VISIBLE_DEVICES` set to the test card (0 or 2, never 1). It allocates once, sleeps, and frees on
  SIGTERM. The A6000 then stands in for a card with 3.2 GiB (a 4 GB laptop card as Windows leaves it), 8 or 12 GB free. Same compute capability (8.6) as the
  RTX 30 series laptop and desktop cards.
- Unit tests in `tests/bench/test_footprint_*.py`: the working-set maths from fixture cgroup files,
  parsing of `docker stats` units, cgroup-to-container mapping from fixture files, percentile maths, the
  bars comparison. Each is shown failing first.

### 11.3 Runs (one wave, by the coordinator)

Per the owner's rule "build first, test once", **no GPU window opens until lanes 1 to 9 are merged**.
The windows below are the one sweep on the merged tree, in this order; nothing is measured on code that
is still changing, and lane 6 onward never waits for a measurement.

1. **Baseline** of today's standard layout with the harness, read-only: no restart of `op-combined`.
2. **A6000 at the `tiny` budget, the first window** (ballast leaves 3.2 GiB free, `API_WORKERS=1`).
   Docker gets no RAM limit for the whole stack, so the harness reads the stack's sum, and the bar is
   checked on that sum. It measures staged ingest, and also the all-resident plan once, which decides
   whether `OP_STAGED_INGEST` stays true for `tiny` (section 6.3).
3. **A6000 at the `small` budget:**
   - a fresh install in its own compose project, `-p op-home-small`, on GPU 0 or 2 (whichever the
     coordinator schedules), with the ballast holding all but 12 GiB (then all but 8 GiB);
   - ingest 50,000 public photos (section 11.1), measure, run the gate;
   - **on the vchord image** (lane `c-vchord`, merged before lane 6): the Postgres rows of section 5.4
     and the `vchordrq` index build of 50,000 vectors at the proposed `maintenance_work_mem`.
4. **The owner's Windows laptop** (RTX 3050 Ti 4 GB, Docker Desktop with WSL2), lane 11. The laptop was
   not reachable over SSH on 5 Dec, so its RAM is not known yet. **Its bars are written only after this
   run**; before it, the `tiny` rate and RAM rows are "report".
   - Steps: read RAM, driver and WSL version; set `.wslconfig`; install `--footprint auto`; ingest
     10,000 public photos; run the gate.
   - Check NVENC, nvJPEG and the per-process VRAM query under WSL2.
   - Clean up afterwards: `docker compose -p <name> down -v`, remove the install folder and the pulled
     images.
   - The run happens only in a window the owner or the coordinator opens. It runs no heavy job while the
     laptop is in use.
5. **Cloud box smoke** (lane 13): one `g4dn.xlarge` launch from the stack link, the first-boot checks,
   ingest 1,000 photos, then delete the stack. About one hour, about $0.60.

Integration and GPU tests run only in these wave runs. Lanes write them and list them as "pending wave
run".

---

## 12. Lanes, in order

Each lane is one worktree under `.claude/worktrees/<name>` with one commit per concern, hooks on.
Each lane runs only light checks: unit and contract tests, hooks on touched files. In every brief:

- **Read the docs first.** Read the official docs of each package or tool the lane touches, for the
  pinned version, and cite the pages in the commit message. The packages here are Celery, Docker
  Compose, Triton, Packer, CloudFormation, CloudNativePG, Helm and KEDA.
- **Corner-cut checklist.**
  - Names come from the code.
  - Specs carry keep-lists.
  - Deviations are asked first.
  - No dead code.
  - No shim.
  - Contracts are regenerated.
  - Docs are updated.
  - Cleanup is reported.
- **Standing rules a lane names and checks** (the owner's global rules): database (SQL only in
  repositories, an index and a plan test for each new query; this plan adds no table), API (thin
  handlers, contract generated), Python, shell and Docker (ruff, mypy, shellcheck and the image-policy
  tests as commit gates, never skipped). Lanes 13 to 15 add their own gates, named in section 10.6
  (`packer validate`, `cfn-lint`, `actionlint`, `kubeconform`, the naming-leak scan over `deploy/**`).

The order avoids writing anything a later lane rewrites. **Before lane 6, lane `c-vchord`
(`docker/postgres`, the VectorChord code change, owner decision 27 Nov) must be merged**, so the
Postgres `command` and image are written once.

| # | Lane | Files (main) | Adds | Checks | Depends on |
|---|---|---|---|---|---|
| 1 | Footprint harness | `scripts/bench/footprint/{__init__,sample,latency,run,gate}.py`, `scripts/bench/vram_ballast.py`, `scripts/bench/scale_run.py` (uses the sampler) and `tests/test_scale_run.py` (changed first, red), `scripts/bench/footprint_bars.tsv` (proposed bars, marked proposed), the 50,000-photo list and its sha256 (section 11.1), `tests/bench/test_footprint_*.py` | the harness of section 11.2, the RAM metric of section 11.1 | ruff, mypy, unit tests red then green, `scripts/codegen` ratchets | none |
| 2 | Footprint value table | `scripts/lib/footprint.sh`, `src/config/footprint.py`, `scripts/lib/host_sizing.sh` and `scripts/lib/config.sh` (one writer of `API_WORKERS`), `env.template`, `tests/test_footprint_tables.py` (bash equals Python; `API_WORKERS` agrees in the three places; the compose default equals `standard`) | `OP_FOOTPRINT` values (proposed), `OP_STAGED_INGEST`, the minimum free VRAM and RAM per footprint | hooks, shellcheck, unit tests red then green | none |
| 3 | One Triton preload setting, and readiness | `docker/triton/start.sh`, `Dockerfile.triton`, `docker-compose.yml` (`triton-server` command and env), `src/clients/model_residency.py`, `src/config/retired_env.py`, `scripts/lib/compose_files.sh`, `scripts/lib/gpu.sh` (`gpu_triton_cards_overlay`), `scripts/lib/export.sh`, `export_steps.sh`, `setup_services.sh`, `openprocessor`, `env.template`, `CHANGELOG.md`, `src/services/engine_inference.py` (docstring), **readiness (section 6.6):** `src/services/models/model_readiness.py`, `src/services/models/model_wait.py`, `src/routers/health.py`, `scripts/lib/api_ready.sh`; delete `docker-compose.ingest-focus.yml`, `docker-compose.faces-off.yml`, `tests/compose/test_ingest_focus_overlay.py`, `tests/compose/test_faces_off_overlay.py`; tests moved or added: `tests/compose/test_triton_preload.py`, `tests/compose/test_n0_bed.py`, `test_mounts_and_env_wiring.py`, `test_triton_service_shape.py`, `tests/clients/test_triton_pool_bounds.py`, `tests/test_model_residency.py`, `tests/test_model_residency_on_demand.py`, `tests/installer/test_cli_compose_files.py`, `tests/installer/test_compose_file_list.py`, `tests/test_model_readiness.py` ("an unloaded on-demand model does not fail `/ready`" red first), `tests/test_model_wait.py`, `tests/integration/test_health_endpoints.py` (pending wave run); docs listed in section 6.1 | `OP_TRITON_PRELOAD`, `OP_TRITON_ON_DEMAND`; retires `OP_LOAD_PROFILE`; the loadable-or-ready rule | hooks, the offline suite's compose, config and readiness tests, `scripts/docs/check_docs_vs_code.py`, a grep test that no `OP_LOAD_PROFILE` is left | 2 |
| 4 | Idle unload and the call retry | `src/services/models/idle_unload.py` (allow-list, "loaded since" marker, quiet check), `src/tasks/periodic.py`, `src/tasks/beat_schedule.py`, `src/clients/model_residency.py`, `src/services/engine_inference.py` (the retry at the engine call site), `tests/services/test_idle_unload.py` (fake Triton client: idle model unloaded, preloaded model kept, **promoted project model kept**, never-used model kept until its TTL from "loaded since", a model that served a call since the last pass kept, unload error surfaces), `tests/clients/test_residency_retry.py` (engine answers `UNAVAILABLE` after an unload: `ensure_loaded` then one retry) | `op.periodic.model_idle_unload`, `OP_TRITON_IDLE_UNLOAD_S` | unit tests; the live check is pending the wave run | 3 |
| 5 | GPU profile `micro` and the staged-ingest default | `config_templates/profiles/micro.json`, `scripts/lib/trt_engine_batch.tsv`, `scripts/lib/trt_settings.sh`, `tests/test_frame_engine_profile_sizes.py` (add `micro`), the staged-ingest path (the re-analysis job named after reading `src/domain/photo_refresh.py` and `src/config/job_kinds/`; where the default processing plan is read, `src/domain/processing_plan.py`) and its tests. **It does not touch the installer floors** (lane 8) | GPU profile `micro`, staged ingest for `tiny` | hooks, the profile tests | 2, 3 |
| 6 | Home layout and one worker image | `Dockerfile` (fold `media` into `api`, delete the `media` target), `scripts/release/image_budgets.tsv` (delete the `media` row, raise `api` by the measured ffmpeg layer), `scripts/lib/image_keys.sh`, `docker-compose.yml` (media workers use `OP_API_IMAGE`; the vchord Postgres `command` from `c-vchord` plus the new `-c` settings), `docker-compose.home.yml` (new: `worker`, `worker-fast` with `--hostname`, healthcheck, `stop_grace_period`, `REMAP_SIGTERM`; the Triton reservation override; limits), `scripts/lib/compose_files.sh`, `tests/compose/test_home_overlay.py` (every queue in `TaskQueues.ALL` with a core or enabled-tier profile has exactly one consumer under the overlay, and the `evaluator` and `overlay` profiles have none; the connection total stays under `OP_PG_MAX_CONNECTIONS` per footprint; limits set; the healthcheck node matches `--hostname`), a Valkey refusal test (a full `noeviction` broker fails an enqueue loudly), `tests/config/test_queue_settings.py` (consumers read the overlay too), `tests/compose/test_media_workers.py` (image), `tests/test_dockerfile_hygiene.py` | the `worker` and `worker-fast` services, `OP_HOME_BULK_CONCURRENCY`, `OP_HOME_FAST_CONCURRENCY`, `OP_HOME_MAX_MEMORY_PER_CHILD_KB`, `OP_STOP_GRACE_HOME`, `OP_PG_EFFECTIVE_CACHE_SIZE`, `OP_PG_WORK_MEM`, `OP_PG_MAINTENANCE_WORK_MEM` | hooks, compose tests, `image_footprint.py --budgets` on a local build (the coordinator builds), image policy test | 2, 3, 5, **`c-vchord` merged**; **OWNER** question 6 for the image fold |
| 7 | Capability document and refusals | `src/services/system_capabilities.py`, the router next to `src/routers/curation/global_status.py`, the wire model, the refusal in the export and upload routes, `contracts/` (regenerated), `frontend/src/lib/stores/capabilities.ts`, the System page and the entry points that hide, `tests/services/test_system_capabilities.py`, `tests/routers/test_capabilities_route.py`, frontend unit tests | `GET /curation/system/capabilities`, refusal `feature_off` | `make contracts-check`, offline suite (targeted), `npm run check`, `npm run build`, open the page in a browser (`DISPLAY=:11`) and look at it at desktop and 430 px widths | 2, 3 |
| 8 | Installer and CLI | `setup-openprocessor.sh` (`--footprint`, `auto`, the `FOOT` and `OFF` lines, WSL detection, **the GPU floors `_triton_need_gb`, `export_need_gb`, `_profile_for_free_gb`, read from the footprint table; exit code 4**, the refusal of the arbiter overlay with a home footprint), `openprocessor` and `scripts/lib/cli_core.sh` (`footprint` subcommand), `scripts/lib/cli_gpu.sh`, `env.template`, installer plan tests for each footprint row of section 7.2 (and each refusal asserts the code 4) | `--footprint` | hooks, shellcheck, installer tests, `--dry-run` on this host prints the plan (no start) | 2, 5, 6, 7 |
| 9 | Home GPU sequencer | `src/domain/gpu_arbiter_state.py`, `src/services/models/idle_unload.py` (claim actions only: this lane adds to lane 4's file and does not rewrite it), `src/tasks/beat_schedule.py` (additive), the second hold source read by the worker claim and the reaper (`src/db/repos/queue_controls.py` or the arbiter document's repository), `tests/domain/test_gpu_arbiter_state.py`, `tests/services/test_home_sequencer.py` (a person's resume leaves the sequencer's hold standing and the reverse; the sequencer takes the `GPU_ARBITER` lock; a promoted model is never unloaded), a compose test that the arbiter overlay is refused under a home footprint. No vLLM sleep | sequencer for `tiny` and `small` | unit tests; live: pending the wave run | 4, 8 |
| 10 | Measurement wave, bars, docs | the one sweep of section 11.3 (steps 1 to 3), `scripts/bench/footprint_bars.tsv` (measured), the footprint table values (numbers only), `docs-site/docs/deployment/homelab.mdx` (new, short user page), `gpu-sizing.mdx`, `sizing-and-storage.mdx`, README hardware table, INSTALLATION.md (`--footprint`), SECURITY.md (merged-worker secrets paragraph), this plan's section 11 numbers | measured bars | the coordinator runs it; the docs checker; `.venv/bin/pre-commit run --all-files` on the integration branch | 1 to 9 merged |
| 11 | Laptop run | `docs-site/docs/deployment/windows-wsl.mdx` (new), the `tiny` bars written after the run, fixes from the run go back to the owning lane | | section 11.3 step 4 | 10 |
| 12 | ONNX release assets (owner said yes, 6 Dec; **built locally, nothing published until the owner says so**: `scripts/release/publish_onnx_assets.py` carries the rows of PE, YOLO11, YOLO26, PP-OCR, SCRFD, ArcFace and the plate detector; `scripts/release/publish_points_asset.py` stages the points-of-interest file with the Overture licence note; the Dockerfile target `engine-builder` builds plans from the released ONNX without torch. **Proven 6 Dec (lane c-onnx):** a local build of `engine-builder` is 6.6 GB (the export image is 13.2 GB), has TensorRT 11.5.0.63 and Polygraphy 0.53.6 and no torch, ModelOpt or ultralytics, and the builder scripts import in it: `yolo_trt_build`, `build_pe_engine`, the plate detector, SCRFD, ArcFace and PP-OCR det and rec. Still to do, with lane 13: the driver that runs `engine-builder` on first boot (it puts each asset ONNX where the SCRFD, ArcFace and PP-OCR scripts expect it and runs them with their download skipped), the pin of each model's SHA-256 where the driver reads it (known only when the owner publishes the files; today only the plate detector's is pinned), and the first publication, which is the owner's) | `scripts/release/` (publish the ONNX files of PE, YOLO, PP-OCR, SCRFD and ArcFace with checksums and each model's licence text beside it), a TensorRT-only builder image target, tests; decides the first-boot engine path | | hooks, unit tests | **OWNER** question 3; runs before 13 |
| 13 | Cloud box | `deploy/cloud/aws/openprocessor.pkr.hcl` (Trivy `rootfs` provisioner, no encrypted snapshot), `deploy/cloud/first-boot.sh` (stamp check with `model_stamps.sh`, the licence notice screen, the edge last, installer output out of the logs), `deploy/cloud/aws/openprocessor-single.yaml` (S3 `templateURL`, IMDSv2, ports, SSM option), `docker-compose.edge.yml`, `scripts/lib/compose_files.sh` (edge when `OP_EDGE_DOMAIN` is set), the `models` row counts in `src/services/system_status.py` plus `contracts/`, Cropwright's "Setting up" page, `/etc/update-motd.d/90-openprocessor` template, **SECURITY.md "Public cloud box" and its changed first line, in the same commit as the template**, the source-offer text, `docs-site/docs/deployment/aws.mdx`, `tests/deploy/` (new: `test_cfn_template.py`, `test_first_boot.py` with fakes, a template test that no port beyond 80, 443 and the SSH CIDR is open) | `OP_EDGE_DOMAIN`, CloudFormation template, AMI build | `packer validate`, `cfn-lint`, shellcheck, unit tests (hooks pinned, never skipped); the launch smoke is wave step 5 | 8, 10, 12; **OWNER** questions 3, 4, 5, 8 |
| 14 | One-click listings and the release pipeline | `deploy/cloud/digitalocean/` (their template layout with `90-cleanup.sh` and `99-img-check.sh` run from the build), `deploy/cloud/vultr/vendor-data.yaml`, `scripts/release/render_store_manifests.py` plus `deploy/stores/{casaos,truenas}/` (generated) and a staleness test, `.github/workflows/cloud-images.yml` (section 10.6), `docs-site/docs/getting-started/one-click.mdx` (the Immich-style page; DigitalOcean and Vultr sections say GPU plans only, or none, per question 1) | listings | `packer validate`, the staleness test, `actionlint` on the workflow; vendor submissions are owner steps | 13; **OWNER** questions 1, 5, 9 |
| 15 | Scale-out chart | `deploy/helm/openprocessor/` (see below), `deploy/helm/README.md`, `tests/deploy/test_helm_render.py` (helm template plus kubeconform, run as a hook when `deploy/helm/**` changes) | the chart | `helm lint`, `helm template` plus kubeconform, unit tests. Wave: a `kind` cluster with KEDA, Valkey, CloudNativePG on our image and the fake Triton of `docker/test/` (no GPU) proves scale-up on queue length, scale-down after drain, and no kill of a running long task | 6 (queue groups), 10 |
| 16 | CPU tier (only if the owner says yes) | design file first, `docs/design/cpu_tier_plan.md`, then lanes | | | 10; **OWNER** question 1 |

**The chart (lane 15).** One Deployment per Celery queue group of the standard layout; a KEDA
`ScaledObject` per queue with the Redis Lists scaler: `address` (the Valkey service), `listName` = the
queue name, `activationListLength: 0`, `listLength` per kind, `databaseIndex`, `enableTLS` when the
queue URL is `rediss` (`src/config/queue.py` allows only `redis` and `rediss`), and a
**`TriggerAuthentication`** that reads the Valkey password from a Kubernetes Secret
(`passwordFromEnv`; the compose stack keeps it in a file, `OP_QUEUE_PASSWORD_FILE`, so the chart mounts
the Secret and sets that variable). GPU workers `minReplicaCount: 0`; `jobs-beat` 1 replica; Triton plus
frame engine in one pod with `nvidia.com/gpu: 1`; API Deployment with `API_WORKERS=1` and
`OP_API_REPLICAS` from the HPA's `maxReplicas` (note below); `db-migrate` as a pre-install and
pre-upgrade hook Job; a PVC init step in place of `volumes-init`.

**Scale-down must not kill a running long task.** The Redis list length counts only messages not yet
delivered; with `acks_late` a task that is running (a three-hour library scan, a backup) is invisible to
the scaler, so KEDA can scale its worker to zero underneath it. The chart therefore sets, per worker
kind, `terminationGracePeriodSeconds` at least the compose `stop_grace_period` of that kind and the
worker's soft shutdown (`REMAP_SIGTERM=SIGQUIT`, so running tasks finish), a `cooldownPeriod` longer
than the typical task, and `minReplicaCount: 1` for the kinds whose tasks outlive any sensible grace
period (`library_scan`, `backup`, `jobs`). A task longer than the broker's visibility timeout
(`VISIBILITY_TIMEOUT_S`, 6 h in `src/config/queue.py`) is redelivered, so the docs state the bound. The
`kind` test of the wave starts a long fake task, forces a scale-down and asserts the task finishes once.
**Unconfirmed:** KEDA's Redis scaler with Valkey; lane 15 proves the pair, as it did for its other
parameters.

**Note on API replicas in Kubernetes.** The pool shares divide totals by `API_WORKERS *
OP_API_REPLICAS`. Under an HPA the replica count changes. The chart sets `OP_API_REPLICAS` to the HPA's
`maxReplicas`, which gives each pod a conservative share and never exceeds the totals. Lane 15 documents
this; there is no dynamic re-split.

**Postgres for scale (lane 15 docs).**

- The database is the vchord image of lane `c-vchord`: the vector extension needs
  `shared_preload_libraries='vchord.so'` and a superuser for `CREATE EXTENSION`, and `src/db/roles.py`
  `prepare_database` runs steps "the owner may not" as that superuser. **No managed service is offered
  (RDS included):** none was found that lists `vchord` or allows a custom preload library, and
  `rds_superuser` is not a true superuser. The owner decided this on 5 Dec.
- The documented path is CloudNativePG running our image (preload library through the cluster's
  PostgreSQL parameters, superuser access for the bootstrap), or the compose Postgres on a StatefulSet.
  **Unconfirmed:** whether our image meets CloudNativePG's container-image requirements; lane 15 reads
  its "container image requirements" page first and, if the image falls short, uses the StatefulSet
  and says so. The `kind` wave run covers whichever is chosen.
- `backup-verify-db` and any restore Job use the same image.

**GPU placement for scale.**

- One Triton pod per GPU node, with the frame engine as a sidecar: CUDA IPC needs the same GPU.
- GPU job workers (train, probe, render, export) run on separate GPU nodes or on the Triton nodes with
  time-slicing. The GPU Operator's time-slicing gives no memory isolation, so the docs say to keep
  Triton nodes exclusive unless VRAM is planned.
- MIG is for data-center GPUs that support it; the chart only documents it.

---

## 13. Risks and what is deliberately not done

- **Queue model unchanged.** No queue is renamed or removed. Merging is a deployment choice, so every
  layout runs the same task routes (`src/config/task_routes/`).
- **The `tiny` footprint is staged by default.** An all-resident plan is granted only by a measurement
  on a card held to 3.2 GiB free (section 6.3). A 4 GB laptop is best effort until lane 11.
- **An 8 GB card for `small` is tight** (the gpu-sizing page already says `minimal` runs about 2 GB over
  an 8 GB budget). The idle unload and the smaller preload list are what make it fit. Lane 10 proves it
  or the bar moves to 10 GB.
- **This plan depends on lane `c-vchord`.** Its Postgres numbers are provisional until they are
  re-measured on the vchord image, and no managed Postgres is offered.
- **Public images carry weights with restrictive licences** (InsightFace non-commercial, MobileCLIP
  research only). The owner decided on 5 Dec that notices, a clear licence screen and the docs are the
  answer for a free, open-source project. Anyone who uses an image commercially reads those notices and
  decides; a paid marketplace listing would be a separate licence matter, outside this plan.
- **No CPU tier in this plan.** It is a separate decision (question 1).
- **No new database tables.** The capability document is computed from settings and the serving
  inventory, and the idle-unload marker is a deployment-settings document.
- **No in-process locks.** The idle-unload tick and the sequencer run in the single beat-driven
  `periodic` task, under the arbiter's advisory lock. Cross-process state stays in Postgres (claims,
  settings).
- **Hard memory limits** may kill a task that genuinely needs more. The recycle limit and the measured
  peaks set them, and a killed task is retried by the existing job recovery (the reaper).
- **Cleanup per lane.** Each lane removes its worktree after merge and reports it. Wave runs remove
  their compose projects (`down -v`) and the ballast container.

---

## 14. Questions for the owner (ten, each with a recommendation)

Three earlier questions are answered (owner, 5 Dec; see the top of this file): managed Postgres is not a
target, the models ship with visible licence notices, and a 6 GB card is the recommended minimum with a
4 GB card as staged, best effort.

1. **Machines with no NVIDIA GPU, and listings on cheap plans.** Build a CPU mode, and may the
   DigitalOcean and Vultr listings show a "needs a GPU" page on CPU plans? *Recommendation:* no CPU
   mode now (plan it after lane 10's numbers). Until then the listings are limited to GPU plans, or held,
   because a listing that installs and then refuses may fail the vendors' review.
2. **Where video-playback preparation runs on a home box.** Put `media_remux` in the fast worker (3
   slots), so a long photo import never blocks playback? *Recommendation:* yes, as section 5.2 says.
3. **Publish the ONNX files** of the default install's models (PE, YOLO, PP-OCR, SCRFD, ArcFace), each
   with its licence text beside it, so a first boot skips the 13 GB export image? *Recommendation:* yes.
   It cuts the first boot on every cloud and store install; the licence notices are already decided.
4. **One image per GPU type, or one for newer cards.** Four cloud images (T4, A10G, L4, L40S), or two
   (T4, and one for Ampere and newer using TensorRT's compatibility mode)? *Recommendation:* measure in
   lane 13 and default to two if the speed loss is under 10 percent.
5. **The AWS account.** Which project account owns the public S3 bucket for the launch-stack template
   (AWS only accepts an S3 link), the copied images in each region and the per-release build bill, and
   in which regions? *Recommendation:* a dedicated project account; us-east-1, us-west-2, eu-west-1.
   This needs your decision and your billing.
6. **One main image with ffmpeg.** Fold the media image into the main image, so its licence label reads
   AGPL and GPL like the media image does today? *Recommendation:* yes. It is one image fewer and the
   precondition for the merged home worker.
7. **Web workers on a big box.** Lower the API worker cap for `standard` from 32 to 8?
   *Recommendation:* yes, if lane 10's latency check shows no loss. It frees about 9.6 GiB on this host.
8. **A public cloud box.** Ship it with the HTTPS edge on, sign-in required, an optional allow-list
   parameter that defaults to open, and the setup link only in the login banner (72 hours, re-issued
   with `./openprocessor user setup-link`), with SECURITY.md changed in the same commit?
   *Recommendation:* yes.
9. **Seller registrations and one listing.** Register as an AWS Marketplace, DigitalOcean and Vultr
   seller (your identity and tax details), and list OpenProcessor and Cropwright as one product?
   *Recommendation:* start with the public images and the launch-stack link, which need no seller
   account; register once the home footprints have shipped; one listing, because Cropwright has no
   backend of its own.
10. **Terraform beside CloudFormation.** *Recommendation:* CloudFormation only at first, since the
    launch-stack link needs it. Add the Terraform module when a user asks.

## Owner answers, 5 Dec 2026 (evening)

- **Recommended answers:** every recommended answer in section 14 is accepted, except the cloud items below.
- **Cloud:** no AWS account is set up and nothing is published yet. The lanes wire everything up and test it locally: templates, Packer builds, the first-boot flow. They also write user documentation for AWS, Vultr, DigitalOcean and any other provider that offers one-click or marketplace apps. Questions 5 (AWS account) and 9 (seller registration) wait until the owner decides to publish.
