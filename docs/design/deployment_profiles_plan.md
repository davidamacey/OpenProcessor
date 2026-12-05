# Deployment profiles plan: homelab, cloud box, scale-out (Dec 2026)

Status: open. Planned 5 Dec 2026 from a read-only measurement of the shared install `op-combined` and
a reading of the code on `int/consolidate`. Nothing below has been built yet.

**Who this is for.** A fresh implementation agent (or person) with no memory of the planning session.
Every lane in section 12 names its files, the names it adds, the order and the checks. Read sections 1
to 4 for the reasons, then run the lanes in order. Steps marked **OWNER** wait for the owner's answer in
section 14.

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
| `video-engine-0` | `openprocessor-video-engine` (DeepStream, built locally) | 2.49 GiB | 16 slots |
| `curation-mlflow` | `mlflow` | 2.42 GiB | 775 threads; MLflow's default worker count |
| `media-analyse-worker` | `openprocessor` | 1.67 GiB | Celery prefork, concurrency 8 |
| `triton-server` | `openprocessor-triton` | 1.50 GiB | |
| `postgres` | `pgvector/pgvector:0.8.7-pg18` | 977 MiB | `shared_buffers=512MB`, `max_connections=400`, limit 4 GiB |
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
| 0 | `video-engine-0` | 1,540 |
| | **Total of this install** | **44,422** |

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

**Note on the vector store.** The running code installs `pgvector` (`src/db/roles.py`,
`_REQUIRED_EXTENSIONS`: `pg_trgm`, `btree_gin`, `vector`, `pg_stat_statements`, `unaccent`) on the
`pgvector/pgvector` image. VectorChord appears only in the benchmark adapters. The managed-Postgres
analysis in section 9 uses these five extensions.

---

## 2. Container inventory and where each goes

Queues come from `src/config/queue.py` and the `-Q` flags in `docker-compose.yml`. "Home" means the
home layout of section 5.

| Service | Image | Queue(s) / role | RAM now | GPU | Home layout (tiny / small) | Cloud box | Scale (Kubernetes) |
|---|---|---|---|---|---|---|---|
| `postgres` | pgvector | database | 977 MiB | | kept, tuned small | kept, on EBS | managed Postgres or CloudNativePG |
| `valkey` | valkey | broker, event wake-ups | 6 MiB | | kept | kept | one Valkey (or a managed Redis-protocol service) |
| `triton-server` | triton | models | 1.5 GiB | yes | kept, small preload list, idle unload | kept | GPU pod, with `frame-engine` in the same pod |
| `frame-engine` | frame-engine | GPU decode and model inputs | 374 MiB | yes | kept, smallest sizes | kept | sidecar in the Triton pod (CUDA IPC needs the same GPU) |
| `api` | server (Rust) | front | 230 MiB | | kept | kept | Deployment, HPA on CPU |
| `api-py` | openprocessor | FastAPI | 12.8 GiB | reservation only | kept, 1 or 2 workers | 2 to 4 workers | Deployment, 1 worker per pod, HPA |
| `jobs-worker` | openprocessor | `jobs` | 832 MiB | | merged into `worker` | merged (small box) or kept | own Deployment, KEDA on `jobs` |
| `library-worker` | openprocessor | `library` | 329 MiB | | merged into `worker` | same | own Deployment, KEDA |
| `library-scan-worker` | openprocessor | `library_scan` | 326 MiB | | merged into `worker` | same | own Deployment, KEDA |
| `open-vocab-worker` | openprocessor | `open_vocab` | 326 MiB | | merged into `worker` | same | own Deployment, KEDA |
| `media-analyse-worker` | openprocessor | `media_analyse` | 1.67 GiB | | merged into `worker` | same | own Deployment, KEDA |
| `media-remux-worker` | media | `media_remux` | 531 MiB | | merged into `worker` (needs ffmpeg, lane 5) | same | own Deployment, KEDA |
| `media-transcode-worker` | media | `media_transcode` | 348 MiB | NVENC | merged into `worker` (GPU device; libx264 when NVENC is absent) | same | own Deployment, GPU or CPU node |
| `backup-worker` | openprocessor | `backup` | 326 MiB | | merged into `worker` | same | own Deployment, 1 replica |
| `cluster-worker` | openprocessor | `cluster` (curation) | 330 MiB | | merged into `worker` when curation is on | same | own Deployment, KEDA |
| `curation-auto-label-worker` | openprocessor | `autolabel` (curation) | 326 MiB | | merged into `worker` | same | own Deployment, KEDA |
| `curation-assist-loop-worker` | openprocessor | `assist_loop` (curation) | 325 MiB | | merged into `worker` | same | own Deployment, KEDA |
| `interactive-worker` | openprocessor | `interactive` | 494 MiB | | merged into `worker-fast` | kept or merged | own Deployment, HPA min 1 |
| `periodic-worker` | openprocessor | `periodic` | 535 MiB | | merged into `worker-fast` | same | own Deployment, 1 to 2 replicas |
| `jobs-beat` | openprocessor | beat | 301 MiB | | kept (one) | kept | Deployment, 1 replica (the beat lock enforces it) |
| `curation-detection-worker` | openprocessor | stream worker (not Celery) | 208 MiB | | kept when curation is on | kept | Deployment; replicas share work through `stream_worker_claims` |
| `curation-vlm-worker` | openprocessor | stream worker | 156 MiB | | kept only with a VLM endpoint | kept | Deployment |
| `curation-probe-worker` | ml (PyTorch) | `gpu_probe` | 330 MiB | yes | off on tiny; opt-in on small | opt-in | GPU Deployment, KEDA min 0 |
| `model-export-worker` | export | `gpu_export` | 228 MiB | yes | **off**; builds run one-shot at install and upgrade | off | KEDA ScaledJob, min 0 |
| `curation-trainer` | trainer | `gpu_train` | 197 MiB | yes | opt-in (training tier) with the home GPU sequencer (section 6.4) | opt-in | GPU Deployment, KEDA min 0 |
| `curation-mlflow` | mlflow | tracking | 2.42 GiB | | opt-in, 1 worker | opt-in | Deployment |
| `library-render` | library-render | `media_render` | 333 MiB | yes | opt-in (render tier) | opt-in | GPU Deployment, KEDA min 0 |
| `video-engine-0` | video-engine | video analysis (gRPC) | 2.49 GiB | yes | off on tiny; small: opt-in with 2 slots | opt-in | GPU Deployment |
| `vlm` | vLLM | local VLM | 5.8 GiB host, 21.6 GiB VRAM | yes | **off**; a remote endpoint instead | g6e only | GPU Deployment |
| `cropwright` | cropwright | web UI | 49 MiB | | kept (on by default) | kept | Deployment, or a static CDN |
| `phone-upload` | tusd | phone uploads | 18 MiB | | kept when the phone app is used | kept | Deployment |
| `backup-verify-db` | pgvector | restore check | 62 MiB | | started only by a restore check | same | Job |
| `volumes-init`, `db-migrate` | openprocessor | one-shot | | | one-shot | one-shot | Helm hook Jobs |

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
- The statistics extension reports `last_inference` per model.
  <https://github.com/triton-inference-server/server/blob/main/docs/protocol/extension_statistics.md>
- The 26.11 server here has `--cuda-memory-pool-byte-size` and `--pinned-memory-pool-byte-size`
  (checked with `tritonserver --help` in the running container).
- A TensorRT engine runs only on the kind of device that built it, with the same TensorRT version.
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
- Sleep mode frees weights and KV cache without stopping the server.
  <https://docs.vllm.ai/en/latest/features/sleep_mode.html>
- **Unconfirmed:** whether the sleep and wake endpoints are exposed in the pinned image without a
  developer-mode setting. Lane 8 checks this before relying on it.

**PostgreSQL.**

- Start `shared_buffers` at 25 % of RAM, and use less on small systems. `work_mem` (4 MB default) applies
  per sort or hash. `maintenance_work_mem` defaults to 64 MB.
  <https://www.postgresql.org/docs/current/runtime-config-resource.html>
- `effective_cache_size` is a planner hint: 1/2 of RAM is conservative, 3/4 aggressive. A few hundred
  connections are fine; use a pooler for more.
  <https://wiki.postgresql.org/wiki/Tuning_Your_PostgreSQL_Server>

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

- KEDA's Redis Lists scaler takes `listName`, `listLength` (default 5) and `activationListLength`.
  <https://keda.sh/docs/latest/scalers/redis-lists/>
- A ScaledObject drives a Deployment: KEDA handles 0 to 1 and the HPA handles 1 to N.
  <https://keda.sh/docs/latest/concepts/scaling-deployments/>
- A ScaledJob starts one Job per event. <https://keda.sh/docs/latest/concepts/scaling-jobs/>
- **Unconfirmed:** an official statement that the scaler works with Valkey. Valkey speaks the Redis
  protocol, and lane 13 proves the pair in a test cluster.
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
- A CloudFormation quick-create link takes `templateURL`, `stackName` and `param_<Name>`.
  <https://docs.aws.amazon.com/AWSCloudFormation/latest/UserGuide/cfn-console-create-stacks-quick-create-links.html>
- AWS Marketplace AMI rules:
  - no critical or high unpatched CVEs;
  - no password authentication for SSH or services, and no built-in secrets or keys;
  - built in us-east-1;
  - a first-login web credential only if it is random per instance and changed at first use.
  <https://docs.aws.amazon.com/marketplace/latest/userguide/product-and-ami-policies.html>
- **Unconfirmed:** the S3 Standard price (not read).

**DigitalOcean and Vultr.**

- DigitalOcean Marketplace images are built with their Packer template on a small Droplet.
  - The image must pass `cleanup.sh` and `img_check.sh`, and needs cloud-init and openssh-server.
  - First-boot scripts go in `/var/lib/cloud/scripts/per-instance`, and passwords are made at boot.
  <https://raw.githubusercontent.com/digitalocean/marketplace-partners/master/README.md>
- DigitalOcean GPU Droplets per hour: RTX 4000 Ada $0.76, RTX 6000 Ada $1.57, L40S $1.57, H100 $4.41.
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
it gets a new name. Reusing `--profile` would break every existing install command.

| Footprint (`OP_FOOTPRINT`, `--footprint`) | Who | Layout | Typical host |
|---|---|---|---|
| `tiny` | Laptop, small homelab | Home layout (about 9 to 10 containers) | 8 GB RAM for Docker, 4 to 6 GB NVIDIA GPU (e.g. RTX 3050 Ti 4 GB, RTX 2060 6 GB) |
| `small` | Homelab, small cloud box | Home layout | 16 GB RAM, 8 to 12 GB GPU (RTX 3060 12 GB, RTX 4060 8 GB), or a 4 vCPU / 16 GiB cloud GPU instance |
| `standard` | Workstation, large cloud box | Today's layout (one container per queue) | 32 GB+ RAM, 16 GB+ GPU |
| `scale` | Service operator | Kubernetes (Helm), each worker kind its own Deployment | A cluster with GPU nodes |

`auto` (the default) picks one from the host (section 7.2). The cloud box (P-cloud-box) is packaging
around `small` or `standard`, chosen by instance size. P-scale is the Helm chart; the compose installer
never writes `scale`.

**One line each.**

- **P-home (`tiny`, `small`)**: about 9 to 10 containers on one GPU. Two merged Celery workers serve all
  CPU queues. One or two API workers. A small Triton preload list with idle unload. Video, VLM, export
  and training are opt-in. Every feature that is off says why.
- **P-cloud-box**: one Packer-built image per GPU family, with images pulled and engines prebuilt for
  that GPU. A CloudFormation "launch stack" link. Caddy TLS. EBS for the database and engines, S3 for
  photos. The setup link appears in the SSH login banner.
- **P-scale**: a Helm chart with one Deployment per worker kind, each scaled by KEDA on its own Valkey
  list length. Stateless API replicas with one worker per pod. Triton and the frame engine together in
  a GPU pod. Managed or operator-run Postgres.

---

## 5. The home layout

### 5.1 Containers

| # | Service | Image | Always | Notes |
|---|---|---|---|---|
| 1 | `postgres` | pgvector | yes | small settings (section 5.4) |
| 2 | `valkey` | valkey | yes | `--maxmemory` 128 to 256 MB |
| 3 | `triton-server` | triton | yes | preload list per footprint (section 6.1) |
| 4 | `frame-engine` | frame-engine | yes | smallest sizes (today's non-`full` sizes) |
| 5 | `api` | server | yes | unchanged |
| 6 | `api-py` | openprocessor | yes | `API_WORKERS` 1 (`tiny`) or 2 (`small`) |
| 7 | `worker` | openprocessor | yes | the bulk queues (section 5.2) |
| 8 | `worker-fast` | openprocessor | yes | `interactive`, `periodic` |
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
today).

| Worker | `-Q` | Concurrency (`tiny` / `small`) | Recycling |
|---|---|---|---|
| `worker` | `jobs,library,library_scan,open_vocab,media_analyse,media_remux,media_transcode,backup` plus `cluster,autolabel,assist_loop` when the `curation` tier is on | `OP_HOME_BULK_CONCURRENCY`: 1 / 3 | `--max-tasks-per-child=20 --max-memory-per-child=${OP_HOME_MAX_MEMORY_PER_CHILD_KB}` (KiB, as the compose file already uses it) |
| `worker-fast` | `interactive,periodic` | `OP_HOME_FAST_CONCURRENCY`: 1 / 2 | `--max-tasks-per-child=200` |

Why this split:

- `interactive` (label operations) and `periodic` (beat ticks, the reaper) must never wait behind a
  library scan or a backup, so they get their own worker.
- Each household is small, so the separate `library_scan` worker of the standard layout is not needed
  there. It exists so one big library's scan never blocks the others.
- `backup` and `library` use `--max-tasks-per-child=1` today. In the merged worker the memory recycle
  limit replaces that. The lane measures the peak of a backup and of a library scan (section 11) and
  sets the limit from those numbers.

Queue liveness works unchanged. `src/tasks/queue_liveness.py` writes one row for each queue a worker
consumes. The reaper fails the jobs of a queue whose profile never started (`QUEUE_PROFILE`); the
merged workers consume every `core` queue, so nothing changes there either.

**`media_remux` and `media_transcode` need ffmpeg.** ffmpeg lives only in the `openprocessor-media`
image today. Lane 5 folds the `media` target into the `api` target of the root `Dockerfile`, one image
with ffmpeg, and deletes the `media` target, its `image_budgets.tsv` row and its key in
`scripts/lib/image_keys.sh`. The standard layout's `media-remux-worker` and `media-transcode-worker`
then run the `openprocessor` image too. That is one image fewer, at about +80 MB on the main image.
**OWNER** (question 2): the main image's licence label becomes "AGPL-3.0-or-later AND
GPL-3.0-or-later" because of the bundled jellyfin-ffmpeg. The media image already carries that label
today.

**Mounts and secrets.** A merged container gets the union of its members' mounts: the SMTP password
(periodic), the backup secret and backup folder (backup), the library secret (library) and the VLM
keys (jobs). This trades isolation for footprint on a single-owner home host. The standard and scale
layouts keep each secret in its own container. SECURITY.md gets one paragraph that says so.

### 5.3 API workers

`API_WORKERS`: `tiny` 1, `small` 2, `standard` `min(nproc, 8)`. The `standard` cap drops from 32 to 8.
**OWNER** (question 3): today's 32 holds 12.8 GiB for no measured gain on a single host. Lane 9 runs a
UI-latency check at 8 against 32 before the cap ships.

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
  footprint grants.
- The vector index builds need `maintenance_work_mem`. Lane 9 measures an index build of 50,000 vectors
  at 256MB.
- The connection total must stay under `OP_PG_MAX_CONNECTIONS`: API processes x pool share, plus every
  worker process, plus beat (ARCHITECTURE.md "Scaling notes"). Lane 5 adds a compose test that computes
  it for each footprint.
- MLflow, when on, runs with `--workers 1` in the home layout (MLflow CLI reference,
  <https://mlflow.org/docs/latest/api_reference/cli.html>, option `--workers`). Its 2.4 GiB is mostly
  the default worker count.

### 5.5 RAM budget per container (planning figures; lane 9 replaces them with measured peaks)

| Service | `tiny` limit | `small` limit | Expected rest |
|---|---|---|---|
| postgres | 1g | 2g | 0.4 to 1 GiB |
| valkey | 256m | 512m | < 50 MiB |
| triton-server | reservation 1g, no limit | reservation 1.5g, no limit | 1 to 1.5 GiB |
| frame-engine | reservation 512m | reservation 768m | 0.3 to 0.5 GiB |
| api | 256m | 256m | 0.23 GiB |
| api-py | 1g | 1.5g | 0.5 GiB per worker |
| worker | 1.5g | 3g | 0.35 GiB plus the running tasks |
| worker-fast | 768m | 1g | 0.35 to 0.5 GiB |
| jobs-beat | 384m | 512m | 0.3 GiB |
| cropwright, phone-upload | 64m each | 64m each | < 50 MiB |
| **Sum of limits** | **about 6.8 GiB** | **about 11.2 GiB** | **about 4.5 GiB (`tiny`), 5.5 to 6.5 GiB (`small`)** |

Hard limits go on the Python containers, Postgres and Valkey. An out-of-memory then kills one
container, which compose restarts; the host does not thrash. Triton and the frame engine keep
reservations only, because model servers pin host memory unpredictably
(`docs-site/docs/deployment/sizing-and-storage.mdx`).

---

## 6. One GPU: memory budget and sequencing

### 6.1 One preload list setting instead of overlay copies

Today, changing the Triton model list means copying the whole `command` into an overlay
(`docker-compose.ingest-focus.yml`, `docker-compose.faces-off.yml`), with a test that keeps each copy
in step. A footprint-driven list would add a third and a fourth copy. Lane 2 replaces the copies with
one setting:

- `OP_TRITON_PRELOAD`: a comma list of the models Triton loads at start. The installer and
  `./openprocessor` write it from the footprint, `OP_FACES_ENABLED`, `OP_CORE_ENCODER` and the tiers.
  The compose default is today's full list.
- A small entry script in the Triton image (`docker/triton/entrypoint.sh`, copied by `Dockerfile.triton`)
  turns the list into `--load-model=` flags and `exec`s `tritonserver`. `tritonserver` stays PID 1,
  which the CUDA IPC rule in the compose comment needs.
- `OP_TRITON_ON_DEMAND` (`true|false`) replaces `OP_LOAD_PROFILE`. `src/clients/model_residency.py`
  `on_demand()` reads it.
- `OP_LOAD_PROFILE` goes into `src/config/retired_env.py`, with a message that names the two new keys.
  Delete `docker-compose.ingest-focus.yml`, `docker-compose.faces-off.yml`, their branches in
  `scripts/lib/compose_files.sh` and their tests
  (`tests/compose/test_ingest_focus_overlay.py`, `tests/compose/test_faces_off_overlay.py`). New tests
  check the generated list (section 12, lane 2).

### 6.2 Idle unload (Immich's model TTL, for Triton)

- A new beat tick, `op.periodic.model_idle_unload`, runs every 60 s on `periodic`. Beat already runs
  only once (the beat lock).
- For each READY model **not** in `OP_TRITON_PRELOAD`, it reads `last_inference` from Triton's
  statistics API. It unloads the model through the model-control API when the model has been idle
  longer than `OP_TRITON_IDLE_UNLOAD_S`. The default is 300 s, the same as Immich's default. 0 turns
  the tick off.
- The tick runs only when `OP_TRITON_ON_DEMAND=true`.
- An unload can race a caller that just checked readiness. Callers retry once: `ensure_loaded` then the
  call, again, on a Triton "model not ready" answer. The retry is bounded, and a second failure fails
  the call.
- Files:
  - `src/services/models/idle_unload.py` (logic; the Triton client is injected);
  - `src/tasks/periodic.py` (registration);
  - `src/tasks/beat_schedule.py` (schedule, only when on demand);
  - `src/clients/model_residency.py` (the retry);
  - `src/services/models/triton_control.py` (reuses `load_model_safely`'s unload).

### 6.3 GPU budget per footprint

These are planning figures from the "alone" table (which over-counts the shared runtime). Lane 9
replaces them with measured peaks.

| Footprint | Card | Preloaded (resident) | Loaded on demand, unloaded when idle | Frame engine | Planned peak |
|---|---|---|---|---|---|
| `tiny` | 4 to 6 GB | detector and library encoder (image) at the `tiny` batch | encoder text tower, faces (uint8), OCR, the FP32 face pair | smallest sizes, 1 lane | **≤ 3.5 GiB on a 4 GB card**: decided by measurement (below) |
| `small` (8 GB) | 8 GB | detector, faces uint8, encoder image and text | OCR, FP32 faces, PE crop encoder | smallest sizes | ≤ 7.0 GiB |
| `small` (12 GB) | 10 to 12 GB | detector, faces uint8, encoder, OCR | FP32 faces, PE crop encoder (curation) | smallest sizes | ≤ 10.5 GiB |
| `standard` | 16 GB+ | today's list (or `ingest`) | | profile sizes | today |

**Smaller engines for small cards.** Batch size is the lever the gpu-sizing page names. MobileCLIP's
image tower at batch 32 holds high-resolution feature maps. Lane 4 adds a GPU profile `tiny`:

- one instance per model, max batch 4, preferred batch 4;
- frame-engine smallest sizes;
- a new `config_templates/profiles/tiny.json` and rows in `scripts/lib/trt_engine_batch.tsv`;
- `trt_settings.sh` builds with a 1 GB workspace.

`small` footprints use the existing `minimal` or `small` GPU profile.

**The `tiny` go/no-go (measured, lane 4).**

- An ingest plan runs every branch of one photo in one frame-engine call. All the models of the plan
  must be resident at once while it runs.
- Lane 4 measures the resident peak of the `tiny` plan with Triton and the frame engine together, on a
  card held to 4 GiB free (section 11.2). The plan is detector, encoder image, faces, face embed and OCR
  at batch 4.
- If the peak is **≤ 3.5 GiB**, `tiny` ships with all-resident ingest.
- If it is not, `tiny` runs **staged ingest**:
  - The ingest plan is `detect,embed_frame` only.
  - A follow-up pass runs `faces,face_embed` and then `ocr` over photos missing those analyses. Each
    pass loads only its models, and the idle unload frees them afterwards.
  - The follow-up reuses the existing re-analysis path (the analysis ledger that
    `src/domain/photo_refresh.py` refers to, and the job kinds in `src/config/job_kinds/`). Lane 4
    names the exact job after reading that code. If no re-analysis job fits, lane 4 stops and
    reports; it does not invent a second ingest path.
- The decision and the numbers go into this file's section 11 table before lane 5 starts.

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
   ingest, using the existing queue hold that the queues page uses. It unloads every Triton model not
   needed by the claim (model-control API). It sleeps vLLM when one is configured (vLLM sleep mode,
   once lane 8 confirms the endpoint). Then it records the claim as confirmed in the same deployment
   setting the arbiter uses (`vlm_paused_for_training`).
3. When the job ends, the tick reloads the preload list, wakes vLLM and releases the hold.
4. Fail closed as today. A claim that cannot be confirmed within `OP_GPU_CLAIM_WAIT_S` fails the job
   with `gpu_busy`.

The Docker-socket arbiter stays as the standard layout's opt-in. The home sequencer is selected by
`OP_FOOTPRINT` in `tiny` and `small`. Files: `src/domain/gpu_arbiter_state.py` (the state rules,
extended), `src/services/models/idle_unload.py` (the actions) and `src/tasks/runtime/gpu_claim.py`
(unchanged wait).

### 6.5 Video, VLM and rendering on small cards

- **Video analysis.** Off on `tiny`. On `small` it is opt-in with `OP_VIDEO_ENGINE_SLOTS=2` and
  `OP_VIDEO_ENGINE_FRESH_SLOTS=1`; lane 9 measures VRAM per slot. The licence prompt stays. Without the
  tier, videos are registered and played but not analysed, as the installer already says.
- **Transcoding.** NVENC when present. GeForce allows 12 concurrent sessions, which is far above the
  home concurrency. libx264 otherwise, as today.
- **VLM.** Off on `tiny` and `small`, because every catalog row needs 15 GB or more. The library works
  without it: memory titles use templates, and the photo lookup answers 409 `vlm_not_configured` with a
  sentence. Users can register a remote OpenAI-compatible endpoint (another machine, or a hosted API
  behind the existing `vlm_external_not_acknowledged` consent).
- **Rendering.** `library-render` (the `render` tier) is opt-in on `small` and runs as a GPU job through
  the sequencer.

---

## 7. Installer and CLI

### 7.1 Flags and settings

- `setup-openprocessor.sh --footprint auto|tiny|small|standard`, written as `OP_FOOTPRINT` in `.env`.
  `auto` is the default on a fresh install. A re-run keeps the installed value, as the encoder and the
  GPU placement already do.
- `scripts/lib/footprint.sh` (new, sourced by the installer and `openprocessor`) holds the one table of
  values per footprint:
  - `API_WORKERS`, `OP_HOME_BULK_CONCURRENCY`, `OP_HOME_FAST_CONCURRENCY`,
    `OP_HOME_MAX_MEMORY_PER_CHILD_KB`;
  - the `OP_PG_*` and `OP_VALKEY_*` values of section 5.4;
  - `GPU_PROFILE`, `OP_TRITON_PRELOAD`, `OP_TRITON_ON_DEMAND`, `OP_TRITON_IDLE_UNLOAD_S`;
  - `OP_DB_API_CONNECTIONS_TOTAL`, and the default tiers.

  A test keeps it equal to the Python twin (below), the way `pe_crop_mib` is kept equal across files
  today.
- `src/config/footprint.py` (new) is the Python twin. It reads `OP_FOOTPRINT` and refuses an unknown
  value. It is used by the capability route (section 8) and the home GPU sequencer.
- `scripts/lib/compose_files.sh`: add `docker-compose.home.yml` when `OP_FOOTPRINT` is `tiny` or
  `small`.
- `docker-compose.home.yml` (new overlay):
  - adds `worker` and `worker-fast` with the commands of section 5.2;
  - moves every one-queue worker it replaces into the profile `split-workers`, so they do not start
    (Compose profiles: <https://docs.docker.com/compose/how-tos/profiles/>);
  - sets the memory limits of section 5.5.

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
| no NVIDIA GPU, or the NVIDIA runtime missing from Docker | refuse, with the sentence of section 10.4 (exit code 9, as for other plan refusals) |
| RAM < 7 GiB or free VRAM < 3.5 GiB | refuse unless `--force` (named reason) |
| RAM < 14 GiB or free VRAM < 7 GiB | `tiny` |
| RAM < 28 GiB or free VRAM < 14 GiB | `small` |
| otherwise | `standard` |

**Changes to the plan's refusals.** Today the core tier needs 8 GB free on the Triton card
(`_triton_need_gb minimal` = 8, floor message "no GPU has at least 8 GB of free VRAM"). That floor
becomes the footprint's planned peak: 3.5 GiB for `tiny`, 7 GiB for `small` on an 8 GB card. The engine
build floor (`export_need_gb`) gets a `tiny` row with the 1 GB workspace. A `tiny` engine build on a
4 GB card is part of lane 4's measurement.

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
  under WSL2. The plan falls back to the card's used and total memory there. **Unconfirmed**; lane 10
  checks it on the laptop.

---

## 8. Telling the user what is on and off

**One served capability document.** Today each feature reports its own availability:
`LibrarySettings.faces_available`, `lookup_available`, `ReviewTab.available`,
`EmbeddingModelEntry.unavailable_reason`, and the 409 `project_tiers_off`. Lane 6 adds one read-only
route that Cropwright reads once per session:

- `GET /curation/system/capabilities` (new). It returns `footprint`, `tiers`, `gpu`
  (`name`, `memory_mib`, `compute_capability`, `budget_mib`) and `features`: one row per feature with
  `name`, `available` (bool), `reason` (closed vocabulary: `tier_off`, `footprint_off`, `gpu_too_small`,
  `model_not_built`, `endpoint_not_configured`) and `words` (one sentence the screen shows, US English).
- The features are `video_analysis`, `local_vlm`, `photo_lookup`, `training`, `slideshow_render`,
  `workspaces`, `faces`, `copy_text`, `semantic_search`, `phone_upload` and `model_upload`.
- The rows are computed in `src/services/system_capabilities.py` (new) from `installed_tiers()`,
  `src/config/footprint.py`, the serving inventory (`serving_reports`) and the VLM activation. The
  handler in `src/routers/curation/` stays thin. The wire model is `src/schemas/curation/system.py`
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

1. Opens the "Launch stack" link on the docs page. It is a CloudFormation quick-create link with
   `templateURL=<release asset URL>` (AWS quick-create link docs).
2. Picks the instance type (default `g6.xlarge`), a key pair, the hostname (optional) and the bucket
   choice (new or existing).
3. Waits for the stack. The output shows the address and the SSH command.
4. SSHes in. The login banner shows the owner's one-time setup link, and the link is never printed
   anywhere else.
5. Opens the link, sets a password or passkey, and uses the app.

AWS Marketplace accepts a first-login credential that is random per instance and changed at first use.
The one-time setup link meets that rule: it is random, single use, and forces a password.

### 9.2 Pieces (lane 11)

| Piece | File (new) | What it does |
|---|---|---|
| Packer template | `deploy/cloud/aws/openprocessor.pkr.hcl` | `amazon-ebs` source on Ubuntu 24.04 with NVIDIA's driver and the NVIDIA Container Toolkit. Installs Docker. Runs `setup-openprocessor.sh --unattended --no-start` with the release's images pulled. **Builds the TensorRT engines on the build instance's GPU.** One AMI per GPU family: `t4` on g4dn, `a10g` on g5, `l4` on g6, `l40s` on g6e. Engines are tied to the GPU model and the TensorRT version, so each family needs its own AMI. Runs the DigitalOcean-style cleanup (no SSH keys, no shell history, no logs) |
| First boot | `deploy/cloud/first-boot.sh` (cloud-init `per-instance`) | Makes the per-instance secrets (`secrets/`, as the installer does). Writes `OP_FOOTPRINT` from the instance's RAM and VRAM (section 7.2). Checks that the GPU matches the AMI family's engines; if not, it rebuilds them and shows progress (section 10.5). Sets `OP_PUBLIC_URL`, starts the stack and writes the login banner (`/etc/update-motd.d/90-openprocessor`) |
| CloudFormation | `deploy/cloud/aws/openprocessor-single.yaml` | One instance from the family's AMI. Instance role with S3 access limited to the bucket. Security group with 443 and 80 open to the world, 22 open to a parameter CIDR, nothing else. gp3 root plus a separate gp3 data volume for `OP_DATA_DIR` (Postgres, Valkey) and `models/`. An optional new bucket (private, unversioned, with the lifecycle rule for `incoming/` that INSTALLATION.md requires). An optional Route 53 record. Outputs: the URL and the SSH command |
| Terraform (optional, **OWNER** question 6) | `deploy/cloud/aws/terraform/` | The same resources as a module, for people who use Terraform |
| TLS edge | `docker-compose.edge.yml` (profile `edge`) | Caddy with automatic HTTPS in front of Cropwright's port. Needs a DNS name; Caddy gets and renews the certificate. Without a name the edge stays off. Cropwright then serves its local-CA certificate (`scripts/tls/make_self_signed.sh --ca`), and the banner says browsers will warn and passkeys will not work, as INSTALLATION.md already says. `OP_TRUSTED_PROXIES` names the Caddy container's network, as INSTALLATION.md requires for an added proxy. SECURITY.md's "one outer proxy, never two, never the API port" holds |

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
  | photos in S3 | at S3 Standard rates (price unconfirmed in section 3) |

  The docs page also lists `g4dn.xlarge` (about $384, the cheapest, T4) and a stop-when-idle note.
- **Quota.** The docs page says first that "Running On-Demand G and VT instances" is often 0 on a new
  account and must be raised before launch (AWS quota page).

### 9.4 Footprint per instance

`g4dn.xlarge`, `g5.xlarge` and `g6.xlarge` have 16 GiB RAM, which gives `small` with the 12 GB-class
GPU budget. The 16 to 24 GB card leaves room, but the RAM decides. `g6e.xlarge` (32 GiB, 48 GB L40S) is
`standard` and can run the local VLM. The template documents the 2xlarge sizes as `standard`.

### 9.5 Security

- The API port is never published. Only Cropwright (behind Caddy) faces the internet.
- Sign-in is required on every route (SECURITY.md). SECURITY.md still says "do not expose this
  service to the internet". A public cloud box is exactly that. **OWNER** (question 5): the plan
  recommends shipping the cloud box with these defaults:
  - the edge on, HTTPS only, HSTS on;
  - Cropwright's sign-in rate limits;
  - the owner's link only in the SSH banner;
  - an optional allow-list CIDR parameter that defaults to open.

  SECURITY.md gets a "Public cloud box" section with the residual risks: no WAF, and the passkey and
  password policy as today.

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
| AWS | AMI product; the AMI is scanned (no high CVEs, no built-in credentials, built in us-east-1). Or a public AMI plus the CloudFormation link | Yes (G families) | **First.** Public AMIs per GPU family plus the "Launch stack" link (section 9). The AWS Marketplace listing follows once the AMI passes the self-service scan (**OWNER** question 7: seller registration) |
| DigitalOcean | Marketplace 1-Click from their Packer template (`marketplace-partners`): `cleanup.sh` and `img_check.sh` must pass, cloud-init `per-instance` first boot, secrets made at boot | GPU Droplets exist (RTX 4000 Ada, RTX 6000 Ada, L40S). **Unconfirmed** whether a 1-Click can target them | **Second.** Lane 12 asks DigitalOcean's vendor portal first. If GPU Droplets are not targetable, there is no listing (section 10.4). Docs then describe a GPU Droplet with the one-line installer instead |
| Vultr | Snapshot or cloud-init vendor data (preferred); design for the smallest plan, keep the filesystem small | Cloud GPU (fractional A16 and A40, whole L40S). **Unconfirmed** whether marketplace apps deploy on GPU plans | **Third.** Vendor data that runs the one-line installer with `--footprint auto`. The smallest filesystem rule makes a snapshot with pulled images a poor fit |

A marketplace image cannot know the GPU model of every size. DigitalOcean's three GPU types are three
different GPUs. So DigitalOcean and Vultr images build the engines at first boot (section 10.5).
Only the AWS AMIs, one per family, ship prebuilt engines.

### 10.3 Homelab app stores

| Store | Format (vendor docs or precedent) | GPU | Plan |
|---|---|---|---|
| Unraid Community Applications | Single-container XML templates; a compose stack through the Compose Manager plugin (Immich's Unraid page uses both routes) | NVIDIA driver plugin (**unconfirmed** exact setup) | Docs page with the compose route plus `--footprint auto`. No CA template: one template per container would be 10 templates with hand-kept wiring |
| TrueNAS (24.10+) | Docker Compose apps; custom YAML install; catalog via the `truenas/apps` repository | NVIDIA passthrough reported to work (forum, **unconfirmed** officially) | A custom-YAML docs page first. A catalog entry once the home layout is released and a TrueNAS GPU run passes (lane 12) |
| CasaOS | Compose with `x-casaos` metadata | **Unconfirmed** | `deploy/stores/casaos/docker-compose.yml` generated from the home layout. GPU noted as required |
| Umbrel | `umbrel-app.yml` plus compose pinned by digest | **Unconfirmed**; Umbrel hardware is mostly GPU-less | No listing until GPU support is confirmed |

Store manifests are **generated** from `docker-compose.yml` plus `docker-compose.home.yml` by
`scripts/release/render_store_manifests.py` (new) at release time. They are never hand-kept copies.
A test fails when a generated file is stale, the same way contracts are guarded.

### 10.4 On a machine without an NVIDIA GPU

- Every photo goes through the frame engine on the GPU. The installer's GPU plan refuses without one,
  and there is no CPU decode path today (`native/frame_engine/src/main.rs`: `GpuPipeline` or the test
  stub).
- So a CPU-only droplet or NAS cannot ingest photos. The honest answer is to refuse clearly:
  - **Installer:** exit 9 with "OpenProcessor needs an NVIDIA GPU with at least 4 GB of memory. This
    machine has none (or Docker has no NVIDIA runtime). Resize to a GPU plan, or see the CPU option in
    the docs when it exists."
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

  Immich shows CPU machine learning is usable at low throughput.

### 10.5 First boot: TLS, the owner, models and progress

| Step | AWS AMI (prebuilt) | DigitalOcean / Vultr / store install |
|---|---|---|
| Secrets | made at boot (per instance) | made at boot or install |
| Images | in the AMI | pulled at first boot: about 10 GB for a library-only install plus 13.2 GB for the export image, unless lane 12's slimmer build applies |
| Engines | in the AMI; first boot only checks that the GPU name matches | built on the target GPU. Today's full list takes about 27 minutes on an A6000 (compose comment on `triton-server`); `small` builds fewer engines. Lane 9 measures `tiny` and `small` build times on the A6000 and lane 10 on the laptop |
| TLS | Caddy on the DNS name, or the local CA | same |
| Owner account | the setup link in the SSH login banner | same; a store install prints it in the install log, as the installer does today |
| Progress the user sees | the stack is up in about 2 minutes | Cropwright serves a "Setting up" page while the API is not ready. It reads the public `GET /ready` and, once the API answers, `GET /curation/system/status`, whose `models` row lane 11 extends with `engines_built` and `engines_total`. The login banner shows the same counts through `./openprocessor status` |

**Why not "first visitor becomes admin" (Immich's way).** On a public IP, whoever arrives first wins.
The setup link from the terminal (SECURITY.md) is safer and passes the AWS first-login rule. Keep it.

**A smaller first boot (lane 12, optional, OWNER question 4).** The 13.2 GB export image exists only to
turn PyTorch weights into ONNX and then engines. If each release published the ONNX files of the models
whose weight licences allow redistribution, a first boot would need only a TensorRT builder image (the
Triton base plus Polygraphy, about 7 GB, mostly shared with the Triton image) instead of the PyTorch
toolchain:

| Model | Weight licence | Redistribute? |
|---|---|---|
| PE-Core | Apache-2.0 | yes |
| YOLO11 | AGPL-3.0 | yes |
| PP-OCR | Apache-2.0 | yes |
| SCRFD and ArcFace (InsightFace) | code MIT; the buffalo_l weights carry InsightFace's own non-commercial terms | needs a licence check before redistribution |
| MobileCLIP2 | apple-amlr | no |

Models that cannot be redistributed keep today's download-and-export path.

### 10.6 Release pipeline

- `.github/workflows/cloud-images.yml` (new), on a release tag (annotated tags only, per the owner's
  rules):
  1. `hashicorp/setup-packer`.
  2. `packer build` for each AWS family. Needs a GPU build account with G quota and an
     `aws-actions/configure-aws-credentials` OIDC role; no stored keys.
  3. The DigitalOcean image.
  4. Trivy on each AMI's filesystem, failing on critical and high (`aquasecurity/trivy-action`,
     `scan-type: fs`). Images already pass the `build_and_publish.sh` gate, and this step scans the OS
     layer.
  5. Publish AMI ids to the release notes and to `release-manifest.txt`.
  6. Upload the CloudFormation template as a release asset.
- **Versioning.** The AMI name is `openprocessor-<version>-<family>-<yyyymmdd>`. The CloudFormation
  template pins the AMI ids per region through a mapping. A new release makes new AMIs; old ones are
  deregistered after two releases.
- **Updates inside a running box** are the same as any install: `./openprocessor upgrade` takes the
  restore point, migrates and restarts (INSTALLATION.md "Upgrade, repair, rollback, uninstall").
  Watchtower-style auto-pulls are not used. Ubuntu `unattended-upgrades` handles security updates for
  the OS packages only, with the NVIDIA driver held (`apt-mark hold`) so a kernel update cannot
  unload it mid-run.

---

## 11. Acceptance bars and the test plan

### 11.1 Bars per footprint

The bars are proposals. Lane 9 measures, and the coordinator confirms or adjusts each bar once, then
writes it to `scripts/bench/footprint_bars.tsv`.

| Bar | `tiny` (8 GB RAM, 4 GB GPU) | `small` (16 GB RAM, 12 GB GPU) | `small` (16 GB, 8 GB GPU) | `standard` |
|---|---|---|---|---|
| Always-on containers | ≤ 10 | ≤ 10 | ≤ 10 | today |
| Stack RAM at rest (sum of container memory) | ≤ 4.5 GiB | ≤ 6.5 GiB | ≤ 6.5 GiB | ≤ 12 GiB (with `API_WORKERS=8`) |
| Stack RAM peak during ingest | ≤ 6.0 GiB | ≤ 10 GiB | ≤ 10 GiB | report |
| VRAM peak of this install's processes | ≤ 3.5 GiB | ≤ 10.5 GiB | ≤ 7.0 GiB | report |
| Ingest rate, public set (COCO val2017 plus a 20 MP set) | ≥ 15 photos/min | ≥ 60 photos/min | ≥ 40 photos/min | report |
| Library size tested | 10,000 photos | 50,000 photos | 50,000 photos | |
| UI p95: `GET /curation/projects/{project}/library/timeline/photos` | ≤ 500 ms | ≤ 300 ms | ≤ 300 ms | report |
| UI p95: `GET /curation/projects/{project}/library/search` | ≤ 1,500 ms | ≤ 800 ms | ≤ 800 ms | report |
| UI p95: `GET /curation/projects/{project}/library/people` | ≤ 500 ms | ≤ 300 ms | ≤ 300 ms | report |
| Engine build time on first install | report | ≤ 30 min | ≤ 30 min | report |
| Zero failed photos in the run | yes | yes | yes | yes |
| Every off feature has a capability row with a reason | yes | yes | yes | yes |

Data rules from the repo: public data only (COCO, Open Images) for bars and docs, and the 20 MP set
already used by the gpu-sizing measurements. The latency probes run with the library fully ingested
and the queues idle, then again during an ingest.

### 11.2 The footprint harness (lane 1)

- `scripts/bench/footprint/` (new package):
  - `sample.py`: one sampler. Memory of each container of one compose project
    (`docker stats --no-stream`, filtered by the label `com.docker.compose.project`). VRAM of each
    process mapped to its container through `/proc/<pid>/cgroup`, which is the method of section 1.
    Under WSL2, the card's used memory only. Host `MemAvailable` and load.
  - `latency.py`: p50/p95/p99 of named GET routes with an API key (`scripts/lib/api_auth.py`), N
    sequential requests.
  - `run.py`: start sampling, drive a bulk ingest through `scale_run.drive`, run the latency probes,
    and write JSON plus a Markdown table.
  - `gate.py`: compare a run with `footprint_bars.tsv` and exit non-zero on a miss.
- `scripts/bench/scale_run.py` drops its own `docker stats` and `nvidia-smi` sampling and imports
  `footprint.sample`, so the sampling exists once.
- `scripts/bench/vram_ballast.py` (new): holds a fixed amount of VRAM on one card so the stack sees only
  the footprint's budget free. Run it inside the `openprocessor-ml` image, which has PyTorch, with
  `CUDA_VISIBLE_DEVICES` set to the test card (0 or 2, never 1). It allocates once, sleeps, and frees on
  SIGTERM. The A6000 then stands in for a 4, 8 or 12 GB card. Same compute capability (8.6) as the
  RTX 30 series laptop and desktop cards.
- Unit tests in `tests/bench/test_footprint_*.py`: parsing of `docker stats` units, cgroup-to-container
  mapping from fixture files, percentile maths, the bars comparison. Each is shown failing first.

### 11.3 Runs (wave runs only, by the coordinator)

1. **Baseline** of today's standard layout with the harness, read-only: no restart of `op-combined`.
2. **A6000 at the `small` budget:**
   - a fresh install in its own compose project, `-p op-home-small`, on GPU 0 or 2 (whichever the
     coordinator schedules), with the ballast holding all but 12 GiB (then all but 8 GiB);
   - ingest 50,000 public photos, measure, run the gate.
3. **A6000 at the `tiny` budget** (ballast leaves 4 GiB, `API_WORKERS=1`). Docker gets no RAM limit for
   the whole stack, so the harness reads the stack's sum, and the bar is checked on that sum. This run
   decides all-resident against staged ingest (section 6.3).
4. **The owner's Windows laptop** (RTX 3050 Ti 4 GB, Docker Desktop with WSL2), lane 10. The laptop was
   not reachable over SSH on 5 Dec, so its RAM is not known yet.
   - Steps: read RAM, driver and WSL version; set `.wslconfig`; install `--footprint auto`; ingest
     10,000 public photos; run the gate.
   - Check NVENC, nvJPEG and the per-process VRAM query under WSL2.
   - Clean up afterwards: `docker compose -p <name> down -v`, remove the install folder and the pulled
     images.
   - The run happens only in a window the owner or the coordinator opens. It runs no heavy job while the
     laptop is in use.
5. **Cloud box smoke** (lane 11): one `g4dn.xlarge` launch from the stack link, the first-boot checks,
   ingest 1,000 photos, then delete the stack. About one hour, about $0.60.

Integration and GPU tests run only in these wave runs. Lanes write them and list them as "pending wave
run".

---

## 12. Lanes, in order

Each lane is one worktree under `.claude/worktrees/<name>` with one commit per concern, hooks on.
Each lane runs only light checks: unit and contract tests, hooks on touched files. In every brief:

- **Read the docs first.** Read the official docs of each package or tool the lane touches, for the
  pinned version, and cite the pages in the commit message. The packages here are Celery, Docker
  Compose, Triton, Packer, CloudFormation, Helm and KEDA.
- **Corner-cut checklist.**
  - Names come from the code.
  - Specs carry keep-lists.
  - Deviations are asked first.
  - No dead code.
  - No shim.
  - Contracts are regenerated.
  - Docs are updated.
  - Cleanup is reported.

The order avoids writing anything a later lane rewrites.

| # | Lane | Files (main) | Adds | Checks | Depends on |
|---|---|---|---|---|---|
| 1 | Footprint harness | `scripts/bench/footprint/{__init__,sample,latency,run,gate}.py`, `scripts/bench/vram_ballast.py`, `scripts/bench/scale_run.py` (uses the sampler), `scripts/bench/footprint_bars.tsv` (proposed bars, marked proposed), `tests/bench/test_footprint_*.py` | the harness of section 11.2 | ruff, mypy, unit tests red then green, `scripts/codegen` ratchets | none |
| 2 | One Triton preload setting | `docker/triton/entrypoint.sh`, `Dockerfile.triton`, `docker-compose.yml` (`triton-server` command and env), `src/clients/model_residency.py`, `src/config/retired_env.py`, `scripts/lib/compose_files.sh`, `scripts/lib/triton_load.sh` if it builds lists, `openprocessor`, `env.template`; delete `docker-compose.ingest-focus.yml`, `docker-compose.faces-off.yml`, `tests/compose/test_ingest_focus_overlay.py`, `tests/compose/test_faces_off_overlay.py`; add `tests/compose/test_triton_preload.py`, `tests/test_model_residency_on_demand.py` | `OP_TRITON_PRELOAD`, `OP_TRITON_ON_DEMAND`; retires `OP_LOAD_PROFILE` | hooks, the offline suite's compose and config tests, `scripts/docs/check_docs_vs_code.py` (docs naming the old overlays are updated in the same lane: `docs-site/docs/operations/ingest-load-profile.mdx`, `docs-site/docs/deployment/gpu-sizing.mdx`, INSTALLATION.md) | none |
| 3 | Idle unload and the call retry | `src/services/models/idle_unload.py`, `src/tasks/periodic.py`, `src/tasks/beat_schedule.py`, `src/clients/model_residency.py`, `tests/services/test_idle_unload.py` (fake Triton client: idle model unloaded, preloaded model kept, fresh model kept, unload error surfaces), `tests/clients/test_residency_retry.py` | `op.periodic.model_idle_unload`, `OP_TRITON_IDLE_UNLOAD_S` | unit tests; the live check is pending the wave run | 2 |
| 4 | GPU profile `tiny`, the build floor and the `tiny` go/no-go | `config_templates/profiles/tiny.json`, `scripts/lib/trt_engine_batch.tsv`, `scripts/lib/trt_settings.sh`, `setup-openprocessor.sh` (`_triton_need_gb`, `export_need_gb`, `_profile_for_free_gb`), `scripts/lib/cli_gpu.sh`, `tests/test_frame_engine_profile_sizes.py` (add `tiny`), installer plan tests | GPU profile `tiny` | hooks, the installer's plan tests (bash tests the repo already runs). **Measurement step**: a short coordinator GPU window on one A6000 with the ballast at 4 GiB, reported in section 11. The staged-ingest decision is written into this file before lane 5 starts | 1, 2 |
| 5 | Home layout and one worker image | `Dockerfile` (fold `media` into `api`, delete the `media` target), `scripts/release/image_budgets.tsv`, `scripts/lib/image_keys.sh`, `docker-compose.yml` (media workers use `OP_API_IMAGE`; new `-c` settings for Postgres), `docker-compose.home.yml` (new), `scripts/lib/compose_files.sh`, `tests/compose/test_home_overlay.py` (every queue in `TaskQueues.ALL` with a core or enabled-tier profile has exactly one consumer under the overlay; the connection total stays under `OP_PG_MAX_CONNECTIONS` per footprint; limits set), `tests/config/test_queue_settings.py` (the consumers-from-compose check also reads the overlay), `tests/compose/test_media_workers.py` (image), `tests/test_dockerfile_hygiene.py` | the `worker` and `worker-fast` services, `OP_HOME_BULK_CONCURRENCY`, `OP_HOME_FAST_CONCURRENCY`, `OP_HOME_MAX_MEMORY_PER_CHILD_KB`, `OP_PG_EFFECTIVE_CACHE_SIZE`, `OP_PG_WORK_MEM`, `OP_PG_MAINTENANCE_WORK_MEM` | hooks, compose tests, `image_footprint.py --budgets` on a local build (the coordinator builds), image policy test | 2, 4; **OWNER** question 2 for the image fold |
| 6 | Capability document and refusals | `src/config/footprint.py`, `src/services/system_capabilities.py`, the system router in `src/routers/curation/`, the wire model, the refusal in the export and upload routes, `contracts/` (regenerated), `frontend/src/lib/stores/capabilities.ts`, the System page and the entry points that hide, `tests/services/test_system_capabilities.py`, `tests/routers/test_capabilities_route.py`, frontend unit tests | `GET /curation/system/capabilities`, refusal `feature_off` | `make contracts-check`, offline suite (targeted), `npm run check`, `npm run build`, open the page in a browser (`DISPLAY=:11`) and look at it at desktop and 430 px widths | 5 (needs `OP_FOOTPRINT` values) |
| 7 | Installer and CLI | `scripts/lib/footprint.sh`, `setup-openprocessor.sh` (`--footprint`, `auto`, the `FOOT` and `OFF` lines, WSL detection), `openprocessor` and `scripts/lib/cli_core.sh` (`footprint` subcommand), `scripts/lib/host_sizing.sh` (`API_WORKERS` cap per footprint), `env.template`, `tests/test_footprint_tables.py` (bash table equals the Python twin), installer plan tests for each footprint row of section 7.2 | `OP_FOOTPRINT`, `--footprint` | hooks, shellcheck, installer tests, `--dry-run` on this host prints the plan (no start) | 5, 6 |
| 8 | Home GPU sequencer | `src/domain/gpu_arbiter_state.py`, `src/services/models/idle_unload.py` (claim actions), `src/tasks/beat_schedule.py`, the queue-hold call the queues page uses, `tests/domain/test_gpu_arbiter_state.py`, `tests/services/test_home_sequencer.py`. First step: confirm vLLM sleep and wake on the pinned image from its docs and a fake client; if they need a developer-mode flag, drop the vLLM part and say so in the commit | sequencer for `tiny` and `small` | unit tests; live: pending the wave run | 3, 7 |
| 9 | Measurement wave, bars, docs | runs of section 11.3 (steps 1 to 3), `scripts/bench/footprint_bars.tsv` (measured), `docs-site/docs/deployment/homelab.mdx` (new, short user page), `docs-site/docs/deployment/gpu-sizing.mdx`, `docs-site/docs/deployment/sizing-and-storage.mdx`, README hardware table, INSTALLATION.md (`--footprint`), SECURITY.md (merged-worker secrets paragraph), this plan's section 11 numbers | measured bars | the coordinator runs it; the docs checker; `.venv/bin/pre-commit run --all-files` on the integration branch | 1 to 8 merged |
| 10 | Laptop run | `docs-site/docs/deployment/windows-wsl.mdx` (new), fixes from the run go back to the owning lane | | section 11.3 step 4 | 9 |
| 11 | Cloud box | `deploy/cloud/aws/openprocessor.pkr.hcl`, `deploy/cloud/first-boot.sh`, `deploy/cloud/aws/openprocessor-single.yaml`, `docker-compose.edge.yml`, `scripts/lib/compose_files.sh` (edge when `OP_EDGE_DOMAIN` is set), the `models` row counts in `src/services/system_status.py` plus `contracts/`, Cropwright's "Setting up" page, `/etc/update-motd.d/90-openprocessor` template under `deploy/cloud/`, `docs-site/docs/deployment/aws.mdx`, `tests/deploy/test_cfn_template.py` (cfn-lint as a pre-commit hook on `deploy/cloud/**/*.yaml`), `tests/deploy/test_first_boot.py` (shell logic with fakes) | `OP_EDGE_DOMAIN`, CloudFormation template, AMI build | `packer validate`, `cfn-lint`, shellcheck, unit tests; the launch smoke is the wave step 5 | 7, 9 |
| 12 | One-click listings and the release pipeline | `deploy/cloud/digitalocean/` (their template layout with `90-cleanup.sh` and `99-img-check.sh` run from the build), `deploy/cloud/vultr/vendor-data.yaml`, `scripts/release/render_store_manifests.py` plus `deploy/stores/{casaos,truenas}/` (generated) and a staleness test, `.github/workflows/cloud-images.yml`, `docs-site/docs/getting-started/one-click.mdx` (the Immich-style page), and optionally the ONNX release assets with the TensorRT-only build image (**OWNER** question 4) | listings | `packer validate`, the staleness test, `actionlint` on the workflow; vendor submissions are owner steps | 11 |
| 13 | Scale-out chart | `deploy/helm/openprocessor/` (Chart, values per worker kind, one Deployment per Celery queue group of the standard layout, KEDA `ScaledObject` per queue with the Redis Lists scaler, `listName` = the queue name, `activationListLength: 0`, `listLength` per kind; GPU workers min 0; `jobs-beat` 1 replica; Triton plus frame engine in one pod with `nvidia.com/gpu: 1`; API Deployment with `API_WORKERS=1` and `OP_API_REPLICAS` from the HPA's current count, see note; `db-migrate` as a pre-install and pre-upgrade hook Job), `deploy/helm/README.md`, `tests/deploy/test_helm_render.py` (helm template plus kubeconform, run as a hook when `deploy/helm/**` changes) | the chart | `helm lint`, `helm template` plus kubeconform, unit tests. Wave: a `kind` cluster with KEDA, Valkey and the fake Triton of `docker/test/` (no GPU) proves scale-up on queue length and scale-down after drain | 5 (queue groups), 9 |
| 14 | CPU tier (only if the owner says yes) | design file first, `docs/design/cpu_tier_plan.md`, then lanes | | | 9; **OWNER** question 1 |

**Note on API replicas in Kubernetes.** The pool shares divide totals by `API_WORKERS *
OP_API_REPLICAS`. Under an HPA the replica count changes. The chart sets `OP_API_REPLICAS` to the HPA's
`maxReplicas`, which gives each pod a conservative share and never exceeds the totals. Lane 13 documents
this; there is no dynamic re-split.

**Postgres for scale (lane 13 docs).**

- The five required extensions (section 1.6) are common on managed services. Amazon RDS for PostgreSQL
  offers `vector` (pgvector) and the contrib ones.
- **Unconfirmed:** RDS support for PostgreSQL 18 and the pgvector version this code pins; lane 13 checks
  both.
- `src/db/roles.py` `prepare_database` runs steps "the owner may not" as the superuser. On RDS the role
  is `rds_superuser`, not a true superuser. Lane 13 runs `prepare_database` against an RDS-like
  restriction in a test (a non-superuser role with `CREATEROLE`) before the chart claims RDS support.
- Without RDS, CloudNativePG with the same pinned image is the documented path.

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
- **The `tiny` footprint may need staged ingest.** It is decided by measurement in lane 4, not assumed.
- **An 8 GB card for `small` is tight** (the gpu-sizing page already says `minimal` runs about 2 GB over
  an 8 GB budget). The idle unload and the smaller preload list are what make it fit. Lane 9 proves it
  or the bar moves to 10 GB.
- **No CPU tier in this plan.** It is a separate decision (question 1).
- **No new database tables.** The capability document is computed from settings and the serving
  inventory.
- **No in-process locks.** The idle-unload tick and the sequencer run in the single beat-driven
  `periodic` task. Cross-process state stays in Postgres (claims, settings).
- **Hard memory limits** may kill a task that genuinely needs more. The recycle limit and the measured
  peaks set them, and a killed task is retried by the existing job recovery (the reaper).
- **Cleanup per lane.** Each lane removes its worktree after merge and reports it. Wave runs remove
  their compose projects (`down -v`) and the ballast container.

---

## 14. Questions for the owner (each with a recommendation)

1. **CPU-only tier (no NVIDIA GPU).** It needs a CPU decode path in the frame engine and Triton's ONNX
   Runtime backend; Immich shows it works at low speed. *Recommendation:* not now. Ship the GPU
   footprints first. Plan the CPU tier after lane 9's numbers, aiming at cheap CPU droplets and NAS
   boxes.
2. **One worker image with ffmpeg.** Fold the media image into the main image, so the label reads AGPL
   and GPL like the media image does today. *Recommendation:* yes. It is one image fewer and the
   precondition for the merged home worker.
3. **API worker cap for `standard`.** Lower it from `min(nproc, 32)` to `min(nproc, 8)`.
   *Recommendation:* yes, if lane 9's latency check shows no loss. It frees about 9.6 GiB on this host.
4. **Publish ONNX files of models whose licence allows it** (PE, YOLO, PP-OCR) so first boots skip the
   13 GB export image. *Recommendation:* yes for those three. Keep the InsightFace and MobileCLIP
   weights on today's download path.
5. **Public cloud box.** It ships with the HTTPS edge on and sign-in required, with SECURITY.md updated.
   *Recommendation:* yes, with an optional allow-list CIDR parameter and the setup link only in the
   SSH login banner.
6. **Terraform beside CloudFormation.** *Recommendation:* CloudFormation only at first, since it is
   what the "launch stack" link needs. Add the Terraform module when a user asks.
7. **Marketplace accounts.** AWS Marketplace and DigitalOcean vendor registration need your identity
   and tax details. *Recommendation:* start with the public AMIs and the "launch stack" link, which
   need no seller account. Register once the home footprints have shipped.
