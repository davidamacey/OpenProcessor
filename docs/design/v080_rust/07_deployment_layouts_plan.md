# v0.8.0: two deployment layouts, home (combined) and scale (split)

Status: **open. Built: the deployment layouts (`v8-r3-install`, merged). Open: L6 (delete the DeepStream path) waits for the video gate; live rows E2 to E6.** Written 10 Dec 2026 on `int/v080` from the owner's direction
of 9 Dec 2026, then revised the same day after an independent review (4 blocking, 18 should-fix and 7
nit findings; section 11 lists what was adopted and what was not). It was re-checked against `int/v080`
at `84218ff944`. A fresh agent can run the lanes of section 8 from this file alone. It builds on
[the deployment profiles plan](../deployment_profiles_plan.md) (the footprints, the merged home
workers, the footprint harness). That plan's lanes 1 to 9 are merged, and its measurement wave (lane 10)
has not run. This plan does not redo them. It changes what "home layout" means and adds the layout
choice, the supervisor and the end-to-end tests of both layouts.

**Owner direction (9 Dec 2026, paraphrased).** Offer two layouts, both installed and tested end to end
on release images before v0.8.0 ships:

- **home**: one machine, fewer containers, combined where sensible, so a home server is not
  overwhelmed;
- **scale**: split, so each kind of work scales on its own.

**The app's job (why this matters).** A detector finds the objects. The user labels them in their own
classes, cluster by cluster, then trains a model. Beside that sits a photo and video library on one GPU.
A home user runs all of it on one box and should see a handful of containers. A service operator needs
each queue to scale on its own. Both layouts run the same images, the same task routes and the same
database.

## Decisions (owner, 10 Dec 2026: proceed on the recommendations; recorded as decided)

| # | Decision |
|---|---|
| D1 | A fresh install defaults to `home` (`--layout auto`). `scale` is chosen with a flag. |
| D2 | A v0.7.0 install keeps its current shape on upgrade (`tiny` and `small` become `home`, `standard` becomes `scale`) and is shown a one-line hint about `layout set`. |
| D3 | The supervisor inside the combined container is s6-overlay v3. Horust is the named fallback. |
| D4 | `phone-upload` stays on by default for 0.8.0. |
| D5 | The main image (`openprocessor`) carries `op-server` and s6-overlay. `openprocessor-server` stays the slim front image of the scale layout. |
| D6 | A single cloud box uses `home`. `scale` is for an operator running more than one machine. |
| D7 | **New in this revision, recommended and proceeding unless the owner objects (question Q1).** The backup runner stays its own container on `home` (`backup-worker`, as in `scale`). The combined container holds none of the database owner or superuser passwords or the backup repository secrets. Cost: one more container (8 on `home`, not 7). Reason in section 3.4. |

**Standing rules this plan applies, and how each is checked.**

| Rule | Check |
|---|---|
| Non-root, multi-stage slim images, pinned digests and checksums | `tests/compose/test_image_policy.py`, `tests/test_dockerfile_hygiene.py`, `scripts/release/image_footprint.py --budgets` |
| Health check per container, graceful stop of every process, logs to stderr | new `tests/compose/test_app_supervision.py` (static), wave rows E1-c to E1-e (live) |
| `docker compose -p`, GPU through the NVIDIA runtime with explicit device ids | `tests/compose/test_ports_names_and_project_name.py`, the device-id assertions in the compose tests |
| One image per concern where CVE scanning needs it | section 3.6; one Trivy scan after all coding, changed images only (owner, 6 Dec) |
| No dead code, no shims | the old `worker` and `worker-fast` services, `OP_HOME_CURATION_QUEUES`, `OP_STOP_GRACE_HOME`, the per-member memory keys and the `home-data-dir` and `home-backup-nas` overlays are deleted in the same lanes that replace them |
| Docs before hand-rolling | section 4 and section 12 cite the official pages; no supervisor is written by us, and every hand-written helper (restart back-off, section 3.2) is justified against the docs |

---

## 1. Current state (int/v080, 10 Dec 2026)

### 1.1 What v0.8.0 changed in the stack

- **Triton is gone.** `triton-server` is no longer in `docker-compose.yml`. The native `frame-engine`
  (`engine/crates/frame_engine`, binary `op-frame-engine`) runs every model in process. Commits
  `22bb79097d` and `8acf087eed` did this.
- **The front is Rust.** `api` runs `op-server api` (`engine/crates/op_server`, image
  `openprocessor-server`). It answers `/live` and its own metrics, and forwards everything else to
  `api-py` (uvicorn, port 4613, not published). `op-server` has the roles `api` and `health`. Its
  `main.rs` says the `worker`, `periodic` and `migrate` roles come with later slices; none exists yet.
- **Video.** The frame engine already decodes video with NVDEC and tracks with `gpu_track`
  (`engine/crates/frame_engine/src/video/`). The DeepStream `video-engine-0` and `video-engine-1`
  services stay in compose until the video gate passes ([00_plan.md](00_plan.md) section 9.3). Then
  they are deleted (phase 7).
- **Footprints exist.** `--footprint auto|tiny|small|standard` (`OP_FOOTPRINT`) is defined in
  `scripts/lib/footprint.sh` (Python twin `src/config/footprint.py`). `tiny` and `small` add
  `docker-compose.home.yml` (`compose_home_footprint` in `scripts/lib/compose_files.sh`); `standard`
  runs the split base file. So today **the footprint decides the layout**. A 64 GB home server gets
  `standard`, which means about 30 containers.

### 1.2 Service inventory of the two layouts as they are now

RAM and VRAM come from the one read-only measurement of 5 Dec 2026 (deployment profiles plan, sections
1.1 and 1.2), which was taken on v0.7.0 in the standard layout. They are the only measured per-container
figures in the repo. The home layout has never been measured: its bars in
`scripts/bench/footprint_bars.tsv` are all `proposed`.

| Service | Image | Process(es) | Scale (base file) | Home (tiny/small today) | RAM 5 Dec | VRAM |
|---|---|---|---|---|---|---|
| `postgres` | `openprocessor-postgres` (vchord) | postgres | on | on | 977 MiB | |
| `valkey` | `valkey/valkey` (digest) | valkey-server | on | on | 6 MiB | |
| `backup-verify-db` | `openprocessor-postgres` | postgres (scratch server for a backup verify) | on (no profile) | on | 62 MiB | |
| `frame-engine` | `openprocessor-frame-engine` | `op-frame-engine` | on | on | 374 MiB (v0.7.0, Triton held the models) | v0.7.0: 586 MiB. v0.8.0 target: at most 6 GiB with the standard model set (B3); the video gate rig measured 3,937 MiB for one video slot, including a 2 GiB frame pool |
| `api` | `openprocessor-server` | `op-server api` | on | on | 230 MiB | |
| `api-py` | `openprocessor` | uvicorn, `API_WORKERS` processes | on | on, 1 or 2 workers | 12.76 GiB at 32 workers (about 0.4 GiB each) | reserves a card (faiss GPU paths) |
| `jobs-worker`, `backup-worker` and 11 other one-queue Celery workers | `openprocessor` | celery prefork | on | `split-workers` profile (off) | 197 to 832 MiB each; `media-analyse-worker` 1.67 GiB | media workers reserve a card |
| `worker`, `worker-fast` | `openprocessor` | celery prefork | n/a | on | not measured (proposed limits 1.5 GiB and 1 GiB on `tiny`) | reserve the media card |
| `jobs-beat` | `openprocessor` | celery beat | on | on | 301 MiB | |
| `cropwright` | `cropwright` | nginx | on (tier) | on (tier) | 49 MiB | |
| `phone-upload` | `tusproject/tusd` (digest) | tusd | on | on | 18 MiB | |
| `curation-detection-worker`, `curation-vlm-worker` | `openprocessor` | python stream workers | tier `curation` | tier `curation` | 208, 156 MiB | |
| `volumes-init`, `db-migrate` | `openprocessor` | one-shot | exits | exits | | |
| `video-engine-0/1` | DeepStream, local build | `video_engine` | tier `video` | tier `video` | | |
| trainer, mlflow, probe, evaluator, export worker, render, segmenter, vlm, monitoring, s3-local | own images | | opt-in profiles | opt-in profiles | mlflow 2.42 GiB; vlm 5.81 GiB host | vlm 21.6 GiB |

**Counts** (checked on 10 Dec against `docker-compose.yml`: 20 services have no `profiles`, two of them
one-shots, so 18 long-running; `cropwright` is in the default `cropwright` tier):

- **Scale**: 19 always-on containers with the default tiers (core and Cropwright), about 30 with the
  common tiers.
- **Home today**: 11 always-on: `postgres`, `valkey`, `backup-verify-db`, `frame-engine`, `api`,
  `api-py`, `worker`, `worker-fast`, `jobs-beat`, `cropwright`, `phone-upload`. The earlier draft of this
  plan said 10 because it missed `backup-verify-db`, which has no profile and so starts with `up`.

**Images.** v0.7.0 sizes, from the deployment profiles plan section 1.5:

- `openprocessor` 1.91 GB;
- `openprocessor-server` 183 MB;
- `openprocessor-frame-engine` 256 MB (v0.8.0 budget: at most 750 MB, B1);
- `cropwright` 81 MB.

### 1.3 What merging containers does and does not save

The RAM is in the processes: uvicorn workers, Celery parents and children, Postgres buffers. The
footprint table already turns those knobs. Putting processes into one container does not shrink them.
It saves:

- the per-container overhead (a few MiB each);
- one image pull (`openprocessor-server`, section 3.6);
- the `docker ps` the owner sees: 8 rows instead of 11 (home today) or 19 (scale).

It also removes the separate memory limit and the separate restart of each member. So the merge is
judged on **operability** (container count, images to pull, one thing to restart), not on RAM. Its RAM
bar is "not worse than the split home layout", measured in wave row E1-b. This plan does not claim a
RAM win it cannot show.

---

## 2. The recommended home layout

### 2.1 Containers

| # | Container | Runs | Why this shape |
|---|---|---|---|
| 1 | `postgres` | PostgreSQL 18 with vchord | **Separate** (section 2.2) |
| 2 | `valkey` | Valkey 9 | **Separate** (section 2.2) |
| 3 | `frame-engine` | `op-frame-engine`: every model, photo and video (after the video gate) | **Separate** (section 2.2) |
| 4 | `api` (combined) | under s6-overlay: `front` (`op-server api`), `api-py` (uvicorn), `worker` (bulk queues except `backup`), `worker-fast` (`interactive,periodic,media_remux`), `beat` (celery beat); with the curation tier also `curation-detection` and `curation-vlm` (the two stream workers) | **Combined**: all are our code from one image and all are stateless. They share the app's secrets (section 3.4 lists them; the backup and superuser secrets are not among them) |
| 5 | `backup-worker` | the one runner of backups and restores (queue `backup`), as in scale | **Separate** (decision D7): it is the only place the database owner password, the superuser password and the backup repository secrets are mounted |
| 6 | `backup-verify-db` | the scratch PostgreSQL a backup verify restores into | **Separate**, unchanged. It must stay always on: the verify job runs in the app (`src/services/backup/verify.py`, `SCRATCH_HOST` in `src/services/backup/dump_restore.py`) and the app has no way to start a container |
| 7 | `cropwright` | nginx with the web app | Separate: its own tier, image and release cadence. TLS ends here |
| 8 | `phone-upload` | tusd | Separate upstream image; stays on for 0.8.0 (decision D4) |
| one-shots | `volumes-init`, `db-migrate` | exit after start | `volumes-init` needs root for `chown`. `db-migrate` gates every service, as in scale |
| opt-in | trainer, mlflow, probe, render, segmenter, vlm, export worker, `video-engine-0` (until the video gate) | | Separate images (PyTorch, vLLM, DeepStream), GPU isolation, 8 GB-class images |

Result: **8 always-on containers** (7 without `phone-upload`), down from 11 in the home layout today and
19 in scale (about 30 with tiers). One fewer image is pulled. The combined container keeps the service
name `api`, so:

- port 4603, the `op-api` alias and every `depends_on: api` in the base file stay as they are;
- it adds the network alias `api-py`, so `http://api-py:4613` (the tusd hooks, the Prometheus job `api`)
  still resolves. The alias is why section 6 stops the old `api-py` container on an upgrade: two
  containers answering one DNS name is a fault.

### 2.2 What must stay separate, and why

| Kept apart | Reason |
|---|---|
| **frame-engine** | (1) **GPU fault isolation.** A sticky CUDA error ends the engine process, and it is ready again within 30 s (B9). A Python or front restart must not reload the models (B5), and an engine fault must not drop the API. (2) **Memory.** The engine pins host memory unpredictably, so it has a reservation and no limit (deployment profiles plan section 5.5). The Python members need a hard limit, and one cgroup cannot be both. (3) **Image.** It is the CUDA user-space image (cuBLASLt, nvJPEG, up to 750 MB), scanned on its own; putting it into the Python image would put CUDA libraries into every scale container. (4) **Same shape as scale**, where the engine is its own pod. (5) **Start order.** The combined container does **not** wait for the engine (section 3.3): the API and the UI start while the engine builds its engines; the workers treat `engine_unavailable` as the transient state it is (CLAUDE.md, frame engine). |
| **Rust roles in one binary (front plus engine)** | Rejected. `op_server` is `#![forbid(unsafe_code)]` and has no CUDA. Merging would load the CUDA driver into the front's address space and turn every engine fault into a front outage. It would also need a new edge in `CRATE_DEPENDENCIES` (`scripts/codegen/check_layering.py --crates`). Rust roles in one binary stay the plan for future Rust-only roles of `op-server` (`worker`, `periodic`, `migrate`), which run in the `api` container as members when they exist. |
| **postgres**, **backup-verify-db** | Durable state. It has its own entrypoint (`initdb`, runs as the postgres user), its own major-version upgrade path, `shm_size`, a memory limit and a backup-verify twin. A crash or OOM of the app must never stop the database mid-write. Immich, our closest peer, keeps Postgres separate too (deployment profiles plan section 3). |
| **valkey** | The broker, `noeviction`, with its own AOF persistence and a tight memory limit. It is an upstream image pinned by digest and scanned upstream. At 6 MiB, merging it gains nothing. |
| **backup-worker** | Secrets (section 3.4). A memory-safety bug in ExifTool, an image parser or the HTTP stack, all of which read untrusted files, must not be able to read the backup repository key or the database superuser password. |
| **cropwright**, **phone-upload** | Different images and tiers. Merging would put nginx or tusd into the Python image, a second concern for CVE scanning. A later option, not in this plan: the front serves Cropwright's static files (`tower-http`), which would retire the nginx container. |
| **GPU job images** | PyTorch and vLLM images of 8 GB or more. Each holds the card for a job. The home GPU sequencer (deployment profiles plan section 6.4) orders them. |

### 2.3 Risks of the combined container, and the answer to each

| Risk | Answer |
|---|---|
| **OOM blast radius.** One memory limit covers all members, and the kernel kills the process with the highest badness in the cgroup, which could be uvicorn or the front. | Each Celery member's run script raises its own `oom_score_adj` before `exec` (`+500` for `worker`, `+300` for `worker-fast` and the stream workers; the front and uvicorn stay at 0). Raising your own value needs no privilege, and `-1000` to `+1000` is the range ([proc_pid_oom_score_adj(5)](https://man7.org/linux/man-pages/man5/proc_pid_oom_score_adj.5.html)). The kernel adds `adj * totalpages / 1000` to the badness score, and `totalpages` is the cgroup limit, so +500 outweighs about half the limit in resident memory. Celery children inherit the value, which is intended. A killed task child is retried by the existing recovery (acks late, the reaper). `memory.oom.group` defaults to 0, so the kernel kills one task, not the whole cgroup ([cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html)). **[U]** (a) Whether the container runtime sets `memory.oom.group` to 1, read inside the container in wave row E1-c. (b) On hosts where Docker uses the systemd cgroup driver, whether `OOMPolicy=stop` on the container's scope stops the whole scope when one child is killed: E1-c reads `systemctl show docker-<id>.scope -p OOMPolicy` on the dev host. `--max-memory-per-child` keeps recycling task children as today. |
| **One member crash-loops.** | s6 restarts each longrun when it exits, after at least one second (servicedir page: the supervisor throttles to one start per second and adds no back-off). Section 3.2 adds the three rules that make this safe: a settings refusal stops the container through a start-up check (the check exits 78, the container exits nonzero), a member that keeps dying backs off before its next start, and a beat that lost its lock (exit 3) waits instead of looping. |
| **Health is one check per container.** | The container's check answers what its dependents need (front and Python API), not the state of every member. A wedged worker or beat shows in `./openprocessor status` (one line per member), in the metrics and in the stall tick, and s6 restarts a dead member by itself. Section 3.3. |
| **Restart one part.** CLAUDE.md asks for a restart of `api-py` after route edits and of a worker after task edits. | Two verbs (section 5): `restart <member>` recreates the container, so a changed `.env` key or mount is applied, as the CLI promises today; `reload <member>` restarts only that member with `s6-svc -r` and applies code edits only. |
| **Shared secrets and mounts.** | Section 3.4: the combined container sees the app's secrets only; backup, owner and superuser secrets stay in `backup-worker`. SECURITY.md gets a new paragraph. Scale keeps one container per secret. |
| **Front loses its read-only root.** | The target is `read_only: true` with `S6_READ_ONLY_ROOT=1`, one tmpfs on `/run` (exec, owned by the app user) and one on `/tmp` (section 3.2). **[U]** If a Python member needs another writable path, it gets its own tmpfs, never a writable root. Lane L1 lists the paths. |

---

## 3. Inside the combined container

### 3.1 Members (s6-rc source definitions under `docker/app/s6-rc.d/`)

The `user` bundle is declared by files in `docker/app/user-bundles.d/user/contents.d/` (one empty file
per member), which is where s6-overlay 3.2 reads it; defining `user` under `s6-rc.d` is deprecated (the
`rc.init` script warns). The image copies both folders under `/etc/s6-overlay/`.

| Member | type | Command (same as the service it replaces) | `timeout-kill` (ms) | `timeout-down` (ms) | Depends on |
|---|---|---|---|---|---|
| `settings-check` | oneshot | `python -m src.config.retired_env` (a new `__main__` that prints the refusal and exits 78 when a retired variable is set, exits 0 otherwise); `up` file names the script | | 20000 | none |
| `front` | longrun | `op-server api` | 35000 | 40000 | `settings-check` |
| `api-py` | longrun | the uvicorn command of `api-py` in `docker-compose.yml` (`--timeout-graceful-shutdown=30`) | 35000 | 40000 | `settings-check` |
| `worker` | longrun | the `worker` command of today's `docker-compose.home.yml`, with `backup` removed from `-Q` | 210000 | 215000 | `front`, `api-py` |
| `worker-fast` | longrun | the `worker-fast` command | 60000 | 65000 | `front`, `api-py` |
| `beat` | longrun | `celery -A src.tasks.app beat -s /run/beat/celerybeat-schedule` | 10000 | 15000 | `settings-check` |
| `curation-detection`, `curation-vlm` | longrun | `python -m scripts.curation.worker --continuous`, `... vlm_worker --continuous` | 60000 | 65000 | `front`, `api-py` |
| `user` | bundle | every member above | | | |

`front` and `api-py` declare readiness (`notification-fd` containing `3`, and a `data/check` script run
by `s6-notifyoncheck`: `op-server health --path /` for the front, a request to `/live` for uvicorn). So
"the workers depend on the front and on uvicorn" means they start when those answer, which is what
`service_healthy` gives in scale. `timeout-up` is 180000 for both. `S6_BEHAVIOUR_IF_STAGE2_FAILS=2` stops
the container when a oneshot fails (the settings refusal) or a declared readiness is not reached in
time; Docker's restart policy then restarts the container (README, "Customizing s6-overlay behaviour";
`rc.init`).

Notes on the table:

- **Shutdown order and the clock.** s6-rc stops services in reverse dependency order, so the workers
  stop first and finish their tasks while the loopback URLs (`OP_API_LOOPBACK_URL`,
  `OP_PHOTO_PATH_URL`) still answer. Two files per member bound each stop: `timeout-kill` makes
  s6-supervise send SIGKILL when the member is still alive after that long (servicedir page: without it
  a service is never killed by `s6-svc -d`), and `timeout-down` is the longest s6-rc waits for the stop to
  complete (`timeout-kill` plus the 5 s a `finish` script may take; s6-rc-compile page; on a timeout s6-rc
  only declares a failure and sends nothing). The stop of the longest chain is `worker` (210 s) and then
  `front` and `api-py` in parallel (35 s), 245 s. `S6_KILL_GRACETIME` (default 3000 ms, applied by
  stage 3 to stragglers after the services stopped) is raised to 5000. **`S6_SERVICES_GRACETIME` is not
  set: it applies only to the legacy `/etc/services.d` folder, which this image does not use.** The 210 s
  of `worker` is the 210 s of `OP_STOP_GRACE_AUTOLABEL` and `OP_STOP_GRACE_ASSIST_LOOP` in
  `docker-compose.yml` (`worker` only consumes those queues when the curation tier is on, but the bound
  does not change). Compose `stop_grace_period` of `api` is **260 s**: 245 s, `S6_KILL_GRACETIME`, and a
  margin. The `timeout-kill` files are constants of the image, and
  `tests/compose/test_graceful_shutdown_grace.py` computes the longest chain from them and requires
  `stop_grace_period` to be at least that plus 5 s. The footprint key `OP_STOP_GRACE_HOME` is **deleted**:
  a user value would drift away from the image's constants.
- **Signals are unchanged.** No `down-signal` file means SIGTERM ([servicedir](https://skarnet.org/software/s6/servicedir.html)).
  Each Celery member keeps `REMAP_SIGTERM=SIGQUIT`, set in its own run script, so a member behaves as it
  does today.
- **Tier-gated members.** `curation-detection`, `curation-vlm` and the three curation queues of `worker`
  follow one variable, `OP_HOME_CURATION` (`1` or empty), which `compose_file_args` derives from
  `COMPOSE_PROFILES` holding `curation` (the signal `compose_home_curation_queues` reads today). Nothing
  reads `OP_TIERS` for this: an empty `OP_TIERS` means "every tier" on a checkout
  (`docker-compose.yml`, the `OP_TIERS` comment), which would start stream workers with no profile and no
  service keys. When the variable is empty, the two members' run scripts end in `exec /command/s6-pause`,
  so s6 keeps a sleeping process and never restarts a script that exits. `app_healthcheck.py` and
  `./openprocessor status` read the same variable and report such a member as `off (tier)`. The variable
  replaces `OP_HOME_CURATION_QUEUES`, which is deleted.
- **Per-member metrics ports.** Every Celery process serves its registry on `OP_WORKER_METRICS_PORT`
  (default 9808, `src/tasks/worker_metrics.py`) and silently skips the port when it is taken. So the run
  scripts set `worker` to 9808 and `worker-fast` to 9809. The stream workers already have their own
  (`OP_REGION_WORKER_METRICS_PORT` 4609, `OP_VLM_WORKER_METRICS_PORT` 4610, `scripts/curation/worker/runner.py`,
  `scripts/curation/vlm_worker.py`). A test asserts the ports of the members are unique.

### 3.2 How a member starts, stops and fails

Every rule here is cited to the s6-overlay README at `v3.2.3.2` or the s6 pages (section 12).

- **Environment.** s6-overlay clears the environment of the supervision tree and keeps the container's
  variables in `/run/s6/container_environment` (`stage0`, unless `S6_KEEP_ENV` is set). Every run, check
  and finish script starts with `#!/command/with-contenv sh`. Without it a member sees no `OP_DB_HOST`
  and no `PYTHONPATH`. That folder is readable by every process in the container, which is fine because
  the secrets are files, not variables. `S6_LOGGING=0` sends member output to the container's
  stdout and stderr.
- **`PATH`.** The s6 tools live in `/command`, which is not on the image's `PATH` for `docker exec`.
  Every call of `s6-svc`, `s6-svstat`, `s6-rc` and `s6-pause` in a script, in the health check, in the
  CLI and in the tests uses the absolute `/command/...` path. The optional "symlinks" tarballs are not
  installed.
- **Read-only root and `/run`.** With `read_only: true`, `cap_drop: ALL` and `no-new-privileges`, s6
  cannot fix a bad `/run` at run time. `/run` must be a writable tmpfs mounted `exec`, owned by the
  container user and mode 0755. Otherwise `preinit` warns "expect /init to crash soon" (a `noexec`
  `/run`) or exits 100 ("`/run` belongs to uid 0 ... insecure"). Docker mounts a tmpfs `noexec` unless
  `exec` is given ([tmpfs mounts](https://docs.docker.com/engine/storage/tmpfs/)). So the service sets:
  - `tmpfs: ["/run:exec,uid=1000,gid=1000,mode=0755", "/tmp"]` (1000 is `appuser`, `Dockerfile:98-99`);
  - `S6_READ_ONLY_ROOT=1`;
  - `/var/run` must already be a symlink to `/run` in the image (preinit tries to make it one and cannot
    on a read-only root). Debian's slim base has it; L1 asserts it with a unit test on the image's
    layout and the wave reads it.
  The Compose reference lists only `mode`, `uid` and `gid` as `tmpfs` options
  ([services reference, `tmpfs`](https://docs.docker.com/reference/compose-file/container-spec/#tmpfs));
  the Docker Engine page lists `exec`. **[U]** The compose short form passes the option string to the
  engine; L2 proves `docker compose config` renders it and the wave reads `/proc/mounts` for `/run`
  (the smoke row E0). Each Python member's multiprocess metrics folder is `/run/op-prom/<member>`, made
  and emptied by that member's run script before it starts (a restart inside the container must not read
  the dead processes' files); the separate tmpfs mounts for them go away.
- **No terminal.** `stdin_open` and `tty` (set on `api-py` today) are dropped: the README says not to run
  containers with `docker run -it`.
- **Refusal to start.** The oneshot `settings-check` is the one place a retired variable is refused
  (`src/config/retired_env.py` raises `RuntimeError`, Python exit 1, today). A failed oneshot is a
  stage-2 failure, so with `S6_BEHAVIOUR_IF_STAGE2_FAILS=2` the container stops, with a nonzero exit code and
  the message in the log, and Docker's restart policy handles the rest. The 78 (`EX_CONFIG`) is the exit
  status of the check script, which the log shows; it is not the container's exit code, which is the one
  s6-rc exits with (1 for a failed oneshot, 2 for a timeout: the s6-rc page, "Exit codes"; `rc.init` at
  `v3.2.3.2` ends stage 2 with `haltwith "$r"` where `r` is that code). Nothing here keys on the code, and
  Docker's restart policy does not tell 78 from 1. The documented way to choose the container's code is
  `S6_STAGE2_HOOK`, which this plan does not use. The front's own
  refusal at start stays as it is: it cannot fire after `settings-check` passed, because the
  environment of a container does not change.
- **Crash back-off.** A member's `finish` script (the exit code is its first argument; 256 means killed
  by a signal) appends a time stamp to `/run/op-backoff/<member>`. The member's `run` script, before it
  starts, counts the stamps of the last 60 s and sleeps 5 s, then 10, 20, 40, 60 when there are three or
  more, so a member with a broken broker URL does not import the Celery app once a second. These are two
  short helper scripts (`docker/app/lib/`): s6 has no restart back-off (servicedir page), so this is not
  hand-rolling something it provides. `finish` never halts the container; a member's exit code is not a
  reason to stop the others. The beat's exit code 3 (it lost the lock to another beat,
  `src/tasks/beat_lock.py`) goes through the same back-off, which is what makes a second beat harmless.
- **Back-off time and `finish` time.** A `finish` script is killed after 5 s by default
  (`timeout-finish`); these scripts only append a line.
- **No replicas.** The combined service has neither `deploy.replicas` nor `OP_API_REPLICAS`. A test
  asserts it, because `--scale api=N` would start N beats and N copies of every worker behind an alias
  that balances nothing.

### 3.3 Health, readiness and what gates what

Today `api` is healthy when the front is up and the Python API answers `/` (`op-server health --path /`),
and `api-py` is healthy when `/live` answers. Nothing is healthy because a worker is; whether the models
are loaded is readiness, not health, and `./openprocessor start` waits for `/ready` with progress
(comments in `docker-compose.yml`). The combined `api` keeps exactly that meaning:

- **`HEALTHCHECK`** of the service: `scripts/healthcheck/app_healthcheck.py`. It passes when
  `/command/s6-svstat` shows `front` and `api-py` up and `op-server health --path /` succeeds. It does
  not run `celery_pool_healthcheck.py`. `interval` 30 s, `timeout` 10 s (the front's own probe waits 9 s),
  `start_period` 60 s, `retries` 5, as `api` has today.
- **What it gates.** `cropwright`, `phone-upload`, `curation-vlm-worker`, `curation-assist-loop-worker`
  and `curation-trainer` depend on `api: service_healthy` in `docker-compose.yml`. They get the same
  guarantee as in scale and are never held back by a wedged thumbnail worker or a stale beat file. Plain
  Docker never restarts an unhealthy container, so an AND of every member would buy no recovery and would
  only block `up`.
- **Member liveness.** `app_healthcheck.py --members` (not the `HEALTHCHECK`) prints one line per
  member: `s6-svstat` state and uptime, `off (tier)` for gated members, and for `worker` and
  `worker-fast` the result of `celery_pool_healthcheck.py` run with its own 12 s deadline. The beat line
  is the schedule file's age (under 300 s, the check `jobs-beat` has today). `./openprocessor status`
  prints these lines under the container. Metrics carry the same facts (`up` of each member's port), and
  the periodic stall tick still catches a worker that stops consuming.
- **No dependency of `api` on `frame-engine`, and none of `frame-engine` on `api-py`.** Today
  `frame-engine` depends on `api-py: service_healthy` (`docker-compose.yml`, the `depends_on` of
  `frame-engine`), and the home `worker` anchor depends on `frame-engine: service_healthy`. With the
  workers inside the service that also holds `api-py`, that is a cycle, which Compose refuses. The edge
  that goes is **`frame-engine` to `api-py`, from the base file**: its comment ("Python populates the
  state volume's `projects` folder") is stale, because `volumes-init` makes the folder and every service
  that mounts the volume waits for it (`docker-compose.yml`, the `volumes-init` comment). The combined
  `api` does not wait for `frame-engine` either (section 2.2, point 5). Both layouts then start the
  engine in parallel with the API. A compose test renders every file list (`docker compose config`
  fails on a cycle) and also asserts that no started service depends on a service of an inactive
  profile.

### 3.4 Environment, mounts and secrets per member

**Rule.** The container-wide environment is Python's, because a one-off `run` of the service (section 5)
is a Python job: `OP_SOURCE_ROOT=/data/source`, `OP_PHOTO_PATH_URL=http://api:8001` (the name resolves to
the container itself, so no change), `OP_API_LOOPBACK_URL=http://api:8000`. The front's run script
overrides what differs: `OP_SOURCE_ROOT=/data/keys`, `OP_API_LISTEN`, `OP_API_INTERNAL_LISTEN`,
`OP_PY_API_URL=http://127.0.0.1:4613` (so the front never depends on a DNS name that an old container
could also answer). Each run script sets what only its member needs: `PROMETHEUS_MULTIPROC_DIR`,
`OP_WORKER_METRICS_PORT`, `REMAP_SIGTERM`, `OP_LOG_SOURCE` (section 3.5), and for `api-py` only
`WEB_CONCURRENCY`, `MALLOC_TRIM_THRESHOLD_`, `MALLOC_TOP_PAD_` and `MALLOC_MMAP_THRESHOLD_` (about 128 MiB
more resident per process, which would interact with the Celery children's `--max-memory-per-child` if it
were container-wide).

**Container-level keys of the replaced services**, each decided:

| Key | Decision |
|---|---|
| `shm_size: 8g`, `ulimits` (`memlock: -1`, `stack: 67108864`) from `api-py` | container-wide (a cap, not an allocation; stated in L2) |
| `extra_hosts: host.docker.internal` | container-wide |
| `NVIDIA_DRIVER_CAPABILITIES: compute,video,utility` (workers only) | container-wide (one card, section 5) |
| `init` | `init: false`: s6-overlay is PID 1, and Docker's `--init` would take that place |
| `stdin_open`, `tty` | dropped |
| `HF_*`, `OP_API_PREFIX` | container-wide, Python members only read them |
| `deploy.replicas`, `OP_API_REPLICAS` | none (section 3.2) |

**Red-first test** (`tests/compose/test_app_member_env.py`). It renders the merged file list of the home
layout with all profiles on (`docker compose --profile '*' config`, so the curation members' mounts and
keys are included) and computes, for every service the combined one replaces (`api`, `api-py`, `worker`,
`worker-fast`, `jobs-beat`, `curation-detection-worker`, `curation-vlm-worker`):

- every environment key whose value differs between them;
- every key that only one of them sets (each must be scoped to its member's run script, or listed in the
  table above as safe container-wide, with the reason);
- every mount target with two sources.

It asserts each conflict is resolved in exactly one member run script and the lists above are complete. It
fails on today's tree, because there are no run scripts yet. **Known mount conflict:** the two stream
workers mount different service keys on the same target, `/run/secrets/op_service_key`
(`docker-compose.yml`, `curation-detection-worker` and `curation-vlm-worker`; the path is a constant,
`SERVICE_KEY_FILE` in `src/services/accounts/service_keys.py`). L1 makes the path read an environment
variable, `OP_SERVICE_KEY_FILE`, with the old path as default; the combined container mounts the two keys
on two targets and each member's run script names its own.

**Secrets and what the combined container sees.** Today the front, which reads untrusted uploads through
ExifTool and Perl, runs in its own read-only container with only the S3 secret. In one container all
members run as the same user in one filesystem, so a memory-safety bug in the front, in ExifTool or in a
parser would read every mounted secret. The combined container therefore mounts the app's secrets only:
`postgres/app_password`, `postgres/vector_password`, `valkey/password`, `storage_s3`, `library`, `vlm`,
`transcribe`, `smtp`, and (curation tier) the two service keys. It does **not** mount
`postgres/owner_password`, `postgres/super_password`, the `backup` folder, `/pgdata`, the install's `.env`
or `docker-compose.yml`, or `/backup/local`; `backup-worker` mounts those exactly as in the base file.
The `backup` queue leaves the combined `worker`'s `-Q` list. `secrets/postgres/super_password` is also
read by `db-migrate` (`src/db/schema_upgrade.py`), which is its own container. `SECURITY.md` has no
paragraph on merged workers today (`rg -i 'merged|combined' SECURITY.md` finds none), and its statement
that the SMTP password is "only the periodic worker" mounts is already untrue on the home layout; L5
writes a new paragraph that names the secrets of the combined container and the ones kept out. A test
asserts the combined service's secret mounts exclude the three above.

### 3.5 Logs, metrics and monitoring

- **Logs.** `S6_LOGGING=0`: every member writes to stdout and stderr, which is Docker's log stream
  (s6-overlay README). There is no logger process. Each member's run script exports
  `OP_LOG_SOURCE=<member>`. The structlog processors (`src/core/logging.py`, `configure_logging`) and the
  front's tracing JSON add it as a field, so the interleaved lines stay attributable.
  `monitoring/alloy-config.alloy` extracts the field into a `member` label (today it labels by compose
  service, so all members would collapse into one). The home overlay's log rotation moves from 5 files of
  10 MB to 10 files of 20 MB for the combined service, because seven writers (uvicorn access lines
  included) share it. `./openprocessor logs api-py` on home filters the `api` log by member.
  `test_app_member_env.py` checks that the variable is set in every run script.
- **Metrics.** The Prometheus job `api` (`api-py:4613`) and `api-front` (`api:8001`) keep working, the
  first through the alias. The job `celery-workers` lists `worker` and `worker-fast` by DNS name, which
  vanish: L2 adds a home job over `names: ['api']` with one `dns_sd_configs` entry per member port (9808,
  9809, 4609, 4610) and a `member` label taken from the port. On scale those targets are down, as the
  curation targets already are when their tier is off. L2 checks `monitoring/alerts/` and the Grafana
  alerting file for an `up == 0` rule that would fire on them (today only `job="frame-engine"` has one).
  `docs-site/docs/operations/monitoring.mdx` documents both sets.

### 3.6 Image

- **No new image.** The root `Dockerfile` target `api` (image `openprocessor`) gains the pieces below.
  The build uses stages of the root `Dockerfile`, modelled on the `op-print-build` stage that already
  compiles a Rust binary there (its pinned Rust image, cargo cache mounts with a per-build-line
  `CARGO_CACHE_SCOPE` id); a `COPY --from` across two Dockerfiles would need bake or a pushed image, and
  the release script builds each image with plain `docker build` (`scripts/release/build_and_publish.sh`).
  - an `op-server-build` stage that compiles `op-server` from `engine/` with the same flags as
    `docker/op-server/Dockerfile`. It needs the same two inputs that file takes: the contract files from
    the named build context `contracts_json` (the root `.dockerignore` keeps `contracts/` out of the main
    context) and `examples/formats/accepted.tsv`. "Both images carry the same binary" means the same
    source and the same flags; there are two Dockerfiles and two cargo caches, and the plan does not claim
    one build.
  - an `s6-fetch` stage that downloads s6-overlay `v3.2.3.2` with `ADD --checksum=sha256:<literal>`, the
    pattern of the `restic-fetch` stage, and unpacks it with `tar -xJf` (the stage installs `xz-utils`;
    `python:slim` has none). The two checksums, taken on 10 Dec 2026 from the release's `.sha256` files
    and compared again by L1 when it writes them:
    `s6-overlay-noarch.tar.xz` `5379750ed30a84bbd2e2dd74847ba6b5bd29cd0b2e3ea2ec58049b57eb2eda12` and
    `s6-overlay-x86_64.tar.xz` `e6befcc96a437a3831386ecfc51808c5d3e939dc5fe3c02ae9284599e8aa2408`. A
    checksum fetched with the file it checks is not a pin; the literal in our `Dockerfile` is. The two
    "symlinks" tarballs are not installed (section 3.2, `PATH`).
  - `docker/app/` copied to `/etc/s6-overlay/` (the `s6-rc.d` and `user-bundles.d` folders and the helper
    scripts); `ExifTool` and Perl are already in the api image and L1 checks they are the same packages
    `docker/op-server/Dockerfile` installs for the front.
- **Build files that change with it.** `scripts/release/build_and_publish.sh` (line 340 lists the images
  that get `--build-context contracts_json=...`: `server`, `frame_engine`, `segmenter`; `api` joins), the
  `root-build` anchor of `docker-compose.dev.yml` (about 20 services inherit it; it gains
  `additional_contexts: contracts_json: ./contracts/json`), `docker/test/compose.yml` and
  `docker/test/compose.built.yml` (the live harness builds the same target).
- **Entrypoint.** The image has no `ENTRYPOINT` and no s6 start by default. The home overlay sets
  `entrypoint: ["/init"]`; Compose then ignores the image's `CMD`
  ([`entrypoint`](https://docs.docker.com/reference/compose-file/container-spec/#entrypoint)). A plain
  `docker run <image>` starts what it does today; `docker run --entrypoint /init <image>` starts the
  whole bundle (section 5 covers one-off commands). Scale containers keep their `command` and never
  start s6.
- **CVE scanning.** The `openprocessor` image grows by about 20 MB (s6 static binaries plus
  `op-server`). Trivy already scans it, once, at the end of the programme (owner, 6 Dec).
  `openprocessor-server` stays the slim front image of the scale layout, with a smaller attack surface on
  the published port. Decision D5.
- **Budget.** `scripts/release/image_budgets.tsv` moves the `api` row by the measured growth only.
  `tests/compose/test_init_process.py` changes from "any file sets `init: true` wins" to the real
  Compose override order (it renders each file list), and allows `init: false` only on a service whose
  entrypoint is `/init`.
- **File overlap.** `tests/test_dockerfile_hygiene.py` asserts there is exactly one `ADD --checksum`
  (restic); it changes to "restic and the two s6 tarballs, each named", and to keep `USER appuser` last.
  `v8-default-weights` also edits the `Dockerfile`, `ATTRIBUTION.md` and that test (section 8, sequencing).

---

## 4. Supervisor choice (sources read 10 Dec 2026)

| Option | Facts | Verdict |
|---|---|---|
| **s6-overlay v3** ([README at v3.2.3.2](https://github.com/just-containers/s6-overlay/blob/v3.2.3.2/README.md), latest `v3.2.3.2` of 16 Jul 2026, ISC licence in `COPYING`, about 4,600 stars, pushed Nov 2026) | Its own words: it "provides proper `PID 1` functionality". It runs oneshots and supervised longruns with dependencies (s6-rc) and restarts longruns automatically. `S6_BEHAVIOUR_IF_STAGE2_FAILS=2` stops the container when a oneshot fails or a declared readiness is missed. `S6_LOGGING=0` means stdout and stderr. `S6_READ_ONLY_ROOT=1` is supported. Static binaries with published sha256 files. "As of version 3.2.3.2, s6-overlay has limited support for running as a user other than `root`": only `fix-attrs`, `logutil-service` and the syslogd emulation do not work, and we use none of them. Per-service `timeout-up`, `timeout-down`, `dependencies.d`, `notification-fd` ([s6-rc-compile](https://skarnet.org/software/s6-rc/s6-rc-compile.html)) and `timeout-kill`, `timeout-finish`, `down-signal` ([servicedir](https://skarnet.org/software/s6/servicedir.html)). | **Recommended.** Mature, made for containers, covers every rule of this plan with a small amount of script and no supervisor code of ours. |
| **Horust** ([repository](https://github.com/FedericoPonzi/Horust), `v0.1.14` of Aug 2026, MIT, about 300 stars) | Rust supervisor configured with TOML. Per-service restart strategy and backoff, health checks (HTTP, file, command), termination signal and wait, `start-after`, `die-if-failed`, `horustctl` status. Its README: "This should be considered Beta software." The README does not describe PID 1 reaping or running as non-root (not re-read for this revision). | Second choice. Nicer per-service health checks and a built-in back-off, but beta, one maintainer, and unknowns on PID 1 and non-root. Re-check at the next release. |
| supervisord | Docker's own page names it ("Use a process manager like `supervisord`", "This is more involved") ([Docker docs](https://docs.docker.com/engine/containers/multi-service_container/)) | Not chosen: Python, a config dialect of its own, and no dependency ordering at shutdown. |
| `--init` (tini, `docker-init`) | Reaps zombies and forwards signals to **one** child (same Docker page) | Not a supervisor; stays on every single-process service. |
| A supervisor role in `op-server` | Would be hand-written process supervision | Rejected by the rule "never hand-roll what a maintained library does". |

Docker's page also says "It's best practice to separate areas of concern by using one service per
container". The s6-overlay README answers that its policy is "one thing per container" and that the
container should stop when the thing stops. The scale layout keeps Docker's rule. The home layout breaks
it on purpose, and only for the stateless processes of our own image (section 2.2); the "thing" is the
app, and a refusal to start stops the container (section 3.2).

---

## 5. How the installer selects the layout

The tiers mechanism is the wrong axis: tiers choose **features** (`OP_TIERS`, the 409
`project_tiers_off`). The footprint chooses **sizes**. The layout chooses **packaging**, so it gets a
new setting:

- `setup-openprocessor.sh --layout auto|home|scale`, written as `OP_LAYOUT` in `.env`.
- `src/config/footprint.py` gains the twin reader of `OP_LAYOUT`. It refuses an unknown value; a test
  keeps the bash and Python tables equal.
- **`auto` on a fresh install is `home`** (D1). It is the right shape for any one machine, whatever its
  size. `scale` is chosen explicitly by an operator who wants one container per queue in compose (the
  Helm chart in `deploy/helm/openprocessor` is the multi-node form of scale and is not installed by
  this script). A `home` install on a large host has a different throughput than `scale` (two Celery
  workers instead of a dozen); wave row E1-h measures it and INSTALLATION.md states it, so the choice is
  informed.
- **Valid pairs and the cells.** `home` works with `tiny`, `small` and `standard`; `scale` needs
  `standard` (`tiny` or `small` with `scale` is refused with the usage exit code).
  - The footprint table gets, for the three `OP_HOME_*` sizing keys that stay
    (`OP_HOME_BULK_CONCURRENCY`, `OP_HOME_FAST_CONCURRENCY`, `OP_HOME_MAX_MEMORY_PER_CHILD_KB`) and the
    new `OP_HOME_APP_MEM_LIMIT`, a `standard` cell as well. `OP_HOME_APP_MEM_LIMIT` is one cgroup limit for
    the whole combined container, so it is the **sum of its members**, and it replaces the three
    per-service keys `OP_HOME_BULK_MEM_LIMIT`, `OP_HOME_FAST_MEM_LIMIT` and `OP_HOME_API_MEM_LIMIT`
    (deleted; no dead keys). Proposed, until row E1-b and E1-h measure them:

    | Key | tiny | small | standard (on home) |
    |---|---|---|---|
    | `API_WORKERS_CAP` | 1 | 2 | 8 on home (the compose default; 32 stays the scale value) |
    | `OP_HOME_BULK_CONCURRENCY` | 1 | 3 | 4 |
    | `OP_HOME_APP_MEM_LIMIT` | 4352m (front 256, uvicorn 1024, worker 1536, worker-fast 1024, beat 512) | 6400m (256, 1536, 3072, 1024, 512) | 12g (256 MiB, 8 uvicorn processes at about 0.4 GiB, 4 bulk slots at the 1.2 GB per-child cap, 3 fast slots, beat) |

    With the curation tier on, 512m is added for the two stream workers (measured 208 and 156 MiB).
  - `footprint_env_lines` today returns after writing only the name for `standard`
    (`scripts/lib/footprint.sh`, the `[[ "$name" != standard ]] || return 0` line), and
    `tests/test_footprint_tables.py` asserts the `standard` cells equal the compose defaults. Both change
    in L3, together: the function takes the layout, writes the `OP_HOME_*` cells for `standard` only
    when the layout is `home`, and the test compares only the keys of the base file with the compose
    defaults and checks every `OP_HOME_*` cell for every footprint on a home layout. A `home` install on a
    `standard` host is otherwise sized as `tiny` (one bulk slot and a 1 GiB limit against 32 uvicorn
    workers).
- **Upgrades and re-runs keep the installed shape** (D2). An `.env` without `OP_LAYOUT`, which every
  v0.7.0 install has, gets `home` when `OP_FOOTPRINT` is `tiny` or `small`, else `scale`. The installer
  prints one line saying `./openprocessor layout set home` would cut the container count (for a
  `standard` install). The in-place `.env` upgrade of `d6d5f2a8ae` (in `int/v080`, not in v0.7.0, so a
  v0.7.0 `.env` does need it) is where this is written.
- **One selector of files.** `scripts/lib/compose_files.sh`: `compose_home_footprint` becomes
  `compose_home_layout`, which reads `OP_LAYOUT`. `docker-compose.home.yml` follows it.
  `docker-compose.home-data-dir.yml` and `docker-compose.home-backup-nas.yml` are **deleted**: they exist
  only to give the merged `worker` the Postgres free-space view and the NAS folder; with `backup-worker`
  back as the base file defines it, the base overlays `docker-compose.data-dir.yml` and
  `docker-compose.backup-nas.yml` already target it. On a checkout, a new `docker-compose.home-dev.yml`
  gives `api` a `build:` of the root `Dockerfile` target `api` (with `!override`, because Compose merges
  mappings and the dev overlay already gives `api` a `build:` of `docker/op-server/Dockerfile`) and
  mounts `./src` and `./scripts` into it, so hot reload keeps working.
- **Other overlays on home.**
  - `docker-compose.pgbouncer.yml` names `api-py` and `jobs-beat`; on `home` it is refused by the
    installer (the combined container talks to Postgres directly, as the merged workers do, and the
    beat's lock needs the direct host anyway). A test pins this.
  - `docker-compose.quarantine.yml` targets `api` and mounts the source folder read-write at
    `/data/keys/source_root`; the Python side mounts the same host folder read-only at `/data/source`,
    which is fine. The compose test renders the combination.
  - `docker-compose.dev.yml`: see `home-dev` above.
- **GPU.** `device_ids` is a YAML list and one variable interpolates to one string, so the combined
  service gets one id: `device_ids: ['${API_GPU_ID:-0}']`. On `home` the installer writes
  `MEDIA_GPU_ID` equal to `API_GPU_ID` and prints the line (the app side shares one card: faiss and the
  media workers' NVDEC and NVENC). `layout set scale` keeps both keys. The wave does not depend on how
  Docker treats a repeated device id.
- **One name for the Python service.** About 30 call sites in `openprocessor`, `Makefile`,
  `scripts/lib/*.sh`, `scripts/setup.sh` and `setup-openprocessor.sh` address `api-py` or another service
  that the home layout moves into `api`. Section 8, lane L3, lists them. Helpers in `compose_files.sh`:
  - `compose_python_service DIR` prints `api` on home and `api-py` on scale;
  - `dc_py_exec DIR ARGS...` and `dc_py_run DIR ARGS...` build the whole command. `dc_py_run` is
    `run --rm --no-deps -T -w /app` plus, **on home, `--entrypoint ''`** (the CLI's one-off Python jobs
    must not start a second front, uvicorn, workers and beat: with `/init` as the entrypoint a `run`
    would boot the whole bundle, run the command as CMD and halt; Compose docs, `docker compose run`:
    `--entrypoint` overrides the image's entrypoint, and the `run` page says `run` starts linked services
    unless `--no-deps`). Every `run` already passes `--no-deps`;
  - a **guard test** (`tests/installer/test_no_literal_layout_services.py`): in the guarded files, none
    of `api-py`, `jobs-beat`, `worker`, `worker-fast`, `curation-detection-worker`,
    `curation-vlm-worker` may appear on a command line (`exec`, `run`, `up`, `restart`, `ps`, `stop`,
    `logs`, `pull`, `rm`, `kill`, `--scale`, or in a `for svc in ...` list) outside the helper, unless the
    line ends with `# layout-ok: <reason>`. Naming a service on a command line activates its profile
    (Compose profiles page), so a literal name on home would start a duplicate split service. The guard
    covers `openprocessor`, `Makefile`, `scripts/lib/`, `scripts/setup.sh`, `scripts/release/` and
    `setup-openprocessor.sh`. It excludes `docs/`, `docs-site/`, `tests/`, `engine/`, `docker/bench/**`
    (lane `v8-bench3-fix` owns it), `scripts/research/**` (the same lane) and `scripts/bench/**` (the
    benchmarks address the scale layout and say so in their headers).
  - `cmd_restart` and `reload` (below).
- **Restart and reload.** `./openprocessor restart <service>` recreates the service
  (`up -d --force-recreate --no-deps`, `openprocessor` `cmd_restart`), because `docker compose restart`
  keeps the old container and so does not apply a changed `.env` key or mount, and the faces purge reads
  the running value with `printenv OP_FACES_ENABLED` inside the container and tells the user to restart
  `api-py` (`scripts/lib/cli_core.sh`). On home, `restart api-py` (or any member name) maps to recreating
  `api`: it stops all members in order (up to 260 s) and the UI is down meanwhile; the CLI says so. A
  new `./openprocessor reload <member>` runs `/command/s6-svc -r /run/service/<member>` in `api` and
  restarts only that member; it is documented as "code edits only, not configuration". The development
  note in CLAUDE.md (restart after a route or task edit) names `reload` for home.
- **The Makefile** builds its file list without any home overlay (`Makefile:23`), so `make up`,
  `make restart-api` (`API_SERVICE := api-py`) and `make curation-up` would start split services on a
  home install. The Makefile is the scale-and-checkout path: it reads `OP_LAYOUT` (it already includes
  `.env`) and stops with a message that names `./openprocessor` when the value is `home`.
  `./openprocessor curation up|down` on home prints that the curation workers are members of `api` and
  follow the installed tier, and names the installer re-run that changes it.
- **The printed plan** gets a `LAYOUT` line, for example
  `LAYOUT home: 8 containers (api runs front, api-py, worker, worker-fast, beat)`.
  `./openprocessor config show` prints the same line.

---

## 6. Migration and upgrade

### 6.1 The stop step (one function, five start paths)

`docker compose up -d --remove-orphans` removes containers of services that no file defines any more,
and does not stop a running service whose profile became inactive. So after an upgrade that moves
`api-py`, `jobs-beat` and the curation workers into the profile `split-app`, they would keep running next
to the new `api`: two containers answer the DNS name `api-py`, the old beat holds the beat lock so the
new beat exits with 3 in a loop (the back-off of section 3.2 keeps that from spinning, but it is still a
broken install), and the old stream workers run beside the new members.

New function `compose_stop_inactive DIR` in `scripts/lib/compose_files.sh`, run **before every
`up -d`** of the installer and the CLI:

1. List the running containers of the project by compose service
   (`docker ps -a --filter label=com.docker.compose.project=<name>`, label
   `com.docker.compose.service`).
2. List the services of the new file list that carry a layout profile (`split-app`, `split-workers`),
   from `dc --profile '*' config --format json`, and subtract `dc config --services` (the active set).
3. Stop (with their own grace period) and remove the running ones that are in the second list and not in
   the active set. Opt-in profile services (flower, segmenter, evaluator, monitoring) are not layout
   profiles and are never touched.

Start paths that call it: `setup-openprocessor.sh` (the three `dc up -d ... --remove-orphans` sites:
the main start, the restore-failure start and the rollback), `openprocessor` `cmd_start`, and
`scripts/lib/setup_services.sh`. A test lists every `up -d` in those files and asserts each is preceded
by it (the file list changes there are what the red-first test of `test_env_upgrade.py` covers).

### 6.2 `layout`

`./openprocessor layout [show|set home|scale]` is a new subcommand in `scripts/lib/cli_layout.sh`,
sourced by `cli_core.sh`. It runs these steps:

1. **Refuse while work runs.** It refuses while a job holds a GPU claim, like `footprint set`. It
   also refuses while any job is `running`, unless `--wait` is given; `--wait` polls the jobs table
   with a bound of `--timeout`, default 30 min.
2. **Check the target pair** (section 5).
3. **Write `OP_LAYOUT`**, then run `compose_stop_inactive` against the **new** file list (the same
   function as 6.1, so no hard-coded service list), then `up -d`, then wait for `/ready` through
   `scripts/lib/api_ready.sh`.

There is no data step. Volumes, bind mounts, the database and the Valkey AOF are the same in both
layouts. A message delivered and not acked is redelivered after the visibility timeout, and the reaper
handles abandoned jobs as today. Rollback is `layout set` back. The installer's `--layout` change during
a re-run calls the same code.

### 6.3 Other hard-coded lists

- `_BACKUP_APP_SERVICES` in `scripts/lib/cli_backup.sh` (the apps stopped while a restore replaces the
  database) lists both layouts' names, including `worker` and `worker-fast`. It becomes the list of the
  active services that run the app image or the front, from the same compose query, and a test asserts
  every name in the old list is either defined in one layout or gone.
- `openprocessor`'s status list (`cmd_status`) and `scripts/lib/cli_transcribe.sh`'s service list use the
  same helper.
- `scripts/bench/footprint/run.py` counts running containers; its home bar is 8 (section 7).

---

## 7. End-to-end test plan (release images, both layouts)

**Where it runs.** On the integration branch after every lane of section 8 is merged, as **one wave**.
No lane runs these.

**Images: build once, scan once.** The wave builds the images it needs a single time, with
`scripts/release/build_and_publish.sh --dry-run --only api,server,frame_engine,cropwright,postgres
--allow-dirty --local-tag-suffix wave --no-scan`, and every install of the wave uses them
(`setup-openprocessor.sh --image-tag`, the documented mode for local builds; local-only tags because
Watchtower re-pulls a public `latest` over a local build). `make release-dry-run` is not used: it builds
all ten images (including `ml`, `export` and `trainer`) and runs Trivy on each. `--no-scan` is a new
flag of L4, valid only with `--dry-run` (a push always scans, as the script enforces today). The one
Trivy scan of changed images runs at the end of the programme, in the push run, which is also the run
that writes `images.lock`. So this wave installs by tag, and the lock-mode install is exercised by the
release checklist's check after the push, not here.

**Each install uses** an isolated install directory and its own `-p` name, a non-default `--port-base`,
and GPU 0 or 2 only under `oplock.sh`, with no other GPU job in the same window.

**Reused, not duplicated.**

- `scripts/release/acceptance_run.sh` is the end-to-end gate. Its full phase list runs **once per
  layout**, which replaces the single acceptance run the checklist already requires.
- The footprint harness (`scripts/bench/footprint/run.py`, `gate.py`) measures on the same install as
  the acceptance run of that layout, which is the deployment profiles plan's lane 10 measurement. No
  separate install is made for it.
- Upgrade rows run only the phases named, not the full list again.

**New pieces (lane L4).**

- `acceptance_run.sh --layout home|scale`, passed to the installer.
- A `layout` phase (optional; required with `--layout`): it asserts the container set and runs the
  supervision checks E1-c to E1-e.
- An `--upgrade-from vX.Y.Z` mode: it fetches that release's installer with `gh release download`,
  installs it from its published images (pulled by digest from `images.lock`), ingests a small public set
  (the 200-photo COCO subset of `scripts/datasets/fetch_coco_subset.py`), then runs the new installer's
  `upgrade --yes --image-tag <wave tag>`. The existing `installer_upgrade` phase upgrades to the
  *recorded* version (it checks the v0.6.0 refusal and that setup state and project count are kept), so
  it cannot test a cross-version upgrade; the new mode and a new `upgrade_layout` phase can.
- An optional `video` phase (section 7, video), required when the `video` tier is installed.
- `footprint_bars.tsv` gets a `layout` column (`home`, `scale` or `-` for both). `gate.py` reads it.
  `always_on_containers` (counted by `run.py` as running containers) has bars **8** on `home` (7 without
  `phone-upload`) and **19** on `scale`, counting `backup-verify-db`. `standard` bars (proposed) are
  added for home and scale.

| Row | Install | Runs | Proves |
|---|---|---|---|
| E0 | `docker run` of the built image with exactly the service's security set: `--read-only --cap-drop ALL --security-opt no-new-privileges --tmpfs /run:exec,uid=1000,gid=1000,mode=0755 --tmpfs /tmp -e S6_READ_ONLY_ROOT=1 --entrypoint /init`, then `/command/s6-svstat /run/service/front` and `cat /proc/mounts` | boots s6 as `appuser` | the supervisor starts under the real restrictions; `/run` is a tmpfs without `noexec`; `/var/run` is a symlink. It runs before every other row, with no stack |
| E1-b | fresh, `--layout home --footprint small`, ballast leaves 12 GiB free (`scripts/bench/vram_ballast.py`), measured before anything else touches the install | `scripts/bench/footprint/run.py` and `gate.py` with the `small` bars | container count (8), stack RAM at rest and peak (not worse than the split home bars), VRAM, UI p95, beat tick lag, Valkey peak. Measured on a fresh install so residual models and caches of a training run do not bias `stack_rest_gib` |
| E1-a | same install, ballast removed | full `acceptance_run.sh --layout home` (all required phases, `library_ingest`, `installer_rerun`; training and VLM labeling need the card) | every feature works with front, API, workers and beat in one container |
| E1-c | same install | `layout` phase: SIGKILL one member (`docker compose -p <name> exec api /command/s6-svc -k /run/service/worker`, then the same for `front`); a member that exits 1 repeatedly (a test task made to fail the member's start) backs off and the container stays up; a retired variable set in `.env` stops the container with a nonzero exit code and a message that names the variable; then a forced OOM of a `worker` child (a test task under a lowered `OP_HOME_MAX_MEMORY_PER_CHILD_KB`, never the person's data); read `memory.oom.group` and `OOMPolicy` of the container's scope | s6 restarts only the killed member; the front keeps answering `/live`; the container health returns to healthy; a refusal is loud and not a loop; the OOM kills a worker child, not uvicorn or the front |
| E1-d | same install | `layout` phase: start a long job (a library scan of the public set), `docker compose -p <name> stop api`, then `up` | workers stop first and the job finishes or is redelivered **once**; container exit code 0; stop time under `stop_grace_period`; no `SIGKILL` in the log |
| E1-e | same install | `layout` phase: a worker that outlasts its `timeout-kill` (a test task that ignores SIGQUIT); `./openprocessor user list`, `faces purge --dry-run` and `restart api-py` and `reload worker` | the worker is killed at its `timeout-kill` and the stop of `front` and `api-py` still runs in order; a one-off `run` starts exactly one extra process (no second front or beat: `docker ps` and the beat lock log); `restart` applies a changed `.env` key and `reload` does not |
| E1-t | fresh, `--layout home --footprint tiny`, dev host, ballast of 3.2 GiB (`footprint_bars.tsv` has the `tiny` card row) | the footprint harness with the `tiny` bars, then `health` and `library_ingest` | the most constrained and most changed shape (one cgroup of 4352m) holds on the dev host, not only on the owner's laptop |
| E1-h | fresh, `--layout home --footprint standard`, no ballast | the footprint harness with the `standard` home bars; `photos_per_min` reported next to E2's | the standard cells are right (no OOM kill, limit not hit); the throughput cost of home against scale on a large host is a recorded number, printed in INSTALLATION.md |
| E2 | fresh, `--layout scale --footprint standard`, GPU 2 | full `acceptance_run.sh --layout scale`, plus one `run.py` pass for the throughput report | the split layout on the same images: every queue has its own worker, the front is the `openprocessor-server` image |
| E3 | v0.7.0 release install, `--footprint tiny`, `--tiers core,cropwright,curation` (so the old stream workers exist), 200 public photos ingested, then the v0.8.0 installer with `upgrade` | `upgrade_layout` phase, then `health`, `library_ingest`, `detect_embed` | the `.env` upgrade in place, `OP_LAYOUT=home` derived, the combined container takes over, old `worker` and `worker-fast` removed, the old `api-py`, `jobs-beat` and curation workers **stopped and removed** (`docker ps` shows no container of those services; `getent hosts api-py` inside `api` returns exactly one address; exactly one beat holds the lock), photos still findable, no re-ingest |
| E4 | v0.7.0 release install, `--footprint standard`, then the v0.8.0 upgrade | same phases as E3 | `OP_LAYOUT=scale` derived, no orphan, data intact, `frame-engine` no longer waits for `api-py` |
| E5 | E1's install after E1-e | `layout set scale`, then `health` and `library_ingest`; `layout set home`, then the same two phases | migration both ways with no data step and no leftover container (`docker ps` filtered by the project label) |
| E6 | the owner's Windows laptop (deployment profiles plan lane 11), `--layout home --footprint tiny` | as that lane says | unchanged; it now runs the combined container |

**Video.**

- **Before the video gate**, the `video` tier adds `video-engine-0` to both layouts. E1-a and E2 each
  run with `--tiers ...,video` and the new `video` phase of L4 (one public clip of video set V
  registered, analysed, its tracks and stills read back). The acceptance run has no video phase today.
- **After the gate**, the DeepStream deletion lane re-runs only E1-a's video phases and E2's video
  phases on the frame engine. The rest of the wave is not repeated.

Cleanup after every row: `docker compose -p <name> down -v`, remove the install directory and the
ballast container, and confirm with `docker ps -a --filter label=com.docker.compose.project=<name>`.

---

## 8. Lanes, in order

Each lane works in its own worktree `.claude/worktrees/<lane>` on the shared `.venv`, with one commit
per concern and hooks on. Light checks only: unit and compose tests, shown red first; hooks on touched
files. No compose up, GPU, integration or e2e run in a lane; those are the wave of section 7. Every
brief carries the corner-cut checklist:

- names come from the code;
- keep-lists;
- deviations are asked first;
- no dead code, no shim;
- contracts unchanged (no route changes here);
- docs updated;
- cleanup reported.

Every brief also says to read the official pages listed in section 12 for the packages the lane touches
(s6-overlay, Compose, Docker, Celery) and to cite them in the commit.

**Sequencing against running lanes (checked 10 Dec).**

- `v8-default-weights` (running) touches `Dockerfile`, `ATTRIBUTION.md`, `tests/test_dockerfile_hygiene.py`,
  `scripts/lib/compose_files.sh`, `scripts/lib/cli_core.sh`, `scripts/lib/model_setup.sh`,
  `scripts/lib/model_groups.sh`, `scripts/lib/install_summary.sh`, `scripts/setup.sh` and the matching
  tests. **L1 and L3 start after it merges**, or merge it first into their branch.
- `v8-bench3-fix` touches `docker/bench/**` and `scripts/research/bench3/*`. The guard test of L3
  excludes both.
- The other running lanes (`v8-06b-fix`, `v8-arena-release`, `v8-face-recall`, `v8-onnx-check`,
  `v8-vp-*`) touch none of this plan's files.
- **L2, L4 and L5 can start now.** L2 refers to the image only through the names fixed in sections 3.1
  and 3.3 (the entrypoint `/init`, the check script path), so it does not wait for L1's content.

| # | Lane | Files | Tests seen red first | Done when |
|---|---|---|---|---|
| L1 | **s6 in the main image** (starts after `v8-default-weights` merges) | `Dockerfile` (stages `op-server-build`, `s6-fetch`; target `api` copies them and `docker/app/`); `docker/app/s6-rc.d/{settings-check,front,api-py,worker,worker-fast,beat,curation-detection,curation-vlm}/` (`type`, `run`, `finish`, `timeout-kill`, `timeout-down`, `timeout-up`, `notification-fd` and `data/check` for the two that declare readiness, `dependencies.d/`), `docker/app/user-bundles.d/user/contents.d/`, `docker/app/lib/` (back-off, run-environment helpers); `scripts/healthcheck/app_healthcheck.py`; `src/config/retired_env.py` (the `__main__`, exit 78); `src/services/accounts/service_keys.py` (`OP_SERVICE_KEY_FILE`); `src/core/logging.py` and `engine/crates/op_server` (the `OP_LOG_SOURCE` field); `scripts/release/build_and_publish.sh` (the `contracts_json` context for `api`); `docker-compose.dev.yml` (`root-build` gains `contracts_json`); `docker/test/compose.yml`, `docker/test/compose.built.yml` (same context); `scripts/release/image_budgets.tsv`; `scripts/lib/image_keys.sh` (build order); `tests/test_release_build_and_publish.py`; `ATTRIBUTION.md` (s6-overlay, ISC) | `tests/compose/test_app_supervision.py`: every member has `type`, a run script whose first line is `#!/command/with-contenv sh`, the timeout files (`timeout-down` at least `timeout-kill` plus 5000), workers depend on `front` and `api-py`, the `user` bundle lists exactly the members, every script uses absolute `/command/` paths, the metrics ports are unique, the refusal exits 78. `tests/test_dockerfile_hygiene.py`: restic plus the two s6 tarballs are the only `ADD --checksum` lines, each with a literal digest, `USER appuser` stays last. `tests/healthcheck/test_app_healthcheck.py` with fake `s6-svstat` output: `front` or `api-py` down means unhealthy, a member down does not, a member off by tier is reported `off (tier)`. A unit test for `python -m src.config.retired_env`. | hooks green; the image builds locally (the coordinator builds); the budget row is moved by the measured growth only; the live smoke is row E0 of the wave |
| L2 | **Home overlay rewrite** | `docker-compose.home.yml`: the combined `api` service (image `OP_API_IMAGE`, `entrypoint: ["/init"]`, `init: false`, aliases `op-api` and `api-py`, port 4603, `stop_grace_period: 260s`, `OP_HOME_APP_MEM_LIMIT`, `device_ids: ['${API_GPU_ID:-0}']`, `read_only`, `cap_drop`, `no-new-privileges`, the `/run` and `/tmp` tmpfs of section 3.2, `S6_READ_ONLY_ROOT=1`, `S6_BEHAVIOUR_IF_STAGE2_FAILS=2`, `S6_KILL_GRACETIME=5000`, `S6_LOGGING=0`, `shm_size`, `ulimits`, the logging of section 3.5, the union of mounts and the app's secrets of section 3.4, the health check of section 3.3); `api-py`, `jobs-beat`, `curation-detection-worker` and `curation-vlm-worker` get `profiles: !override [split-app]`; delete the `worker` and `worker-fast` services; the one-queue workers stay in `split-workers` **except `backup-worker`, which is no longer overridden**; `depends_on: !override` on every service that named a moved one; delete `docker-compose.home-data-dir.yml` and `docker-compose.home-backup-nas.yml`; new `docker-compose.home-dev.yml`; `docker-compose.yml` (remove `frame-engine`'s dependency on `api-py` and fix its comment); `monitoring/prometheus.yml` (the home job, section 3.5); `monitoring/alloy-config.alloy` (the `member` label); the SMTP, owner and superuser statements in the overlay header comment | `tests/compose/test_home_overlay.py` rewritten: every queue of `TaskQueues.ALL` with an active profile is consumed exactly once across the s6 members' `-Q` lists plus `backup-worker`; no started service depends on a profiled one and no file list has a dependency cycle (parse of `docker compose config`); aliases present; the limit is set; the combined service has no replicas, no `tty`, no `stdin_open`; its secret mounts exclude `owner_password`, `super_password` and `backup`. `tests/compose/test_app_member_env.py` (section 3.4). `tests/compose/test_init_process.py` (real override order) and `test_graceful_shutdown_grace.py` (the longest stop chain from the image's timeout files, 260 s) gain the rows. The tests that name `api-py` or the split workers are each re-read against the home file list or pinned to the base file: `test_mounts_and_env_wiring.py`, `test_api_front.py`, `test_control_plane_services.py`, `test_store_volume.py`, `test_quarantine_overlay.py`, `test_model_cache_mounts.py`, `test_pgbouncer_overlay.py`, `test_monitoring_targets.py`, `test_source_root_consumers.py`, `test_images_build_and_overlays.py`, `test_db_secret_mounts.py`, `test_beat_single_instance.py` | `docker compose -f docker-compose.yml -f docker-compose.home.yml config` parses with no warning for the file lists of section 5 (including `--profile '*'`); the offline compose tests are green |
| L3 | **Installer and CLI** (starts after `v8-default-weights` merges; merges after L2) | `setup-openprocessor.sh` (`--layout`, `auto`, the valid pairs, the v0.7.0 derivation and hint, the `LAYOUT` line, `MEDIA_GPU_ID` on home, the pgbouncer refusal, `compose_stop_inactive` before each `up -d`); `scripts/lib/footprint.sh` and `src/config/footprint.py` (`OP_LAYOUT`, the layout argument of `footprint_env_lines`, the standard-home cells, `OP_HOME_APP_MEM_LIMIT`; delete `OP_STOP_GRACE_HOME` and the three per-service memory keys); `scripts/lib/compose_files.sh` (`compose_home_layout`, `compose_python_service`, `dc_py_exec`, `dc_py_run`, `compose_stop_inactive`, `OP_HOME_CURATION`; delete `OP_HOME_CURATION_QUEUES` and `compose_home_footprint`); every call site of a layout-moved service, found with the guard's pattern: `openprocessor` (`cmd_restart`, the status list at `openprocessor:333`, `cmd_start`), `Makefile` (guard, lines 30, 148 and the `curation-*` targets), `scripts/lib/cli_core.sh` (the `dc restart api-py`, the `printenv` read and `dc ps -q api-py` of the faces purge, and the eight `dc run ... api-py` one-offs: faces purge, users setup-link, reset-link, list, enable/disable, service-keys, text purge, plate-text purge), `scripts/lib/model_setup.sh` (`install_places` run, `dc restart api-py`), `scripts/lib/cli_network.sh:94`, `scripts/lib/vlm_switch.sh` (the `exec` and the restart loop), `scripts/lib/cli_transcribe.sh`, `scripts/lib/cli_backup.sh` (`_BACKUP_APP_SERVICES`), `scripts/lib/setup_services.sh`, `scripts/setup.sh` (the `dc pull` and the loop), `setup-openprocessor.sh` (the API probe at lines 2879 to 2886, which also tells the user to read `logs api-py`); `scripts/lib/cli_layout.sh` (new), `cli_core.sh` (`layout`, `reload`), `env.template`, `tests/test_env_surface.py` | `tests/installer/test_compose_file_list.py` (file list by layout, not footprint); `tests/installer/test_footprint_choice.py` (refused pairs exit with the usage code); `tests/installer/test_env_upgrade.py` (a v0.7.0 `.env` gets the derived layout); new `tests/installer/test_cli_layout.py` (refusals, the stop list per direction from the compose query, the rollback); new `tests/installer/test_compose_stop_inactive.py` (a fake `docker ps` with the v0.7.0 home set: `api-py`, `jobs-beat`, a curation worker are listed for removal, an opt-in `flower` is not; every `up -d` is preceded by it); `tests/test_footprint_tables.py` (bash equals Python; the standard cells rule of section 5); `tests/installer/test_no_literal_layout_services.py` (the guard); a test that no `dc_py_run` on home omits `--entrypoint ''`; `tests/installer/test_cli_status_lists_new_services.py` | installer `--dry-run` on this host prints both layouts' plans with no container started |
| L4 | **Acceptance additions** | `scripts/release/acceptance_run.sh` (`--layout`, `--upgrade-from`), `acceptance_phases.sh` (`layout` and `upgrade_layout` phases: container set, E1-c to E1-e, E3 and E4 assertions), `acceptance_phases_library.sh` (`video` phase: one public clip, analysis, tracks, stills), `acceptance_lib.sh`; `scripts/release/build_and_publish.sh` (`--no-scan`, dry-run only), `tests/test_release_build_and_publish.py`; `scripts/bench/footprint/gate.py` and `run.py` (the `layout` column, the count by layout); `scripts/bench/footprint_bars.tsv` (rows per layout, standard rows) | `tests/release/test_acceptance_run.py` and `test_acceptance_library_phases.py`: the phases are registered, optional unless `--layout`, `--upgrade-from` or the `video` tier, and they only address `-p <name>`; `tests/bench/test_footprint_*.py` for the count by layout; a test that `--no-scan` with `--push` is refused | `bash -n` and shellcheck clean; unit tests green; the live phases are listed as pending the wave |
| L5 | **Docs** | `INSTALLATION.md` (a "Layouts: home and scale" section beside "Library, projects, or both", with the throughput note), `docs-site/docs/deployment/` (homelab page; `kubernetes.mdx` says scale), `docs-site/docs/operations/workers.mdx`, `monitoring.mdx`, `health-and-stalls.mdx`, `upgrade-and-backup.mdx`, `docs-site/docs/architecture/overview.mdx`, `docs-site/docs/developer-guide/system-overview.mdx`, `docs/ARCHITECTURE.md`, `SECURITY.md` (the new combined-container paragraph and the corrected SMTP sentence), `CLAUDE.md` (services table and the restart and reload notes), `deploy/cloud/first-boot.sh` and `deploy/cloud/README.md` (a cloud box now gets the `home` layout by default), `CHANGELOG.md`, `docs/releases/RELEASE_CHECKLIST.md` (the section 7 matrix replaces the single acceptance run) | `scripts/docs/check_docs_vs_code.py` (it does not check container names in prose: the lane reads the pages for names) | the docs checker and naming-leak scan are green |
| W | **Wave** (coordinator) | section 7, rows E0 to E5 (E6 is the owner's laptop), then the `--all-files` pre-commit and pre-push on the merged tree | | every row passes; reds go back to one lane as code work; the bars measured in E1-b, E1-t and E1-h replace the proposed values (numbers only) |
| L6 | **After the video gate** (owned by the DeepStream deletion lane, phase 7) | delete `video-engine-0`/`1` from `docker-compose.yml` and from the installer's `video` tier (the EULA prompt goes); `OP_VIDEO_ENGINE_URLS` points at the frame engine; the home `OFF` line and the docs; rerun only the video phases of E1-a and E2 | `tests/compose/` asserts that no DeepStream service or image key is left | video phases pass on both layouts with the frame engine alone |

**Order and dependencies.** L2, L4 and L5 start now. L1 and L3 start after `v8-default-weights` merges.
L1 merges before L2 (L2's tests read L1's member files); L3 merges after L2. The wave comes after L1 to
L5 are merged. L6 waits for the video gate and never blocks the wave. Nothing here waits on the
deployment profiles plan's lane 10: its measurement is rows E1-b, E1-t and E1-h.

**Gates every lane names.** Python: ruff, mypy, bandit. Shell: shellcheck, shfmt. Docker: hadolint,
the image-policy tests. Rust (L1's log field): the `cargo` hooks scoped to `engine/`. Plus the
`scripts/codegen/` ratchets and `scripts/codegen/check_naming_leaks.py`.

---

## 9. Risks and what is deliberately not done

- **Not done:** merging Postgres, Valkey, the frame engine, Cropwright, the backup runner or the GPU job
  images into the combined container (section 2.2); a CPU-only mode; RAM claims beyond what the wave
  measures; a supervisor of our own.
- **s6-overlay is a new runtime dependency.** It is pinned and checksum-verified, under the ISC
  licence. Horust is the named alternative.
- **Unknowns [U] resolved by the wave:**
  - `memory.oom.group` and the scope's `OOMPolicy` (E1-c);
  - that the compose `tmpfs` short form with `exec` renders and mounts as intended, and that
    `/var/run` is a symlink in the image (E0);
  - the writable paths under a read-only root (L1, E1-a);
  - that a one-off `run --entrypoint ''` on the combined service starts only its command (E1-e).
- **Two shapes of the same app.** Every lane keeps the task routes and queue names identical. The
  compose test of L2 proves each queue has exactly one consumer per layout.
- **Cost of the combined container, stated.** A `restart <member>` that applies configuration takes the
  UI down for up to 260 s (section 5); a Celery crash loop is slowed by the back-off, not stopped; a
  single cgroup limit means a leak in one member affects the others until the OOM score picks the
  worker.

---

## 10. Owner questions (recommendation first)

Decisions D1 to D6 of the table at the top are the owner's earlier answers and are not open.

- **Q1. Backup runner on home (D7).** Keep `backup-worker` as its own container (8 containers, secrets
  isolated), or merge it into the combined container (7 containers; the front and uvicorn could then
  read the database owner and superuser passwords and the backup repository key)? *Recommended: keep it
  separate; one more container is cheap against a leaked backup key.*

---

## 11. Review findings

An independent review of 10 Dec 2026 found 4 blocking, 18 should-fix and 7 nit points. Each was checked
against the code before it was applied. **All 29 are applied** (4 + 18 + 7). Three of them were applied
with one suggested option declined (section 11.3), and two were applied in a different form than the
review suggested (section 11.2). No finding was wrong.

### 11.1 Adopted, with where

| Finding | Section |
|---|---|
| B1 cycle with the frame engine | 3.3 (the edge from `frame-engine` to `api-py` goes), L2 |
| B2 `/run` tmpfs, absolute s6 paths | 3.2, E0, L1, L2 |
| B3 one-off `run` boots the bundle; widened guard | 5, L3, E1-e |
| B4 upgrade leaves the old services | 6.1, E3, L3 |
| S1 restart versus reload | 5, E1-e |
| S2 `with-contenv` | 3.2, L1 |
| S3 refusal code, readiness, back-off | 3.1, 3.2, E1-c |
| S4 health semantics | 3.3 |
| S5 secrets, SECURITY.md | 2.1, 3.4, D7, Q1, L5 |
| S6 metrics ports, scrape targets, logs | 3.1, 3.5 |
| S7 single-service keys, `shm_size`, `ulimits`, tty | 3.4 |
| S8 build mechanism and files | 3.6 |
| S9 standard cells, throughput cost | 5, E1-h |
| S10 stop-time facts | 3.1 |
| S11 test plan (cross-version upgrade, ballast, release dry-run, ordering, tiny row, counts) | 7, L4 |
| S12 hard-coded lists, Makefile | 5, 6.3 |
| S13 device ids | 5 |
| S14 overlap with running lanes | 8 |
| S15 container counts, `backup-verify-db` | 1.2, 2.1, 7 |
| S16 one tier signal, the "mark down" idiom | 3.1 |
| S17 overlays | 3.6, 5 |
| S18 tests that encode the topology | 3.6, L2 |
| N1 OOM details | 2.3, E1-c |
| N2 the L1 smoke check | E0 |
| N3 beat lock, replicas | 3.2 |
| N4 `PATH` | 3.2 |
| N5 docs list | L5 |
| N6 `entrypoint` and `CMD` | 3.6 |
| N7 inaccuracies | 1.2, 5 |

### 11.2 Adopted in a different form

- **S3(a), a wrapper that maps the retired-variable error to a code in every member.** Replaced by one
  oneshot `settings-check` that all longruns depend on (section 3.2). Same effect (the container stops
  with a visible code), one script instead of seven wrappers, and it uses the documented stage-2 failure
  path. The front's own refusal stays.
- **S10(a), "S6_SERVICES_GRACETIME unused, `timeout-down` bounds the stop".** Adopted, and made
  complete: the servicedir page says a service is never forcibly killed by `s6-svc -d` unless a
  `timeout-kill` file exists, so the plan adds `timeout-kill` per member and derives `timeout-down` from it
  (section 3.1). `timeout-down` alone only declares a failure.

### 11.3 Review findings not adopted (one suggested option each)

The finding was fixed; only the option named here was declined, with its evidence.

- **S15, option "give `backup-verify-db` a profile and start it on demand".** Not adopted; the other
  option (count it, bar 8 and 19) is. The scratch server must be always on because the verify is an app
  job, not a CLI step: `src/services/backup/verify.py:10` restores into `backup-verify-db` and
  `src/services/backup/dump_restore.py:61` fixes the host name, while the app has no way to start a
  container.
- **S9, option "restrict `home` to `tiny` and `small` for 0.8.0".** Not adopted: decision D1 makes `home`
  the default on every fresh one-machine install, and `scripts/lib/footprint.sh` already resolves
  `auto` to `standard` on a large host. The standard cells are proposed and measured in row E1-h instead.
- **S12, "make the Makefile use `scripts/lib/compose_files.sh`".** Declined in favour of the guard
  (section 5): `Makefile:23` is the checkout path (dev overlay, `wildcard src/main.py`), and a second
  file-list builder there would duplicate the installer's. The Makefile refuses on a home `.env`.
- **S11(c), the review's `--only ... --allow-dirty --local-tag-suffix` build.** Adopted, with one
  addition the review did not name: `build_and_publish.sh --dry-run` always scans
  (`scripts/release/build_and_publish.sh`, `scan_image`), so the plan adds `--no-scan` (L4) to honour the
  owner's "scan once at the end" rule. And `images.lock` is written only by `--push`
  (`write_images_lock`), so the wave installs by tag (section 7).

---

## 12. Sources (read 10 Dec 2026)

s6-overlay and s6 (pinned version `v3.2.3.2`):

- [s6-overlay README at `v3.2.3.2`](https://github.com/just-containers/s6-overlay/blob/v3.2.3.2/README.md):
  "The Docker Way", init stages, installation tarballs, "Writing a service script", "Writing an optional
  finish script", "Container environment" (`with-contenv`), "Read-Only Root Filesystem", "Customizing
  s6-overlay behaviour" (`PATH`, `S6_KEEP_ENV`, `S6_LOGGING`, `S6_BEHAVIOUR_IF_STAGE2_FAILS`,
  `S6_KILL_GRACETIME`, `S6_SERVICES_GRACETIME`, `S6_CMD_WAIT_FOR_SERVICES_MAXTIME`,
  `S6_YES_I_WANT_A_WORLD_WRITABLE_RUN_BECAUSE_KUBERNETES`), the `USER` and "Terminal support" notes.
- The scripts of the same tag: `layout/rootfs-overlay/init`, `libexec/preinit` (the `/run` rules),
  `libexec/stage0` (the environment folder, `S6_KILL_GRACETIME`), `etc/s6-linux-init/skel/rc.init` (stage
  2: `s6-rc -u change`, `haltwith`, the `user-bundles.d` warning) and `rc.shutdown` (`s6-rc -bda change`).
- [s6-rc-compile](https://skarnet.org/software/s6-rc/s6-rc-compile.html): `timeout-up`, `timeout-down`,
  `dependencies.d`, `notification-fd`, bundles.
- [servicedir](https://skarnet.org/software/s6/servicedir.html): `finish` (arguments, 5 s limit),
  `timeout-kill`, `timeout-finish`, `down-signal`, `max-death-tally`, `notification-fd`.
- [s6-notifyoncheck](https://skarnet.org/software/s6/s6-notifyoncheck.html): the readiness check
  program.
- Release assets `s6-overlay-noarch.tar.xz.sha256` and `s6-overlay-x86_64.tar.xz.sha256` of `v3.2.3.2`.

Docker and Compose:

- Compose file reference, [services](https://docs.docker.com/reference/compose-file/container-spec/):
  `entrypoint` (a non-null value makes Compose ignore the image `CMD`), `init`, `tmpfs` options,
  `stop_grace_period`, `oom_score_adj`. The `depends_on` conditions and the "Compose removes services in
  dependency order" rule are in the [workload specification](https://docs.docker.com/reference/compose-file/workload-spec/#depends_on).
- [Compose profiles](https://docs.docker.com/compose/how-tos/profiles/): "Auto-starting profiles and
  dependency resolution" (a service named on the command line runs whatever its profile).
- [`docker compose run`](https://docs.docker.com/reference/cli/docker/compose/run/) (`--entrypoint`,
  `--no-deps`) and [`docker compose up`](https://docs.docker.com/reference/cli/docker/compose/up/)
  (`--remove-orphans`: services not defined in the Compose file; `--wait`).
- [tmpfs mounts](https://docs.docker.com/engine/storage/tmpfs/) (the `exec` and `noexec` options).
- [Multi-service containers](https://docs.docker.com/engine/containers/multi-service_container/).

Kernel and Celery (unchanged from the first draft):
[proc_pid_oom_score_adj(5)](https://man7.org/linux/man-pages/man5/proc_pid_oom_score_adj.5.html),
[cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html), and the Celery pages cited in
`docker-compose.home.yml` (workers, optimizing, periodic tasks).
