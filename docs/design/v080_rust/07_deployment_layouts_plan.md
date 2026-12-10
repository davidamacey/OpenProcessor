# v0.8.0: two deployment layouts, home (combined) and scale (split)

Status: **open, plan only; nothing built.** Written 10 Dec 2026 on `int/v080` at `03804bee17` from the
owner's direction of 9 Dec 2026. A fresh agent can run the lanes of section 8 from this file alone. It
builds on [the deployment profiles plan](../deployment_profiles_plan.md) (the footprints, the merged home
workers, the footprint harness). That plan's lanes 1 to 9 are merged, and its measurement wave (lane 10)
has not run. This plan does not redo them. It changes what "home layout" means and adds the layout
choice, the supervisor and the end-to-end tests of both layouts.

**Owner direction (9 Dec 2026, paraphrased).** Offer two layouts, both installed and tested end to end
on release images before v0.8.0 ships:

- **home**: one machine, fewer containers, combined where sensible, so a home server is not
  overwhelmed;
- **scale**: split, so each kind of work scales on its own.

**The app's job (why this matters).** A detector finds the objects. The user labels them in their own
classes, cluster by cluster, then trains a model. Beside that sits a photo library on one GPU. A home
user runs all of it on one box and should see a handful of containers. A service operator needs each
queue to scale on its own. Both layouts run the same images, the same task routes and the same
database.

**Standing rules this plan applies, and how each is checked.**

| Rule | Check |
|---|---|
| Non-root, multi-stage slim images, pinned digests and checksums | `tests/compose/test_image_policy.py`, `tests/test_dockerfile_hygiene.py`, `scripts/release/image_footprint.py --budgets` |
| Health check per process, graceful stop of every process, logs to stderr | new `tests/compose/test_app_supervision.py` (static), wave rows E1-c and E1-d (live) |
| `docker compose -p`, GPU through the NVIDIA runtime with explicit device ids | `tests/compose/test_ports_names_and_project_name.py`, the device-id assertions in the compose tests |
| One image per concern where CVE scanning needs it | section 3.4; one Trivy scan after all coding, changed images only (owner, 6 Dec) |
| No dead code, no shims | the old `worker` and `worker-fast` services are deleted in the same change that makes them members (lane L2) |
| Docs before hand-rolling | section 4 cites the official pages; no supervisor is written by us |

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
`scripts/bench/footprint_bars.tsv` are all `proposed`. DeepStream figures are left out on purpose.

| Service | Image | Process(es) | Scale (base file) | Home (tiny/small today) | RAM 5 Dec | VRAM |
|---|---|---|---|---|---|---|
| `postgres` | `openprocessor-postgres` (vchord) | postgres | on | on | 977 MiB | |
| `valkey` | `valkey/valkey` (digest) | valkey-server | on | on | 6 MiB | |
| `frame-engine` | `openprocessor-frame-engine` | `op-frame-engine` | on | on | 374 MiB (v0.7.0, Triton held the models) | v0.7.0: 586 MiB. v0.8.0 target: at most 6 GiB with the standard model set (B3); the video gate rig measured 3,937 MiB for one video slot, including a 2 GiB frame pool |
| `api` | `openprocessor-server` | `op-server api` | on | on | 230 MiB | |
| `api-py` | `openprocessor` | uvicorn, `API_WORKERS` processes | on | on, 1 or 2 workers | 12.76 GiB at 32 workers (about 0.4 GiB each) | reserves a card (faiss GPU paths) |
| `jobs-worker` and 12 other one-queue Celery workers | `openprocessor` | celery prefork | on | `split-workers` profile (off) | 197 to 832 MiB each; `media-analyse-worker` 1.67 GiB | media workers reserve a card |
| `worker`, `worker-fast` | `openprocessor` | celery prefork | n/a | on | not measured (proposed limits 1.5 GiB and 1 GiB on `tiny`) | reserve the media card |
| `jobs-beat` | `openprocessor` | celery beat | on | on | 301 MiB | |
| `cropwright` | `cropwright` | nginx | on (tier) | on (tier) | 49 MiB | |
| `phone-upload` | `tusproject/tusd` (digest) | tusd | on | on | 18 MiB | |
| `curation-detection-worker`, `curation-vlm-worker` | `openprocessor` | python stream workers | tier `curation` | tier `curation` | 208, 156 MiB | |
| `volumes-init`, `db-migrate` | `openprocessor` | one-shot | exits | exits | | |
| `video-engine-0/1` | DeepStream, local build | `video_engine` | tier `video` | tier `video` | (DeepStream licence) | (DeepStream licence) |
| trainer, mlflow, probe, evaluator, export worker, render, segmenter, vlm, monitoring, s3-local | own images | | opt-in profiles | opt-in profiles | mlflow 2.42 GiB; vlm 5.81 GiB host | vlm 21.6 GiB |

**Counts.** Scale: 21 always-on containers (no tiers), about 30 with the common tiers. Home today: 10
always-on (`postgres`, `valkey`, `frame-engine`, `api`, `api-py`, `worker`, `worker-fast`,
`jobs-beat`, `cropwright`, `phone-upload`), plus two one-shots that exit.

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
- one image pull (`openprocessor-server`, section 3.4);
- the 10-row `docker ps` the owner sees.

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
| 4 | `api` (combined) | under s6-overlay: `front` (`op-server api`), `api-py` (uvicorn), `worker` (bulk queues), `worker-fast` (`interactive,periodic,media_remux`), `beat` (celery beat); with tier `curation` also `curation-detection` and `curation-vlm` (the two stream workers) | **Combined**: all are our code from one image, all are stateless and share the same secrets on a one-owner host |
| 5 | `cropwright` | nginx with the web app | Separate: its own tier, image and release cadence. TLS ends here |
| (6) | `phone-upload` | tusd | Separate upstream image; owner question 4 decides whether it becomes opt-in |
| one-shots | `volumes-init`, `db-migrate` | exit after start | `volumes-init` needs root for `chown`. `db-migrate` gates every service, as in scale |
| opt-in | trainer, mlflow, probe, render, segmenter, vlm, export worker, `video-engine-0` (until the video gate) | | Separate images (PyTorch, vLLM, DeepStream), GPU isolation, 8 GB-class images |

Result: **5 always-on containers** (6 with `phone-upload`), down from 10 in the home layout today and
about 30 in scale. One fewer image is pulled. The combined container keeps the service name `api`, so:

- port 4603, the `op-api` alias and every `depends_on: api` in the base file stay as they are;
- it adds the network alias `api-py`, so `http://api-py:4613` (the tusd hooks, Cropwright) still
  resolves.

### 2.2 What must stay separate, and why

| Kept apart | Reason |
|---|---|
| **frame-engine** | (1) **GPU fault isolation.** A sticky CUDA error ends the engine process, and it is ready again within 30 s (B9). A Python or front restart must not reload the models (B5), and an engine fault must not drop the API. (2) **Memory.** The engine pins host memory unpredictably, so it has a reservation and no limit (deployment profiles plan section 5.5). The Python members need a hard limit, and one cgroup cannot be both. (3) **Image.** It is the CUDA user-space image (cuBLASLt, nvJPEG, up to 750 MB), scanned on its own; putting it into the Python image would put CUDA libraries into every scale container. (4) **Same shape as scale**, where the engine is its own pod. |
| **Rust roles in one binary (front plus engine)** | Rejected. `op_server` is `#![forbid(unsafe_code)]` and has no CUDA. Merging would load the CUDA driver into the front's address space and turn every engine fault into a front outage. It would also need a new edge in `CRATE_DEPENDENCIES` (`scripts/codegen/check_layering.py --crates`). Rust roles in one binary stay the plan for future Rust-only roles of `op-server` (`worker`, `periodic`, `migrate`), which run in the `api` container as members when they exist. |
| **postgres** | Durable state. It has its own entrypoint (`initdb`, runs as the postgres user), its own major-version upgrade path, `shm_size`, a memory limit and a backup-verify twin. A crash or OOM of the app must never stop the database mid-write. Immich, our closest peer, keeps Postgres separate too (deployment profiles plan section 3). |
| **valkey** | The broker, `noeviction`, with its own AOF persistence and a tight memory limit. It is an upstream image pinned by digest and scanned upstream. At 6 MiB, merging it gains nothing. |
| **cropwright**, **phone-upload** | Different images and tiers. Merging would put nginx or tusd into the Python image, a second concern for CVE scanning. A later option, not in this plan: the front serves Cropwright's static files (`tower-http`), which would retire the nginx container. |
| **GPU job images** | PyTorch and vLLM images of 8 GB or more. Each holds the card for a job. The home GPU sequencer (deployment profiles plan section 6.4) orders them. |

### 2.3 Risks of the combined container, and the answer to each

| Risk | Answer |
|---|---|
| **OOM blast radius.** One memory limit covers all members, and the kernel kills the process with the highest badness in the cgroup, which could be uvicorn or the front. | Each Celery member's run script raises its own `oom_score_adj` before `exec` (`+500` for `worker`, `+300` for `worker-fast` and the stream workers; the front and uvicorn stay at 0). Raising your own value needs no privilege, and `-1000` to `+1000` is the range ([proc_pid_oom_score_adj(5)](https://man7.org/linux/man-pages/man5/proc_pid_oom_score_adj.5.html)). A killed task child is retried by the existing recovery (acks late, the reaper). `memory.oom.group` defaults to 0, so the kernel kills one task, not the whole cgroup ([cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html)). **[U]** Whether the container runtime sets it to 1 is read inside the container in wave row E1-c. `--max-memory-per-child` keeps recycling task children as today. |
| **One member crash-loops.** | s6 restarts each longrun when it exits. A member that refuses its settings (retired variable, bad config) exits with the refusal code. Its `finish` script writes that code to `/run/s6-linux-init-container-results/exitcode` and calls `/run/s6/basedir/bin/halt`, so the container stops with a visible error instead of looping (s6-overlay README). `S6_BEHAVIOUR_IF_STAGE2_FAILS=2` stops the container when a service cannot come up. |
| **Health is one check per container.** | One `HEALTHCHECK`, `scripts/healthcheck/app_healthcheck.py`, is the AND of per-process checks: `s6-svstat` shows each enabled longrun up; the front answers `/` through to `api-py` (`op-server health --path /`); `celery_pool_healthcheck.py worker` and `worker-fast` pass (run in parallel, bounded); the beat schedule mtime is fresh. `./openprocessor status` prints each member's line. |
| **Restart one part.** CLAUDE.md asks for a restart of `api-py` after route edits and of a worker after task edits. | `./openprocessor restart api-py` (or `worker`) becomes `s6-svc -r /run/service/<member>` in the `api` container on the home layout. Only that member restarts. |
| **Shared secrets and mounts.** | This is the same trade the merged workers already made. SECURITY.md's existing paragraph is widened from "merged workers" to "the combined container". Scale keeps one container per secret. |
| **Front loses its read-only root.** | The target is `read_only: true` with `S6_READ_ONLY_ROOT=1` and tmpfs on `/run`, `/tmp` and the Prometheus folders. **[U]** If a Python member needs a writable path, it gets its own tmpfs, never a writable root. Lane L1 lists the paths. |

---

## 3. Inside the combined container

### 3.1 Members (s6-rc source definitions under `docker/app/s6-rc.d/`)

| Member | type | Command (same as the service it replaces) | `timeout-down` (ms) | Depends on |
|---|---|---|---|---|
| `front` | longrun | `op-server api` | 35000 | none |
| `api-py` | longrun | the uvicorn command of `api-py` in `docker-compose.yml` (`--timeout-graceful-shutdown=30`) | 35000 | none |
| `worker` | longrun | the `worker` command of today's `docker-compose.home.yml` | 210000 (`OP_STOP_GRACE_HOME`) | `front`, `api-py` |
| `worker-fast` | longrun | the `worker-fast` command | 60000 | `front`, `api-py` |
| `beat` | longrun | `celery -A src.tasks.app beat -s /run/beat/celerybeat-schedule` | 10000 | none |
| `curation-detection`, `curation-vlm` | longrun | `python -m scripts.curation.worker --continuous`, `... vlm_worker --continuous` | the compose values | `front`, `api-py` |
| `user` | bundle | every member above | | |

Notes on the table:

- **Shutdown order.** s6-rc stops services in reverse dependency order. The workers depend on `front`
  and `api-py`, so the workers stop first and finish their tasks while the loopback URLs
  (`OP_API_LOOPBACK_URL`, `OP_PHOTO_PATH_URL`) still answer. That is stricter than compose today.
- **Signals are unchanged.** No `down-signal` file means SIGTERM ([s6 servicedir](https://skarnet.org/software/s6/servicedir.html)).
  Each Celery member keeps `REMAP_SIGTERM=SIGQUIT` from its compose service, so a member behaves as it
  does today.
- **Tier-gated members.** A member whose tier is off has a run script that marks it down
  (`s6-svc -O`) and exits 0. The health check skips members that are marked down. The two curation
  members read `OP_TIERS`.
- **Compose stop time.** `stop_grace_period` of `api` is 260 s: the longest chain (210 s) plus the
  front and uvicorn drain (35 s) plus a margin. `tests/compose/test_graceful_shutdown_grace.py` gains
  the row.

### 3.2 Environment and mounts per member

Container-wide environment is the union of the replaced services' keys. **Keys with conflicting
values** are set in the member's run script, never container-wide. Known ones:

- `OP_SOURCE_ROOT`: `/data/keys` for the front, `/data/source` for Python;
- `PROMETHEUS_MULTIPROC_DIR`: a separate tmpfs folder per Python member;
- the front's `OP_API_LISTEN` and `OP_API_INTERNAL_LISTEN`.

Mounts are the union. Two different sources on one target is a failure.

**Red-first test** (`tests/compose/test_app_member_env.py`). It computes, from `docker-compose.yml`
and the home overlay, every key whose value differs between the replaced services, and every mount
target with two sources. It then asserts that each conflict is resolved in exactly one member run
script. It fails on today's tree, because there are no run scripts yet.

### 3.3 Logs

`S6_LOGGING=0`: every member writes to stdout and stderr, which is Docker's log stream (s6-overlay
README). There is no logger process. Each member's run script exports `OP_LOG_SOURCE=<member>`. The
structlog processors (`src/core/logging.py`, `configure_logging`) and the front's tracing JSON add it
as a field, so the interleaved lines stay attributable. `test_app_member_env.py` checks that the
variable is set in every run script.

### 3.4 Image

- **No new image.** The root `Dockerfile` target `api` (image `openprocessor`) gains:
  - the s6-overlay `noarch` and `x86_64` tarballs, pinned by version, sha256-checked in a build stage
    with the published `.sha256` files;
  - `op-server`, copied from the `docker/op-server/Dockerfile` build through a named build context
    (the `contracts_json` pattern already used), so the binary is compiled once;
  - `docker/app/s6-rc.d/`.
- **Entrypoint.** It is not changed. The home overlay sets `entrypoint: ["/init"]` and `init: false`,
  because s6-overlay must be PID 1 and Docker's `--init` would take that place. Scale containers keep
  their `command` and never start s6.
- **CVE scanning.** The `openprocessor` image grows by about 20 MB (s6 static binaries plus
  `op-server`). Trivy already scans it. `openprocessor-server` stays the slim front image of the scale
  layout, with a smaller attack surface on the published port. Both images carry the same binary from
  the same build. **Owner question 5.**
- **Budget.** `scripts/release/image_budgets.tsv` moves the `api` row by the measured growth only.
  `tests/compose/test_init_process.py` allows `init: false` only on a service whose entrypoint is
  `/init`.

---

## 4. Supervisor choice (sources read 10 Dec 2026)

| Option | Facts | Verdict |
|---|---|---|
| **s6-overlay v3** ([README](https://github.com/just-containers/s6-overlay/blob/master/README.md), latest `v3.2.3.2` of 16 Jul 2026, ISC licence in `COPYING`, about 4,600 stars, pushed Nov 2026) | Its own words: it "provides proper `PID 1` functionality". It runs oneshots and supervised longruns with dependencies (s6-rc) and restarts longruns automatically. `S6_BEHAVIOUR_IF_STAGE2_FAILS=2` stops the container. A `finish` script plus `halt` sets the container's exit code. `S6_LOGGING=0` means stdout and stderr. `S6_READ_ONLY_ROOT=1` is supported. Static binaries with published sha256 files. "As of version 3.2.3.2, s6-overlay has limited support for running as a user other than `root`": only `fix-attrs`, `logutil-service` and the syslogd emulation do not work, and we use none of them. Per-service `timeout-up`, `timeout-down`, `dependencies.d`, `down-signal` and `notification-fd` ([s6-rc-compile](https://skarnet.org/software/s6-rc/s6-rc-compile.html)). The shutdown defaults `S6_SERVICES_GRACETIME` and `S6_KILL_GRACETIME` are 3000 ms and must be raised. | **Recommended.** Mature, made for containers, covers every rule of this plan with no code of ours. |
| **Horust** ([repository](https://github.com/FedericoPonzi/Horust), `v0.1.14` of Aug 2026, MIT, about 300 stars) | Rust supervisor configured with TOML. Per-service restart strategy and backoff, health checks (HTTP, file, command), termination signal and wait, `start-after`, `die-if-failed`, `horustctl` status. Its README: "This should be considered Beta software." The README does not describe PID 1 reaping or running as non-root. | Second choice. Nicer per-service health checks, but beta, one maintainer, and unknowns on PID 1 and non-root. Re-check at the next release. |
| supervisord | Docker's own page names it ("Use a process manager like `supervisord`", "This is more involved") ([Docker docs](https://docs.docker.com/engine/containers/multi-service_container/)) | Not chosen: Python, a config dialect of its own, and no dependency ordering at shutdown. |
| `--init` (tini, `docker-init`) | Reaps zombies and forwards signals to **one** child (same Docker page) | Not a supervisor; stays on every single-process service. |
| A supervisor role in `op-server` | Would be hand-written process supervision | Rejected by the rule "never hand-roll what a maintained library does". |

Docker's page also says "It's best practice to separate areas of concern by using one service per
container". The scale layout keeps that rule. The home layout breaks it on purpose, and only for the
stateless processes of our own image (section 2.2).

---

## 5. How the installer selects the layout

The tiers mechanism is the wrong axis: tiers choose **features** (`OP_TIERS`, the 409
`project_tiers_off`). The footprint chooses **sizes**. The layout chooses **packaging**, so it gets a
new setting:

- `setup-openprocessor.sh --layout auto|home|scale`, written as `OP_LAYOUT` in `.env`.
- `src/config/footprint.py` gains the twin reader of `OP_LAYOUT`. It refuses an unknown value; a test
  keeps the bash and Python tables equal.
- **`auto` on a fresh install is `home`.** It is the right shape for any one machine, whatever its
  size. `scale` is chosen explicitly by an operator who wants one container per queue in compose (the
  Helm chart in `deploy/helm/openprocessor` is the multi-node form of scale and is not installed by
  this script). **Owner question 1.**
- **Valid pairs.**
  - `home` works with `tiny`, `small` and `standard`. `footprint.sh` gains the `standard` cells of the
    `OP_HOME_*` rows and a new `OP_HOME_APP_MEM_LIMIT` row, proposed as the sum of the members'
    limits, for example about 4.1 GiB on `tiny`.
  - `scale` needs `standard`. `tiny` or `small` with `scale` is refused with the usage exit code.
- **Upgrades and re-runs keep the installed shape.** An `.env` without `OP_LAYOUT`, which every
  v0.7.0 install has, gets `home` when `OP_FOOTPRINT` is `tiny` or `small`, else `scale`. That is
  exactly what runs today. The installer prints one line saying `--layout home` would cut the
  container count. **Owner question 2.** The in-place `.env` upgrade of `d6d5f2a8ae` is where this is
  written.
- **One selector of files.** `scripts/lib/compose_files.sh`: `compose_home_footprint` becomes
  `compose_home_layout`, which reads `OP_LAYOUT`. The home overlays (`docker-compose.home.yml`,
  `-home-data-dir`, `-home-backup-nas`) follow it. On a checkout, a new `docker-compose.home-dev.yml`
  mounts `./src` and `./scripts` into the combined `api`, so hot reload keeps working.
- **One name for the Python service.** About 28 call sites in `openprocessor`, `scripts/lib/*.sh` and
  `setup-openprocessor.sh` address `api-py` by service name, for example `dc exec -T api-py ...`. A
  helper `compose_python_service DIR` (`compose_files.sh`) prints `api` on home and `api-py` on scale,
  and every site calls it. A test greps that no literal `exec`, `run` or `restart` of `api-py` is left
  outside the helper.
- **The printed plan** gets a `LAYOUT` line, for example
  `LAYOUT home: 5 containers (api runs front, api-py, worker, worker-fast, beat)`.
  `./openprocessor config show` prints the same line.

---

## 6. Migration between layouts

`./openprocessor layout [show|set home|scale]` is a new subcommand in `scripts/lib/cli_layout.sh`,
sourced by `cli_core.sh`. It runs these steps:

1. **Refuse while work runs.** It refuses while a job holds a GPU claim, like `footprint set`. It
   also refuses while any job is `running`, unless `--wait` is given; `--wait` polls the jobs table
   with a bound of `--timeout`, default 30 min.
2. **Check the target pair** (section 5).
3. **Stop and remove the old layout's app services by name**, with their grace periods:
   - home to scale: `api`;
   - scale to home: `api`, `api-py`, `jobs-beat` and the one-queue workers.

   `docker compose up` does not stop a running service whose profile became inactive, so this step is
   explicit.
4. **Write `OP_LAYOUT`**, then `up -d` with the new file list, then wait for `/ready` through
   `scripts/lib/api_ready.sh`.

There is no data step. Volumes, bind mounts, the database and the Valkey AOF are the same in both
layouts. A message delivered and not acked is redelivered after the visibility timeout, and the reaper
handles abandoned jobs as today. Rollback is `layout set` back. The same code runs on the installer's
`--layout` change during a re-run.

---

## 7. End-to-end test plan (release images, both layouts)

**Where it runs.** On the integration branch after every lane of section 8 is merged, as **one wave**.
Each install uses:

- release-candidate images from `make release-dry-run`, built once;
- an isolated install directory and its own `-p` name;
- a non-default `--port-base`;
- GPU 0 or 2 only, under `oplock.sh`, with no other GPU job in the same window.

**Reused, not duplicated.**

- `scripts/release/acceptance_run.sh` is the end-to-end gate. Its full phase list runs **once per
  layout**, which replaces the single acceptance run the checklist already requires.
- The footprint harness (`scripts/bench/footprint/run.py`, `gate.py`) measures on the same home
  install, which is the deployment profiles plan's lane 10 measurement, so no separate install is
  made for it.
- Upgrades run only the `installer_upgrade` phase plus the library phases, not the full list again.

**New pieces.**

- `acceptance_run.sh` gains a `layout` phase (optional, required with `--layout`). It asserts the
  container set and runs the supervision checks E1-c and E1-d.
- `acceptance_run.sh` gains `--layout home|scale`, passed to the installer.
- `acceptance_run.sh` gains an optional `video` phase (section 7, video), required when the `video`
  tier is installed.

| Row | Install | Runs | Proves |
|---|---|---|---|
| E1-a | fresh, `--layout home --footprint small`, ballast leaves 12 GiB free (`scripts/bench/vram_ballast.py`) | full `acceptance_run.sh` (all required phases, `library_ingest`, `installer_rerun`) | every feature works with front, API, workers and beat in one container |
| E1-b | same install | `scripts/bench/footprint/run.py` and `gate.py` with the `small` bars, plus `always_on_containers <= 6` | container count, stack RAM at rest and peak (not worse than the split home bars), VRAM, UI p95, beat tick lag, Valkey peak |
| E1-c | same install | `layout` phase: SIGKILL one member (`docker compose -p <name> exec api s6-svc -k /run/service/worker`, then the same for `front`); then a forced OOM of a `worker` child (a test task under a lowered `OP_HOME_MAX_MEMORY_PER_CHILD_KB`, never the person's data); read `memory.oom.group` | s6 restarts only the killed member; the front keeps answering `/live`; health returns to healthy; the OOM kills a worker child, not uvicorn or the front |
| E1-d | same install | `layout` phase: start a long job (a library scan of the public set), `docker compose -p <name> stop api`, then `up` | workers stop first and the job finishes or is redelivered **once**; container exit code 0; stop time under `stop_grace_period`; no `SIGKILL` in the log |
| E2 | fresh, `--layout scale --footprint standard`, GPU 2 | full `acceptance_run.sh` | the split layout on the same images: every queue has its own worker, the front is the `openprocessor-server` image |
| E3 | v0.7.0 release install, `--footprint tiny` (home overlay with two workers), 200 public photos ingested, then the v0.8.0 installer with `--upgrade` | `installer_upgrade` phase, then `health`, `library_ingest`, `detect_embed` | the `.env` upgrade in place, `OP_LAYOUT=home` derived, the combined container takes over, old `worker` and `worker-fast` removed, photos still findable, no re-ingest |
| E4 | v0.7.0 release install, `--footprint standard`, then the v0.8.0 upgrade | same phases as E3 | `OP_LAYOUT=scale` derived, Triton container removed, no orphan, data intact |
| E5 | E1's install after E1-d | `layout set scale`, then `health` and `library_ingest`; `layout set home`, then the same two phases | migration both ways with no data step and no leftover container (`docker ps` filtered by the project label) |
| E6 | the owner's Windows laptop (deployment profiles plan lane 11), `--layout home --footprint tiny` | as that lane says | unchanged; it now runs the combined container |

**Video.**

- **Before the video gate**, the `video` tier adds `video-engine-0` to both layouts. E1-a and E2 each
  run with `--tiers ...,video` and the new `video` phase of L4 (one public clip of video set V
  registered, analysed, its tracks and stills read back). The acceptance run has no video phase today.
  No DeepStream figure is recorded.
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

Every brief also says to read the official docs listed in section 4 and the Compose merge and profiles
pages, and to cite them in the commit.

| # | Lane | Files | Red-first tests | Done when |
|---|---|---|---|---|
| L1 | **s6 in the main image** | `Dockerfile` (target `api`: s6 build stage with version pin and sha256 check; `COPY --from` the `op-server` build through a named context); `docker/app/s6-rc.d/{front,api-py,worker,worker-fast,beat,curation-detection,curation-vlm}/{type,run,finish,timeout-down,dependencies.d/}` and `user/contents.d/`; `scripts/healthcheck/app_healthcheck.py`; `src/core/logging.py` (the `OP_LOG_SOURCE` field); `engine/crates/op_server` (the same field in the tracing JSON); `scripts/release/image_budgets.tsv`; `scripts/lib/image_keys.sh` (build order); `ATTRIBUTION.md` (s6-overlay, ISC) | `tests/compose/test_app_supervision.py`: every member has `type`, an `exec` run script, a `timeout-down` at least its compose grace, workers depend on `front` and `api-py`, finish scripts propagate the refusal code. `tests/test_dockerfile_hygiene.py`: the s6 tarballs are checksum-verified and `USER appuser` stays last. `tests/healthcheck/test_app_healthcheck.py` with fake `s6-svstat` output: one member down means unhealthy, a member marked down by its tier is skipped | hooks green; the image builds locally and `docker run --rm --entrypoint /init <image> true` exits 0 as `appuser` (the coordinator builds); the budget row is moved by the measured growth only |
| L2 | **Home overlay rewrite** | `docker-compose.home.yml`: the combined `api` service (image `OP_API_IMAGE`, `entrypoint: ["/init"]`, `init: false`, aliases `op-api` and `api-py`, port 4603, `stop_grace_period: 260s`, `OP_HOME_APP_MEM_LIMIT`, GPU `device_ids` from the installer's deduplicated `OP_APP_GPU_IDS`, tmpfs `/run`, `/tmp` and the Prometheus folders, the union of mounts and secrets, the health check of L1); `api-py`, `jobs-beat`, `curation-detection-worker` and `curation-vlm-worker` move into the profile `split-app`; delete the `worker` and `worker-fast` services; `depends_on: !override` on every service that named a moved one; `docker-compose.home-data-dir.yml`, `docker-compose.home-backup-nas.yml` and new `docker-compose.home-dev.yml` retarget to `api` | `tests/compose/test_home_overlay.py` rewritten: every queue of `TaskQueues.ALL` with an active profile is consumed exactly once across the s6 members' `-Q` lists; no started service depends on a profiled one (parse of `docker compose config`); aliases present; the limit is set. `tests/compose/test_app_member_env.py` (section 3.2). `tests/compose/test_init_process.py` and `test_graceful_shutdown_grace.py` gain the new rows | `docker compose -f docker-compose.yml -f docker-compose.home.yml config` parses with no warning; the offline compose tests are green |
| L3 | **Installer and CLI** | `setup-openprocessor.sh` (`--layout`, `auto`, the valid pairs, the v0.7.0 derivation, the `LAYOUT` line, `OP_APP_GPU_IDS`); `scripts/lib/footprint.sh` and `src/config/footprint.py` (`OP_LAYOUT`, the standard-home cells, `OP_HOME_APP_MEM_LIMIT`); `scripts/lib/compose_files.sh` (`compose_home_layout`, `compose_python_service`); the roughly 28 `api-py` sites; `scripts/lib/cli_layout.sh` (new), `cli_core.sh`, `openprocessor` (`layout`; `restart <member>` through `s6-svc -r`; `status` member lines); `env.template` | `tests/installer/test_compose_file_list.py` (file list by layout, not footprint); `tests/installer/test_footprint_choice.py` (refused pairs exit with the usage code); `tests/installer/test_env_upgrade.py` (a v0.7.0 `.env` gets the derived layout); new `tests/installer/test_cli_layout.py` (refusals, the stop list per direction, the rollback); `tests/test_footprint_tables.py` (bash equals Python); a grep test for literal `api-py` exec, run or restart | installer `--dry-run` on this host prints both layouts' plans with no container started |
| L4 | **Acceptance additions** | `scripts/release/acceptance_run.sh` (`--layout`), `acceptance_phases.sh` (`layout` phase: container set, E1-c, E1-d), `acceptance_phases_library.sh` (`video` phase: one public clip, analysis, tracks, stills), `acceptance_lib.sh`; `scripts/bench/footprint/gate.py` (`always_on_containers` read by layout); `scripts/bench/footprint_bars.tsv` (rows per layout) | `tests/release/test_acceptance_run.py` and `test_acceptance_library_phases.py`: both phases are registered, optional unless `--layout` or the `video` tier, and they only address `-p <name>`; `tests/bench/test_footprint_*.py` for the count by layout | `bash -n` and shellcheck clean; unit tests green; the live phases are listed as pending the wave |
| L5 | **Docs** | `INSTALLATION.md` (a "Layouts: home and scale" section beside "Library, projects, or both"), `docs-site/docs/deployment/` (homelab page; `kubernetes.mdx` says scale), `docs/ARCHITECTURE.md`, `SECURITY.md` (the combined-container paragraph), `CLAUDE.md` (services table and the restart notes), `CHANGELOG.md`, `docs/releases/RELEASE_CHECKLIST.md` (the section 7 matrix replaces the single acceptance run) | `scripts/docs/check_docs_vs_code.py` | the docs checker and naming-leak scan are green |
| W | **Wave** (coordinator) | section 7, rows E1 to E5, then the `--all-files` pre-commit and pre-push on the merged tree | | every row passes; reds go back to one lane as code work; the bars measured in E1-b replace the proposed values (numbers only) |
| L6 | **After the video gate** (owned by the DeepStream deletion lane, phase 7) | delete `video-engine-0`/`1` from `docker-compose.yml` and from the installer's `video` tier (the EULA prompt goes); `OP_VIDEO_ENGINE_URLS` points at the frame engine; the home `OFF` line and the docs; rerun only the video phases of E1-a and E2 | `tests/compose/` asserts that no DeepStream service or image key is left | video phases pass on both layouts with the frame engine alone |

**Order and dependencies.** L1, then L2 (it needs L1's members and health check). L3 can be written
beside L2 but merges after it. L4 and L5 run beside L2 and L3. The wave comes after L1 to L5 are
merged. L6 waits for the video gate and never blocks the wave. Nothing here waits on the deployment
profiles plan's lane 10: its measurement is row E1-b.

**Gates every lane names.** Python: ruff, mypy, bandit. Shell: shellcheck, shfmt. Docker: hadolint,
the image-policy tests. Rust (L1's log field): the `cargo` hooks scoped to `engine/`. Plus the
`scripts/codegen/` ratchets and `scripts/codegen/check_naming_leaks.py`.

---

## 9. Risks and what is deliberately not done

- **Not done:** merging Postgres, Valkey, the frame engine, Cropwright or the GPU job images into the
  combined container (section 2.2); a CPU-only mode; RAM claims beyond what E1-b measures.
- **s6-overlay is a new runtime dependency.** It is pinned and checksum-verified, under the ISC
  licence. Horust is the named alternative.
- **Unknowns [U] resolved by the wave:**
  - `memory.oom.group` inside the container (E1-c);
  - the writable paths under a read-only root (L1, E1-a);
  - Docker's handling of a repeated device id (L3 deduplicates it in any case).
- **Two shapes of the same app.** Every lane keeps the task routes and queue names identical. The
  compose test of L2 proves each queue has exactly one consumer per layout.

---

## 10. Owner questions (recommendation first)

1. **Default for a fresh install:** `home` on every one-machine install, `scale` only by flag?
   *Recommended: yes.*
2. **v0.7.0 upgrades:** keep their shape (`standard` stays split as `scale`) and print a hint, rather
   than moving them to `home` on upgrade? *Recommended: keep the shape; the user runs `layout set home`.*
3. **Supervisor:** s6-overlay v3 (ISC, mature), with Horust as the fallback? *Recommended: s6-overlay.*
4. **`phone-upload` on home:** make it opt-in (on only when phone backup is turned on), giving 5
   containers instead of 6? *Recommended: keep it on for 0.8.0 (18 MiB) and decide with the phone app
   release.*
5. **The main image carries `op-server` and s6** (about +20 MB), so a home install pulls one image
   fewer, while scale keeps the slim server image for the published front? *Recommended: yes.*
6. **The cloud single box** (deployment profiles plan section 9) uses the `home` layout? *Recommended:
   yes; `scale` is for operators running more than one machine.*
