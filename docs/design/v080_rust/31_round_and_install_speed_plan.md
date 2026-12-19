# Plan 31: speed of the release round and of an install

Status: **plan only, nothing built.** Written 19 Dec 2026 by a read-only audit lane, against the round
folders `artifacts_local/rounds/v080-RR11`, `-RR12`, `-RR13` (RR14 was running and was only read) and the
code of `int/v080` at `5f7b6cb60f`. No code, test, Docker, GPU or install was run. The test round itself is
plan [20_test_integrity_plan.md](20_test_integrity_plan.md) section 5; the offline and database tiers were
sped up by plan [27_test_suite_efficiency_plan.md](27_test_suite_efficiency_plan.md) (built), whose open
question OQ-3 (seed age) this plan does not reopen; the installer's process count is plan
[28_installer_process_count_plan.md](28_installer_process_count_plan.md).

Marks, as in plan 27: **[M]** measured in a round folder named in the row (step lines `== <label> <utc>`,
`status.tsv`, file mtimes, `load.tsv`, JUnit); **[E]** read in the code or computed from [M] numbers;
**[U]** unknown until the step named in the row measures it.

## 0. The user's job, the ask, the result

An existing detector finds the objects; the user labels them in their own classes, cluster by cluster, and
trains a model. The round is the proof that every change keeps that working; an install is the user's first
hour. A round that takes 5 to 10 hours runs less often and holds every fix back; an install whose steps
print no time cannot be made faster because nobody can see where it goes.

Two problems, kept apart:

- **A. The round on this host** (`scripts/test/round.sh`). Measured: RR11 610 min (10 h 10), RR12 293 min,
  RR13 328 min [M]. 52 % of RR13 is phase 3 (installs and the tiers on them); 22 % is phase 0 (builds).
  Phases run strictly one after the other; within phase 3 everything is serial although the two installs sit
  on different cards.
- **B. A user's fresh install** (`setup-openprocessor.sh`). It prints no step times; only the model groups
  record seconds (`.install/groups.tsv`). Measured on this host: a 0.8.0 install with images and a warm model
  cache 12.5 min; the TensorRT re-run 38.5 min of which the engine group is 32 min (1,923 s); the 0.7.0
  install 47 to 54 min, 32 min of it engine builds and 19 min a VLM health wait that could only fail [M].

**Top five changes** (section 3 and 4 give all of them):

| # | Change | Saves (RR13-like round) | Kind |
|---|---|---|---|
| A6 | The two installs in parallel (0.7.0 on GPU 0, fresh on GPU 2) instead of one after the other | 55 min [E from M] | harness, safe quick win |
| A7 | A dependency scheduler: a track starts when its own builds, cores and card are free, not when the whole previous phase ends | 40 to 55 min more [E] | harness, needs more |
| A1+A2+A3 | Phase 0: Trivy only on the final build, OS refresh pinned for rounds, nextest archives and the two engine sets built beside the images | 29 min every round, 45 to 85 min on a first-of-day or engine-rebuild round [M] | harness, safe quick wins |
| A10 | Cache the prepared ONNX and the AutoCast FP16 graph of each model in the model cache (the existing `onnx_cache` pattern) | 20 to 23 min of `install-trt`; 30 to 50 min of an engine-rebuild round; the same for a user's re-run | product (export image), needs more |
| B1 | Per-step timings in the installer (`.install/timings.tsv` and a summary table) | 0 min by itself; it is what lets B2 to B6 be measured | installer output, quick win |

**Round after the changes** (section 5): quick wins only 236 min (RR13 328); with the scheduler 180 min; with
the ONNX cache 158 min; with CI accepted as the proof of the CPU tiers (owner decision, A13) and the image
build tidy (A12) about 120 min. **User install after B1 to B7:** rust executor on a new machine about 25 to
35 min [E/U]; TensorRT executor first install about 45 to 55 min, a re-run or repair 15 min instead of 38 [E].

## 1. Measured timelines

### 1.1 Round RR13 (head `cc31220db4`, the tiers of `RR14.tiers` plus fe-e2e, install-trt, py-install-cli) [M]

| Phase | UTC | Minutes | What bounds it |
|---|---|---|---|
| preflight | 07:48 | < 0.2 | |
| 0 builds | 07:48:24 to 09:00:55 | **72.5** | serial chain below |
| 1 CPU tracks + GPU 0 | 09:00:56 to 09:41:35 | **40.7** | `py-db` 40.7, `rust-gpu-device` 39.5 |
| 2 stacks | 09:41:36 to 10:24:04 | **42.5** | `py-live-serial` 37.1 |
| 3 installs and their tiers | 10:24:05 to 13:16:27 | **172.4** | everything serial |
| 4 verdict, cleanup (+ the coordinator's apply stage later) | 13:16 to 13:21 | ~3 | |
| **Total** | | **~328 (5 h 28)** | |

Phase 0, serial in `track_build` (`scripts/test/lib/round_build.sh`):

| Item | Minutes | Note |
|---|---|---|
| images: build + audit + size budgets (`build_and_publish.sh --dry-run`) | 39.7 | 10 images one after the other; BuildKit `DONE` steps sum to 21 min; Rust compiled five times (op-server in the api image 325 s and again in the server image 245 s, frame engine 257 s, op-print 105 s, segmenter 87 s), all with a forced rebuild of the workspace crates (`find /repo ... -exec touch`) |
| images: Trivy gate + report (20 scans) | 17.0 | 08:28:07 to 08:45:05; the export image's gate scan alone 5 min; the report scans hit the cache (seconds) |
| test images | 0.6 | |
| engines card 0, then card 1 | 1.6 + 1.5 | current already; in RR11 (schema change) **60 + 59 min, serial, on two different cards** |
| nextest archive cpu, then gpu (release, all device features) | 2.5 + 9.6 | host cargo with sccache; independent of the images |

Phase 1 tracks (cores per `TRACK_CORES` in `round_core.sh`): cpu-a `py-offline` 19.6; cpu-b `py-db` 40.7;
cpu-c `precommit` 20.4 then `rust-host` 5.5 then `release-checks` 0.2; cpu-d `fe-e2e` 17.3; gpu0
`rust-gpu-device` 39.5. Cores 0-15 sit idle from minute 20, 38-47 from minute 17, 26-37 from minute 26.

Phase 2: both stacks up in 2 to 2.5 min; stack-gpu tiers (`py-gpu` 2.4, `rust-stack` 0.6, `py-export` 2.0)
done after 6 min; stack-live `py-live` 2.8 then `py-live-serial` 37.1.

Phase 3, one track (`track_inst` in `round_install.sh`):

| Stage or tier | Minutes | Card |
|---|---|---|
| installs-v070 (0.7.0 installer, `--prepare-only`) | **54.5** (failed: VLM not serving) | 0 |
| installs-fresh (0.8.0, rust executor) + owner key | 12.6 | 2 |
| acceptance | 19.0 (`layout` 7.5, `bakeoff` 2.6, `dataset_import` 1.8, `library_ingest` 1.4) | 2 |
| installs-fresh-seed | 15.3, of which `check` **10.0** = the whole `--wait 600` on gaps that can never fill | 2 |
| fe-live-writes, fe-live, fe-passkeys, fe-ui-acceptance prepare | 1.4, 10.4, 1.0, 5.0 | 2 |
| acceptance-upgrade | NOT RUN (the 0.7.0 install was not up) | 0 |
| example-wheel (installer re-run + wheel example) | 11.5 | 2 |
| install-trt (installer re-run, TensorRT executor) | **38.5** | 2 |
| py-install-cli | 1.5 | 2 |

Shares of RR13: builds 72.5 (22 %), phase-1 CPU and GPU-0 tiers 40.7 (12 %), stacks 42.5 (13 %), installs
proper (0.7.0, fresh, TensorRT re-run) 105.6 (32 %), acceptance + seed + wheel example 45.8 (14 %), browser
tiers 17.8 (5 %).

### 1.2 RR12 and RR11 [M]

| Phase | RR12 (`4c2a269a`) | RR11 |
|---|---|---|
| 0 builds | 81.8: images 63.8 (first round of a UTC day: `OS_PACKAGES_REFRESH` changed, every apt layer and all above rebuilt, BuildKit `DONE` sum 42 min, Trivy 17 min), archives 14.2, engines 3.6 | **151.3**: images 16.6 (same day, warm, Trivy 7 s), engines **60 + 59 serial**, archives 15.7 |
| 1 | 51.3 (`py-db`) | 60 (`py-db` 55, then `native-parity-real` after `rust-gpu-device`) |
| 2 | 16.0 (stack-gpu only) | 62 (`py-live-serial` 41, `py-differential` 8, s3 stack 6) |
| 3 | 144: v070 46.8 (ok), fresh 13.8, acceptance 18.4, seed 3.8 (failed fast), browser 1.8, acceptance-upgrade 8.4, example-wheel 10.5, install-trt 37.2, py-install-cli 1.7 | 337: v070 failed at once, fresh 18.3, **acceptance 240 (killed at its 4 h bound: `teardown` hung 90 min)**, example-wheel 9.9, install-trt 67.5 (failed) |
| Total | **293 (4 h 53)** | **610 (10 h 10)** |

### 1.3 Idle capacity (RR12 `load.tsv`, 48 cores, GPU 0/2 A6000, GPU 1 3080 Ti) [M]

| Phase | Load mean / p90 / max | GPU 0 / 1 / 2 busy (> 1 GB) | RAM max |
|---|---|---|---|
| 0 builds, 82 min | 16 / 45 / 59 | 0 / 0 / 0 % | 62 GB |
| 1, 51 min | 52 / 74 / 94 | 61 / 0 / 0 % | 260 GB |
| 2, 16 min | 37 / 59 / 68 | 44 / 94 / 0 % | 66 GB |
| 3, 144 min | 21 / 45 / 66 | 99 / 0 / 42 % | 129 GB |

The host is two-thirds idle through phase 0 and phase 3; GPU 2 is idle for 3 h of a 4 h 53 round, GPU 1 for
4 h 37. Other sessions share the cards (the installer warned "GPU 0: 17 % of its VRAM is already in use by
other processes"; OpenTranscribe books GPU 1 and 2 over relay), so every card this plan uses is booked
through the host-coord relay first.

### 1.4 The installs, step by step [M]

0.7.0 install in RR13 (`inst/v070`, file mtimes, local time = UTC-5, `groups.tsv` seconds):

| Step | Minutes |
|---|---|
| release, preflight, GPUs | 0.8 |
| base weights | 0.1 |
| yolo (ONNX export 1, trtexec 6) | 7.0 |
| faces (4 engines) | 4.8 |
| ocr | 4.5 |
| identity text detector + reader | 3.5 |
| pe (two 1.27 GB ONNX exports, three engines) | 11.7 |
| VLM weights (Qwen3-VL-4B into the install's own cache) | 3.4 |
| start, health: API ready, then the VLM wait (`wait_http .../health 1200`), which ran its full 20 min and failed | 18.8 |
| **Total** | **54.5** |

Every round rebuilds the same 0.7.0 engines for the same card, because the install folder is new each
round ("engine stamp is stale (no build stamp)").

0.8.0 fresh install in RR13 (rust executor, images present, `OP_R3_MODEL_CACHE` warm): release + preflight
0.6, weights converted into `model.safetensors` + `model.json` 6.0 (PE image, crop and text 4.3 of it),
start + health 5.9 [M].

0.8.0 TensorRT re-run (`install-trt`, `.install/logs/engines_build.log`): installer before the engine group
3.6; engine group 32.0: arcface + OCR 1.6, **PE crop: ONNX export 3.0 + AutoCast reference pass and FP16
conversion 7.1**, PE crop engines 0.9, **PE image: ONNX export 3.7 + AutoCast 8.8**, PE image engines 1.2,
the remaining nine engines 4.3 (each TensorRT build 2 to 13 s on a warm timing cache); start + health 2.9.
So 22.6 of the 32 minutes is card-independent graph preparation that is thrown away after every run
(`PreparedCache` in `export/trt/build_engines.py` lives in a temporary folder) [M+E].

## 2. Findings

### 2.1 Round (A)

| Id | Finding | Evidence |
|---|---|---|
| FA1 | The phases are a barrier: phase 2 waits for the slowest phase-1 track, phase 3 for phase 2, though phase 2 needs only GPU 1 and its own cores and phase 3 only GPU 0 and GPU 2 | `round.sh` `run_phase` waits every track of the phase; 1.1, 1.3 |
| FA2 | Phase 3 runs the 0.7.0 install, then the fresh install, then all tiers, on one track, though they use different cards (`V070_GPU=0`, `INST_GPU=2`) and different compose projects and ports | `round_install.sh` `track_inst`; RR13 54.5 + 12.6 serial |
| FA3 | The 0.7.0 install is rebuilt from nothing each round: 32 min of engines for a frozen release on the same card, plus the VLM download | 1.4 |
| FA4 | Trivy scans every image every round (17 min in RR12 and RR13) though the owner's rule is one CVE scan at the end, and its result is not read by any tier or the verdict | `round_build.sh` `build_images` passes no `--no-scan`; `rg trivy scripts/dev` finds nothing |
| FA5 | `OS_PACKAGES_REFRESH` defaults to today's UTC date, so the first round of each day rebuilds every apt layer and every layer above it, and Trivy re-analyses them (RR12 images 63.8 min against RR11 16.6) | `build_and_publish.sh` line 200 |
| FA6 | The nextest archives (12 min) wait for the images though they share nothing with them; the engine sets of card 0 and card 1 are built one after the other (RR11: 60 + 59 min) | `track_build` loops `BUILD_ITEMS` serially |
| FA7 | The op-server binary is compiled twice per round (api image stage `op-server-build` and the server image), and all ten images are built one after the other on a host whose load stays at 16 | `Dockerfile` line 683, `docker/op-server/Dockerfile` line 59, `build_and_publish.sh` main loop |
| FA8 | `rust-gpu-device` spends 18 of its 39.5 min on four timing tables (`permodel_timing_device`: `pe_image_336` 441 s, `pe_crop_224` 401 s, `yolo_detector` 137 s, `arcface` 102 s) that assert answers, not times; each row samples until `OP_PERMODEL_BUDGET_MS` (default 20,000) is spent | JUnit RR13; `engine/crates/frame_engine/tests/permodel_timing_device.rs` lines 461-486 |
| FA9 | The seed `check` waits its full 600 s on gaps no wait can fill ("no id source is defined", "has no share link") | RR13 `installs-fresh-seed.log`; `round_seed.py check --wait 600` |
| FA10 | `install-trt` and the engine sets redo 22.6 min of card-independent ONNX export and AutoCast per model each run | 1.4 |
| FA11 | A single-tier re-run (`--only py-gpu`) rebuilds all ten images, scans them and (on a new day) refreshes the OS layers: 30 to 80 min before one 3-minute tier | `needed_items` maps `images` to every image |
| FA12 | `py-live-serial` (37 min) is serial by design (tests that kill workers, pause the database, restart the engine); the waits are product timeouts (reaper tick 10 s, interrupt within 80 s, bulk-run backoff) | `tests/live/test_job_recovery_real_handlers.py`, `test_live_engine_unavailable.py` |
| FA13 | `py-db` (40.7 min, the phase-1 floor) is bound by cold seed builds: its slowest tests are seed builds of 400 to 530 s (`test_erasure_site_plans`, `test_core_people_plans`); plan 27 owns this | JUnit RR13 |
| FA14 | CI already runs the offline suite (4 shards), the db tier (8 shards), pre-commit, native and frontend jobs on every push to `int/**`; the round runs the same tiers again on the host | `.github/workflows/ci.yml` lines 3-8, 89, 175 |
| FA15 | Docker's data root is on a RAID of rotating disks; every image export, container start and install database commit goes there. the NVMe data disk has 269 GB free (85 % used), so moving the data root is not possible; the round's installs could put their database on NVMe with the installer's own `--data-dir` | `/etc/docker/daemon.json`; installer warning in every install log |
| FA16 | RR11's acceptance ran 240 min into its bound because `teardown` hung 90 min; a hang costs its whole bound | RR11 `acceptance.json` |
| FA17 | The round cleans its cargo target dir at the end (`phase4` `cargo clean`), so every round compiles the archives again (sccache keeps the dependency crates; the release archive still takes 9.6 min) | `round.sh` `phase4`; owner rule on build caches |

### 2.2 Installer (B)

| Id | Finding | Evidence |
|---|---|---|
| FB1 | `log_step` prints a heading only; no step has a time. Only `model_setup` writes per-group seconds (`MODEL_SETUP_GROUPS_FILE`, `.install/groups.tsv`), and a re-run overwrites it | `setup-openprocessor.sh` line 138; `scripts/lib/model_setup.sh` header |
| FB2 | `pull_images` pulls the missing images one `docker pull` at a time | `setup-openprocessor.sh` `pull_images` (line 3132) |
| FB3 | The model groups run one after the other and each downloads with one stream (`export/source_fetch.py`, resumable, SHA-checked: good) only after the export image (about 15 GB with its ml and api parents, `scripts/release/image_budgets.tsv`) is pulled | `model_setup.sh`, `image_budgets.tsv` |
| FB4 | The VLM weights are downloaded by vLLM at its first start, inside the health wait (`wait_http .../health 1200`): on a slow link the wait can expire before a 10+ GB model arrives, and nothing overlaps that download with the model groups | `run_health` line 3432; `scripts/lib/vlm_switch.sh` line 230 |
| FB5 | `wait_http` polls a URL every 5 s until its bound and never looks at the container: a VLM, segmenter or API that exited is waited for 20, 10 or 60 min | `scripts/lib/api_ready.sh` line 155 (`api_ready_wait` already fails fast on a model that cannot load) |
| FB6 | The engine group prepares and AutoCasts each model again on every run (FA10) and does the CPU-bound ONNX export of model N+1 only after model N's engines are built | `export/trt/build_engines.py` `build_one`, `PreparedCache` |
| FB7 | The vLLM compile cache (`/root/.cache/vllm`, the default `VLLM_CACHE_ROOT`) is not mounted, so every recreate of the `vlm` container compiles again; only `/root/.cache/huggingface` is mounted | `docker-compose.yml` `vlm` (line 3026) |
| FB8 | Resume already works: present images are skipped, a group whose weights are installed takes 5 s, a current engine is kept (`engine_key.verdict`) | RR13 `groups.tsv` of the re-run |

## 3. Changes for A, the round, ranked

Kinds: **QW** = safe quick win (harness or config only, no product behaviour change, offline test under 30
min); **H** = harness, needs more; **P** = product or release-script change. **Now** = helps this release's
remaining work (single-tier fix re-runs, the final install, speed runs); **Later** = after 0.8.0 (scope
freeze: a P item goes in only if the coordinator classes it as a fix).

### A1. Trivy only on the final release build (QW, Now)

- Change: `scripts/test/lib/round_build.sh` `build_images` passes `--no-scan` (it exists, dry-run only)
  unless the round is the release build (`--final` flag of `round.sh` or `OP_R3_SCAN=1` in the inputs file);
  `round_preflight.sh` needs `trivy` only then (`pf_needed '^images$' && pf_tool trivy`).
- Saves: 17 min a round when layers changed (RR12, RR13), 0 when warm (RR11) [M].
- Risk: a CVE is seen only at the final build; that is the owner's rule ("CVE scan only at the end").
- Test: `tests/scripts/test_round_sh.py` dry-run case: the build line carries `--no-scan` without the flag and
  not with it; `tests/scripts/test_round_real.py` keeps its fake `trivy` for the final case. Round shows: no
  `scanning` line in `build-images.log`, phase 0 shorter by the Trivy window.

### A2. Pin the OS refresh value for rounds (QW, Now)

- Change: `build_images` passes `--os-refresh "$(input_value OP_R3_OS_REFRESH)"` when the input is set
  (`scripts/test/test_inputs.env.example` documents it; the coordinator sets it once per release window and
  the final build uses today's date, as the release does).
- Saves: the apt-layer rebuild of the first round each UTC day: RR12 images 63.8 min vs RR11 16.6 [M];
  about 20 to 45 min on such a round, about 10 to 15 min averaged over 2 to 3 rounds a day [E].
- Risk: rounds test images whose OS packages are up to a week old; the final build refreshes them.
- Test: dry-run case asserts `--os-refresh VALUE` from the inputs file. Round shows `OS_PACKAGES_REFRESH=<pinned>`
  in line 4 of `build-images.log` and the apt steps `CACHED`.

### A3. Phase 0 side by side (QW, Now)

- Change: `track_build` runs `archive-cpu` then `archive-gpu` in a background subshell started before
  `images`, and after `images` + `test-images` runs `engines-0` and `engines-1` as two background jobs (two
  cards, two `docker run`s); it `wait`s all pids (each item already writes its own `build-<item>.log` and
  `.built/<item>` marker, so nothing is shared). The two cargo jobs keep `CARGO_BUILD_JOBS` at 16 so the
  image build's Rust stages are not starved (host load in phase 0 is 16 of 48 [M]).
- Saves: 12.1 min every round (archives hidden behind the 40-min image build) [M]; 59 min in a round where
  the engines rebuild (RR11) [M].
- Risk: low; the dry-run "a command line appears twice" check still holds (each command once).
- Test: `test_round_sh.py` dry run lists the same commands; a new case checks that `archive-*` start before
  `images` ends (order of the `[build]` lines with a fake `docker` that sleeps). Round shows overlapping
  `== archive-gpu` and `== build-and-audit` timestamps.

### A4. A smaller sample budget for the timing tables (QW, Now)

- Change: `tier_rust_gpu_device` (`round_stacks.sh`) exports `OP_PERMODEL_BUDGET_MS=2000` to
  `gpu_device_tests.sh` (round only; a speed run keeps the 20 s default). Each row still takes at least 5
  samples (`permodel_timing_device.rs` line 478) and every assertion is unchanged.
- Saves: the four tables fall from 1,081 s to about 150 to 250 s: about 14 min of the gpu0 track [E from M].
  It shortens the round only once A7 lets the 0.7.0 install start when gpu0 ends.
- Risk: none for the verdict (no time is asserted); the printed medians are noisier, so speed numbers come
  from speed runs, never from a round.
- Test: dry-run case shows the variable; round shows `pe_image_336` under 120 s in `rust-gpu-device.xml`.

### A5. The seed check fails at once on a gap no wait can fill (QW, Now)

- Change: `scripts/test/lib/round_seed.py` `check` splits the report into gaps that work in progress can
  still fill (a list that is empty while a job of the install runs: people grouping, memories, tracks) and
  structural gaps (`no id source is defined`, `has no share link`, `serves no region profile`, a project not
  in `GET /curation/projects`). It waits (bounded, `--wait`) only while every remaining gap is of the first
  kind and a job is still running, and exits 1 at once otherwise.
- Saves: up to 10 min on a red round (RR13: the whole 600 s) [M].
- Risk: low; the same gaps fail the same way, sooner.
- Test: `tests/scripts/test_round_seed.py`: a fake API with one structural gap returns within a second; one
  with a running job and an empty list waits and then passes. Round shows `check` under 1 min when red.

### A6. The two installs on two tracks (QW, Now; book GPU 0 and 2 over relay first)

- Change: split `track_inst` into `track_inst_v070` (installs-v070, its key, `acceptance-upgrade`) and
  `track_inst_fresh` (installs-prepare, installs-fresh, its key, `acceptance`, the seed, the browser tiers,
  `example-wheel`, `install-trt`, `py-install-cli`), both in `PHASE_TRACKS[3]`, both in `TRACK_PHASE` as 3.
  `_release_bundle` runs before both (the upgrade reads the bundle too). `.down` recipes and the
  `.keep-installs` rule are per install already (`register_down inst-op-r3-v070`, `inst-op-r3-inst`).
  `tiers.toml`: the `round` field of `acceptance-upgrade` becomes `inst-v070`, the others `inst-fresh`;
  `check_tier_matrix.py` and `plan_check` accept the two track names.
- Saves: RR13 phase 3 from 172 to about 117 min (the fresh chain; the 0.7.0 chain of 63 min runs beside it):
  **55 min**; RR12 144 to about 87: **57 min** [E from M].
- Risk: two installs and the browser tiers at once on a host at load 21 in phase 3 [M]; separate cards, ports
  and projects. The 0.7.0 VLM needs 17 GB on GPU 0: book GPU 0 with the other sessions.
- Test: dry run: both tracks appear, every tier once; `test_round_real.py` case with two fake installs
  proves a failed 0.7.0 install leaves the fresh track running (today one track's failure is the other's
  NOT RUN). Round shows `installs-v070` and `installs-fresh` with overlapping times in `status.tsv`.

### A7. A dependency scheduler instead of phase barriers (H, Now if time allows, else first after 0.8.0)

- Change: `round.sh` `run_phases` becomes one event loop in the main shell. Each track declares what it
  waits for: build items (`.built/<item>`), tracks that own its cores or card. Proposed edges:
  `stack-gpu` after `cpu-a` (it takes cores 0-15 and GPU 1); `stack-live` after `cpu-d` (cores 38-47, then
  26-37 when `cpu-c` ends); `image` after `gpu0`; `inst-v070` after `gpu0` (GPU 0); `inst-fresh`'s install
  stage right after phase 0 (GPU 2 idle, the install is GPU and IO work), its tiers after `cpu-b` (`py-db`,
  so the browser and acceptance tiers run on a quieter host). The loop starts every track whose edges are
  met, then `wait -n -p pid` (bash 5.1+, the host has 5.2) and starts what that end unblocks: a signal, no
  polling (global rule). `TRACK_CORES` changes: `stack-gpu` 0-15, `stack-live` 38-47. `--phase N` keeps
  working as "only the tracks of phase N" for partial runs.
- Saves: stacks start 20 min earlier, the 0.7.0 install starts 15 to 40 min earlier, the fresh install is
  done before phase 1 ends: about 40 to 55 min on top of A6 [E] (section 5).
- Risk: medium; the round's own plan check and the dry-run duplicate check must keep passing; a round with
  more running at once makes reds from load more likely, so `load.tsv` is read after the first such round
  (owner rule: test passes on a quiet host).
- Test: `test_round_sh.py`: the dry run prints each track's edges; a `test_round_real.py` case with fake
  tracks of known lengths proves start order and that no track starts before its edges; an interrupt still
  tears everything down (`on_exit`). Round shows the start times of `status.tsv` following the edges.

### A8. A frozen 0.7.0 install, restored instead of reinstalled (H, Now: helps every `acceptance-upgrade` re-run)

- Change: after a round whose `installs-v070` and its key passed, `round_install.sh` keeps a snapshot:
  the install folder (models with their engines and `.install/precision.tsv` stamps, `pytorch_models`,
  `cache`, `.env`, `secrets`) and its named volumes (Docker's documented `docker run --rm -v <vol>:/v
  -v <dir>:/backup ... tar` backup), taken with the stack stopped, under
  `artifacts_local/r3-v070-snapshot/<key>/`, where key = sha256 of v0.7.0's `SHA256SUMS`, the card's NVML
  name and driver major, the `--old-install-args`, `V070_BASE` and the project name. `_setup_v070` restores
  it (copy, volume restore, `./openprocessor start` of the 0.7.0 CLI under `env -u OP_SECRETS_DIR`) when the
  key matches, else installs as today and writes the snapshot. The keys folder of op-r3-v070 is kept with it
  (`round_owner_key.py` output). One snapshot at a time (about 19 GB): the round's cleanup removes others.
- Saves: the 0.7.0 chain from 47 to 54 min to about 4 to 6 min (copy 19 GB on NVMe, volume restore, start,
  VLM load) [E]; on the critical path only without A6, but it makes an `acceptance-upgrade` re-run 10 to 15
  min instead of 55 to 65, and takes 32 min of engine builds off GPU 0 each round.
- Risk: the snapshot hides nothing of 0.8.0 (0.7.0 is frozen and pinned by digest); a stale snapshot after a
  driver or card change is caught by the key. Disk: the NVMe data disk is at 85 %, so the snapshot replaces the
  round's own `inst/v070` copy, not adds to it.
- Test: `tests/scripts/test_round_*.py` case with a fake installer: second round restores, a changed key
  reinstalls. Round shows `installs-v070` under 6 min and `acceptance-upgrade` passing on it.

### A9. Re-runs build only what their tiers read (H, Now)

- Change: a tier's `needs` may name images (`images:api,server,frame_engine,postgres`); `needed_items` passes
  them to `build_and_publish.sh --only` (the flag exists; it already skips the size budgets for a subset).
  And `--reuse-images TAG`: when `git diff --quiet <commit of TAG> HEAD -- <each image's context paths>`
  (the contexts are in `IMAGE_SPECS`) the round retags instead of building.
- Saves: 15 to 45 min per single-tier re-run (images 17 to 64 min [M] plus Trivy, now off).
- Risk: medium; a context list that misses a path would reuse a stale image, so the path list comes from the
  Dockerfiles' `COPY` sources (the audit script already parses them: `audit_image_files.py`
  `_final_stage_copies`), not a hand list.
- Test: offline cases for the path list against each Dockerfile; dry run of `--only py-gpu` shows
  `--only api,server,frame_engine,postgres`.

### A10. Keep the prepared ONNX and the AutoCast graph in the model cache (P, Later unless classed a fix; biggest single GPU saving)

- Change: `export/trt/build_engines.py` `build_one`: the output of `source.prepare` (cut ONNX + its
  attributes) and of `backend.bake_fp16` (`cut.fp16.onnx`) are kept under
  `<cache dir>/prepared/<model>/<key>/` through `export/onnx_cache.py` `reuse_or_build` (the project's
  existing pattern: a sidecar stamp holding the sha256 of the inputs, the parameters, the text of
  `export/*.py` and the ONNX library versions; written last, removed before a rebuild). Key: source checkpoint
  sha256, family recipe, opt shapes, `tool_digest()`, the calibration sha256, the `autocast_for` parameters,
  the ModelOpt/onnx/onnxruntime versions and the card's compute capability (AutoCast's reference pass runs on
  the card; keying by capability lets card 0 and card 1, both sm_86, share it). The engine record is
  unchanged (it already records the calibration).
- Saves: `install-trt` 38.5 to about 16 min [E from M: 22.6 min of preparation]; an engine-rebuild round
  (RR11) 119 min to about 60 (card 1 reuses card 0's graphs) and to about 15 with A3; a user's repair,
  upgrade, executor switch or second install on the same cache, the same 22 min (B6).
- Risk: medium; a key that misses an input would reuse a wrong graph. The engine check
  (`model_setup_engines_check`) and the device tiers prove the engines.
- Test: `tests/export/test_build_engines.py` with a fake backend: a second build of the same line calls
  neither `prepare` nor `bake_fp16`; a changed calibration file, recipe text or capability rebuilds; an
  interrupted write is not reused. Round shows `install-trt` under 20 min and no `reference pass` line for a
  cached model in `engines_build.log`.

### A11. The fresh install's database on NVMe (H, measure first)

- Change: `_setup_fresh` passes `--data-dir "$(INST_DIR fresh)/data"` (on the NVMe data disk). The 0.7.0 install keeps
  the default named volumes, so the upgrade still proves that path.
- Saves: [U]; acceptance, seed and the wheel example are database-commit bound on the HDD data root. Measure
  with B1's timings and the acceptance phase seconds before and after.
- Risk: the default (volume) path of a fresh 0.8.0 install is no longer exercised by the round; the installer
  tests and the upgrade still cover it.

### A12. Build the images once and side by side (P, Later)

- Change: (a) the api image takes the op-server binary from the server image's build stage (one named build
  context, `--build-context op_server=docker-image://...`, or one stage both Dockerfiles name through a bake
  file) instead of compiling it again; (b) `build_and_publish.sh` builds independent images in parallel
  (`docker buildx bake`, which runs targets concurrently and dedups shared stages), keeping the audit, smoke
  and size steps per image; (c) `log()` prints a UTC time so each build, audit and the size check is
  measured (today only Trivy lines carry times).
- Saves: about 4 to 5 min for (a) [M: 245 s]; 10 to 20 min for (b) [E: 40 min serial at host load 16];
  (c) measures the 19 min of RR13 that the BuildKit step sums do not explain [U].
- Risk: medium (release images); the audit and Trivy gate of the final build prove them.

### A13. CI on the same commit as the proof of the CPU tiers (owner decision, Later)

- Change: when CI on the round's exact head is green, the round fetches the shards' JUnit (`gh run download`)
  as `py-offline.xml`, `py-db.xml`, `precommit.xml`, `fe-unit.xml`, `fe-e2e.xml`, `rust-host.xml` and does not
  run those tiers; the verdict's partition check reads them like its own.
- Saves: `py-db` (40.7 min) leaves the critical path; phase 1 becomes `rust-gpu-device` alone; the host stays
  quiet for the installs [E].
- Risk: CI and the round must select the same tests (`OP_GATE_STRICT`, markers); needs `int/v080` pushed for
  every round head (owner's consent to push).

### A14. Not adopted, or left to their own plans

- Seed age (`SEED_MAX_AGE` 6 h): plan 27 OQ-3 decided to keep it for 0.8.0.
- `py-live-serial` on two live stacks (37 to about 19 min): after A7 its chain (62 min from phase-1 start) is
  shorter than the fresh chain, so it buys nothing; reconsider if A13 lands.
- Partitioning `rust-gpu-device` over GPU 0 and GPU 2 (`cargo nextest run --partition hash:1/2`, stable
  buckets; nexte.st "Partitioning"): about 13 min of the gpu0 track; only worth it if the gpu0 track becomes
  critical (it gates the 0.7.0 install under A7, which A8 makes short).
- Keeping the round's cargo target dir between rounds (FA17): saves about 8 min, conflicts with the owner's
  build-cache rule while the NVMe data disk has under 300 GB free. sccache already keeps the dependency crates.
- Moving Docker's data root to NVMe: no room (FA15).

## 4. Changes for B, the installer, ranked

### B1. Per-step timings (QW-sized, installer output only; Now: the owner's final install should print them)

- Change: `setup-openprocessor.sh` `log_step` keeps `EPOCHREALTIME` of the step it opens (a bash 5
  variable: no new process, plan 28), closes the previous one and appends `step<TAB>start_utc<TAB>seconds`
  to `.install/timings.tsv` (mode 600, one file per run, kept as `timings-<utc>.tsv` so a re-run does not
  overwrite the first install's); the summary prints the table, slowest first. `retry_step`
  (`model_setup.sh`) adds one row per model step (`group/step`), so the groups file and the timings agree.
  The round copies each install's `timings*.tsv` into its folder (`installs-<name>.timings.tsv`).
- Saves: nothing by itself; it is how every number below gets measured on a user's machine.
- Risk: none for behaviour; output only.
- Test: `tests/installer` dry-run case: every `=== step ===` has a row, seconds are numbers, the summary
  table is printed, the process count of a dry run does not grow (plan 28's count test).

### B2. Pull the missing images concurrently (P, Later)

- Change: `pull_images` keeps its checks (tag mode never pulls an unpinned op image; lock mode verifies
  digests after) and pulls the missing list with `docker compose pull --policy missing --quiet <services>`
  (Compose pulls services concurrently; Docker docs, `docker compose pull`: `--policy`, `--ignore-buildable`,
  `--include-deps`) or, where the list is not services, with at most four `docker pull` jobs (`&` + `wait`).
  The export image goes first (B3).
- Saves: [U] until B1 measures a cold pull; layer downloads per image are already concurrent (the daemon's
  `max-concurrent-downloads`, default 3), so the gain is the extraction of several images at once: about 30
  to 50 % of the pull step on a fast link [E].
- Test: installer test with a fake `docker` recording the calls: every missing image pulled once, none when
  present, the digest check unchanged.

### B3. Weights while the other images pull (P, Later)

- Change: after the export image is present, `model_setup` starts the weights groups (download + convert in
  `model-export`) while the remaining pulls run; the engine group and the start wait for both (`wait` on the
  two pids).
- Saves: the shorter of the two (weights about 6 to 10 min [E], pulls [U]).
- Risk: medium (two long jobs share the network); B1 shows whether it pays.

### B4. Fetch the VLM weights before the health wait (P, Later)

- Change: as soon as the `vlm` image is present, a background step downloads `VLM_MODEL` at `VLM_REVISION`
  into `${OP_MODEL_CACHE_DIR}/vllm` (the folder the `vlm` service mounts as `/root/.cache/huggingface`) with
  the hub CLI in that image (`hf download <repo> --revision <rev> --cache-dir ...`, HF docs "Command Line
  Interface"), `HF_XET_HIGH_PERFORMANCE=1` (HF docs, environment variables: saturates the link and uses all
  cores), the token from `secrets/huggingface/token` for gated models. Start waits for it; the health wait
  then only waits for the load.
- Saves: the download (10 to 20+ GB) overlaps the model groups and the engine group; on a slow link it also
  stops the 1200 s VLM wait from failing a good install [E].
- Test: installer test with fakes: the download starts before `Model setup` ends and `Start` waits for it.

### B5. Health waits stop when the container is gone (P, Now-eligible as a fix: RR13 lost 19 min to it)

- Change: `wait_http` gains an optional compose service; each poll (every 5 s, or every 30 s to keep plan
  28's process count) reads `docker compose ps --format json <service>` and stops with the last 30 log lines
  when the container is `exited`, or `restarting` with a non-zero exit code or `OOMKilled`. `run_health`
  passes `vlm`, `segmenter`, `curation-mlflow`.
- Saves: up to 20 min (VLM), 10 (segmenter), 60 (API, but `api_ready_wait` already stops on a model that
  cannot load) on a failing install; 0 on a good one.
- Test: `tests/installer/test_api_ready.py`-style case with a fake `docker` answering `exited` on the second
  poll: the wait ends within one step and names the service.

### B6. The engine group: reuse and overlap (P, Later)

- Change: A10's cache (re-runs skip 22.6 min); then a two-stage pipeline in `build_engines.py`: one worker
  prepares model N+1 (the CPU-bound torch to ONNX export, 3 to 4 min for each PE tower [M]) while the main
  thread AutoCasts and builds model N. Two AutoCast reference passes at once only when NVML's free memory
  holds both ("a pass may hold" estimates are already logged). TensorRT builds stay one at a time: their
  timings are measured on the card, and the shipped timing cache (`tensorrt_timing/<cc>_<trt>.cache`)
  already makes each build seconds on a warm cache.
- Saves: about 7 min (prepare overlap) plus up to 8 min (two AutoCasts at once) on a first TensorRT install
  [E from M]; 22 min on every re-run (A10).
- Risk: medium; GPU memory on small cards (the 12 GB 3080 Ti) keeps it serial there.

### B7. Keep vLLM's compile cache (P, Later)

- Change: `docker-compose.yml` `vlm` mounts `${OP_MODEL_CACHE_DIR:-./cache}/vllm-compile:/root/.cache/vllm`
  (vLLM's `VLLM_CACHE_ROOT` default; its torch.compile artifacts live under it: vLLM docs "torch.compile
  integration" and "Environment Variables"; the docs site was rate-limited during this audit: check the page
  for the pinned image's vLLM version before the lane starts).
- Saves: [U] per VLM restart after the first (an upgrade, a repair, `example-wheel`'s and `install-trt`'s
  installer re-runs, every `train-mode` switch).

### B8. Already right, keep

Resume (FB8), the SHA-pinned resumable downloads (`source_fetch.py`), the persistent TensorRT timing cache,
`api_ready_wait`'s fail-fast on unloadable models, the shared model cache (`--model-cache`).

## 5. Round time after the changes (RR13 as the base, minutes) [E from M]

| Stage | Now | Quick wins A1-A6 | + A7 scheduler | + A10 cache | + A12, A13 |
|---|---|---|---|---|---|
| Phase 0 | 72.5 | 43.5 (no Trivy, archives beside) | 43.5 | 43.5 | about 30 |
| Phase 1 | 40.7 | 40.7 | 40.7 (`py-db`) | 40.7 | 26 (gpu0 only) |
| Phase 2 | 42.5 | 42.5 | hidden (starts at minute 17 to 20 of phase 1) | hidden | hidden |
| Phase 3 | 172.4 | 107 (two tracks; seed check 5 on red) | 94 after `py-db` ends (install done during phase 1) | 72 | 72, starting at minute 13 |
| Phase 4 | 3 | 3 | 3 | 3 | 3 |
| **Total** | **328** | **236** | **180** | **158** | **about 120** |

For a round with the RR14 tier list (no `install-trt`, `py-install-cli`, `fe-e2e`): now about 297, quick
wins about 195, with A7 about 140 [E]. RR11-type rounds (engine rebuild, a hang): A3 takes 59 min off the
engines, A10 another 30 to 45; a hang still costs its bound (FA16: the acceptance teardown bound is a
separate fix).

User install on a new machine (all tiers, 1 Gbit, SSD) [E/U]: rust executor now about 35 to 50, after B2 to
B5 about 25 to 35; TensorRT executor now about 65 to 80, after B6 about 45 to 55; a TensorRT re-run or
repair 38.5 [M] to about 16. The first B1-instrumented install replaces these estimates with numbers.

## 6. Order of work, lanes, checks

1. **Lane `v8-s-round-quick`** (Sonnet, effort medium, about 3 h; harness only): A1, A2, A3, A4, A5, each
   its own commit. Files: `scripts/test/lib/round_build.sh`, `round_stacks.sh`, `round_preflight.sh`,
   `round_seed.py`, `scripts/test/test_inputs.env.example`, their tests under `tests/scripts/`. Light checks
   only: the touched tests, `shellcheck`/`shfmt` and `ruff`/`mypy` through the hooks on touched files,
   `scripts/test/round.sh --dry-run` once.
2. **Lane `v8-s-round-inst`** (Sonnet, effort high, about 4 h): A6, then A8. Files: `round_install.sh`,
   `round.sh`, `round_core.sh`, `scripts/test/tiers.toml` (two track names), `check_tier_matrix.py` if it
   lists tracks, tests. Starts after lane 1 merges (`round.sh` and `round_core.sh` are shared).
3. **Lane `v8-s-installer-timing`** (Sonnet, effort medium, about 2 h): B1 and B5 (the coordinator classes
   them as fixes or defers them, scope freeze). Files: `setup-openprocessor.sh` (`log_step`, `run_health`
   callers), `scripts/lib/api_ready.sh`, `scripts/lib/model_setup.sh` (`retry_step`), `tests/installer/`.
4. **After the next round reads clean:** A7 (Opus plans the event loop's edges against the measured
   `load.tsv`, Sonnet builds it), A9, A11 measured.
5. **After 0.8.0:** A10/B6 (one lane: `export/trt/build_engines.py`, `tests/export/test_build_engines.py`),
   A12, B2, B3, B4, B7; A13 when the owner decides.

Every lane: its own worktree under `.claude/worktrees/`, the main checkout's `.venv` by absolute path, one
commit per change, hooks on, no `--no-verify`, no Docker, compose, GPU or full-suite run in a lane, every
wait bounded and no polling loop, no `pgrep -f` waits. The coordinator's next round is the proof: compare
`status.tsv` and `load.tsv` with section 1 and write the new numbers into this file's status line. GPU 0 and
GPU 2 are booked over the host-coord relay before a round that runs A6 or A7.

**Standards that apply and how they are checked.** Shell (`rules/shell.md`): `shellcheck` and `shfmt` hooks;
every new wait bounded (`timeout` or a bound in the loop) and signal-based (`wait -n`), checked in review.
Python (`rules/python.md`): `ruff`, `mypy`, tests for `round_seed.py` and `build_engines.py`. Docker
(`rules/docker.md`): A12's images still pass the audit, the smoke and the final Trivy gate. No dead code: A1
removes the round's own use of the scan, not the release's. Docs: `scripts/test/test_inputs.env.example`
names `OP_R3_OS_REFRESH` and `OP_R3_SCAN`; `docs/releases/RELEASE_CHECKLIST.md` says the final build scans;
`scripts/docs/check_docs_vs_code.py` stays green.

## 7. Docs consulted

- Docker: `docker compose pull` reference (options `--policy missing|always`, `--ignore-buildable`,
  `--include-deps`, `--quiet`); "Volumes: back up, restore, or migrate data volumes" (the `tar` through a
  helper container); BuildKit cache (https://docs.docker.com/build/cache/, already cited in
  `round_build.sh`); Bake (https://docs.docker.com/build/bake/) for A12.
- nextest: "Partitioning" (https://nexte.st/docs/ci-features/partitioning/: `hash:m/n` keeps a test in its
  bucket when tests or filters change; `count:` is deprecated in favour of `slice:`); "Archiving" (already
  cited in `round_build.sh`).
- Hugging Face Hub: CLI guide (`hf download --revision`, `--cache-dir`, `--local-dir`); environment
  variables (`HF_XET_HIGH_PERFORMANCE`: "try to saturate the network bandwidth ... and utilize all CPU
  cores"; `HF_HUB_OFFLINE`; `HF_HUB_ENABLE_HF_TRANSFER` is deprecated in favour of Xet).
- NVIDIA TensorRT best practices (timing caches and builder optimisation levels cut build time); ModelOpt
  0.48 AutoCast (as cited in `build_engines.py`'s docstring).
- vLLM: "torch.compile integration" and "Environment Variables" (`VLLM_CACHE_ROOT`) — not readable during the
  audit (HTTP 429); B7's lane reads them for the pinned version first.
- Prior art: OpenTranscribe's speed audit of 18-19 Dec (relay): one cargo target per checkout, nextest over
  `cargo test`, background engine-hook leg, parallel frontend checks, waits that poll 1-2 s with the same
  deadlines, the gate run once on the built images, and (planned there) content-keyed result reuse and a DAG
  scheduler with GPU slots and port blocks — the same direction as A7 and A9.

## 8. Open questions

| Id | Question | Recommendation | Who |
|---|---|---|---|
| Q1 | B1 and B5 change the installer during the scope freeze: fixes (missing measurement; a 20-minute wait on a dead container) or 0.8.1? | fixes: no feature, no wire change, and the owner's final install then prints its own timings | coordinator |
| Q2 | A13: may CI on the exact head stand for the round's CPU tiers? | yes once one round shows CI's and the round's JUnit select the same ids (`gate_verdict.py --partition` on both) | owner |
| Q3 | A11: may the round's fresh install keep its database on NVMe (not the default volumes)? | yes after one measured pair of rounds; the upgrade keeps the default path | coordinator |
| Q4 | Disk for A8's snapshot (about 19 GB) with the NVMe data disk at 85 %? | yes: it replaces the round's own `inst/v070`, which the cleanup then removes | coordinator |

## 9. Owner decisions (19 Dec 2026)

- **D1, scans:** the vulnerability scan (Trivy) and the OS package refresh run only when what they
  check changes: a requirements or lock file, a Dockerfile base or its OS package list. The round
  records the inputs' hashes of the last scan that passed and skips a scan whose inputs are
  unchanged. One full scan always runs before a release (dated, recorded in the release notes'
  checklist). Answers A1 and A2.
- **D2, fail fast:** a failing step fails at once. No wait or hold on a check that cannot turn green
  (the seed check, a health wait on an exited container, a waiter on a dead job). Answers A5 and B5.
- **D3, local caches for local testing:** rounds on the build host reuse the images, model weights,
  prepared ONNX and engines already on it; nothing is pushed and pulled again. A test install is
  "fresh" in its state (new folders, new database) but reads the local caches. The full from-scratch
  install, exactly as a new user runs it from the published scripts and registry, runs once, at
  publish time. Answers A8 and A10 for the round.
- **D4, idle machine:** a round that leaves the host 50 % idle is a defect: independent work runs side
  by side (A3, A6, then A7).
- **Q1 answered:** B1 and B5 are fixes for 0.8.0.
