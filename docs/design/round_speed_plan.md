# Round speed plan: a 2 hour release round and live tiers that stay green

Status: plan only, nothing built. Written 17 Dec 2026 on `int/v080` at `8029ae0f30`.
Scope: the test harness (`scripts/test/`, `docker/test/`, the build step of `scripts/release/`). No product
behaviour changes. It continues [plan 11](v080_rust/11_build_test_once_plan.md) (build once, test once) and
[plan 20](v080_rust/20_test_integrity_plan.md) section 5 (the round script); it does not touch the offline and
database tier work of [plan 27](v080_rust/27_test_suite_efficiency_plan.md) and
[db_test_speed_plan.md](db_test_speed_plan.md).

## 1. The job, the problem, the targets

The user's job: an existing detector finds the objects, the user labels them in their own classes and trains a
model. A release is only safe when the install, the upgrade and the live paths that serve that job were run on
the release commit. The round (`scripts/test/round.sh`) is that proof.

The problem, in two parts:

1. A full round takes about 8 hours of wall time, so it is run rarely and a fix round costs most of a day.
2. The live, GPU and install tiers ran only at release time. Their setup steps had drifted for months (a seed
   without a fake segmenter, a wrong engine port, a secrets folder passed to the old installer). Each fix
   uncovered the next broken step, one round per layer.

Targets, each measured as section 9 says:

| Target | Today (measured or summed, section 2) | Bar |
|---|---|---|
| Full round R on a head whose images a health run already built | about 8 h | 2 h 05 min, never above 2 h 35 min |
| Phase 0 on such a head | 60 to 100 min | 10 min |
| Re-run of one tier on unchanged product code, fresh `--out` | 30 to 70 min of builds first | 5 min before the tier's first test |
| Health run of every stack tier after a merge batch | not run | 15 min (plus the image build when product code changed) |
| Health run of the install tiers | not run | 35 min, once per day that had a merge |
| Time from a broken setup step to a red result | up to a release cycle | the same day |
| A round that cannot pass stops | after hours | within 20 min (phase S) |

## 2. Where the time goes (measured)

Source: the 16 round folders `artifacts_local/rounds/v080-*` of 16 to 18 Dec 2026 on the round host (48 cores,
503 GB RAM, GPU 0 and GPU 2 with 48 GB, GPU 1 with 12 GB). Step times are read from the `== <step> <time>`
lines of each `<tier>.log`, tier times from `status.tsv`, load from `load.tsv`. No folder holds a full green
round; the 8 h figure is the sum of the measured parts in the order `round.sh` runs them.

| Part | Measured | Notes |
|---|---|---|
| `build-images` (10 images, audit, size check, Trivy) | 19 to 70 min; 13 runs in two days, 430 min in total | serial `docker build` per image; Trivy runs twice per image (gate, report), about 15 min of a 70 min run |
| `archive-cpu`, `archive-gpu`, release binaries | 3 to 5, 10 to 16, 4 min | rebuilt per round; the cargo folder is cleaned in phase 4 |
| Phase 1 CPU tracks | 60 to 80 min | `py-db` 43 to 51, `py-offline` 17 to 32, `precommit` 11 min on a quiet host and 44 min on a loaded one |
| `rust-gpu-device` on GPU 0 | 42 to 58 min | then `native-parity-real`, 5 to 12 min |
| Stack up (live, S3, GPU) | 3 to 10 min each | |
| `py-live`, `py-live-serial`, `py-differential` | 2.5, 24 and 7 min | measured in the smoke run `v080-livesmoke` on existing images, the only green-path timing there is |
| 0.7.0 install for the upgrade (`installs-v070`) | 36 min, and 60 min when it hit its bound | it rebuilds every TensorRT engine with the 0.7.0 toolchain; the bound is now 3 h |
| Fresh install | 12 to 27 min | |
| `install-trt` (reinstall on TensorRT) | 74 to 86 min | cold timing cache, cold model cache |
| `db-scale` at 1,000,000 photos | 137 to 165 min | seed part 86 min, rebuild part 74 min, load and plans 5 min; pinned to the 10 cores `py-db` also uses |
| Mac tiers | about 65 min | another machine |

Four findings carry the plan:

- **Images are rebuilt for every head.** The tag is `<version>-r3-<head>`, so a head that changed only a test
  or the harness still pays the whole build. The `OS_PACKAGES_REFRESH` build argument defaults to the UTC date:
  a round that starts after midnight re-runs the OS upgrade layer and everything after it in all ten images
  (the 70 min run started at 00:45 UTC).
- **The phases are serial, the cards are idle.** Phases 1, 2 and 3 run one after the other. GPU 2 does nothing
  until phase 3, GPU 1 nothing until phase 2. Peak GPU memory was 12.6, 10.1 and 11.7 GB of 48, 12 and 48.
- **Phase 1 is over the host's CPU.** The four CPU tracks pin all 48 cores, and the containers (database
  servers of `py-db`, the scale gate's eight workers) run on top, unpinned. The 1-minute load reached 128 to
  303 and stayed above 48 for 22 to 72 minutes of a round. More parallel work in that window slows everything.
- **Setup is tested last.** A stack that cannot come up is found after phases 0 and 1, an install that cannot
  be keyed after phase 2. The step bounds are sized for a disaster (`py-live` has 4 h for 2.5 min of tests).

Also found: the scale stack starts even when `db-scale` is not selected (`track_scale` has no selection check;
`stack-scale-up` is in the `status.tsv` of the GPU-only rounds RR4 and RR5).

## 3. Rules of this plan

1. **Artifacts are reused, results are not.** An image, a test archive, a prepared old install or a seeded
   database with the same inputs is the same artifact and is built once. In the release round R every tier
   still runs once on the release head; no green result of another commit stands in for it. Result reuse
   (plan 11 rule 2.3) applies to health runs and fix rounds only.
2. **The tool that owns the cache decides the hit.** BuildKit decides whether an image layer is unchanged, git
   whether a tree is unchanged, the installer's build stamp whether an engine is current. The harness compares
   the identifiers those tools give (image config digest, git tree hash). It never keeps its own copy of what a
   Dockerfile reads.
3. **Every reuse is written into the verdict.** `verdict.txt` lists each artifact as `built` or `reused` with its
   key. `--no-reuse` forces the cold path for any of them.
4. **A miss is always the cold path that exists today.** No new way to make an artifact, only a way to keep it.
5. **Measure first.** No green-path time exists for `acceptance`, `acceptance-upgrade`, `example-wheel`, the
   `fe-*` live tiers and `py-gpu`. Card RS0 records them; cards RS6 and RS7 read those numbers.

## 4. Documentation relied on

Read on 17 Dec 2026. Each card cites the pages it used in its hand-back.

| Topic | Page | What the plan takes from it |
|---|---|---|
| Build cache invalidation | <https://docs.docker.com/build/cache/invalidation/> | `COPY` and `ADD` are matched by a checksum of file metadata and "the modification time of a file is not taken into account"; "build arguments do result in cache invalidation" |
| Bake | <https://docs.docker.com/build/bake/> | one file declares every target; a group "can be built concurrently" |
| `docker buildx bake` | <https://docs.docker.com/reference/cli/docker/buildx/bake/> | `--print` gives the resolved targets as JSON; `--metadata-file` gives `containerimage.config.digest` per target; `--set` overrides one field |
| Bake contexts | <https://docs.docker.com/build/bake/contexts/> | a target can use another target's result as a named context (the export test image on the export image) |
| Reproducible timestamps | <https://docs.docker.com/build/ci/github-actions/reproducible-builds/> | `SOURCE_DATE_EPOCH` "makes the timestamps in the image index, config, and file metadata reflect the specified Unix time" |
| Build context | <https://docs.docker.com/build/concepts/context/> | `.dockerignore` keeps test-only trees out of a context |
| Trivy cache | <https://trivy.dev/latest/docs/configuration/cache/> | the scan cache stores analysis results; the file backend "allows only one process to access the cache at a time" |
| Trivy database | <https://trivy.dev/latest/docs/configuration/db/> | `--download-db-only`, `--skip-db-update` |
| Compose profiles | <https://docs.docker.com/compose/how-tos/profiles/> | a service with a profile starts only when the profile is active or the service is named |
| `docker compose up`, `create` | <https://docs.docker.com/reference/cli/docker/compose/up/>, <https://docs.docker.com/reference/cli/docker/compose/create/> | `--wait`, `--wait-timeout`; `create` makes the project's volumes without starting it |
| Volume backup | <https://docs.docker.com/engine/storage/volumes/> | back up and restore a volume with `tar` in a helper container |
| PostgreSQL file system backup | <https://www.postgresql.org/docs/18/backup-file.html> | "the database server must be shut down"; whole cluster only |
| nextest archives, filtersets | <https://nexte.st/docs/ci-features/archiving/>, <https://nexte.st/docs/filtersets/> | an archive is run where the source tree is present; a filterset selects the smoke part |
| Cargo dep-info | <https://doc.rust-lang.org/cargo/reference/build-cache.html> | the `.d` files list every file a build read |
| pytest markers | <https://docs.pytest.org/en/stable/how-to/mark.html> | the smoke part is a marker expression |
| TensorRT timing cache | plan 09 section 4.2 in [`v080_rust/09_tensorrt_executor_plan.md`](v080_rust/09_tensorrt_executor_plan.md), `export/trt/build_engines.py` | the builder already keeps a timing cache per compute capability in the model cache folder |

Not adopted: parallel Trivy scans (the file cache backend is single-process; the ledger of section 5.1 removes
most scans, so the Redis backend or server mode would be a new service for little gain); a registry or
`--cache-to` cache backend (one build host, the local BuildKit cache already holds every layer); `--no-cache`
anywhere (the standards forbid it for routine builds).

## 5. Design

All kept artifacts live in one folder outside any round's `--out`: `ROUND_CACHE_DIR`, default
`<main checkout>/artifacts_local/round_cache/` (git-ignored, on the data disk). One helper,
`scripts/test/round_cache.py`, reads and writes its ledgers (`images.tsv`, `gates.tsv`, `snapshots.tsv`),
with `list`, `gc --dry-run` and `gc --apply`.

### 5.1 Images: one set tag per content, one scan per digest (requirement 1)

Today `build_images` calls `scripts/release/build_and_publish.sh --dry-run`, which builds the ten images one by
one and tags them with the head.

1. **One declaration.** A `docker-bake.hcl` at the repo root declares the ten release images and the three
   test images (fake VLM, fake segmenter, export test) as targets of one group: Dockerfile, context, target
   stage, named contexts and build arguments. `build_and_publish.sh` builds through it (`docker buildx bake`)
   and stops holding its own copy of those fields. A test compares `docker buildx bake --print` with
   `scripts/lib/image_keys.sh` so the two tables cannot disagree. The export test image takes the export image
   as a linked target context in place of its `EXPORT_IMAGE` argument.
2. **Head-independent builds for rounds.** A round or health build passes fixed metadata: the revision and
   date arguments are constants, `SOURCE_DATE_EPOCH` is fixed, and `OS_PACKAGES_REFRESH` is the ISO week
   (`date -u +%G-W%V`), not the day. With every layer a cache hit, the result is then the same image config
   digest as last time. The release build (`--push`, and the final build C6) keeps today's behaviour: real
   revision, real date, today's OS refresh. A tier that asserts the running revision gets it at run time
   (`OP_BUILD_SHA` is read from the environment first, as the Dockerfile comment says).
3. **The set tag.** After the bake, `--metadata-file` holds each target's `containerimage.config.digest`. The
   set key is the SHA-256 of the sorted `<image name> <config digest>` lines; every image is tagged
   `<version>-set-<first 12 of the key>`. `ROUND_IMAGE_TAG` becomes that tag (the harness and the installer
   take one tag for all images). The per-head tag `<version>-r3-<head>` and `ROUND_SUFFIX` are deleted.
4. **Gates once per digest.** The file audit, the Cropwright config smoke, the size budget and the Trivy gate
   run per image digest and write a line to `gates.tsv`: image, config digest, gate, hash of the gate's own
   inputs (allowlist file, budgets file, Trivy database version), result, report path. A line that matches is a
   hit and the gate is skipped. Trivy: the database is refreshed once (`trivy image --download-db-only`), then
   every scan runs with `--skip-db-update`; scans stay serial.
5. **No bake at all when nothing an image reads changed** is *not* built in the first step. It is added only if
   the measured no-op bake is above 3 min, and then as a git comparison of the paths outside every
   `.dockerignore`, proven by the test of step 6.
6. **Test-only paths must not reach an image.** The proof of step 2 is a test: two exports of trees that differ
   only under `tests/`, `docs/`, `docs-site/`, `scripts/test/` and `docker/test/` give the same ten config
   digests. An image that differs has a context that takes a test-only path; its `.dockerignore` is fixed in the
   same card.

Measured by: `build-images` step time in `timings.tsv` for (a) no change, bar 3 min; (b) a test-only change,
bar 3 min and the same set tag; (c) a change under `engine/`, recorded (the four Rust images share one locked
cargo registry mount, so their compiles stay serial: expected 15 to 25 min); `gates.tsv` hit count per run.

### 5.2 Test archives by tree hash (requirement 1, second part)

The nextest archives and the release binaries are kept in `ROUND_CACHE_DIR/archives/<key>/`. The key is the
git tree hash of `engine/` and of every path outside it that the build read (the `.d` dep-info files name them,
`contracts/json` is one), the feature list and the toolchain file. A test fails when a dep-info path is outside
the declared key paths. Lower priority than the rest: it saves 20 to 25 min on a miss-free head and nothing on
a head that changed `engine/`.

Measured by: `archive-*` step times; bar 1 min on a hit.

### 5.3 The 0.7.0 install and the seeded database are restored, not rebuilt (requirement 2)

**0.7.0 install.** 0.7.0 is released and never changes, so the prepared install is a fixed artifact.

- Step A: the install's `--models-dir` moves out of `--out` into `ROUND_CACHE_DIR/v070/models/`. The 0.7.0
  installer rebuilds a model group only when its build stamp is stale (its log says so), so a second round
  finds current engines and builds none. Expected: `installs-v070` falls from 36 to 60 min to the time of an
  install without engine builds (10 to 15 min, to be measured).
- Step B, only if step A leaves `installs-v070` above 10 min: the whole prepared install is snapshotted once and
  restored each round. Snapshot: `docker compose stop`, then one `tar` per project volume through a helper
  container (the documented volume backup) and one of the install folder. Restore: untar the folder, `docker
  compose create` (the project's volumes exist, empty and labelled), untar into the volumes, start. The install
  folder is a fixed path, `ROUND_CACHE_DIR/v070/live/`, because the install records absolute paths.
- Key (both steps): the release tag and the `SHA256SUMS` of its assets, the old-install argument string, the
  card's model name (TensorRT engines belong to a card model), the tree hash of `scripts/release/upgrade_seed`.
- The owner key is made after the restore, as today (2 min); no key is stored in a snapshot.

**Seeded database of `db-scale`.** `scripts/validation/ch2_gate.sh` already has `--only seed|rebuild|load|plans`.
The seed part is setup and takes 86 of the 165 minutes.

- Snapshot point: after the seed part. The scale stack's database server is stopped and its data folder is
  archived with `tar --zstd` (a file system level backup needs a stopped server and the whole cluster).
- Restore: untar before `up`; `db-migrate` then upgrades the restored database to the head. That is the documented
  upgrade path and adds a proof the round lacks today: a migration applied to a million photos.
- Key: the PostgreSQL major version and the vector extension version of `docker/postgres/Dockerfile`, the tree
  hash of `scripts/validation/ch2_seed_rows.py` and the modules it imports, and the Alembic revision at snapshot
  time, which must be an ancestor of the head (otherwise a miss).
- On a hit the tier runs `--only rebuild`, `--only load`, `--only plans` on the release head's code. On a miss
  it runs the whole gate and writes a new snapshot after the seed part.
- Open point for the card's reviewer: the seed part also writes state rows with the code of its day. The card
  confirms with the code that the rebuild part empties and rebuilds them before it compares (the gate's header
  says so for a half-built state); if it does not, the snapshot is taken before the state rows are written.

Snapshots keep the newest two per kind; `round_cache.py gc --apply` deletes the rest (our own files). Images are
only listed: removing images stays the owner's step.

Measured by: `installs-v070` and `db-scale` step times; snapshot size and restore time in `snapshots.tsv`. Bars:
0.7.0 ready in 10 min; `db-scale` done in 80 min on a hit; restore under 10 min each.

### 5.4 Only the stacks the selection needs (requirement 4)

- One helper `needs_harness NAME` (twin of `needs_install`) reads `needs = ["harness:<name>"]` from
  `tiers.toml`. Every track asks it; the hand-written tier lists in `track_stack_gpu`, `track_stack_live` and
  `track_inst` go, and `track_scale` gets the check it lacks.
- A stack starts only the services its selected tiers use, by compose profile or by naming the services. The
  GPU stack starts the media worker with a card only when `py-live-burn` is selected.
- With section 5.1 a fresh `--out` finds the images by set tag, so `--only <tier>` no longer needs the old
  round folder to avoid a rebuild.

Measured by: for every tier T, the dry run of `--only T` names exactly the stacks and installs in T's `needs`
(one parametrized test); time to the first test of `--only py-live` on unchanged code, bar 5 min.

### 5.5 Order and parallelism by card and by core (requirement 3)

Phases 1, 2 and 3 become one phase with a track per resource. Phase 0 and phase 4 stay. Capacity used: 48
cores, three cards; memory is not a limit (peak 259 GB of 503). T0 is the end of phase 0.

| Track | Resource | Order (estimated minutes after T0) |
|---|---|---|
| cpu-a | cores 0-15 | `py-offline` (0 to 30), then `db-scale` restore, rebuild, load, plans (30 to 90) |
| cpu-b | cores 16-25 | `py-db`, `py-db-events` (0 to 55) |
| cpu-c | cores 26-37 | `precommit`, `rust-host`, `rust-host-data`, `py-native`, `py-families`, `py-host-data`, `release-checks` (0 to 70) |
| cpu-d | cores 38-47 | `fe-unit`, `fe-e2e` (0 to 25), then the live stack: `py-live`, `py-live-serial`, `py-differential`, then the S3 stack: `py-live-s3`, `rust-s3` (25 to 80); `py-image` |
| gpu0 | GPU 0, 48 GB | `rust-gpu-device`, `native-parity-real` (0 to 60); the 0.7.0 install is restored meanwhile (disk only); `acceptance-upgrade` (60 to 110) |
| gpu1 | GPU 1, 12 GB | GPU stack: `py-gpu`, `rust-stack`, `py-live-burn`, then `py-export` (0 to 35); a second small install `op-r3-web` (library tiers, shared model cache) for `fe-live`, `fe-live-writes`, `fe-passkeys` (35 to 77); `install-trt` on it (77 to 110) |
| gpu2 | GPU 2, 48 GB | fresh install with a cold model cache (0 to 22), `acceptance` (22 to 55), `fe-ui-acceptance` prepare (55 to 65), `example-wheel` (65 to 90), `py-install-cli` (90 to 95) |
| mac | the Mac | as today (0 to 65) |

Why this order:

- `db-scale` no longer shares cores with `py-db`. It starts when `py-offline` frees 16 cores.
- The live stacks start when the frontend tiers free their cores, so the window with all 48 cores pinned and
  containers on top is not made worse.
- The installs start at T0 on cards that were idle until phase 3.
- The browser tiers move to their own small install on the 12 GB card (the footprint an install picks there).
  The fresh install on GPU 2 keeps the cold-cache proof and the tiers that train.
- `install-trt` runs on the second install with the shared model cache (`--model-cache`), so the weights are
  there and the TensorRT timing cache is warm. The installer still builds every engine; the tier proves the same
  thing (reinstall on TensorRT, then `/ready`).

Conditions, checked by card RS7 before the order is switched on:

- `acceptance-upgrade` may start beside `rust-gpu-device` on GPU 0 (ending near T0 + 57) only if no device test
  asserts on wall time. Otherwise it follows it, as in the table.
- If the warm `install-trt` is above 45 min, it runs detached to phase 4, as `db-scale` does today, and the
  round is as long as that tier.
- Bar for the whole phase: the 5-minute mean of the 1-minute load stays at or under 48. Above it, the track
  widths are cut, not the order.

Measured by: `load.tsv` (with the new columns of RS0: busy CPU share, GPU utilisation per card), the start and
end of every tier and stage in `status.tsv`, and one line per track in `timings.tsv`.

### 5.6 Harness health after every merge batch (requirement 5)

`scripts/test/round.sh --health` is a mode of the same script, on the same functions, stacks and images:

1. Phase 0 as in section 5.1 (no change: 3 min; product change: the changed images).
2. Every harness stack comes up in parallel (live, S3, GPU stack on GPU 1), gets its owner key, and each tier
   that needs it runs its **smoke part**; then the stack goes down.
3. `rust-gpu-device`, `native-parity-real` and `py-export` run their smoke part on their card.
4. `--health --installs` adds: one fresh install on GPU 2 (rust executor) to `/ready`, its owner key, the smoke
   part of every install tier; and the restored 0.7.0 install, upgraded to `/ready`. No training, no engine
   build, no wheel example.

The smoke part of a tier is a new field `smoke` in `tiers.toml`:

- a tier whose measured green time is 5 min or less runs whole: `smoke = "all"` (`py-live`, `rust-s3`, `py-export`);
- a longer pytest tier names a marker expression over a new marker `tier_smoke` (3 to 10 tests that touch every
  fixture and every service the tier's setup starts);
- a nextest tier names a filterset; a script tier names its first phases (`acceptance`: `health`,
  `resource_links`, `project_create`);
- `smoke = "none: <reason>"` is allowed only for tiers without a stack, an install, a card or the Mac.
  `scripts/codegen/check_tier_matrix.py` enforces the field.

Who runs it: the coordinator, as part of the wave after each merge batch (lanes still run no compose or GPU
work). `--health --installs` runs once on a day that had a merge. The result is a round folder with a verdict
like any other, so a red goes to one lane the same day.

What it proves that no other step proves: that each stack and install can be set up and keyed and that each
live or GPU tier's first tests pass on the merged tree. It reuses the images and the functions of the round; it
builds nothing of its own.

Measured by: wall time of `--health` (bar 15 min on unchanged product code) and of `--health --installs` (bar
35 min); days between a red health run and its fix; the count of setup failures in the next release round R
(bar: zero stages with a non-zero exit before the first test of a tier).

### 5.7 Budgets and the early stop (requirement 6)

- **Budget per tier.** A new field `budget_s` in `tiers.toml` replaces the literal bounds in
  `scripts/test/lib/round_*.sh`. Rule: three times the measured green median or the median plus 5 min,
  whichever is larger, rounded up to a minute. A tier with no green measurement keeps today's bound and the
  verdict lists it as "no budget yet". A tier that passes above its budget is green and listed "over budget".
- **Phase S, smoke first.** In a full round, right after phase 0: every stack up, every install started, every
  owner key made, every tier's smoke part run (section 5.6, the same selections). About 15 min; the installs
  finish inside their tracks. If any smoke part or setup stage is red the round stops with the verdict "not
  measured: setup red" and the list of reds. `--continue-after-smoke-red` runs on, for the case where the reds
  are known.
- **Early stop inside a tier.** A tier runs in two commands: its smoke part, then the rest (the same expression
  with the smoke part excluded); `round_junit.py --merge` joins the two files, as it does for the two stages of
  `fe-ui-acceptance`. If the smoke part fails, the rest does not run; the junit file gets one error case that
  names the count of ids not run, `status.tsv` gets `early-stop`, and the verdict counts the tier as failed. A red
  is still never retried into green.
- The stacks' `up` uses `--wait-timeout` sized from the measured up time (3 to 10 min), not the 90 min step bound.

Measured by: for a deliberately broken stack (a wrong port in a test overlay), time from start to the round's
exit, bar 20 min; the sum of budgets of the critical track, bar 150 min.

### 5.8 What stays only in the release sequence, and why (requirement 7)

| Stays release-only | Why it cannot move to a health run |
|---|---|
| The fresh install with a cold model cache, and the full `acceptance` on it (label, train, promote) | it proves the downloads and the whole user job; it trains a model and takes a card for 35 min or more |
| The full `acceptance-upgrade` from 0.7.0 | three installer runs and a training; the upgrade smoke of `--health --installs` covers only `/ready` |
| `install-trt` | it builds every TensorRT engine through the installer |
| `example-wheel`, `fe-ui-acceptance` | a teacher model and a training; the coordinator writes the verdicts by hand |
| Trivy on the final images with a database refreshed that hour, the image file audit and the size budgets on the final digests | the final build C6 has the real revision and today's OS packages, so its digests are new and no ledger line matches |
| The final build C6 with the real revision, date and OS refresh | only the pushed images carry them |
| `db-scale` from a cold seed, when its key missed | the seed is rebuilt only when the seed script or the schema history changed |
| The partition proof and the stale-skip check of the verdict | they need every tier of one head |
| The phone on the cable (`ios-device`) | a person plugs it in |

Everything else has a smoke part in the health run. The release sequence keeps its order: G0, R, one fix round C1,
the final build and install C6. C1 re-runs only the touched tiers on set-tag images, so it costs minutes when
the fix is in a test or the harness.

## 6. Estimated round time

Assumption: R runs on a head whose images, archives and snapshots a health run already made (the normal case
when section 5.6 is in use). Times marked (m) come from a measurement of section 2; the rest are estimates that
RS0 replaces.

| Segment | Today | Planned | Basis |
|---|---|---|---|
| Phase 0: images, gates, archives, partition lists | 60 to 100 min | 10 min | no-op bake 3, gate hits 0, archive hits 1, id collection 4 (the pytest collect step alone is 2.4, m), video engine ctest image 2 to 3 (m) |
| Phase S: stacks up, keys, smoke parts | none | inside the tracks | stacks up 3 to 10 (m); costs no wall time on the critical track |
| CPU tracks | 60 to 80 min | 70 min, in parallel with all below | (m) |
| `db-scale` | 137 to 165 min, detached | 60 min, ends at T0 + 90 | rebuild part 74 on shared cores (m), own 16 cores assumed 50; load and plans 5 (m); restore 5 |
| Live and S3 stacks | after phase 1, about 50 min | ends at T0 + 80 | 2.5 + 24 + 7 (m), up and down 10 (m), S3 tiers 10 |
| GPU 0: device tests, then the upgrade | 60 min, then phase 3 | ends at T0 + 110 | 42 to 58 + 5 to 12 (m); upgrade acceptance 50 (estimate) |
| GPU 1: GPU stack, web install and its tiers, `install-trt` | phase 2, then 74 to 86 min at the end of phase 3 | ends at T0 + 110 | stack tiers 35 (estimate), install 15 (m: 12 to 27), browser tiers 27 (estimate), warm engine build 33 (estimate) |
| GPU 2: fresh install and the tiers that train | phase 3, serial, 4 h and more with the two rows above | ends at T0 + 95 | install 12 to 27 (m), the rest estimates |
| Phase 4: wait, verdict, teardown, cleanup | 10 min | 5 to 8 min | (m) |
| **Total** | **about 8 h** | **about 2 h 05 min** (10 + 110 + 5 to 8) | |

Range: 1 h 55 min if `acceptance-upgrade` may share GPU 0 with the device tests and the warm engine build is
under 30 min; 2 h 35 min if `install-trt` needs 60 min warm or the upgrade acceptance needs 75. On a head where
`engine/` changed since the last health run, add 15 to 25 min of image build and 20 min of archives.

## 7. Cards

One lane per card, its own worktree `.claude/worktrees/<lane>` on branch `lane/<lane>`, the main checkout's
`.venv` and `node_modules`. Lanes run light checks only: the unit tests named below, `shellcheck`, `shfmt`, ruff
and mypy through the hooks on touched files, `round.sh --dry-run`. Everything that needs Docker or a card is
listed as "pending wave run" and run by the coordinator.

| Card | Lane | Wave | Model, effort | Owns (no other lane of the wave edits these) | Depends on |
|---|---|---|---|---|---|
| RS0 timings and the sampler | `v8-rs-timings` | 1 | Sonnet, medium | `scripts/test/lib/round_core.sh` (`stage_run`, `item_run`, `sample_load`), new `scripts/test/round_timings.py` | none |
| RS1 image set tag and gate ledger | `v8-rs-image-set` | 1 | Sonnet, high; card review by Opus before coding | new `docker-bake.hcl`, `scripts/release/build_and_publish.sh`, `scripts/test/lib/round_build.sh`, new `scripts/test/round_cache.py`, `.dockerignore` files | none |
| RS2 only the needed stacks | `v8-rs-needed-stacks` | 1 | Sonnet, medium | the `track_*` functions of `round_stacks.sh` and `round_install.sh` | none |
| RS5a smoke parts | `v8-rs-smoke-parts` | 1 | Sonnet, medium | `scripts/test/tiers.toml`, `scripts/test/tiers.py`, `scripts/codegen/check_tier_matrix.py`, the `tier_smoke` marker in `pyproject.toml` and on tests | none |
| RS3 0.7.0 install kept | `v8-rs-v070-kept` | 2 | Sonnet, high | `_setup_v070` in `round_install.sh`, new `scripts/test/lib/round_snapshot.sh` | RS2 merged |
| RS5b health mode, phase S, early stop | `v8-rs-health` | 2 | Sonnet, high | `scripts/test/round.sh`, `tier_run` in `round_core.sh`, `scripts/test/lib/round_junit.py`, `scripts/dev/gate_verdict.py` | RS0, RS5a merged |
| RS8 archives by tree hash | `v8-rs-archives` | 2 | Sonnet, medium | the archive functions of `round_build.sh` | RS1 merged |
| RS4 seeded database kept | `v8-rs-scale-kept` | 3 | Sonnet, high | the `db-scale` block of `round_stacks.sh` | RS3 merged (uses `round_snapshot.sh`) |
| RS7 tracks by card and core | `v8-rs-tracks` | 3 | Opus plans the final table from RS0's numbers, Sonnet (high) codes it | `PHASE_TRACKS` in `round.sh`, `TRACK_*` in `round_core.sh`, the install track of `round_install.sh` | RS0 numbers of one green run, RS2, RS3, RS5b merged |
| RS6 budgets | `v8-rs-budgets` | 4 | Sonnet, medium | `budget_s` in `tiers.toml`, every step bound in `scripts/test/lib/round_*.sh` | one green round after wave 3 |

Order of value: RS1, RS5 (a and b), RS7. RS2 is the cheapest and goes first with them.

Each card updates `docker/test/README.md` and the header of `round.sh` in the same commit as the behaviour, and
`docs/releases/RELEASE_CHECKLIST.md` where a release step changes.

### Red-then-green tests per card

The offline tests go in `tests/scripts/` beside `test_round_sh.py` and use its sandbox and dry-run helpers.
Each is seen red on today's code first.

| Card | Offline test, red today | Pending wave run (coordinator), with its bar |
|---|---|---|
| RS0 | `round_timings.py` on a fixture round folder gives one line per tier, stage and build item with seconds; red: stages and build items have no times in `status.tsv`. The sampler's header has the new columns | a real `--only py-live` round has a complete `timings.tsv` |
| RS1 | (a) the `bake --print` JSON names the same Dockerfile, context and target per image as `image_keys.sh`; (b) the dry run of two different heads prints the same image tag command and no `-r3-<head>` tag; (c) `round_cache.py` on a fixture ledger: a matching digest and gate-input hash is a hit, a changed allowlist is a miss; (d) a round build passes the fixed metadata arguments, a `--push` build the real ones | two builds from trees that differ only in test paths give the same ten config digests and one set tag; no-op `build-images` at or under 3 min; second run scans nothing |
| RS2 | parametrized over every tier T: the dry run of `--only T` names a stack or install only if it is in T's `needs`; red today for the scale stack with any tier of the GPU or live tracks | `--only py-live` on a fresh `--out`: first test within 5 min |
| RS3 | the dry run's 0.7.0 prepare step names a models folder under `ROUND_CACHE_DIR`, not under `--out`; the key function changes with the argument string and the card model and not with the head; a restore with a missing or wrong-key manifest falls back to the prepare step | second round: `installs-v070` at or under 10 min, no engine group rebuilt in its log; if above, step B and the same bar |
| RS4 | with a snapshot manifest whose key matches, the dry run prints the restore and `--only rebuild`, `--only load`, `--only plans`, and no seed; with none it prints the whole gate and the snapshot step; a manifest whose Alembic revision is not an ancestor of the head is a miss | hit: `db-scale` at or under 80 min, restore under 10 min, `db-migrate` exits 0 on the restored database |
| RS5a | the tier matrix check fails on a stack, install, card or Mac tier without `smoke`; `tiers.py` rejects `smoke = "none: ..."` on such a tier; every `tier_smoke` test is in exactly one tier | each smoke part runs green and under 3 min on its stack |
| RS5b | the dry run of `--health` prints every stack's up, key, smoke part and down and no full tier; a fake tier whose smoke command exits 1 gives `early-stop` in `status.tsv`, a junit error case with the count not run, and a failed verdict; the dry run of a full round prints phase S before the tracks | `--health` at or under 15 min; a stack broken on purpose stops a full round within 20 min |
| RS8 | the key changes with a file under `engine/` or `contracts/json` and not with a file under `tests/`; a dep-info path outside the declared key paths fails the test | `archive-*` at or under 1 min on a hit |
| RS7 | the dry run puts each tier on the track of section 5.5; no two tracks claim the same card at the same position unless the pair is on an allow list with its reason; `install-trt` and the browser tiers name the `op-r3-web` install | one full round: total at or under 2 h 35 min, load bar of section 5.5 held |
| RS6 | no numeric step bound is left in `scripts/test/lib/round_*.sh` for a tier's main command; a tier without `budget_s` is listed "no budget yet" by the verdict | the sum of the critical track's budgets at or under 150 min |

### Coordinator steps

1. Before wave 1: an independent review of RS1 and RS5a against this plan (Opus), then the four lanes.
2. After each wave: merge with `--no-ff`, run the offline tests of `tests/scripts/`, `round.sh --dry-run`,
   then the pending wave runs of that wave's cards on a quiet host, and write the measured numbers into
   section 6 of this file.
3. From wave 2 on: `round.sh --health` after every merge batch of any work, `--health --installs` once on a day
   with a merge.
4. Phase exit (after wave 3): an Opus review of the whole round and CI pipeline for duplicate runs, rebuilds
   and repeated stack-ups, as the standards ask.
5. The lesson goes back to the shared standards repo (`standards/07-release-round.md`: health runs, artifacts
   by content, smoke first) as a change there, not here.
6. Cleanup after each merge: worktree, branch, lane scratch; `round_cache.py gc --apply` for old snapshots; the
   stale image list for the owner; free disk reported. The data disk is at 79% (377 GB free) today, and the two
   snapshot kinds are sized in RS3 and RS4 before they are kept.

## 8. Standards that apply and how each is checked

| Standard | Check |
|---|---|
| Shell: `shellcheck`, `shfmt`, every step bounded | the hooks on touched files; RS6's test that no bound is missing |
| Python: ruff, mypy, tests in `tests/` | the hooks; the tests of section 7 |
| Docker: BuildKit cache, no `--no-cache`, digest-pinned bases, non-root | `tests/test_dockerfile_hygiene.py` unchanged and green; RS1 adds no Dockerfile stage |
| Test integrity: every test in one tier, no unlisted skip | the tier matrix check with the `smoke` field; the verdict's partition proof in R |
| Supply chain: Trivy gate on every published image | the ledger skips only an identical digest with identical gate inputs; C6 always scans |
| No dead code, no second copy | `ROUND_SUFFIX` and the per-head tag are deleted in RS1; the image fields live only in the bake file and `image_keys.sh`, held equal by a test |
| Lanes and waves | section 7; no compose, database or GPU run in a lane |
| Docs against code | `scripts/docs/check_docs_vs_code.py` on each card's doc changes |
| Database and API rules | not touched: no query, route or schema changes |

## 9. How each requirement is measured (summary)

| Requirement | Number | Where it is read | Bar |
|---|---|---|---|
| 1 image reuse, scan per digest | `build-images` seconds; gate hits | `timings.tsv`, `gates.tsv` | 3 min no-op; zero scans of a known digest |
| 2 snapshots | `installs-v070`, `db-scale` seconds; restore seconds | `timings.tsv`, `snapshots.tsv` | 10 min; 80 min; restores under 10 min |
| 3 order and parallelism | round wall time; 5-minute load mean; idle minutes per card | `status.tsv`, `load.tsv` | 2 h 05 min target, 2 h 35 min limit; load at or under 48 |
| 4 unselected stacks | stacks named by `--only T` | the dry-run test; `status.tsv` | none outside T's `needs` |
| 5 harness health | `--health` wall time; setup reds in R | the health round folders; R's `status.tsv` | 15 min; 35 min with installs; zero |
| 6 budgets, early stop | time to exit with a broken stack; tiers over budget | the verdict | 20 min; listed, not hidden |
| 7 release-only | tiers without a smoke part | `tiers.toml` | only the rows of section 5.8 |

## 10. Risks

- **A kept artifact that should have been rebuilt.** Guard: the key is an identifier from the owning tool, a
  miss is the old path, `--no-reuse` exists, the verdict names every reuse, and C6 builds and installs cold.
- **Two images that should be equal are not** (a context that takes a test path). RS1's test names the image;
  until its `.dockerignore` is fixed that image is rebuilt per head and the others are still reused.
- **Two tenants on one card.** Only where the measured peak memory of both fits with 25% headroom and the
  condition of section 5.5 holds; otherwise serial on that card.
- **The estimates of section 6.** Five tiers have no green timing. RS0 runs first for that reason, and RS7 is
  planned from its numbers, not from this table.
- **Disk.** Snapshots and set-tagged images are new residents of the data disk. Sizes are measured before they
  are kept, old snapshots are deleted by the helper, images are listed for the owner.
