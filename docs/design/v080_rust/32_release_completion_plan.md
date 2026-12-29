# Plan 32: finishing 0.8.0

Status: **plan only, nothing built.** Rewritten 19 Dec 2026 after round RR14 (head `5f7b6cb60f`, verdict FAIL),
against `int/v080` at `a740f7a11f`; an independent second pass the same day (head `38c046f66a`) re-read the code
and the round's files, sorted every owner question and added what Appendix B lists. Every file, function and
line named here was read in that tree; every RR14 root cause is marked **verified** (the round's own logs or
JUnit files in the coordinator's private archive `.claude/work/rounds_history/v080-RR14/`, or the code) or
**inferred**, with the short reproduction that proves it (section 1.4). No code, test, Docker, GPU or install
was run for this plan.

Companion documents: plan [31](31_round_and_install_speed_plan.md) (round and install speed audit, items A1 to A13
and B1 to B8, owner decisions D1 to D4), plan [19](19_library_gpu_memory_plan.md) (card memory), plan
[20](20_test_integrity_plan.md) (the round), plan [29](29_ocr_range_profiles_plan.md) (OCR range engines),
[RELEASE_CHECKLIST.md](../../releases/RELEASE_CHECKLIST.md), the [v0.8.0 release notes](../../releases/v0.8.0.md),
the [upgrade ledger](../../releases/upgrade_0.7.0_to_0.8.0.md).

Marks: **[M]** measured (a round file), **[E]** read in the code (file:line at `a740f7a11f`), **[I]** inferred,
replaced by the step that measures it.

## 0. The job, the goal, the hard stop

**The user's job.** An existing detector finds the objects; the user labels them in their own classes, cluster
by cluster, then trains and promotes a model; the photo library sits beside it. 0.8.0 replaced the model server
with the native frame engine. This plan finishes 0.8.0 up to the point just before the tag.

**Done means:** every tier green on one full round (RR15) of the final head; images built once and scanned;
a fresh install and the upgrade from 0.7.0 both pass acceptance; browser checks at desktop and phone width;
README, docs site, screenshots, roadmap, changelog and release notes current; preliminary image and video speed
numbers; the owner's stack running on an A6000; the open issues this work completes closed with their evidence
(section 13.2).

**The release requirement on models (owner, 19 Dec): installs and upgrades must work.** Every model loads and
works after a fresh install **and** after an upgrade from 0.7.0, on each supported card size (12 GB, 24 GB,
48 GB), each proven by a named tier (section 5.4 item 6); a 12 GB card runs ingest and processing with the full
model set; readiness never waits on a model that cannot load: it fails within one poll and names the model.

**HARD STOP: no `v0.8.0` tag (not even local), no merge to `main`, no image push, no publish.** Those need the
owner's explicit yes after the hand-off. Section 15 lists what happens then.

A lane brief depends on nothing private: the coordinator's archive, its notes and the host's relay are named
only in coordinator steps.

**How to use this file.** Section 1 is the evidence, with the short reproduction of every cause that was not
proven (1.4). Section 2 holds the rules pasted into every lane brief. Section 3 lists the lanes and who touches
what. Sections 4 to 10 are the lane briefs: a Sonnet agent with no memory of this session executes a lane from
its brief and section 2 alone; 4.3 is the 12 GB card, 4.7 the models by task, the model screen and uploads.
Section 11 is the order of work. Section 12 maps every lesson, every red and every decision of the owner to
its change. Section 13 records the owner's answers and the open issues, section 14 the risks. Appendix A is
the owner's delete list, Appendix B what the second pass changed.

## 1. Evidence: round RR14

RR14 was a targeted round of 18 tiers. Its purpose was to prove earlier fixes and to document every error.

### 1.1 Wall clock, the "before" of every speed lane [M: `status.tsv`, console log]

| Phase | UTC | Minutes | What bounds it |
|---|---|---|---|
| preflight + phase 0 (builds, scan) | 13:48 to 14:58 | 70 | serial: images and audit 27, scan 13.4, test images 0.7, engines card 0 then card 1 3.5, nextest archive cpu then gpu 15.5 |
| phase 1 (CPU tracks + GPU 0) | 14:58 to 15:38 | 40 | `py-db` 39.4 and `rust-gpu-device` 39.7; `rust-host` (6.0) waited for `precommit` (20.9) |
| phase 2 (stacks) | 15:38 to 16:20 | 42 | `py-live-serial` 37.0 |
| phase 3 (installs and their tiers) | 16:20 to 20:28 | 248 | one track: 0.7.0 install, fresh install, acceptance 18.1, seed 15, browser tiers 17, `acceptance-upgrade` 128 (about 70 of it the engine rebuild after the upgrade, 35 a readiness wait that could not end), `example-wheel` 12 |
| UI apply + verdict | 20:31 to 20:41 | 10 | |
| **Total** | | **410 (6 h 50 min)** | a full round after this plan: about 2 h 30 to 3 h (section 5.1) |

### 1.2 Every red, its verified root cause, and the lane that fixes it

| # | Tier | Red | Root cause (verified against the log and the code) | Lane |
|---|---|---|---|---|
| R1 | acceptance-upgrade | `upgrade_seed` HTTP 422 `share_slug_needs_password` | **Harness.** `scripts/release/acceptance_phases_upgrade.sh:230` posts a share link with `slug` and no `password` to the **0.7.0** install. The rule is not new: v0.7.0 already refuses it (`src/services/sharing/links.py` at tag `v0.7.0`), so no 0.7.0 data holds such a link and the upgrade has nothing to migrate | F1 |
| R2 | acceptance-upgrade | `models READY 3 of 5: waiting for scrfd_10g_bnkps_uint8, arcface_w600k_r50_uint8 (UNAVAILABLE)`, ended by hand after 2,100 s of a 3,600 s wait | **Product, two defects. Verified in the code [E]; the log lines are gone (the archive holds neither the installer's wait output nor the engine log; the quoted line is from the coordinator's notes). The quoted line matches the code to the model: the seed's list (`UP_PRELOAD_DEFAULT`, line 35) holds three of the five required models and lacks exactly the two the wait named. Reproduction X1 (section 1.4) shows it offline in seconds.** (a) The seed writes a person's `OP_TRITON_PRELOAD` (four models plus three legacy ones, `acceptance_phases_upgrade.sh:35,132`); the upgrade renames it with its value (`scripts/lib/retired_env.sh:75`); `.env` wins over `.install/managed.env`; `docker-compose.yml:172` gives the engine exactly that list; the installer writes `OP_REQUIRED_MODELS` with the face pair (`setup-openprocessor.sh:5189`); on `standard` (`OP_MODEL_ON_DEMAND=false`) nothing ever loads a required model that is not in the list. Nothing checks that the list covers the required models. (b) `/ready` reports such a model `UNAVAILABLE` with no reason and `_api_ready_failed` (`scripts/lib/api_ready.sh:57-66`) treats that as "keep waiting" | S0 (the residency), F1 (the settings, the wait) |
| R3 | acceptance-upgrade | the acceptance phases after readiness never ran on the upgraded install | consequence of R2 | RR15 |
| R4 | example-wheel | `FAILED step promote: wheel_example is not listed ready by GET /models/` | **Example.** `scripts/examples/wheel_example_live.py:403-408,434-436,489` look for `cfg.model_name`; outside the `default` project the served name is `<slug>__<name>` (`src/config/projects.py:211`) | F6 |
| R5 | py-gpu (12 GB card) | 10 errors + 1 failure, one card-full condition in two shapes: 7 setup errors are `RESOURCE_EXHAUSTED` (`paddleocr_det_trt_uint8 workspace: 1513349200 bytes requested but the device reports 2345074688 free, of which ... 1073741824 must stay free`); the 3 `test_gpu_line_reader` setup errors are `INTERNAL` (`TensorRT createExecutionContext(kUSER_MANAGED) failed: ... weights: 2048 bytes requested ... of which 1513349200 are leased`); `/analyze` answers 500 | **Harness first, then product.** The first load was 231 MiB short (2,236 MiB free minus the 1,024 MiB reserve leaves 1,212 MiB against the 1,443 MiB asked). **The card was that full because the harness stack ran engines sized for a 48 GB card [M + E]:** it mounted the test model repository (`OP_TEST_MODELS`, `scripts/test/lib/round_stacks.sh:34`), whose configs carry the `full` profile's batches (detector 64, face detector 64, face embedder 128), while a 12 GB install writes 16, 16 and 32; the engine records of that repository give the three models 3,095 MiB of working memory at those batches against about 775 MiB at an install's (section 4.3.1). `card_residency.sh` copies the install's preload list and on-demand switch only, so its header's "what a 12 GB install runs" was not true of the engines. An honest stack would have had about 2.3 GiB more free and the load would have fit (reproduction X3). The product gaps the refusal exposed are real all the same: nothing unloads an idle model when an on-demand load is refused (`src/clients/model_residency.py:150-166`). The same governor refusal met while TensorRT creates a context leaves the engine as `INTERNAL`: `over_budget` (`engine/crates/frame_engine/src/repository/native.rs:403-408`) knows only `LoadError::Vram`, and the context call wraps the refusal in a TensorRT call error (`engine/crates/gpu_trt/src/context.rs:97-114`). Also: `/analyze` turns the refusal into a bare 500 (`src/routers/analyze.py:124-128` lets only three error types through), and `footprint_preload small` adds OCR "from 12 GB" by whole GiB (`scripts/lib/footprint.sh:177`), which a 12 GB card (12,206 MiB free) never reaches | V0, F3, F3a, S0 |
| R6 | py-offline | `test_a_model_another_caller_is_loading_is_waited_for` | **Product race.** `_ready_after_failed_load` (`src/clients/model_residency.py:128-141`) reads `is_ready` and then the index as two calls; a model that turns READY between them is neither ready (first read) nor LOADING (second read), so the refused load is raised although the model serves | F3 |
| R7 | py-offline | `test_an_unset_or_empty_image_directory_fails_naming_the_variable[None]` and `[]` | **Test.** The child run's first failure is the autouse module fixture `engine_models` (`tests/gpu/conftest.py:35-43`, added by `5c21e21157`): it fails or connects before the module's own input check runs. The child printed `1 error` in 13.6 s and never the expected line | F5 |
| R8 | py-offline | `test_closing_the_walk_early_does_not_scan_the_rest_of_the_tree`: `assert 41 < 41` | **Test.** The one worker thread scans 40 one-file folders faster than the loaded host schedules the consumer's `close()` (`tests/curation/test_bulk_ingest_preflight.py:145-162`); the product's stop flag (`walk.py:88-90`) is right | F5 |
| R9 | py-offline | `test_pool_reaches_restarted_server_within_bound`: `Failed to bind to address 127.0.0.1:38935` | **Test.** It stops a gRPC server and binds the same TCP port 28 s later (`tests/test_triton_reconnect.py:58-69`); another process took the port (the pool's log shows `Failed parsing HTTP/2 ... got frame type 79`) | F5 |
| R10 | py-live | teardown error in `test_listing_crops_makes_no_engine_call_and_a_thumbnail_is_made_once` | **Test.** `files()` (`tests/live/test_live_derived_files.py:80-84`) lists then `stat`s while the product's project delete removes the files | F5 |
| R11 | installs-fresh-seed, fe-live (2 tests) | `GET .../library/vehicles` answers 500: `sighting_count` 0 breaks `ge=1` | **Product.** `stats_sql` counts `count(DISTINCT bx.box_key)` (`src/db/repos/library_vehicle_reads.py:109,124`); `box_state.box_key` is nullable (`src/db/models/item_state.py:257`) and a plate a person typed has none, so a vehicle known only from typed plates counts 0 sightings | F4 |
| R12 | fe-live (2 tests) | a video tile's `images/{id}/thumbnail` answers 404 on `library/recent` and `library/videos` | **Product.** `PhotoTile.svelte:130-146` always requests `thumbnail_url`; a video has no poster until its analysis wrote one (`src/services/curation/derived_files.py:149`), and the tile wire already says so in `analysis_words` (`src/schemas/curation/library_organise.py:384`) | F4 |
| R13 | fe-live (1 test) | axe `aria-prohibited-attr`, 35 nodes | **Product.** `CropCard.svelte:441-446`: a `<span>` with `aria-label` and no role | F4 |
| R14 | fe-live (1 test) | route `/` timed out waiting for `/p/`; the page went to `/projects` | **Test.** With several libraries and none used last the product sends `/` to `/projects` by rule (`frontend/src/lib/projects/signInHome.ts:36-40`); `frontend/e2e/fixtures/live_routes.py:296` hard-codes `redirects_to='/p/'` | F4 |
| R15 | fe-live (1 test) | unlisted skip of `/p/[project]/library/videos/[imageId]` | **Harness.** The line exists in `scripts/dev/gate_skips.txt:15` but its regex starts `...real_ids\[/p/`; the test id is `[chromium-/p/...` | F4 |
| R16 | fe-live (4 tests), seed check | no `verify_rejected` region, the workspace serves no map | **Seed. Inferred [I]:** the seed sends library photos the workspace already holds (the workspace step's own `send_to_project` phase ran first), and a duplicate gets no place and is not processed again (`round_seed.py:15-18`). The round's seed log shows `send_to_workspace: ok` and then the two gaps, and no count of duplicates, so it neither proves nor refutes this. Proven first offline (lane F6 item 7, a fake API), then live by the proof wave (X5) | F6 |
| R17 | fe-live (2 tests), seed check | people list empty in the seed library | **Harness. Verified [M]:** the seed log reports `faces_total: 35`, `faces_unassigned: 35`, `people: null`: the COCO photos hold faces of 35 different people and no person with several photos, because the input `OP_R3_SEED_FACES` gave no face set and nothing refuses that (`round_install.sh:66-70`, `round_seed.py:189`) | F6 |
| R18 | fe-live (1 test), seed check | `GET .../ingest_profiles` answers 502 from the front (`engine/crates/op_api/src/forward/mod.rs:185`, "The API did not answer correctly") | **Unknown; the evidence is gone** (no API log was kept, and no container of the round exists). What the round's files do show [M]: the same list call answered while the seed made its profile (17:38:28 UTC), then 502 in the check 26 s later and again in `fe-live` 12 minutes later, so it is a state of the workspace, not a blip; and the front answers 502 only when the Python API breaks the connection without a valid answer (`forward/mod.rs:165-187`), which a Python exception (a 500) never does. Reproduction X4 (section 1.4), minutes on the CPU | F4 |
| R19 | API log | `ExceptionGroup` / `anyio.BrokenResourceError` logged when an event-stream client leaves (6 times) | **Product.** FastAPI 0.165's keepalive sender for `EventSourceResponse` (`fastapi/routing.py:641-663`), used by `src/routers/curation/events.py:44` | F4 |
| R20 | both installs | seven `config.pbtxt` files at mode 0600 | **Product.** `scripts/lib/config.sh:152,193` write through `mktemp` and `mv` | F2 |
| R21 | fe-live | `.../videos/{id}/file` answered 416 once | not a defect by the route's contract (`library_videos.py:99-103`); F4 confirms the player's own request | F4 |

Green in RR14: precommit, release-checks, rust-host, py-db, rust-gpu-device, rust-stack, py-export,
py-live-serial, acceptance (fresh), fe-live-writes, fe-passkeys, fe-ui-acceptance.

### 1.3 Claims in the coordinator's notes that the code does not support

- "0.8.0 refuses a share link with a chosen address and no password; check what the upgrade does to such links":
  the rule is in v0.7.0 too. No migration is needed (R1).
- "The installer keeps the old `OP_MODEL_PRELOAD` through `write_footprint_env`": the carried value was a
  **person's** value in `.env`, which the installer keeps by design (`env_set_default`,
  `setup-openprocessor.sh:1975-1986`). An installer-computed value lives in `.install/managed.env` and is
  replaced. The defect is the missing check that the list covers the required models (R2).
- "`OP_UID`, `OP_GID`, `OP_STOP_GRACE_JOBS`, `OP_MODEL_CACHE_DIR`, `OP_SOURCE_EXTRA_ROOTS` each need a migration
  decision": four of the five differ by the harness's own choices (section 4.1.2).
- "The py-offline input test fails because the round's inputs leak into the child": the new autouse fixture is
  the cause; a leaked engine address only adds the 13 s (R7).
- "`/library/videos/[imageId]` goes green when the seed is fixed": it is a listed skip whose line does not match
  (R15).
- "Add a preflight check for the veth rule": it exists (`pf_veth_rule`, `scripts/test/lib/round_preflight.sh:373`).
- "The 12 GB stack runs what a 12 GB install runs" (`scripts/test/lib/card_residency.sh:9`, and this plan's
  first version): true of the preload list, false of the engines (R5). The test model repository's configs are
  also older than the tracked ones (face detector 64 against 16, face embedder 128 against 32 since `4e7ca9d87e`).
- "The other photo app runs its models in about 2 GB": its documentation states no GPU memory figure at all
  (section 4.3.9). Our own measurement of it is about 0.85 GiB (plan 19 section 1.1).
- "Only issue #510, and perhaps #498 and #513, can close" (this plan's first version): plan 21 section 2.1 already
  maps ten open issues to work that 0.8.0 carries (section 13.2).

### 1.4 Every cause that was inferred or lost: where its evidence is, and its short reproduction

No full round is run to see a log again. Each row is proven by a step of minutes in session E1a (section 11.1),
beside the lanes, so the lanes fix proven causes and RR15 confirms. `<X>` is a throwaway round folder.

| Id | Cause | Evidence that still exists | Reproduction (command, card, minutes, what it saves) |
|---|---|---|---|
| X1 | R2: after the upgrade the engine never loads two required models; readiness waits for them | none of the logs (the archive has six lines of `acceptance-upgrade.log`); the kept 0.7.0 install folder is the state **before** the upgrade | Offline, seconds, no card: lane S0's red test `.venv/bin/python -m pytest tests/services/test_readiness_by_set.py -q --no-cov` (with the seed's own list, three of the five required models, `models_not_ready` reports exactly the two models RR14 waited for; after the fix it reports none) and lane F1's `tests/installer/test_env_upgrade.py -k start_list` (the seed's `.env` lines through `migrate_retired_env`). The red lines go into the lane reports. Live: the first slice of RR15, where a readiness failure now ends within one poll with the engine log saved (lane R2) |
| X2 | What each model holds on a 12 GB card | the engine records beside every built engine (TensorRT's own device-memory figure per profile, section 4.3.1); RR14 saved no memory reading | **M0**: `scripts/bench/model_vram_table.sh --card 1 ...` (lane V0, section 4.3.8), GPU 1, about 15 minutes once the images and V0's first commit exist (about T0+2.5 h); writes `vram_table.json` and `.md` |
| X3 | R5: the 12 GB refusal came from engines sized for a 48 GB card | the engine records and the two sets of configs [M + E] | first M0 (X2): the library ingest set and each task model load on engines of the card's profile with no refusal; then the proof wave: `scripts/test/round.sh --out <X> --only py-gpu,vram-table` on the head that holds lanes V0, F3 and F3a; GPU 1; tests 10 minutes after the build. Expected: all 97 tests of `py-gpu` green with no eviction counted |
| X4 | R18: `GET .../ingest_profiles` answers 502 | none | lane F4's new live test (4.4 item 5) in the proof wave: `--only py-live` (stub engine, CPU, tests 3 minutes after the build); the stack's API and front logs are saved by lane R2's capture. If it is green there, the same call runs on the seeded install of X5, whose API log is saved too |
| X5 | R16: no map and no rejected region in the seed workspace; R17 with the face set; R11 to R15 on a real install; R4 | the seed log (gaps only) | the proof wave: `--only fe-live-writes,fe-live,example-wheel` (a fresh install, the seed, the check, the browser tiers, the wheel example); GPU 2; about 75 minutes, in the background |
| X6 | R19: the event-stream error on a client that leaves | the 6 log lines quoted in the notes; no traceback file | offline, seconds: lane F4's red test with an ASGI client that disconnects (4.4 item 4) |
| X7 | R21: the 416 on a video file | one line of the `fe-live` log | read in the browser trace of X5; no step of its own |

The readiness after an upgrade (X1) is the one cause whose **live** proof waits for RR15's first slice: an
upgrade is an install, a restore and an engine build, not a step of minutes. It is bounded instead: the offline
reproduction is exact, the readiness now fails within one poll, and the slice keeps the engine's log.

## 2. Rules for every lane (the coordinator pastes this block into every brief)

1. **Worktree.** `.claude/worktrees/<lane>` on branch `lane/<lane>` from the head named at spawn. Link the main
   checkout's `.venv`, `frontend/node_modules` and `docs-site/node_modules`; never `pip install`, `npm ci` or
   `npm install` in a worktree. A Rust lane sets `CARGO_TARGET_DIR` to `.claude/tmp/<lane>/target` and uses the
   shared `sccache`.
2. **Light checks only.** The touched tests; `.venv/bin/pre-commit run --files <touched>`; `cargo test -p <crate>`
   and `cargo clippy -p <crate>` for a touched crate; `npm run check` and the touched vitest files for the
   frontend; `scripts/test/round.sh --dry-run` when the round changes. **No** Docker, compose, GPU, database
   tier, live tier, full suite or `--all-files`. A test that needs one of those is written and listed in the
   report as **pending wave run**.
3. **Red first.** Write the failing test named in the brief, run it, keep the red line for the report, then fix,
   then show it green. A test never seen red is not evidence.
4. **Docs before code.** Read the pages named in the brief for the pinned version and cite them in the commit
   body. Use the documented pattern or the library's own feature; custom code needs one sentence of why.
5. **Commits.** One per concern, conventional message (`fix(scope): ...`), hooks on, never `--no-verify`, never a
   new `# type: ignore` or `noqa` without the reason the hook accepts, no `git stash`, never `git commit` under
   `timeout`. Never push, never merge.
6. **Project standards.** No dead code and no compatibility shim: delete what a change supersedes in the same
   commit. Fail closed. Class identity is the name, never an index. SQL only in `src/db/repos/`; project queries
   inside `project_tx`. After a route or wire model change run `make contracts` and commit `contracts/` in the
   same commit. User-visible text in US spelling. No host path, private name or private data in a tracked file
   (`.venv/bin/python scripts/codegen/check_naming_leaks.py` must print no hit). Public data only (COCO, Open
   Images, the public face set).
7. **Waits.** Every wait bounded; no poll loop to watch a job; no `pgrep -f`. A lane that would only wait ends
   with "pending: X".
8. **Corner-cut checklist** (answer each line in the report): root cause named, not a symptom; no retry added to
   hide a failure; no assertion relaxed; no skip added; no timeout raised without a measurement; every new
   branch has a test; nothing left "for later" without saying so; the brief's done commands were run.
9. **Report.** Commits (hash, subject); the red and green line of each test; pending wave tests and what each
   must show; any name or rule decided outside the brief; files touched outside the brief's list (should be none).

**Standing code standards and how each is checked in this plan.**

| Standard | Applies to | Check |
|---|---|---|
| Database | F4 (vehicles SQL), S1 (the settings row through its repository), U0 (revision 0107), T1 (revision 0108) | SQL stays in `src/db/repos/`; the query-plan test of the changed statement (`tests/db/test_vehicle_analyst_plans.py`, `tests/db/test_models_site_plans.py`) in the DB tier; one Alembic head (`tests/db/test_migrations.py`); a round trip test per revision; one session per request |
| API | F1 (`/ready`), F3 and S1 (typed refusals), S0, S1 (the catalog route, the settings section), U0 (the upload form), F4, T1 | thin handlers over services; no handler blocks (a conversion is a job of the export worker); `make contracts-check`; frontend types from the contract (`frontend/src/lib/contract/*`) |
| Python | every Python lane | `ruff`, `mypy`, `bandit` and the ratchets through pre-commit on touched files; `check_layering.py` |
| Rust | F3a, F3b, T3 | `cargo fmt`, `clippy`, `test`, `deny` hooks scoped to `^engine/` |
| Svelte | F4, S2, T2, H0 | `npm run check`, vitest, Prettier hook; the page opened in a browser at 1440 and 430 px in the proof wave and in RR15 |
| Shell | V0, F1, F2, F3, S0, U0, R1 to R4 | `shellcheck`, `shfmt` hooks; every wait bounded and signal based |
| Docker | R1 (build order), F2, S0 (the compose default) | the image audit, smoke and size budgets of `scripts/release/build_and_publish.sh`; Trivy on the final build |

## 3. The lanes

Two coding sessions (E1a, E1b), then one test round (E2), then the release material (E3); section 11 has the clock. Sizes are agent wall time and are estimates [I].

| Lane | Branch `lane/...` | Goal in one line | Model, effort | Size | Starts |
|---|---|---|---|---|---|
| V0 | `v8-vram-table` | One command measures each model's memory on engines built for the card; the 12 GB stack runs those engines | Sonnet, medium | 3 h | E1a, GO; its first commit after about 2 h; merges first |
| F1 | `v8-fix-upgrade-settings` | The upgrade migrates every setting by a table; readiness names what blocks it | Sonnet, high; Opus review | 4.5 h | E1a, GO |
| F2 | `v8-fix-installer-waits` | Step timings, health waits that stop on a dead container, config files at 0644, no root-owned leftovers | Sonnet, medium | 3 h | E1a, GO |
| F3 | `v8-fix-12gb` | A refused load makes room and retries; a typed refusal; the 12 GB class gets its profile | Sonnet, high; Opus review | 5 h | E1a, GO; its commit 1 (the signatures) after about 1.5 h |
| F3a | `v8-fix-12gb-refusal` | The engine reports every card-full refusal with one status, and when each model was last used | Sonnet, high | 3.5 h | E1a, GO |
| F3b | `v8-fix-12gb-engine` | Engine-side memory cuts, only if M0's rule asks | Sonnet, high; Opus review | up to 4 h | E1a, after M0 |
| S0 | `v8-models-by-set` | Every model loads for the work that needs it; the library ingest set at start; YOLO26 the one default detector; the on-demand switch retired; video and the GPU sequencer under the new rule | Sonnet, high; Opus review | 8 h | E1a, from F3's commit 1 |
| S1 | `v8-model-catalog` | The model catalog route, the stored on/off list, the stages of a model that is off, refusals by name | Sonnet, high; Opus review | 7 h | E1b, from the head E1a ends on |
| U0 | `v8-upload-as-model` | An uploaded detector is a model like any other: its purpose, its task read by the backend, a conversion that makes room, the two acceptance phases | Sonnet, high; Opus review | 6 h | E1a, GO |
| S2 | `v8-model-screen` | The Cropwright screen: every model, its memory, on and off, uploaded detectors in the same list, the upload form's purpose field | Sonnet, high | 5.5 h | E1b, from S1's commit 1 |
| F4 | `v8-fix-product-reds` | Vehicles list, video tile, badge, event-stream log, the 502, the two harness lines | Sonnet, high | 4 h | E1a, GO |
| F5 | `v8-fix-load-tests` | Four tests made deterministic under host load | Sonnet, medium | 2.5 h | E1a, GO |
| F6 | `v8-fix-seed-examples` | Wheel example served name, seed gaps, waiters that cannot spin | Sonnet, high | 4 h | E1a, GO |
| R1 | `v8-round-build` | Scan as its own step and only when its inputs change, pinned OS refresh, small timing budget | Sonnet, medium | 2 h | E1a, GO |
| R2 | `v8-round-evidence` | Every new round flag, named tier sets, the round's own tier list, known reds skipped, evidence before teardown, cleanup in the round | Sonnet, high | 4 h | E1a, GO; merges first of the round lanes |
| R3 | `v8-round-scheduler` | A dependency scheduler, three install tracks, the frozen 0.7.0 snapshot, engine reuse, the card-size tiers | Sonnet, high; Opus review | 7 h + 0.5 h joining | E1a, GO |
| R4 | `v8-round-release-tiers` | Speed runs, leak runs, screenshots and the owner stack as committed round steps | Sonnet, high | 4 h + 0.5 h joining | E1a, GO |
| P1 | `v8-speed-engine-cache` | Prepared ONNX and FP16 graphs kept between engine builds | Sonnet, high; Opus review of the key | 4 h | E1a, GO |
| L0 | `v8-leak-check` | A bounded memory leak check with pass bars | Sonnet, medium | 3 h | E1a, GO |
| T1 | `v8-rename-backend` | The old model server's name leaves wire, code and database (Python side) | Sonnet, high; Opus review | 6 h in E1a, 1.5 h in E1b | E1a, GO (the branch, reviewed, not merged); E1b: a fresh agent re-runs its codemod on the merged head |
| T2 | `v8-rename-frontend` | The same in the frontend | Sonnet, medium | 2.5 h in E1a, 0.5 h in E1b | E1a, from T1's commit 2 (the branch, not merged); E1b: applied again after S2 |
| T3 | `v8-rename-engine` | The same in the Rust engine, dashboards, Docker files | Sonnet, medium | 1.5 h | E1a, GO |
| H0 | `v8-hero-boxes` | Box overlay proven right; the README hero made from `/detect` and checked | Sonnet, high | 3.5 h | E1a, GO |
| D1 | `v8-docs-text` | Docs site and READMEs say what 0.8.0 does; the models page; roadmap and the feature index | Sonnet, medium | 4 h in E1a, 2.5 h in E1b | E1a, GO (items 1 to 4); E1b: the models guide and the rename wording |
| D2 | `v8-readme-landing` | The README and the landing page as the front door | Sonnet, high; Opus reviews the copy | 2 h | E1a, GO |
| D3 | `v8-docs-shots` | Every screenshot re-shot from the final install and looked at | Sonnet, medium (+ a Sonnet vision review) | 2.5 h | E3, RR15 green |
| D4 | `v8-changelog` | CHANGELOG, release notes, upgrade notes | Sonnet, medium | 2 h draft + 1 h final | E1a, GO (draft); final in E3 after the speed runs |
| C1 | `v8-repo-cleanup` | Reusable private scripts become committed tooling with tests | Sonnet, medium | 2.5 h | E3, RR15 green |

28 lanes. Session E1a runs 24 of them (21 start at GO; S0 and T2 start from another lane's commit; F3b runs
only if M0 asks); session E1b runs S1 and S2 and finishes T1, T2 and D1; session E3 runs D3, C1 and D4's
final part. No Opus lane. Opus reviews before the merge: F1 (the upgrade rules), F3 (eviction policy), F3b (if
it runs), S0 (residency, the retired switch, video and the sequencer), U0 (the registry change and the claim),
S1 (the catalog's rules, the stages of a model that is off, the refusals), R3 (scheduler), P1 (cache key), T1
(schemas, migration, error codes), the README copy. The plan itself was reviewed three times: by a Sonnet
reviewer against the code, by an independent second planning pass, and by an Opus reviewer whose every
blocker and fix is resolved in this text (Appendix B).

**Bases and joining commits.** A lane's done commands run on its own base, named in its brief. Three lanes
start from another lane's commit instead of the session's head: S0 from F3's commit 1 (the signatures it
wires), T2 from T1's commit 2, S2 from S1's commit 1. R3 and R4 are written against the head at GO, where
lane R2's flags do not exist yet; after R2 and R1 have merged, the coordinator resumes the R3 agent and then
the R4 agent, in the same session, for one joining commit each on the merged head (the commands are in their
briefs). A session cannot resume another session's agents: T1 and T2 finish their branches in E1a, and in
E1b a fresh agent gets the same brief plus "the branch `lane/<name>` holds the work: re-run its codemod on
this head, fix what the new code needs, run the done commands". The docs lanes D1, D2 and D4 use the names of
section 7.3 from the start. Haiku: the mechanical file moves of section 9.2 (coordinator's own, not a lane).

**After every merge the coordinator regenerates what several lanes generate**, so no lane resolves a conflict
in a generated file: `make contracts` (lanes F3, S0, U0, S1, T1 change `contracts/`),
`.venv/bin/python scripts/codegen/env_reference.py` (lanes F1, S0, F3b change the settings catalog), then the
offline guard tests.

### 3.1 Who touches what, and the merge order

| Lane | Files it owns | Shared with | Rule |
|---|---|---|---|
| V0 | new `scripts/test/profile_test_models.sh`, `scripts/bench/model_vram_table.py` and `.sh`, their tests; `scripts/bench/gpu_memory_budget.py` (`--budget-mib`); `scripts/test/lib/round_build.sh` (the engines function, lines 43-57); `scripts/test/lib/round_stacks.sh` (`_stack_exports`, the `stack-gpu` track's body, the new tier's runner); `scripts/test/tiers.toml` (the row `vram-table`); `scripts/test/lib/card_residency.sh` (header); `tests/scripts/test_round_sh.py` (its own test functions) | R1, R3 (`round_build.sh`: other functions), R1 and S0 (`round_stacks.sh`: other lines), R2 to R4 (`tiers.toml`: other rows), F3 and S0 (`card_residency.sh`), R1, R2, R3 (`test_round_sh.py`: each adds test functions, none edits another's), L0 (imports the budget tool's parsers) | **first** |
| F1 | `scripts/lib/retired_env.sh` (the four names, the reset list), `src/config/retired_env.py`, `contracts/json/retired_env.json`, `scripts/lib/api_ready.sh` (`_api_ready_failed`, `_api_ready_assess`, `api_ready_wait`), `src/services/models/model_wait.py`, `setup-openprocessor.sh` (the migration call and the summary lines named in 4.1), `src/config/env_catalog.toml` with its generated `docs-site/docs/configuration/environment-reference.mdx` and `scripts/lib/env_managed_keys.sh` (one row, `OP_READY_STALL_S`), `scripts/release/acceptance_phases_upgrade.sh`, `scripts/release/acceptance_run.sh` (the stop rule), new `scripts/release/env_keyset_diff.py` and its allow file, `tests/installer/test_env_upgrade*.py`, `tests/installer/test_api_ready.py`, `tests/test_model_wait.py`, `tests/release/test_acceptance_upgrade.py`, `test_acceptance_run.py`, `tests/release/test_env_keyset_diff.py` | F2, F3, S0, S1 (`setup-openprocessor.sh`: other functions), F2 (`api_ready.sh`: `wait_http`), S0 (the retired lists and the universe test: the on-demand names; `acceptance_phases_upgrade.sh`: `carry_env`), S0 and F3b (the settings catalog: other rows), U0 (`acceptance_run.sh`: the phase list) | after F3, before F2 and S0 |
| F2 | `setup-openprocessor.sh` (`log_step`, `run_health`, the timings summary), `scripts/lib/api_ready.sh` (`wait_http`), `scripts/lib/model_setup.sh` (`retry_step`), `scripts/lib/config.sh` (`config_replace` and the two writers at 152 and 193), the uninstall path, new `tests/installer/test_wait_http.py` and `test_install_timings.py`; it hands lane D1 its two lines for `INSTALLATION.md` in its report | F1, F3, S0 (`setup-openprocessor.sh`), F3, F3b and S0 (`config.sh`: other functions) | after F1 |
| F3 | `src/clients/model_residency.py` (`_ready_after_failed_load`, `ensure_loaded`, `ensure_loaded_sync`, `load_unloaded`, `call_reloading`, the `MakeRoom` and `_SyncClient` protocols), `src/clients/model_client.py`, `src/clients/engine_control.py`, `src/services/models/idle_unload.py` (`make_room`), `src/routers/analyze.py`, `src/core/error_handlers.py`, `src/schemas/curation/config_common.py` (`model_memory_full`), `contracts/**` (that code), `src/core/metrics.py` (one counter), `scripts/lib/footprint.sh` (`footprint_gpu_profile`, the two constants), `src/config/footprint.py` (the same constants), `setup-openprocessor.sh` (`_profile_for_free_gb` and its three callers, the two calls that pass free memory), `scripts/lib/config.sh` (`generate_env_file`: the unit of its call), `scripts/test/lib/card_residency.sh` (the unit of its call), `config_templates/profiles/small.json`, `tests/clients/**`, `tests/test_footprint_tables.py`, `tests/scripts/test_card_residency.py` | S0 (`model_residency.py`, `idle_unload.py`, `footprint.sh`, `footprint.py`: other functions; `tests/clients/**`: the tests that set the on-demand switch), S1 (`config_common.py`: another code), F1, F2, S0 (`setup-openprocessor.sh`), F2, F3b, S0 (`config.sh`), T1 (renames) | after F3a; before F1, S0 and T1 |
| F3a | `engine/crates/gpu_trt/src/context.rs`, `errors.rs`, `engine/crates/frame_engine/src/repository/native.rs`, `repository/statistics.rs`, `engine/crates/frame_engine/src/models/metrics.rs` (one value per model), `engine/crates/frame_engine/src/models/trt/**` (only where a context is created), their tests | F3b, T3 (the metric's rename in `metrics.rs`, comments) | before F3, F3b and T3 |
| F3b | `scripts/lib/config.sh` and `config_models.sh` (the per-profile batches), `engine/crates/ppocr_rs/src/buckets.rs`, `engine/crates/frame_engine/src/models/trt/range.rs`, `engine/crates/frame_engine/src/models/config.rs`, one footprint cell with its twin, one catalog row with its generated files | F2 and S0 (`config.sh`), F3 and S0 (footprint files), F1 and S0 (the catalog), F3a, T3 | after F3a, F1 and F2; before S0 |
| S0 | new `src/domain/model_sets.py`, new `src/services/models/residency.py`, `src/config/settings.py` (`YOLO_MODEL`), `src/clients/model_residency.py` (`on_demand`, `loads_on_demand`), `src/services/models/model_readiness.py`, `src/services/models/idle_unload.py` (the docstring, `BASE_MODELS`, the `allow` of `run_pass` and `serve_claims`), `src/services/periodic/model_idle_unload.py`, `src/services/periodic/home_sequencer.py` (the list it passes), `src/services/engine_inference.py` and `src/services/sync_model.py` (the wiring), `src/services/library/video/analyse_job.py` (`_stream_loading_model`), `src/clients/video_engine.py` (the error's model), `src/schemas/models.py` (the note list), `scripts/lib/retired_env.sh`, `src/config/retired_env.py` and `contracts/json/retired_env.json` (the on-demand names only), `tests/installer/test_env_upgrade_universe.py` (one line), `scripts/release/acceptance_phases_upgrade.sh` (`carry_env`'s expectation), `scripts/lib/model_groups.sh`, `scripts/lib/compose_files.sh`, `scripts/lib/footprint.sh` (`footprint_preload`, the residency cells and lines), `src/config/footprint.py` (the same cells, `sequencer_enabled`), `scripts/lib/config.sh` (the detector's entry), `scripts/lib/cli_core.sh:428`, `setup-openprocessor.sh` (the ingest detector default and the start-list callers), `docker-compose.yml` (lines 146-172), `docker/test/compose.real-engine.yml`, the two detector `config.pbtxt` counts, `examples/ingest_profiles/coco80.json`, the settings catalog rows of the retired switch with the generated files, `scripts/test/lib/card_residency.sh` (the switch), `scripts/test/lib/round_stacks.sh:157`, `frontend/e2e/fixtures/live_seeds.py:33`, `docs-site/docs/operations/ingest-load-profile.mdx`, its new tests and every existing test that names the switch (`tests/clients/**` among them) | F3, F1, F2, F3b, V0 (above), S1 (`residency.py`: S1 adds one argument), U0 (`schemas/models.py`: another class), T1 (renames), T3 (config comments) | after F3, F1, F2, (F3b), U0; before T3, S1 and T1 |
| S1 | new `src/schemas/model_catalog.py`, `src/services/models/model_catalog.py`, `src/routers/models_catalog.py` and its mount in `src/app/factory.py`, new `src/db/repos/model_usage.py`, `src/db/scope_allowlist.py` (one entry), `tests/db/test_models_site_plans.py` (one test), `src/services/server_settings/**`, `src/schemas/curation/admin_settings.py`, `src/routers/curation/admin_settings.py`, `src/services/system_capabilities.py`, `src/services/curation/stage_switches.py`, `src/domain/processing_choice.py` (`family_for`), the callers of `FAMILIES`, `src/schemas/curation/config_common.py` (`model_disabled`), `src/services/models/residency.py` (the `off` argument), `tests/services/test_uploads_are_models.py` (case (e)), `setup-openprocessor.sh` (the settings import line of the plate detector), `docs/design/curation_api_contract.md`, `contracts/**`, its tests | all merged before it starts (its base is the head E1a ends on); S2 (reads the contract), T1 (renames) | first of E1b; before S2's merge and T1 |
| U0 | `src/db/models/training.py` (two columns of `Model`), new revision `0107_model_purpose`, `src/db/repos/model_uploads.py`, `src/routers/models_export.py` (the form of `upload_model`), `src/schemas/models.py` (`ExportTaskStatus`), `src/services/models/model_export_jobs.py` and `model_export.py` (carrying the fields, reading the task, the card claim), `src/domain/model_families.py` (`MODEL_TASKS`), new `scripts/release/acceptance_phases_models.sh`, `scripts/release/acceptance_run.sh` (two entries of the phase list), `tests/models/**`, `tests/release/test_acceptance_models_work.py`, `test_acceptance_uploaded_detector.py`, `contracts/**` | F1 (`acceptance_run.sh`: the stop rule), S0 (`schemas/models.py`: another class), T1 (renames; its revision follows this one) | after F1; before S0 (so the one-head check of every later lane sees 0107) |
| S2 | `frontend/src/routes/admin/models/+page.svelte`, new `frontend/src/lib/models/modelCatalog.ts`, `modelCatalogController.svelte.ts`, new `frontend/src/lib/components/models/ModelCatalogTable.svelte`, `CardMemoryBar.svelte`, `frontend/src/lib/components/models/AddDetectorPage.svelte` and `frontend/src/lib/models/detectorUploadController.svelte.ts` (the purpose field), their tests, one live test, `frontend/CHANGELOG.md` `[Unreleased]` | T2 (renames), F4 and H0 (the changelog file: one line each) | after S1; before T2 |
| F4 | `src/db/repos/library_vehicle_reads.py`, `frontend/src/lib/components/library/PhotoTile.svelte`, `frontend/src/lib/components/CropCard.svelte`, new `src/core/stream_disconnect.py` and its mount in `src/app/factory.py` (or the two `requirements` pins), `src/services/library/tiles.py`, `src/domain/video_words.py`, `frontend/e2e/fixtures/live_routes.py`, `scripts/dev/gate_skips.txt`, new `tests/live/test_live_ingest_profiles_list.py`, their tests | S1 (`factory.py`), T1, T2 | before S1, T1 and T2 |
| F5 | `tests/test_gpu_core_routes_inputs.py`, `tests/gpu/conftest.py`, `tests/curation/test_bulk_ingest_preflight.py`, `tests/test_triton_reconnect.py` (renamed, see 4.5), `tests/live/test_live_derived_files.py` | T1 (the renamed test file) | before T1 |
| F6 | `scripts/examples/wheel_example_live.py`, `scripts/release/acceptance_phases.sh`, `scripts/test/lib/round_seed.py`, `scripts/test/lib/round_seed_workspace.py`, `scripts/validation/ch4_live_api.py`, their tests | T1 (`triton_name` in the example) | before T1 |
| R1 | `scripts/test/lib/round_build.sh` (`build_images`, new `build_scan`, `BUILD_ITEMS`), `round_stacks.sh` (`tier_rust_gpu_device`), `round_preflight.sh` (the scan's tool, the face-set input), `scripts/test/test_inputs.env.example`, `scripts/release/build_and_publish.sh` (a scan-only mode), `tests/scripts/test_round_sh.py` (its own test functions) | V0, R3 (`round_build.sh`: other functions), R3 (`round_preflight.sh`: the new track names), V0, R2, R3 (`test_round_sh.py`) | R2, then R1, then R3 |
| R2 | `scripts/test/round.sh` (**all** argument parsing: `--set`, `--scan`, `--keep`, `--resume-green`, `--snapshot-from`, the named phases; `phase4`, `verdict_args`, `cleanup_notes`, `on_exit`), `round_core.sh` (`tier_run`, `teardown_all`, `register_down`, new `EXTRA_PHASES`), new `lib/round_evidence.sh`, new `lib/round_cleanup.sh`, new `scripts/test/known_red.tsv`, `scripts/test/tiers.py`, `tiers.toml` (`[sets]` only), `scripts/codegen/check_tier_matrix.py`, `scripts/dev/gate_verdict.py` | R1, R3, R4, V0 | **first** of the round lanes |
| R3 | `scripts/test/round.sh` (`PHASE_TRACKS`, `run_phase`, `run_phases`, `wait_detached`, `plan_check`; no argument parsing), `round_core.sh` (`TRACK_PHASE`, `TRACK_CORES`, `DETACHED_TRACKS`, `kill_tracks`, new `NODE_AFTER`), `round_build.sh` (`track_build`), `round_install.sh`, new `lib/v070_snapshot.sh`, `tiers.toml` (`round` and `needs` of install tiers, the new install and card-size tiers) | R1, R2, R4, V0 | after R2 and R1; then its joining commit |
| R4 | new `scripts/test/lib/round_release.sh`, new `scripts/release/owner_stack.sh`, new `docker/test/compose.video-service.yml`, `tiers.toml` (new rows only), `docs/releases/RELEASE_CHECKLIST.md`; in its joining commit one `source` line in `round.sh` and its entries in `EXTRA_PHASES` | R2, R3 (`tiers.toml` rows) | after R3; then its joining commit |
| P1 | `export/trt/build_engines.py`, `export/onnx_cache.py`, `tests/export/test_build_engines.py` | none | any time |
| L0 | new `scripts/bench/leak_check.py`, new `tests/bench/test_leak_check.py` | none | any time |
| T1 | `src/**`, `tests/**` (Python), `scripts/**`, `examples/**`, `contracts/**` | everyone | **last**; its codemod is re-run on the merged head |
| T2 | `frontend/src/**` | F4, H0, S2 | after F4, H0, S2 and T1 |
| T3 | `engine/**` (one metric, comments), `models/**` comments, `docker/**`, `monitoring/**` | F3b, S0 | after F3b and S0 |
| H0 | overlay components and tests, `scripts/docs/render_detect_hero.py` (new), `scripts/docs/create-workflow-gif.sh`, `scripts/docs/capture_backend_screens.py` | T2 | before T2 |
| D1, D2, D4 | docs (section 8). The root `README.md` and `docs-site/site.config.ts` are D2's alone; `CHANGELOG.md`, `frontend/CHANGELOG.md` `[0.8.0]` and `docs/releases/**` are D4's alone (a fix lane adds its line under `[Unreleased]` of `frontend/CHANGELOG.md` only, and hands D4 its upgrade-note row in its report); `INSTALLATION.md` and `gpu-sizing.mdx` are D1's alone (lanes F2 and S0 hand it their lines); `ingest-load-profile.mdx` is S0's; everything else is D1's | each other only through links | D2, D4 draft, D1's first part in E1a; D1's last part (the models guide, the rename wording) last in E1b |
| D3, C1 | section 8.5, section 9 | none | after RR15 |

**Five lanes edit `setup-openprocessor.sh`** (F3, F1, F2, S0, S1) and four edit `scripts/lib/config.sh` (F2,
F3, F3b, S0), each in the functions the table names; they merge in that order and each brief forbids touching
another function of the file. `tests/scripts/test_round_real.py` is shared by R2 and R3 the way
`test_round_sh.py` is: each lane adds its own test functions.

**The one merge order (all `--no-ff`, one at a time, hash checked; after each: the regeneration of section 3
and the offline guard tests).**
Session E1a: V0, P1, L0, F5, F6, F4, F3a, F3, F1, F2, (F3b), U0, R2, R1, *the proof wave runs on this head*,
then H0, R3 (+ joining), R4 (+ joining), S0, T3, D2, D4's draft, D1's first part.
Session E1b: S1, S2, T1 (its codemod re-run on this head, Opus review of the result), T2, D1's last part.
After each merge: `git worktree remove`, branch delete, `.claude/tmp/<lane>` removed, `cargo clean` of a Rust
lane's target. The branches of T1 and T2 and the codemod in `.claude/tmp/v8-rename-backend/` are kept from
E1a to E1b (they are not merged yet, so the cleanup rule does not apply to them).

## 4. The fix wave: one lane brief per group of reds

### 4.1 Lane F1 `v8-fix-upgrade-settings` (Sonnet, high, 4.5 h; Opus reviews the upgrade rules; base: the GO head)

**Goal.** An upgrade from 0.7.0 carries every setting by a written rule, and a readiness wait that cannot end
stops and names the model. The residency half of R2 (a required model outside the start list) is fixed at its
root by lane S0: every model loads on demand, so such a model only has to be loadable; lane S0 also retires
the on-demand switch, in the one commit that removes its readers, so this lane does not touch that name. The
acceptance phase that proves every model works is lane U0's (4.7.7 item 4).

#### 4.1.1 Root causes [E]

- R2a: no code checks that the effective preload list covers the required models. The pieces:
  `RETIRED_RENAMED_ENV` (`scripts/lib/retired_env.sh:73-88`, entry `OP_TRITON_PRELOAD|OP_MODEL_PRELOAD`),
  `migrate_retired_env` (`retired_env.sh:401`, called at `setup-openprocessor.sh:4986`), the write of
  `OP_REQUIRED_MODELS` (`setup-openprocessor.sh:5189`, from `model_setup_required_models`,
  `scripts/lib/model_groups.sh:165`), the compose default (`docker-compose.yml:172`, read by
  `compose_preload_default` in `scripts/lib/compose_files.sh:136`).
- R2b (fixed by lane S0, which retires the switch): `on_demand_model_names`
  (`src/services/models/model_readiness.py:150-159`) returns nothing when
  `OP_MODEL_ON_DEMAND` is off, so every required model must be READY, also one the preload list leaves out;
  `models_not_ready` (`model_readiness.py:204`) reports it with no reason; `_api_ready_failed`
  (`scripts/lib/api_ready.sh:57-66`) returns "keep waiting" for an `UNAVAILABLE` with an empty reason;
  `api_ready_wait` (`api_ready.sh:120`) then runs to `API_READY_DEFAULT_TIMEOUT_S=3600`.
- R1: `upgrade_seed_share` (`scripts/release/acceptance_phases_upgrade.sh:227-239`) sends no `password`;
  `carry_share` (`:503-509`) opens the link with the slug alone.
- Four settings of a 0.7.0 `.env` are read by nothing in 0.8.0 and are in no retired list, so they silently do
  nothing after the upgrade: `OP_DB_SSLROOTCERT`, `OP_JOB_DRAIN_S`, `OP_JOB_MAX_RUNNING`,
  `OP_JOB_POLL_INTERVAL_S` (read by the Rust database client and job runner of 0.7.0, which 0.8.0 does not
  ship). The existing test (`tests/installer/test_env_upgrade.py:359`) walks the retired list, not the 0.7.0
  settings, so it cannot see a name nobody listed.

#### 4.1.2 The settings migration table (the rule of the upgrade)

A 0.7.0 install has two files: `.env` (a person's values, and in 0.7.0 also a copy of every installer value) and
`.install/managed.env` (installer values). The 0.7.0 template names 488 settings. Each falls in exactly one class:

| Class | Rule on upgrade | Where it is written | Names in the list [E] |
|---|---|---|---|
| **keep** | the name is in the 0.8.0 catalog (`src/config/env_catalog.toml`); the line stays as it is | nothing to do | 392 of the 488 |
| **rename** | same meaning, new name; the value moves under the new name in the file that held it | `RETIRED_RENAMED_ENV` (14 names; 13 once lane S0 has merged) | 14 |
| **drop** | configured a part that no longer exists; the line is deleted, nothing is lost | `RETIRED_STRIPPED_ENV` | 32 today, 36 after this lane, 37 once lane S0 has merged (the universe test is the authority on every count of this table) |
| **refuse** | removed with no safe default; the upgrade stops and names what to do | `RETIRED_REMOVED_ENV` minus the stripped ones | 7 |
| **move into the app** | the value is imported into the database (`.install/settings-import.env`) and the line removed | `RETIRED_MOVED_ENV`, `RETIRED_MOVED_ENV_PREFIXES` (`OP_REGION_DETECTION_*`) | 34 names + 1 prefix |
| **move into a secret file** | the value is written to a mode-600 file and the line removed | `RETIRED_SECRET_ENV` (4 names) | 4 |
| **reset** | the name is kept but 0.8.0 needs more than the old value gives: the installer computes the value again, or completes a person's value | new: `RETIRED_RESET_ENV` | 1 |
| **not a setting** | a test-harness variable that was in the template by mistake | the allow list of the new test | 1 (`OP_E2E_GATE`) |

The full per-name table is generated, not hand-kept: `scripts/release/env_keyset_diff.py --table` prints
name, class and target for all 488 names from the lists above, and the lane commits its output as the "Settings"
section of `docs/releases/upgrade_0.7.0_to_0.8.0.md` (the test below fails when the section is stale).

The names an installed system actually carries (RR14, both installs, 26 names) [M: key names only]:

| Setting | 0.7.0 upgraded `.env` | Fresh 0.8.0 `.env` | Class | Decision |
|---|---|---|---|---|
| `OP_MODEL_PRELOAD` (was `OP_TRITON_PRELOAD`) | yes | no | **rename + reset** | Renamed as today. Then the reset rule: an installer-computed value (equal in `.env` and `managed.env`, or only in `managed.env`) is dropped from `.env` and computed again (lane S0's start list). A person's value is kept as it is: it only says what is warm at start, and every other model loads on first use (owner's answer to Q2: the upgrade must work; with lane S0 it works with any list). The install summary prints the kept list and the line "every other model loads on first use" |
| `OP_MODEL_IDLE_UNLOAD_S`, `OP_MODEL_REPO` (were `OP_TRITON_*`) | when set | no | rename | unchanged rule |
| `OP_TRITON_ON_DEMAND` and its 0.8.0 name `OP_MODEL_ON_DEMAND` | when set | no | rename today; **drop** once lane S0 has merged | **not this lane's edit.** Lane S0 (4.7.4 item 3) moves both names to the drop class in the same commit that deletes every writer and reader of the switch, so that no merged head refuses its own settings (`reject_retired_env` runs at every process entry, `src/config/retired_env.py`, and `scripts/lib/footprint.sh` writes the name into every install until then). This lane's universe test classes the 0.7.0 name as a rename; lane S0 changes that one line |
| `FRAME_ENGINE_GPU_ID` (was `TRITON_GPU_ID`) | yes | yes | rename | unchanged rule |
| `API_GPU_ID`, `API_PORT`, `MEDIA_GPU_ID`, `SEGMENTER_GPU_ID`, `VLM_GPU_ID`, `PHONE_UPLOAD_PORT` | yes | yes | keep | |
| `COMPOSE_PROFILES`, `COMPOSE_PROJECT_NAME`, `OP_TIERS`, `OP_FOOTPRINT`, `OP_LAYOUT`, `OP_IMAGE_TAG`, `OP_CORE_ENCODER` | yes | yes | keep (installer-owned: rewritten by `env_set` on every run) | `OP_LAYOUT` is new in 0.8.0: the upgrade writes it from the footprint (`write_footprint_env`) |
| `OP_BIND_ADDRESS`, `OP_CROPWRIGHT_BIND_ADDRESS`, `OP_CROPWRIGHT_PORT`, `OP_PUBLIC_URL`, `OP_SOURCE_ROOT_HOST`, `OP_STORAGE_URL` | yes | yes | keep | |
| `OP_UID`, `OP_GID` | yes | no | keep | Read by compose (`docker-compose.yml:655,839,3338,3417`). A fresh install writes them to `managed.env` only when `.env` has none (`scripts/lib/secrets_control_plane.sh:262-274`); a 0.7.0 `.env` value wins by design. No change; the key-set check compares the union of the two files, so this is no difference |
| `OP_STOP_GRACE_JOBS` | yes | no | keep | a person's value the upgrade seed sets on purpose (`UP_KEPT_ENV`, `acceptance_phases_upgrade.sh:62`) |
| `OP_MODEL_CACHE_DIR` | no | yes | harness difference | The round gives the fresh install `--model-cache` and the 0.7.0 install none, on purpose (`round_install.sh:52-57`). Unset means `./cache`, where the upgrade moves `./pytorch_models` |
| `OP_SOURCE_EXTRA_ROOTS` | no | yes | harness difference | the round's `--extra-source-root seed=...` of the fresh install only |
| `OP_DB_SSLROOTCERT`, `OP_JOB_DRAIN_S`, `OP_JOB_MAX_RUNNING`, `OP_JOB_POLL_INTERVAL_S` | when set | no | **drop (new)** | added by hand to `RETIRED_REMOVED_ENV` and `RETIRED_STRIPPED_ENV` with the reason "the Rust database client and job runner are not part of this release; Celery runs every job" and to `RETIRED_ENV` in `src/config/retired_env.py`; the contract JSON is then rendered from that |

#### 4.1.3 Changes

1. **The universe test (red first).** New `tests/installer/test_env_upgrade_universe.py`:
   `test_every_v070_setting_has_exactly_one_upgrade_rule` reads the committed list
   `tests/installer/fixtures/v070_env_keys.txt` (the 488 names; make it with
   `git show v0.7.0:env.template | sed -n -E 's/^#? ?([A-Z][A-Z0-9_]+)=.*/\1/p' | sort -u`) and asserts each
   name is in exactly one class of 4.1.2. Red today on the four names and `OP_E2E_GATE`.
   `test_the_settings_section_of_the_upgrade_ledger_is_current` compares the ledger section with `--table`.
2. **Retire the four names.** By hand in both places: `scripts/lib/retired_env.sh` (the two lists) and
   `RETIRED_ENV` in `src/config/retired_env.py` (line 49, the one definition, `removed: ...` wording). Then
   `scripts/codegen/retired_env_contract.py` renders `contracts/json/retired_env.json` **from**
   `src/config/retired_env.py` (its header says how; the Rust `op_config` crate reads the JSON, so
   `cargo test -p op_config` is a light check here).
3. **The reset class.** `scripts/lib/retired_env.sh`: new list `RETIRED_RESET_ENV=("OP_MODEL_PRELOAD")` and, in
   `_retired_env_migrate_file`, after the rename: when the `.env` line equals the `managed.env` line the `.env`
   line is removed (the existing "equal in both files" comparison of `migrate_retired_env`'s comment, made a
   rule with a test).
4. **A person's start list on an upgrade.** No completion and no stop: the list is kept (4.1.2). Tests in
   `tests/installer/test_env_upgrade.py`: `test_a_persons_start_list_is_kept_on_upgrade` (the seed's own lines,
   `acceptance_phases_upgrade.sh:35,132`, through `migrate_retired_env`: the list is there under its new
   name); `test_a_computed_start_list_is_replaced_not_kept`. The expectation of `carry_env`
   (`acceptance_phases_upgrade.sh:397-404`) stays as it is in this lane: the person's list is carried.
5. **Readiness names what blocks it.** With lane S0 a model can block readiness only when it is missing,
   misconfigured or failed to load, and `_api_ready_failed` (`scripts/lib/api_ready.sh:57-66`) already stops
   for the first two and for an `UNAVAILABLE` with a reason. What is missing is the line a person reads: the
   wait's failure prints, per model, its state, the engine's reason and the one command that repairs it
   (`./openprocessor models repair`), and the job-side wait (`will_not_load`,
   `src/services/models/model_wait.py:147`) says the same. Tests: `tests/installer/test_api_ready.py`
   `test_a_model_that_failed_to_load_ends_the_wait_naming_it_and_the_repair` (a fake `/ready`);
   `tests/test_model_wait.py` for the job side.
6. **A stall bound for every other case.** `api_ready_wait`: when the pending line has not changed for
   `OP_READY_STALL_S` (default 600) and no pending model is `LOADING`, stop with "no model is loading and
   nothing changed for 600 s" and the pending list. `OP_READY_STALL_S` goes into `src/config/env_catalog.toml`
   (the docs check reads it); run `scripts/codegen/env_reference.py` and commit the reference page and
   `scripts/lib/env_managed_keys.sh` it regenerates. Test: a fake `/ready` that never changes ends at the stall bound, not at 3,600 s;
   a fake that shows `LOADING` keeps waiting.
7. **The harness seed.** `upgrade_seed_share` sends a password. The request goes to the **0.7.0** server, so
   read the field names at the tag: `git show v0.7.0:src/schemas/curation/sharing.py` (`LinkCreate`) and the
   open route's body there; `carry_share` opens
   with it. Test: `tests/release/test_acceptance_upgrade.py` fake refuses a slug with no password (red first).
   And one rule in
   `scripts/release/acceptance_run.sh` (the phase loop at lines 430-484): with `--upgrade-from`, a failed
   `upgrade_seed` ends the run at once with its message; RR14 went on for two hours after it, upgrading an
   install whose seed was incomplete. Red test in `tests/release/test_acceptance_run.py`.
8. **The key-set check of an upgraded install.** New `scripts/release/env_keyset_diff.py` (header, `--help`):
   `--upgraded DIR --fresh DIR --allow FILE` reads **key names only** of `.env` and `.install/managed.env`, as
   one set per install (the union: where a key sits is the installer's business), (it never prints or stores a value), and exits 1 naming every key one side has and the other
   lacks that the allow file (`scripts/release/env_keyset_allow.tsv`: name, side, reason; seeded with the three
   harness and person rows of 4.1.2: `OP_STOP_GRACE_JOBS`, `OP_MODEL_CACHE_DIR`, `OP_SOURCE_EXTRA_ROOTS`) does not explain. `--table` prints the settings table. Test
   `tests/release/test_env_keyset_diff.py` with two temp folders. Lane R3 calls it as a stage of the 0.7.0 track.
**Docs read first.** Docker Compose "Set, use, and manage variables in a Compose file" (precedence of several
`--env-file` values: later files win); the project's `scripts/lib/retired_env.sh` header;
`docs/design/v080_rust/25_env_minimal_plan.md` section 4.4.

**Done when** these pass in the lane:
`.venv/bin/python -m pytest tests/installer/test_env_upgrade_universe.py tests/installer/test_env_upgrade.py tests/installer/test_api_ready.py tests/test_model_wait.py tests/test_env_surface.py tests/release/test_acceptance_upgrade.py tests/release/test_acceptance_run.py tests/release/test_env_keyset_diff.py -q --no-cov`;
`.venv/bin/python scripts/docs/check_docs_vs_code.py`; `make contracts-check`; pre-commit on touched files.
**Standards.** Shell and Python hooks; `cargo test -p op_config` (it reads the retired contract). **Pending
wave run:** `acceptance-upgrade` from the frozen 0.7.0 snapshot reaches `ready` and runs every later phase
(`models_work` among them, lane U0's). The first slice also keeps what RR14 lost:
the installer's readiness lines, `GET /ready`'s body and the frame engine's log of the upgraded install (lane
R2's evidence folder); if they contradict root cause R2, the coordinator stops and re-reads before any further
fix.

### 4.2 Lane F2 `v8-fix-installer-waits` (Sonnet, medium, 3 h)

**Goal.** An install prints where its time went, a health wait stops when its container is gone, and nothing an
install writes needs root to read or remove.

1. **Step timings (plan 31 B1).** `setup-openprocessor.sh` `log_step` (line 138) records `EPOCHREALTIME` (a
   bash 5 variable, no new process), closes the previous step and appends
   `step<TAB>start_utc<TAB>seconds<TAB>result` to `.install/timings-<utc>.tsv` (mode 600); the summary prints
   the table slowest first. `scripts/lib/model_setup.sh` `retry_step` (line 183) adds one row per model step,
   and the engine group one row per engine with a "n of m" progress line while it builds. Red test in
   the new `tests/installer/test_install_timings.py`: a dry run has one row per `=== step ===` heading and the process count of plan 28's count
   test does not grow.
2. **Health waits stop on a dead container (plan 31 B5).** `scripts/lib/api_ready.sh` `wait_http` (line 155)
   gains an optional compose service; every sixth poll (30 s) it reads `docker compose ps --format json
   <service>` and stops with the last 30 log lines when the state is `exited`, or `restarting` with a non-zero
   exit code or `OOMKilled`. `run_health` (`setup-openprocessor.sh:3409`) passes `vlm`, `segmenter`,
   `curation-mlflow`. Red test in the new `tests/installer/test_wait_http.py`: a fake `docker` answering `exited` on the
   second read ends the wait within one step and names the service.
3. **Config files keep their mode (R20).** `scripts/lib/config.sh:152,193`: replace the bare `mktemp` + `mv`
   with one helper `config_replace FILE` that writes a temp file beside the target, copies the target's mode
   (`chmod --reference`) and renames it. Red test: `update_config_profile_settings` on a 0644 file leaves 0644.
4. **No root-owned leftovers (lesson 10).** The `vlm` service writes its hub cache as root into
   `${OP_MODEL_CACHE_DIR}/vllm` (`docker-compose.yml:3044`). The installer already creates mount sources before
   Docker can (as the installing user). Add: `--uninstall` (`cmd_uninstall`, `scripts/lib/cli_core.sh:818`, the
   installer's uninstall path) hands every bind-mounted cache folder back to the installing user through a
   container before it removes anything (`docker run --rm --user 0 -v DIR:/d --entrypoint chown <an image the
   install already has> -R UID:GID /d`), so no step needs `sudo`. Red test with a fake `docker` recording the
   call. Running `vlm` itself as the installing user is on the after-0.8.0 list (it changes a third-party
   image's runtime user and needs a GPU proof).
5. `INSTALLATION.md`: one line on the timings file and one on the stall bound of lane F1.

**Docs read first.** Docker "Bind mounts" (a missing source is created by the daemon, owned by root);
`docker compose ps` reference (`--format json`, the `State`, `ExitCode` fields); GNU coreutils `chmod
--reference`; bash manual, `EPOCHREALTIME`.

**Done when:** `.venv/bin/python -m pytest tests/installer -q --no-cov -k "timing or wait_http or config or uninstall"`
passes; pre-commit on touched files. **Pending wave run:** every install of RR15 prints its `timings` table.

### 4.3 The 12 GB card: what holds its memory, the measurement, lanes F3, F3a, F3b and V0

#### 4.3.1 Evidence: what holds the card's memory

**RR14's refusal.** `py-gpu` ran on the 12 GB card (R5) with the residency of an install of that card
(`scripts/test/lib/card_residency.sh`): footprint `small`, on-demand loading, preload = detector, face pair, PE
image, PE text. The load of the OCR detector was refused by the device check of the engine's governor
(`engine/crates/gpu_runtime/src/governor.rs:161-166`): `free - pending - headroom >= requested`; free 2,236
MiB, headroom `OP_FRAME_ENGINE_VRAM_RESERVE_MIB` 1,024 (a fixed default,
`engine/crates/frame_engine/src/models/config.rs:208`), requested 1,443 MiB: **231 MiB short** [M]. The archive
holds no memory reading of that stack, only the refusal's own figures.

**Why the card was full: working memory sized for the largest batch [M + E].** Every built engine has a record
beside it (`engine.json`, `engine/crates/frame_engine/src/models/trt/engine_json.rs`) with TensorRT's own
figure per optimization profile, `device_memory_bytes` (the value of `getDeviceMemorySizeForProfileV2`, checked
again at load, `trt/trunk.rs:339-346`), and `weights_bytes`. The session leases the **largest** profile's
figure once (`trt/trunk.rs:196`), so three aspect profiles do not add up. The figure is linear in the profile's
largest batch: the face detector's FP16 engine is 335 MiB at batch 16 and 1,339 MiB at batch 64, exactly four
times. The records of the test model repository the 12 GB stack mounted, for that card:

| Model | Weights MiB (FP16 / FP32) | Largest batch in the record | Working memory MiB (FP16 / FP32) | Batch a 12 GB install writes | Working memory at that batch, FP16 [I: linear] |
|---|---|---|---|---|---|
| `yolov11_small_trt_end2end` (the default detector until now) | 18 / 38 | 64 | 1,162 / 2,300 | 16 (the profile's) | 291 |
| `yolo26_small_trt` (the one detector from now on) | 19 / 43 | 32 | 581 / 1,138 | 16 (committed) | 290 |
| `scrfd_10g_bnkps_uint8` (face detector) | 8 / 38 | 64 | 1,339 / 2,572 | 16 (committed) | 335 [M: the sibling engine's record at 16] |
| `arcface_w600k_r50_uint8` (face embedder) | 83 / 212 | 128 | 594 / 1,274 | 32 (committed) | 149 |
| `pe_image_encoder` (336 px) | 606 / 1,210 | 32 | 397 / 2,022 | 32 | 397 [M] |
| `pe_crop_encoder` (224 px, the same weights again) | 607 / 1,210 | 32 | 178 / 565 | 32 | 178 [M] |
| `pe_text_encoder` | 1,350 (FP32 only, no engine: the Rust executor, `vit_rs`) | 8 | 1,390 with its arena at batch 32 [M, plan 19] | 8 | about 1,400 |
| `paddleocr_det_trt_uint8` (FP32 under `auto`) | 59 | 1, side up to 1,920 px | 1,099; the lease RR14 asked for was 1,443 with its 64 reserved shapes | 1 | 1,443 [M] |
| `paddleocr_rec_trt_uint8` (FP32 under `auto`) | 73 | 16, width up to 2,048 | 589 | 16 | 589 [M] |
| `plate_detector`, `plate_reader` | 5, 2 | 8, 32 | 73, 116 | same | 73, 116 [M] |
| `mobileclip2_s2_image_encoder` | 68 / 136 | 64 | 365 / 730 | 16 | about 90 |
| `facemesh_v2`, `blendshape_v2`, `yolo26_small_pose`, `mobileclip2_s2_text_encoder` | no engine record (Rust executor) | | **unknown** | | M0 |

The stack's configs carried the `full` profile's batches (detector 64, face detector 64, face embedder 128;
`count: 4` too, which the engine does not read). So its five preloaded models held about 5,560 MiB plus the
text tower's arena where an install's hold about 3,240 [I] (310 + 343 + 232 + 1,003 + 1,350): **about 2.3
GiB too much (3,095 against 775 MiB of working memory for the three models), against a shortfall of 0.23
GiB: the refusal was the harness's.** Nothing in the product was shown unable to fit.

**What else is on the card [E unless marked].**

- One process and one CUDA context: every runtime opens the device's primary context
  (`engine/crates/gpu_runtime/src/cuda.rs`, plan 19 section 2.2). `api-py` has no CUDA library. The segmenter,
  the local VLM, the DeepStream video engine, the trainer and the media workers are separate processes, each
  with a context of its own, each only when its tier or job runs (section 4.7.1).
- Instance counts hold nothing: `instance_group.count` is read by a test-only accessor
  (`engine/crates/frame_engine/src/repository/config.rs:401-409`). Two detector configs still say `count: 2`;
  lane S0 sets them to 1 so the file says what runs.
- The engine's own fixed parts at the `small` sizes: input region 64 MiB, frame pool cap 727 MiB (trimmed
  after 30 s idle), 211 MiB of nvJPEG buffers per decode lane at 26 megapixels (one lane), at most 96 MiB of
  colour tables (`docs-site/docs/deployment/gpu-sizing.mdx`).
- Memory no gauge names: 1,670 MiB at the `full` sizes (plan 19 section 1.2: the context, measured alone at
  336 MiB, the frame pool's high-water mark, captured graphs). At the `small` sizes it is **unknown**; M0
  measures it. The 1,024 MiB reserve exists for exactly this.
- The engine never unloads by itself (`governor.rs:3-6`); the Python policy unloads on a timer only
  (`run_pass`, `src/services/models/idle_unload.py:179`). A load refused while idle models hold the card fails
  the call (`ensure_loaded`, `src/clients/model_residency.py:150-166`).

**The estimate for a 12 GB card [I, replaced by M0].** The library ingest set of section 4.7.2 (one detector,
the face pair, the two face-expression models, the OCR pair, PE image and PE text): 310 + 343 + 232 + 1,502 +
662 + 1,003 + 1,400 = 5,452 MiB plus the two expression models (unknown, small networks). Fixed parts at
most 1,100 MiB, unnamed memory between 336 and 1,670 MiB. **Total 7.0 to 8.5 GiB of the 10.9 GiB a 12 GB card
has after the reserve** (12,206 free less 1,024): the set fits resident together, with 2.5 GiB or more for the task models that come and
go (the crop encoder 785, the plate pair 196, an uploaded detector about 310, a second embedding family).

#### 4.3.2 What the official documents offer (read for the pinned versions)

| Source | What it says | Use here |
|---|---|---|
| TensorRT C++ API, `ICudaEngine` | `getDeviceMemorySizeForProfileV2`: "Return the maximum device memory required by the context for a profile"; `getDeviceMemorySizeV2`: the maximum "over all profiles" | the per-model figure of 4.3.1 is TensorRT's own; a smaller largest batch in the profile is a smaller reservation (reductions 1, 3, 4) |
| TensorRT "How TensorRT Works", runtime memory | a context has persistent memory and **enqueue memory**; with user-managed allocation the application supplies it (`setDeviceMemoryV2`) and may "share it between multiple contexts that are not running concurrently" | used inside one range engine today; reduction 8 |
| same page, build-phase memory | the `kWORKSPACE` pool limit applies at build time only | capping the builder workspace is **not** a run-time lever |
| TensorRT "Working with Dynamic Shapes" | enqueue memory is sized for the profile's largest shapes | reductions 3 to 5, 7 |
| TensorRT "Weight Streaming" | a build flag plus a run-time budget keeps part of the weights on the host, at a latency cost | not used: our weights fit; it slows every batch |
| CUDA Programming Guide, "Lazy Loading" | "As of CUDA 12.3, lazy loading is enabled by default on all platforms" | the first version's `CUDA_MODULE_LOADING=LAZY` measurement is dropped: it is already the default on the engine's CUDA 13 |
| Triton "Model Management", explicit model control (the protocol the frame engine serves, `src/clients/engine_control.py:3-9`) | after start every load and unload is an explicit request; a loaded model is unloaded before it is loaded again | loading by task and eviction are the client's job, by design |
| Triton "Model Configuration" | `instance_group` is "the number of execution instances"; `max_batch_size` "the maximum batch size that the model supports" | our engine keeps the file format and ignores the count (4.3.1) |
| Triton "Rate Limiter" (cited by `governor.rs`) | a request names what it needs and is granted or refused | unchanged |

#### 4.3.3 Decisions (owner, 19 Dec) and the order of reductions

1. **The library ingest set is resident together on a 12 GB card** (section 4.7.2), with headroom, proven by
   M0's numbers. This settles the earlier questions Q4 and Q11: a 12 GB card gets the `small` profile and
   holds the whole set, OCR and the expression models included; the fallback is never a smaller model set.
2. **If M0 shows the set does not fit**, the reductions below apply in this order until it does, and the
   owner is told the numbers before anything else changes. No model leaves the set.
3. **One status for a full card (lane F3a), make room on refusal and a typed refusal (lane F3)**: always,
   whatever M0 says: a task model that needs room evicts idle ones, and a refusal that stands names what to
   turn off.
4. **Thresholds in MiB (lane F3).** The profile rule compares whole GiB today (`footprint_gpu_profile`,
   `scripts/lib/footprint.sh:149-163`; `_profile_for_free_gb`, `setup-openprocessor.sh:1241`): a 12 GB card
   with 11.9 GiB free gets the 8 GB profile `minimal`. From now on a card with at least `SMALL_MIN_FREE_MIB =
   11264` free is the 12 GB class and gets `small`.

| # | Reduction | Mechanism (document) | Expected saving on a 12 GB card | Risk | Where |
|---|---|---|---|---|---|
| 1 | The test stack's engines follow the card's profile | profile maximum decides the reservation (`ICudaEngine`) | about 2,320 MiB in the harness; none in the product | none | lane V0, always |
| 2 | Models load by task; idle ones are evicted to make room | Triton explicit model control | everything outside the running task | a reload of seconds when tasks alternate | lanes S0, F3, always |
| 3 | PE image and crop encoders: largest batch 32 to 16 on `small`, `minimal`, `micro` | dynamic-shape profile maximum | about 200 + 90 MiB | lower peak throughput for crops; one worker runs on these profiles | F3b option A |
| 4 | OCR recogniser: largest batch 16 to 8 on those profiles | same | about 295 MiB | slower on text-heavy photos | F3b option B |
| 5 | OCR detector: reserved lazy shapes 64 to 16 on those profiles | the lease counts `max_contexts * 4 MiB` (`trt/range.rs:266-282`, `MAX_LAZY_DET`, `engine/crates/ppocr_rs/src/buckets.rs:81`) | about 190 MiB of lease | a shape dropped and asked for again costs about 0.7 s | F3b option C |
| 6 | The reserve 1,024 to 768 MiB on `small` and `micro` | the governor's headroom | 256 MiB | a driver out-of-memory instead of a clean refusal if the unnamed memory is larger than measured | only if M0 shows unnamed memory of at most 512 MiB |
| 7 | OCR detector: largest side 1,920 to 1,536 px on those profiles | profile maximum, quadratic | about 400 MiB | changes what is read on large photos: the owner decides with the numbers | F3b option D, last |
| 8 | The OCR pair on one enqueue block | "share it between multiple contexts that are not running concurrently" | about 590 MiB | the two models can no longer run at the same time | not planned; named so nobody tries it first |

After 0.8.0, each a new engine layout (section 10): one engine with two profiles for the PE image and crop
encoders (one copy of the 606 MiB of weights instead of two); an FP16 text tower (about 675 MiB).

#### 4.3.4 M0: the measurement (coordinator; minutes on the 12 GB card, while the lanes code)

The tool is lane V0's (section 4.3.8); the coordinator runs it from the lane's first commit (two scripts, a
wrapper and their red tests: about 2 hours of lane time), so the numbers exist about 2.5 hours after GO. That
is still before any lane that depends on them ends.

1. At GO, in the background, the images the test stack needs: `scripts/test/round.sh --out <M0> --only py-gpu
   --phase 0` (the round builds only the items the named tier reads; about 20 minutes on the warm build cache).
2. Book GPU 1 over the host's relay. Then one command:
   `scripts/bench/model_vram_table.sh --card 1 --tag <the round's image tag> --models <the test model
   repository> --cache <the round's model cache> --profile small --out <M0>/vram`. It makes the profile's view of the repository, builds the
   engines that view lacks (about 10 minutes the first time, seconds after), starts the engine alone, measures
   and stops it. Measuring takes about 5 minutes.
3. It writes `vram_table.json` and `vram_table.md`: for each model its weights, its working memory, the
   engine process's MiB with that model alone and after its unload; the process with nothing loaded (the
   unnamed memory `U`); the library ingest set loaded together (`S`); then each task model added in turn,
   with the first refusal and its figures if one comes.

**The rule, written before the measurement.** `F` is what the card has free before the engine starts (12,206
MiB on this host's card: 12,288 total, 82 held by the display), `R` the reserve (1,024).

- `S + R <= F - 1536` (the set fits with 1.5 GiB for the models that come and go): the plan stands. The
  coordinator sets, in one commit with the table in its body, `small.json` `vram_budget_mib` to `S` plus the
  largest other model set, rounded up to 128, and `library.json`'s the same way from the set alone (lane S0
  item 4); `SMALL_MIN_FREE_MIB` stays 11,264 unless `S + R + 1536` is larger, in which case it becomes that
  figure rounded up to 256.
- Else: lane F3b with options A, B, C in that order until the rule holds on the tool's second run; then row 6;
  then the owner is shown the table and asked about row 7. A second run costs the coordinator a rebuild first:
  the engines of the changed models for A and B (about 15 minutes), and for C a new frame-engine image as
  well (about 30 to 45 minutes together). F3b (up to 4 hours from about T0+2.5 h) then merges at about
  T0+7 h, before lane S0, whose merge waits for it.
- The table goes into section 4.3.7 of this file, into `docs-site/docs/deployment/gpu-sizing.mdx` (lane D1),
  and into the catalog's figures (lane S1 reads the same records).

#### 4.3.5 Lane F3 brief (Sonnet, high; Opus reviews before merge; 5 h; session E1a; base: the GO head)

**Goal.** A refused load makes room and retries, on the API path and the worker path; a refusal that stands is
a typed 503 that says what holds the card; the card thresholds are in MiB; two concurrent loaders never race.
Lane S0 (section 4.7.4) wires this into every caller; this lane delivers the parts.

**Commit 1, within about 1.5 hours (lane S0 starts from it):** the signatures only, with their tests green on
"no `make_room` given behaves as today": the `MakeRoom` protocol and its sync twin, `ensure_loaded(model_name,
*, keep=(), make_room=None)`, the same two arguments on `ensure_loaded_sync`, `load_unloaded` and
`call_reloading`, and `make_room(control, wanted, keep, candidates, *, now)` in `idle_unload.py` returning the
names it unloaded (an empty list in this commit). The behaviour follows in the later commits.

Changes, each red first:

1. **The race (R6).** `src/clients/model_residency.py` `_ready_after_failed_load` (lines 128-141): one index
   read per turn decides: a row `READY` returns true, `LOADING` waits, anything else returns false. No separate
   `is_ready` call. The existing test `test_a_model_another_caller_is_loading_is_waited_for`
   (`tests/clients/test_model_control_engine.py:64-73`) is made deterministic: the fake engine
   (`tests/clients/_engine_server.py`) flips `LOADING` to `READY` on the n-th index read (a counter in the fake),
   not on a wall-clock timer; a new test `test_a_model_that_turns_ready_between_two_reads_is_ready` flips it
   after the refused load and before the first index read (red on today's code every time).
2. **Make room, inside the layering rule.** `src/clients` may not import `src.services`
   (`scripts/codegen/check_layering.py`, `CONTRACTS`), and `model_residency.py` is imported by the Celery app
   (`tests/tasks/test_no_cuda_import.py`), so the policy is **injected**, never imported:
   - `src/clients/model_residency.py`: a `MakeRoom` protocol (`async def __call__(self, wanted: str, keep:
     Collection[str]) -> list[str]`, the names it unloaded) and its sync twin; `ensure_loaded(model_name, *,
     keep: Collection[str] = (), make_room: MakeRoom | None = None)`: on an `EngineControlError` whose `status`
     contains `RESOURCE_EXHAUSTED` (`EngineControlError.status`, `src/clients/engine_control.py:58-73`; no text
     matching; lane F3a makes that status complete) and with a `make_room`, call it and retry the load while
     it returns a name. `load_unloaded` and `call_reloading` pass their whole model list as `keep` and hand
     `make_room` through. `ensure_loaded_sync` (line 112, the worker path through
     `src/clients/model_client.py:53`) gets the same two arguments with the sync twin. The sync policy needs
     more than `_SyncClient` has today (ready and load, lines 55-57): the protocol gains the three calls the
     sync `tritonclient.grpc` client already offers, `get_model_repository_index`, `get_inference_statistics`
     and `unload_model`, each with `client_timeout`.
   - `src/services/models/idle_unload.py`: new `make_room(control, wanted, keep, candidates, *, now)` beside
     `run_pass`: among the `candidates` the caller passes (this lane's tests pass `BASE_MODELS`, line 57; lane
     S0 passes every model the index lists) it takes those that are READY, not in `keep`, and **idle for at
     least 30 s by the engine's own clock**: `now - last_inference` of the model's statistics, where
     `last_inference` is, from lane F3a on, the time of the last answered call **or of the load when no call
     was answered since** (the engine fills neither today, `engine/crates/frame_engine/src/repository/statistics.rs:6-8`;
     the reader `use_from_statistics`, line 141, already parses the field). Least recently used first; one
     unload per call through the existing unload path. A model of the start list is a candidate too; the next
     call that needs it loads it back. An unload the engine refuses because the model is in use
     (`FAILED_PRECONDITION`: the registry's `StillLeased`, `engine/crates/frame_engine/src/repository/native.rs:389-391`)
     is not an error here: the candidate is skipped and the next one tried. The policy reads the engine and
     nothing else: no marker, no database.
   - The wiring into the callers is lane S0's (`src/services/models/residency.py`); this lane adds the
     constructor argument to `ModelClient` (`src/clients/model_client.py:53`) and proves the parts with the fake
     engine.
3. **No lock, and why two callers cannot fight.** A session advisory lock held across a load is ruled out: the
   opt-in PgBouncer overlay is transaction pooling (`deploy/compose/docker-compose.pgbouncer.yml`), where
   session locks are not valid, and `src/db/schema_upgrade.py:76-90` records why a blocking advisory lock held
   across a wait deadlocks. None is needed, by three facts of the engine: it loads one model at a time and
   refuses a second load of a loading model; it refuses to unload a model that has a call in flight; and the
   30 s floor is counted from the load too (lane F3a), so a model one caller just loaded can never be another
   caller's candidate. Two callers that race end READY, or one gets the typed refusal of item 4 with a
   `Retry-After` and comes back. Every eviction reads the engine's index and statistics again; nothing is
   decided from a remembered state. Until lane F3a's change is in the engine (it merges before this lane),
   `last_inference` reads 0 and every READY model outside `keep` looks idle: the tests of this lane set the
   field in the fake engine, and one test pins that a model with `last_inference` 0 **is** a candidate (a
   model loaded by an engine older than the change must not be kept for ever).
4. **A refusal that stands.** When `make_room` returns nothing `ensure_loaded` raises `EngineControlError` with
   the engine's text plus "unloaded: a, b; still short". `src/routers/analyze.py:124`: `RetryExhaustedError` joins
   the tuple that is re-raised, so the handler of `src/core/error_handlers.py:41` answers 503; that handler
   gains a branch for a status containing `RESOURCE_EXHAUSTED` with the typed error `model_memory_full` and a
   `Retry-After` (add the code to the closed error vocabulary in `src/schemas/curation/config_common.py`, run
   `make contracts`). The error's detail has the fields `needed_mib`, `free_mib` and `resident` (a list, empty
   in this lane; lane S1 fills it). Test: `/analyze` with a fake engine that refuses answers 503
   `model_memory_full`, not 500.
5. **A counter.** `op_model_evictions_total{model}` on the API's `/metrics` (the existing Prometheus registry
   in `src/core/metrics.py`), incremented by the services-side `make_room`.
6. **Thresholds in MiB, and the 12 GB class gets its profile (owner decision, 4.3.3).**
   `footprint_gpu_profile FOOTPRINT FREE_MIB` (`scripts/lib/footprint.sh:149-163`) and the installer's
   `_profile_for_free_gb` (`setup-openprocessor.sh:1241`, renamed to take MiB, with its three callers at about
   lines 1431, 1458 and 1494) compare MiB with named constants: `SMALL_MIN_FREE_MIB=11264` (the 12 GB class: `small`),
   `MINIMAL_MIN_FREE_MIB=8192`; the callers that pass whole GiB (`scripts/test/lib/card_residency.sh:36`,
   `setup-openprocessor.sh` at about 2562 and 2587, `scripts/lib/config.sh` `generate_env_file`) pass MiB; the
   Python twin `src/config/footprint.py` holds the same constants and `tests/test_footprint_tables.py` keeps
   them equal. `footprint_preload` is lane S0's and is not touched here. Red tests in
   `tests/scripts/test_card_residency.py` and `tests/installer/` beside the profile tests: 12,206 MiB free
   picks `small` (red today: `minimal`); 11,263 picks `minimal`; 8,191 is refused on the `small` footprint.
   `config_templates/profiles/small.json`'s description says "11 GiB free or more"; the docs page is lane D1's
   and the upgrade-note row (a 12 GB card moves from `minimal` to `small`) goes to lane D4 in the report.
7. Tests for 2 to 4 in `tests/clients/test_model_residency_make_room.py` (new; the policy tests beside the
   existing idle-unload tests, `rg -l run_pass tests`), all offline with the fake engine and a fake statistics
   source: a refused load unloads the least recently used idle model and succeeds; a model in `keep`, busy in
   the last 30 s or loaded in the last 30 s is never unloaded; two concurrent callers wanting different models
   never unload each other's fresh load and each ends READY or with the typed refusal; a preloaded model that
   was evicted loads back on its next call, and a run of ingest calls with the detector in `keep` unloads the
   detector zero times; the sync path makes room the same way; nothing to unload raises with the figures;
   a candidate whose unload the engine refuses as in use is skipped and the next one goes; `ensure_loaded`
   with no `make_room` behaves as today.
   `.venv/bin/python scripts/codegen/check_layering.py` and `tests/tasks/test_no_cuda_import.py` stay green.

**Docs read first.** Triton model management and the model repository extension (links in
`src/clients/engine_control.py:6-8`); PgBouncer "Features" (what transaction pooling does not support);
`prometheus_client` Counter.

**Done when:**
`.venv/bin/python -m pytest tests/clients tests/tasks/test_no_cuda_import.py tests/test_footprint_tables.py tests/scripts/test_card_residency.py -q --no-cov`
and `.venv/bin/python scripts/codegen/check_layering.py` pass and `make contracts-check` is clean (the new
error code changes `contracts/`: `make contracts` in that commit).
**Standards.** Python hooks, the layering check, contracts. **Pending wave run:** tier `py-gpu` on the 12 GB
card (all 97 tests); a new row in `tests/gpu/`: with the card filled by loaded models, load one that needs room
and assert one eviction and a READY model; tier `vram-budget-small` (lane R3).

#### 4.3.6 Lane F3a `v8-fix-12gb-refusal` (Sonnet, high, 3.5 h): one status for a full card, and the engine says when a model was last used

**Goal.** A load the card cannot hold is refused as `RESOURCE_EXHAUSTED` wherever the governor says no, so the
three `test_gpu_line_reader` reds of RR14 take the same path as the other eight.

Root cause [E]: `registry_refusal` (`engine/crates/frame_engine/src/repository/native.rs:385-400`) maps a load
error to `OverBudget` only when `over_budget` (lines 403-408) sees `LoadError::Vram` or a weights refusal.
When the engine's allocator refuses a lease **inside** TensorRT's `createExecutionContext(kUSER_MANAGED)`
(`engine/crates/gpu_trt/src/context.rs:97-114`), TensorRT reports a failed call and the refusal travels as a
call error, so the front answers `INTERNAL` (`repository/service.rs:57-68`). The deserialize path already
keeps the refusal typed (`engine/crates/gpu_trt/src/engine.rs:170` and the header of `allocator.rs`: "to report
as the governor's out-of-budget error"); the context path does not.

Change: the context creation hands the allocator's recorded refusal back as the typed error, the way
deserialize does (read `allocator.rs` and `errors.rs:225` first and reuse that mechanism; no text matching),
and every caller in `engine/crates/frame_engine/src/models/trt/` passes it on as `LoadError::Vram`. Red test
first with the crate's fake (`engine/crates/gpu_trt/src/fake.rs`): a context creation whose allocation the
governor refuses yields the typed refusal, not a call error; and in `frame_engine`'s repository tests: such a
load maps to `RepositoryError::OverBudget`. Device leg (pending wave): tier `py-gpu`.

**Second change: the last use of a model.** The eviction of lane F3 and the idle timer need to know when a
model was last used, and the engine does not say: its statistics leave `last_inference` unset
(`engine/crates/frame_engine/src/repository/statistics.rs:6-8`) and its index has no load time. Add one value
per model to `ModelMetrics` (`engine/crates/frame_engine/src/models/metrics.rs`, beside `inference_count`,
line 81): milliseconds since the epoch, held in an atomic, **not** exported as a metric family (the golden
`metrics_families.json` does not change), set where `inference_count` is counted (the call answered, about
line 351) and where a load completes (`NativeRepository::load`, `repository/native.rs:421`).
`repository/statistics.rs` fills `last_inference` with it; its header says what the field means here ("the
last answered call, or the load when none was answered since": the field of the statistics extension, read
our way, so that a model just loaded never looks idle). Red tests in `statistics.rs`'s own tests: after a
counted call the field is the call's time; after a load with no call it is the load's time; a model never
loaded reports 0. No Python changes: `use_from_statistics` already reads the field.

**Docs read first.** TensorRT `NvInferRuntime.h`, `IGpuAllocator` and `createExecutionContext`; the statistics
extension of the KServe protocol as linked from `statistics.rs` (`last_inference`: milliseconds since the
epoch). **Standards.** Rust hooks scoped to `^engine/`; no `unwrap` outside tests. **Done when:**
`cargo test -p gpu_trt -p frame_engine` (host tests) and `cargo clippy -p gpu_trt -p frame_engine` pass.

#### 4.3.7 Lane F3b `v8-fix-12gb-engine` (only if M0's rule asks; Sonnet, high; Opus review; up to 4 h)

Expected not to run: the estimate of 4.3.1 leaves 2.5 GiB of room. If M0's rule fails, the options of 4.3.3 in
its order, each a commit with its measured saving:

- **A, B (largest batches by profile).** `scripts/lib/config.sh` (`generate_model_config`, lines 54-79 and the
  model list at 251) and `scripts/lib/config_models.sh`: on `small`, `minimal` and `micro` the PE image and
  crop encoders get largest batch 16 and the OCR recogniser 8; the engines of those models are rebuilt (the
  engine key holds the profile, `export/trt/engine_key.py`; an engine is current only at the config's batch,
  `covers`, `engine/crates/frame_engine/src/models/trt/engine_dir.rs:384-392`). Red test in
  `tests/installer/` beside the config tests: the generated configs per profile.
- **C (reserved shapes).** `engine/crates/ppocr_rs/src/buckets.rs` (`MAX_LAZY_DET` becomes a value the session
  is built with, default 64, from a new engine setting `OP_FRAME_ENGINE_OCR_DET_LAZY` in
  `engine/crates/frame_engine/src/models/config.rs`, a footprint cell with its Python twin and a row of
  `src/config/env_catalog.toml`, whose generated files are rendered again on the merged head);
  `engine/crates/frame_engine/src/models/trt/range.rs` (`max_contexts`, `lease`). Host test: the lease falls
  by the expected bytes.
- **D (the detector's largest side)** only on the owner's word, with M0's table.

Device leg (pending wave): OCR lines byte-equal on the public text set before and after A to C; `py-gpu`.
**Standards.** Rust hooks scoped to `^engine/`, shell hooks. **Done when:** the touched tests and
`cargo test -p ppocr_rs -p frame_engine` pass. M0's table, written by the coordinator:

| Model or part | Weights MiB | Working MiB | Process MiB alone | Note |
|---|---|---|---|---|
| (filled by M0) | | | | |

#### 4.3.8 Lane V0 `v8-vram-table` (Sonnet, medium, 3 h; merges first; its commit 1 after about 2 h)

**Goal.** One command measures what each model holds on a card, on engines built the way an install of that
card builds them; the 12 GB test stack runs those engines.

1. **The profile's view of a model repository (commit 1 with item 2; the coordinator runs M0 from it).** New
   `scripts/test/profile_test_models.sh --from DIR --to DIR --profile NAME [--gpu N] [--diff]` (header,
   `--help`). `--to` must be on the same filesystem as `--from` (compare `stat -c %d`; else stop with "the view
   must be on the filesystem of the source: hard links cannot cross it"); the round uses the sibling folder
   `<source>-<profile>`. Steps: a hard-link copy of the repository (`cp -al`: no second copy of the weights or
   of the engines already built, and a folder safe to mount in a container, which links pointing outside the
   mount are not); then, for each model, **remove the view's `config.pbtxt` first** (the installer's config
   writers write with `cat > "$config_file"`, `scripts/lib/config_models.sh:63,165,217`, which through a hard
   link would change the source repository) and copy the **tracked** `models/<name>/config.pbtxt` in its
   place; then run the installer's own profile functions on the view (`generate_all_configs`,
   `scripts/lib/config.sh`, with `PROJECT_DIR` set so that `MODELS_DIR` is the view) and delete the `.backup`
   files they leave (`config.sh:60-65`). Models that function does not list (`config.sh:250-262`:
   `yolo26_small_trt` and the PE models among them) keep the tracked copy, which is what an install has. Run
   again it only adds what is missing. `--diff` prints, without changing anything, each model whose config in
   `--from` differs from the tracked one. Red test `tests/scripts/test_profile_test_models.py` on a
   three-model fixture: the view's detector has the profile's batch; **every file of the source has the same
   bytes and the same mtime as before** (the test that catches a write through a link); no `.backup` is
   left; a second run changes nothing; another filesystem is refused.
2. **The measurement.** New `scripts/bench/model_vram_table.py` (imports the parsers of
   `scripts/bench/gpu_memory_budget.py`; arguments `--container`, `--metrics-url`, `--gpu`, `--set` and
   `--task-models` lists, `--out`): through the engine's model control (the `tritonclient.grpc` calls
   `src/clients/engine_control.py` uses) it unloads everything, reads the process (`U`), loads each model alone
   and reads `op_frame_engine_model_device_bytes{model}`, the ledger by kind and the process's MiB, unloads and
   reads again (a model that does not give its memory back is reported), loads the set together (`S`), then
   adds each task model and records the first refusal's text. Every wait is a bounded read of the index. And
   the wrapper `scripts/bench/model_vram_table.sh --card N --tag TAG --models DIR --cache DIR --profile NAME --out DIR`:
   the view (item 1), `scripts/test/build_test_engines.sh --card N --tag TAG --models <view> --cache DIR` (the wrapper takes `--cache` too and hands both on), the frame engine alone
   under its own compose project (`docker compose -p op-vram-<N> -f docker/test/compose.yml -f
   docker/test/compose.built.yml -f docker/test/compose.real-engine.yml up -d --no-build --wait frame-engine`
   with the variables `_stack_exports` sets, `scripts/test/lib/round_stacks.sh:18-40`, and an empty start
   list), the measurement, and `down` in a `trap`. Red tests `tests/bench/test_model_vram_table.py` with a fake
   engine and fake `nvidia-smi` text: the table's arithmetic; a refusal is recorded, not raised; a model that
   keeps memory after its unload is flagged.
3. **A bar in MiB for the budget tool.** `scripts/bench/gpu_memory_budget.py` gains `--budget-mib N` beside
   `--profile-json` (the card-size tiers of lane R3 use it). Test in `tests/bench/` beside its tests.
4. **The 12 GB stack runs the card's engines (commit 2).** `scripts/test/lib/round_build.sh` (the engines
   function, lines 43-57): for the card of the real-engine stack (`_GPU_STACK_CARD`) the models folder is the
   view of the card's profile (the sibling folder of the test repository, so it outlives the round);
   `scripts/test/lib/round_stacks.sh` `_stack_exports` (line 34) hands the same view to the stack. A new tier
   `vram-table` (`scripts/test/tiers.toml`, round `stack-gpu`, `needs = ["gpu:1"]`, after `py-gpu` and
   `rust-stack` in the track's body) runs the wrapper's measurement against the stack's engine and writes the
   table into the round folder; exit 1 when the library ingest set is refused. The tier's log starts with
   `profile_test_models.sh --diff` (the models whose test-repository config differs from the tracked one; the
   device tiers of GPU 0 keep the repository as it is, and refreshing it is the coordinator's call after
   reading that list). The round's preflight file is not touched by this lane.
   `scripts/test/lib/card_residency.sh`: the header says what it copies. Red tests in
   `tests/scripts/test_round_sh.py`: the dry run's engines line of card 1 and the stack's `OP_TEST_MODELS`
   name the view; `check_tier_matrix.py` accepts the tier.

**Standards.** Shell and Python hooks; every wait bounded. **Docs read first.** GNU coreutils `cp` (`-l`,
`-a`); Docker "Bind mounts"; the Triton model repository extension (load, unload, index). **Done when:**
`.venv/bin/python -m pytest tests/scripts/test_profile_test_models.py tests/bench/test_model_vram_table.py tests/scripts/test_round_sh.py -q --no-cov`,
`scripts/test/round.sh --dry-run --only py-gpu,vram-table` and `.venv/bin/python scripts/codegen/check_tier_matrix.py`
pass. **Pending wave run:** M0, then the proof wave (X3).

#### 4.3.9 The comparison with the other self-hosted photo app, stated honestly

Its documentation gives **no GPU memory figure**; "about 2 GB" is not a published number. We measured its
machine-learning container at about 0.85 GiB of its own on 2,000 photos (plan 19 section 1.1). Why it is
smaller, from its own pages and repository (read 19 Dec 2026):

| | The other app | Ours (12 GB class) |
|---|---|---|
| Runtime | ONNX Runtime's CUDA provider, arena set to grow only by what is asked (`arena_extend_strategy: kSameAsRequested`, its `sessions/ort.py`) | TensorRT engines and our own executor; working memory reserved once for the profile's largest batch |
| Batch | faces 4, OCR 6 at most (`MaxBatchSize`, its `config.py`); one worker | 16 to 32 per model |
| Loading | on first use; unloaded after `MACHINE_LEARNING_MODEL_TTL` 300 s; "each GPU must be able to load all models" | by task from this release; the library ingest set stays together |
| Search encoder | a ViT-B/16 class model by default (`ViT-B-16-SigLIP2__webli`) | PE-Core L/14 at 336 px: 606 MiB of weights per image tower, 1,350 for text |
| Faces | the `buffalo_l` pack | the same class of detector and embedder (SCRFD 10G, ArcFace R50) |
| Text | `PP-OCRv5_mobile`, largest side 736 px | PP-OCR server networks, largest side 1,920 px: 1.4 GiB reserved for the detector alone |
| No equivalent there | | the object detector, one vector per object box, face expressions, plates, poses, uploaded detectors |

What we hold that it does not is therefore three things: models it does not have, a much larger search encoder
and text detector, and memory reserved ahead for batches. The first two are the product; the third is what
4.3.3 cuts where a card needs it.

### 4.4 Lane F4 `v8-fix-product-reds` (Sonnet, high, 4 h)

**Goal.** Every product defect RR14's browser and seed tiers found is fixed at its cause, with a test.

1. **Vehicles list (R11).** `src/db/repos/library_vehicle_reads.py:109`: `sight = 'bx.box_key'` becomes the
   table's own key `bx.box_row_key` (`src/db/models/item_state.py:251`, never null). Check the detail reads of
   `src/services/library/sightings.py` for the same assumption. Red test first, DB tier (pending wave):
   in `tests/library/test_vehicles.py` (or the file that seeds `box_state` rows there, `rg -l stats_sql tests`)
   `test_a_vehicle_known_only_from_a_typed_plate_counts_its_sightings`: a `box_state` row with `text_fold` set
   and `box_key` null gives `sighting_count == 1`. Offline: a unit test of `merge` already covers the sum. The
   query-plan test of the statement (`tests/db/test_vehicle_analyst_plans.py`) must stay green: the new column is
   the primary key, no new index.
2. **Video tile (R12).** `frontend/src/lib/components/library/PhotoTile.svelte`: when the tile is a video and
   `photo.analysis_words` is not null (the server says there is no poster yet), render the video mark
   (`data-testid="tile-pending"`) with the served words as its title and **no `<img>` request**. Red test in
   the component's vitest file: a video tile with `analysis_words: 'Waiting to be analyzed'` renders no `img`
   and shows the mark. Then check the one case the words do not cover: an analysed video whose poster call
   failed (`_finish`, `src/services/library/video/analyse_job.py:656-663`, `result` is `None`): read
   `finish_video` and decide with evidence whether the ledger state then yields words; if it yields none, the
   tile wire must say so (the backend serves the fact, the frontend renders it): make `analysis_words` carry
   "No preview" for that state in `src/services/library/tiles.py:54-65` and `src/domain/video_words.py:188`,
   with a test. `frontend/CHANGELOG.md` entry.
3. **Badge (R13).** `frontend/src/lib/components/CropCard.svelte:441-446`: add `role="img"` to the span (an
   `aria-label` needs a role that takes a name; WAI-ARIA 1.2 "aria-label", axe rule `aria-prohibited-attr`).
   Red test in `CropCard.test.ts`: the badge has role `img` and the accessible name "Label locked".
4. **Event stream disconnect (R19).** The error is raised inside FastAPI's own keepalive task group
   (`fastapi/routing.py:641-663` of the pinned 0.165.0: `send_keepalive.send` under `create_task_group`), not
   in our generator, so nothing in `_event_streams.py` can catch it. In this order:
   (a) read FastAPI's "Server-Sent Events" page and search its issue tracker and release notes for
   `BrokenResourceError` with `EventSourceResponse`; if a newer release fixes it and the contract tests pass
   on it, the fix is the pin (`requirements/requirements.txt` and `requirements-test.txt` together; the
   coordinator installs it into the shared venv before the lane tests).
   (b) Otherwise one small pure ASGI middleware, new `src/core/stream_disconnect.py`, mounted in
   `src/app/factory.py`: for a response whose content type is `text/event-stream`, once the client has sent
   `http.disconnect`, an exception group made only of `anyio.BrokenResourceError` or `ClosedResourceError`
   ends the request at log level debug; any other error, and the same errors without a disconnect, pass
   through untouched. The case goes on the coordinator's upstream report list.
   Red test either way: an ASGI client that disconnects in the middle of `GET .../events` leaves no `ERROR`
   record (`caplog`), and a real error in the stream still logs.
5. **The 502 (R18), reproduction X4.** The cause is unknown and its log is gone (section 1.2). Red test
   first, live tier: new `tests/live/test_live_ingest_profiles_list.py`: in a fresh workspace, list the ingest
   profiles, create the seed's profile with the seed's own body (`frontend/e2e/fixtures/live_seeds.py`
   `INGEST_PROFILE`, imported, not copied), then list 20 times **through the front** and once on the Python
   API's own port (`docker/test/compose.py-api.yml`): every answer is 200 and names the profile. The lane
   cannot run it (rule 2); it also reads `list_ingest_profiles` (`src/routers/curation/ingest_profiles.py:257-287`),
   `store.refresh()`, `build_record` and `_to_summary` for anything that can end a connection instead of
   raising (a worker that exits, a response whose length is wrong) and writes what it found. The coordinator
   runs the test in the proof wave: a red there has the API's log beside it (lane R2) and comes back to this
   lane; a green there moves the question to the seeded install of X5, whose logs are kept the same way. The
   front is right to answer 502 (`forward/mod.rs:161-187`); do not change it.
6. **The root route's expectation (R14).** `frontend/e2e/fixtures/live_routes.py:296`: compute `redirects_to`
   from the served project list with the product's own rule (several selectable libraries and no default
   library: `/projects`; else `/p/`; this holds for the fresh browser profile the sweep uses, since the product
   rule also reads the tab's last-used library). Red test in `frontend/e2e/audit/test_live_mode.py` (its line 311 asserts
   the old constant): two libraries give `/projects`.
7. **The skip line (R15).** `scripts/dev/gate_skips.txt:15`: the regex must match the browser-prefixed id
   (`\[(chromium-)?/p/\[project\]/...`). Red test in `tests/dev/test_gate_strict.py`: the id
   `...real_ids[chromium-/p/[project]/library/videos/[imageId]]` with the route sweep's skip reason is covered.
8. **Range answer (R21).** Read the player's request in the `fe-live` trace of RR15's first slice; if the 416
   came from the test's own probe past the end, write that in the report and change nothing.

**Docs read first.** PostgreSQL 18 "Aggregate Functions" (`count(DISTINCT x)` ignores nulls); WAI-ARIA 1.2;
axe-core rule `aria-prohibited-attr`; FastAPI "Server-Sent Events"; Svelte 5 docs for conditional blocks.

**Done when:** `cd frontend && npm run check` and the touched vitest files pass;
`.venv/bin/python -m pytest tests/library/test_vehicles.py tests/dev/test_gate_strict.py -q --no-cov` passes
for the offline parts, and `frontend/e2e/audit/test_live_mode.py` passes under the runner of tier `fe-e2e`
(`tier_fe_e2e`, `scripts/test/lib/round_host.sh:142`; that one file only). **Pending wave run:** the DB-tier vehicle test, `fe-live` (every route above),
the seed check.

### 4.5 Lane F5 `v8-fix-load-tests` (Sonnet, medium, 2.5 h)

**Goal.** Four tests give the same answer on an idle host and at load 55 on 48 cores. No retry, no longer
timeout, no weaker assertion.

1. **R7.** `tests/gpu/conftest.py`: the autouse fixture `engine_models` must not run before a module's own
   input check. Give the conftest one fixture `gpu_inputs` (module scope, autouse, declared before
   `engine_models`, which takes it as an argument) that fails with `<NAME> is not set (docstring)` for every
   name in the module's `REQUIRED_INPUTS` tuple; `tests/gpu/test_gpu_core_routes.py` declares
   `REQUIRED_INPUTS = ('OP_API', 'OP_API_KEY', 'OP_TEST_FACE_IMAGES')` and keeps `_env` for the values.
   `tests/test_gpu_core_routes_inputs.py` `_run`: the child gets a **built** environment (`PATH`, `HOME`,
   `PYTHONPATH` if set, plus the names the test sets and a fixed unused engine address), never a copy of
   `os.environ`. The red is the test as it is today, run with `OP_TEST_MODEL_GRPC` set to an unused address.
2. **R8.** `tests/curation/test_bulk_ingest_preflight.py:145-162`: the counting `os.scandir` blocks on a
   `threading.Event` for every folder after the first two, the test takes one path, closes the walk, sets the
   event, joins the worker (bounded, 10 s) and asserts `len(scanned) <= 3`. It fails on a walk that ignores the
   stop flag (prove it: remove the `_stop` check in `_list` locally and see red; do not commit that).
3. **R9.** The file is renamed to `tests/test_model_pool_reconnect.py` (its final name; lane T1 keeps it). The
   test server and the pool use a Unix domain socket in `tmp_path` (`unix:<path>`, gRPC "Name Resolution":
   "`path` indicates the location of the desired socket"; a restart binds the same path again and no other
   process can take it). First confirm with a three-line check that `AsyncModelPool`
   (`src/clients/model_pool.py`) hands its address to `grpc.aio.insecure_channel` unchanged; if it parses
   host and port, keep TCP and hold the port instead: the test owns a listening socket on the port with
   `SO_REUSEPORT` for the whole down window (Linux `socket(7)`) and the restarted server binds beside it with
   the gRPC option `grpc.so_reuseport`. The assertion on the reconnect bound is unchanged.
4. **R10.** `tests/live/test_live_derived_files.py:80-84`: a path that vanished between the listing and the
   `stat` is not in the result (`try: ... except FileNotFoundError: continue`). The 240 s bound and the
   assertion that the delete leaves no file stay. Unit-test the helper offline with a folder whose file is
   removed by a patched `Path.stat`.

**Done when:**
`.venv/bin/python -m pytest tests/test_gpu_core_routes_inputs.py tests/curation/test_bulk_ingest_preflight.py tests/test_model_pool_reconnect.py -q --no-cov -p no:cacheprovider`
passes 20 times in a row under `taskset -c 0-1` with `stress-ng --cpu 8 --timeout 120s` beside it if the tool
is on the host (else `-n 24` over the three files in a loop of 20); report the loop's counts.
**Pending wave run:** `py-offline` and `py-live` in RR15.

### 4.6 Lane F6 `v8-fix-seed-examples` (Sonnet, high, 4 h)

**Goal.** The wheel example and the round's seed work on a real install the first time, and none of their
waiters can spin or wait on a gap that cannot fill.

1. **Wheel example served name (R4).** `scripts/examples/wheel_example_live.py` `step_promote` (383-408): read
   the served name from the finished promote job (`PromoteJobStatus.triton_name`,
   `src/schemas/train_promote.py:52-74`; lane T1 renames the field later), match `GET /models/` on it, store it
   in `out['promote']['model']`; `step_compare` (422-448) and `step_infer` (475-489) use the stored name.
   Red first: the fake in `tests/scripts/test_wheel_example_dry_run.py:154` serves
   `f'{project}__wheel_example'`.
2. **Acceptance cluster step** (items 2 and 4 have no RR14 red: they come from the coordinator's pre-review of
   code that had never run live, which the owner asked to carry; each is kept only if its red test fails on
   today's code, else the lane drops it and says so). `scripts/release/acceptance_phases.sh` `cluster_items`
   (line 251): on a 409
   `job_busy` follow the live job the refusal names, as `near_dup_post` (lines 396-405) already does. Test in
   `tests/release/` with a fake answering 409 first.
3. **A waiter that cannot spin.** `scripts/validation/ch4_live_api.py` `wait_event` (87-104) returns at once on
   an `OSError`; `wait_job` (`scripts/test/lib/round_seed.py:222-236`) then polls with no pause. On an error
   `wait_event` sleeps the remaining share of a fixed 2 s gap before it returns (one bounded sleep, documented
   in its docstring). Red test: a fake stream that refuses every connection sees at most
   `timeout / 2 + 1` job reads.
4. **`completed_with_errors`.** Read the meanings and memories build handlers the seed waits on
   (`rg -n completed_with_errors src/tasks src/services`); if the status is a legitimate partial success for
   them, `wait_job` accepts it and the seed's report records the count; else it stays a failure. Say which and
   why in the commit body. Same question for `POST library/stacks` 409 `no_image_run` before the first
   duplicate scan: a bounded wait on the scan job if the seed can reach that state.
5. **Seed check fails at once on a gap no wait can fill (plan 31 A5).** `round_seed.py` `check` (491-512)
   splits its lines: structural gaps (a route whose id read failed with an HTTP error, "serves no region
   profile", a project not listed) end the check with exit 1 immediately; lists that a running job can still
   fill are waited for, bounded by `--wait`, only while a job of the install is active. Red test in
   `tests/scripts/test_round_seed.py`: a fake API with one structural gap returns within a second.
6. **Faces (R17).** `round_seed.py` `build_folder` (177-195): `--require-faces` fails the step when the face
   set gives no photo ("OP_R3_SEED_FACES is unset, or its labels.jsonl lists no public-domain photo of a person
   with three or more photos"); lane R3 passes the flag whenever a browser tier is selected and lane R1 adds
   the input to the preflight. The coordinator fills the input with the public face set
   (`scripts/datasets/fetch_commons_faces.py`) before the round.
7. **Map and rejected region (R16).** First prove the cause offline: read `photo_ids` (`round_seed.py:205`),
   `send_step` (`round_seed_workspace.py:76-85`) and the acceptance run's `send_to_project` phase
   (`rg -n "send_to_project" scripts/release/acceptance_phases*.sh`) and list which library photos each sends.
   If they overlap (the inferred cause), `seed_documents` takes its photos from the **end** of the library's
   list, the ones the acceptance phases never touch (its own docstring, lines 15-18, already says "the last N
   photos"), and `send_step` asserts after the job that the workspace's `GET {W}/map` says `available` and
   fails the step naming the duplicate count otherwise. For the rejected region: after the send, wait (bounded,
   through the job stream) for the region worker's pass over the new items, then read
   `review/regions?region_status=verify_rejected`; if the honest verifier rejects nothing on these photos, the
   seed rejects one proposed region through the product's own review route as a person would
   (`rg -n "verify_rejected" src/routers/curation/regions.py` for the write that sets it; a person's rejection
   must yield the same status the tests read, else say so and stop). Red test with a fake API: a send of photos
   the workspace holds fails the step. The live proof is reproduction X5 (the proof wave), not RR15.

**Docs read first.** Python `urllib.request` timeouts; the project's own `docs/design/release_acceptance_plan.md`.

**Done when:**
`.venv/bin/python -m pytest tests/scripts/test_wheel_example_dry_run.py tests/scripts/test_round_seed.py tests/release -q --no-cov -k "wheel or seed or cluster or acceptance"`
passes. **Pending wave run:** the first slice of RR15 (`installs-fresh-seed` check with nothing missing,
`example-wheel` through `promote`, `compare`, `infer`).

### 4.7 Models by task: what loads, why, and who chooses (owner decision, 19 Dec; lanes S0, S1, U0, S2)

The owner's rule: **models are never all resident at once.** The library ingest set is loaded together so one
photo is processed in one pass; every other model loads for the task that needs it and is evicted when idle and
room is needed; a person chooses in Cropwright which models are on. Built-in models and uploaded detectors sit
in one list. This is a product change during the freeze, decided by the owner, in 0.8.0 whole.

#### 4.7.1 What a default install loads at start today, and why [E]

The engine loads exactly `OP_FRAME_ENGINE_PRELOAD` (`docker-compose.yml:172`; `engine/crates/frame_engine/src/engine/native.rs:166`).
The file's default names 14 models; the CLI, the installer and the Makefile pass a derived list
(`compose_model_preload`, `scripts/lib/compose_files.sh:179-206`): the default less the embedding family
`OP_CORE_ENCODER` does not name, less the face models when faces are off, less a plate detector nobody supplied.

| Model | The feature that needs it (stage of the processing choice, `src/domain/processing_choice.py`) | Who calls it | Loaded at start today: `standard` / `small` / `tiny` / library-only install | MiB on a 12 GB install (4.3.1) |
|---|---|---|---|---|
| `yolov11_small_trt_end2end` | objects (`detect`); `/detect`, `/analyze`; the default of `YOLO_MODEL` (`src/config/settings.py:40`) | ingest plan, core routes | yes / yes / yes / no | 310 |
| `yolo26_small_trt` | the video service's detector (`model_setup_service_loaded_models`); the family every trained and promoted detector belongs to | the video service at its own start (`engine/crates/frame_engine/src/video/wiring.rs:273-287`) | only with the video service | 310 |
| `scrfd_10g_bnkps_uint8`, `arcface_w600k_r50_uint8` | people (`faces`) | ingest plan, `/faces` | yes / yes / no / no | 343 + 232 |
| `facemesh_v2`, `blendshape_v2` | eyes closed and smile for culling (`expressions`); never gate readiness (`model_setup_soft_models`) | ingest plan (`src/services/engine_faces.py:81`) | yes / no / no / no | unknown |
| `paddleocr_det_trt_uint8`, `paddleocr_rec_trt_uint8` | text search and copy text (`ocr`) | ingest plan, `/ocr` | yes / from 12 GiB free only / no / no | 1,502 + 662 |
| `pe_image_encoder` | search by meaning, near duplicates (`embed_frame`) | ingest plan, `/embed` | yes / yes / yes / no | 1,003 |
| `pe_text_encoder` | the text side of a search | `/search/text` | yes / yes / no / **yes, alone** (`compose_library_preload`) | 1,400 |
| `pe_crop_encoder` | one vector per object box: clusters, the assist loop (`embed_crops`) | ingest plan with that stage | yes / no / no / no | 785 |
| `mobileclip2_s2_image_encoder`, `_text_encoder` | the same two jobs for a library that chose that family (`--encoder mobileclip`) | as PE | only when it is the active family; **both families** when it is active and the `curation` tier is installed (`compose_inactive_encoder_models`) | about 160 + 300 |
| `plate_detector`, `plate_reader` | plate text (`plates`); the detector is supplied by the user, never published (`COMPOSE_USER_SUPPLIED_MODELS`) | ingest plan with that stage | detector only when supplied, reader always / no / no / no | 78 + 118 |
| `yolo26_small_pose` | poses (`pose`), off in every preset | first use (`opt_in_models`) | never | unknown |

So a `standard` install holds 12 models from start to stop whatever it does (on-demand loading is off there:
`OP_MODEL_ON_DEMAND` is `true|true|false` for tiny, small, standard, `scripts/lib/footprint.sh:71`); with the
video service a second detector; with MobileCLIP and workspaces a second embedding family. The reader of plates
is resident on installs that have no plate detector to feed it.

Other holders of card memory, each a process with a CUDA context of its own:

| Service | When it exists | Holds | MiB |
|---|---|---|---|
| `segmenter` | only with the `segmenter` tier (a compose profile); never in a library-only install | SAM 3, loaded when the service starts, for as long as it runs | about 2,000 (`gpu-sizing.mdx`); own context unknown |
| `vlm` | only with the `vlm` tier | the catalog model, sized by vLLM | by the model; the installer plans it on the largest other card |
| `video-engine-0`, `-1` | only with the `video` profiles | its own TensorRT engines | unknown here |
| `curation-trainer`, `curation-evaluator`, `model-export-worker` | per job | PyTorch or TensorRT for the job | per job |
| media transcode, remux, render workers | per job | NVDEC and NVENC sessions | per job |
| `api-py` and the Celery workers | always | no CUDA library | 0 |

#### 4.7.2 Decisions (owner, 19 Dec)

| # | Decision | Effect |
|---|---|---|
| M1 | **One detector: YOLO26.** `yolo26_small_trt` is the default detector of photos as it already is of video | `YOLO_MODEL` default, the preload, the required list, the examples. Nothing found that YOLO26 lacks [E]: both families answer the same fused output (`src/schemas/models.py:118`), both have a native family and a TensorRT engine, both carry the COCO 80 names (lane S0 proves the two label files equal), and every trained or promoted detector is already YOLO26. The old default stays installed and loads on demand for a profile that names it; it is no longer loaded at start or required |
| M2 | **One embedding family at a time**, the one the active space uses | the inactive family is never loaded at start, also on an install with MobileCLIP and workspaces; it loads when a library or space that chose it is used. The default family stays PE-Core (the standard-benchmark note `docs/research/wb2_standard_benchmarks.md` kept it; the installer already falls back to MobileCLIP2-S2 where PE does not fit) |
| M3 | **The library ingest set** is loaded together: one detector, the face pair, the two face-expression models, the OCR pair, the active family's image encoder and text tower: **9 models** in place of 12 to 14 | resident at start on a card of the 12 GB class and larger; on a smaller card the set loads at the first photo and the timer frees it |
| M4 | **Everything else loads for the work that needs it** and is evicted, least recently used first, when another task needs the room: the crop encoder (clusters, the assist loop), poses, the other embedding family, every uploaded or promoted detector, the plate pair | `OP_MODEL_ON_DEMAND` is retired: every model loads on first use on every footprint |
| M5 | **Plates are an add-on, off by default**: the plate detector a user supplies, and the reader beside it if wanted, turned on in the model screen | never loaded at start. No dependency forbids it [E]: plates need the detector and the OCR pair, the reader is optional (with the detector alone PP-OCR reads the plates, `plate_text_status_of`, `src/services/system_capabilities.py:250-286`); an install without a supplied detector already reports the feature unavailable; plate text a person types stays (R11). This reverses the default of 6 Dec (plate text read by default when a detector is there): the later decision wins, lane D4 lists it as a breaking change, and an upgraded install that has a detector keeps plates on |
| M6 | **The segmenter only for project-space segmentation** | already so at the tier level [E]: it is a service of the `segmenter` tier and no library-only install has it. In 0.8.0 the model screen shows it with its memory and its tier; loading SAM 3 on the first request instead of at service start is a change inside another service and is listed in section 10 |
| M7 | **A person chooses the models**: one screen lists built-in models and uploaded detectors with on/off, state, memory and the tasks that use them; the choice is stored in the server settings, not in a variable | lanes S1 and S2 |
| M8 | **An uploaded model is a model like any other**: the same registry, residency, pass and storage. Uploadable in 0.8.0: **YOLO detectors** (`POST /models/upload`, a `.pt` or `.onnx` file, `src/routers/models_export.py:85-123`); the backend converts it and reads its task from the file (`detect`); the person says what it is for. An embedding model, a face model, an OCR model, a classifier, a segmenter or a plate reader cannot be uploaded: the task list names them as future types | lanes U0, S1, S2; said on the screen and in the docs; section 10 |

#### 4.7.3 What exists and what is missing

| Need | Exists [E] | Missing |
|---|---|---|
| Load a model when a call needs it | `ensure_loaded`, `load_unloaded`, `call_reloading` (`src/clients/model_residency.py`); `plan_models` lists an ingest plan's models (`src/services/engine_inference.py:291-308`) | on by a switch that is off on `standard`; `plan_models` does not name the two expression models the faces spec carries (`engine_faces.py:81`) |
| Unload idle models | `run_pass` on a timer (`src/services/models/idle_unload.py`), `OP_MODEL_IDLE_UNLOAD_S`, markers in `deployment_settings`; the GPU sequencer of the home footprints (`serve_claims`) | eviction when a load is refused (lane F3); a last-use time from the engine (lane F3a: it reports none today); both act on a fixed list that leaves out uploaded and promoted models |
| Load and unload by hand | `POST /models/{model_name}/load`, `/unload`, `GET /models/`, `GET /models/{model_name}/status` (`src/routers/models_lifecycle.py`), the guard of what may be unloaded (`src/services/models/model_unload_guard.py`) | nothing |
| A short list at start | `compose_library_preload` (the text tower alone for a library-only install), `footprint_preload` | one rule for every install, by the card |
| Which features a model serves | the stages and features of `src/domain/processing_choice.py`; the install groups of `scripts/lib/model_groups.sh`; `system_capabilities.py`; the `built` set of a stage family and the switches (`src/domain/stage_choice.py:104`, `src/services/curation/stage_switches.py`) | a table from model to stages, read by code and by the screen |
| A model's memory | the engine record of every built engine (4.3.1); `op_frame_engine_model_device_bytes{model}` when loaded | a route that serves it |
| A stored choice | the server settings document with sections and a revision (`src/services/server_settings/`, `GET` and `PATCH` in `src/routers/curation/admin_settings.py`) | a `models` section |
| A screen | `/admin/models` with the Add a detector page (`frontend/src/lib/components/models/AddDetectorPage.svelte`, `frontend/src/lib/models/detectorUploadController.svelte.ts`) | the list with on/off and the card's memory |
| A refusal that says what to do | the closed error vocabulary (`src/schemas/curation/config_common.py`) | `model_memory_full` (lane F3), `model_disabled` (lane S1) |

#### 4.7.4 Lane S0 `v8-models-by-set` (Sonnet, high; Opus reviews before merge; 8 h; base: lane F3's commit 1)

**Goal.** Every model loads for the work that needs it, on every footprint; an install starts with the library
ingest set where the card holds it; YOLO26 is the one default detector; the installer, the compose file and the
API agree on one table; the video service and the GPU sequencer keep working under the new rule.

**Base and words.** The lane starts from lane F3's first commit (the `MakeRoom` protocol and the new
arguments of `ensure_loaded`; about T0+1.5 h), not from the GO head. "Model set" is this lane's word for a group
of models that load together; a model's **task** stays the registry's word (`Model.task`: `detect`, lane U0).

Changes, each red first:

1. **One table of model sets (commit 1).** New `src/domain/model_sets.py` (imports only `config`): the sets
   and, per model, its purpose in one sentence, the stages of `src/domain/processing_choice.py` that need it,
   and its kind (`built_in`, `add_on`, `uploaded`):

   | Model set | Models | Loads |
   |---|---|---|
   | `library_ingest` | the default detector, the face pair, the two expression models, the OCR pair, the active family's image encoder and text tower | at start on a card of the 12 GB class or larger; else at the first photo |
   | `box_vectors` | the active family's crop encoder | first use of `embed_crops` (clusters, the assist loop) |
   | `plates` (add-on, off by default) | `plate_detector`; `plate_reader` when it is on too | first use of `plates` |
   | `poses` | the pose model | first use of `pose` |
   | `other_family` | the models of the family `OP_CORE_ENCODER` does not name | first use by a library or space that chose it |
   | `detectors` | every uploaded or promoted detector, and the old default | first call that names it |

   Functions: `models_of(stages, *, encoder)` (the models a set of stages needs), `stages_without(models_off)`
   (the stages that cannot run when those models are off: lane S1 uses it), `start_list(...)` (item 4's rule,
   the Python twin of the shell function). Test `tests/domain/test_model_sets.py`: every model of
   `scripts/lib/model_groups.sh` is in exactly one set (the test reads the shell file, as
   `tests/test_footprint_tables.py` reads `footprint.sh`); `plan_models` of a plan with every stage on equals
   `models_of` of those stages (red today: `plan_models`, `src/services/engine_inference.py:291-308`, leaves
   out the two expression models the faces spec carries, `src/services/engine_faces.py:81`; the fix adds them).
2. **The default detector (M1).** `src/config/settings.py:40` `YOLO_MODEL` default `yolo26_small_trt`;
   `docker-compose.yml:172`; `scripts/lib/model_groups.sh` (`model_setup_service_loaded_models` loses the
   detector: it is in the start list now); `count: 2` becomes 1 in `models/yolo26_small_trt/config.pbtxt` and
   `models/yolov11_small_trt_end2end/config.pbtxt`; `examples/ingest_profiles/coco80.json`;
   `scripts/lib/cli_core.sh:428`; the installer's `env_set_default OP_INGEST_PRIMARY_DETECTOR_MODEL`
   (`setup-openprocessor.sh:5013`: read how that value is carried on an upgrade and make an upgraded install
   follow the new default unless a person chose another detector; the summary names the switch); the note list
   of `src/schemas/models.py:116-123`; `frontend/e2e/fixtures/live_seeds.py:33` and
   `scripts/test/lib/round_stacks.sh:157` (`R1E_DETECTOR`). Tests that call the old detector **by name** keep
   doing so: it stays a model of the repository. Red tests `tests/test_default_detector.py`: the default of
   `/detect` is `yolo26_small_trt`; the two `labels.txt` files hold the same names in the same order; the
   compose default, the start list and `YOLO_MODEL` name one detector.
3. **`OP_MODEL_ON_DEMAND` is retired here, readers and name in one commit (M4).** So that every merged head
   starts: in this one commit the name (and its 0.7.0 form `OP_TRITON_ON_DEMAND`) goes into
   `RETIRED_REMOVED_ENV` and `RETIRED_STRIPPED_ENV` (`scripts/lib/retired_env.sh`; the entry leaves
   `RETIRED_RENAMED_ENV`), into `RETIRED_ENV` (`src/config/retired_env.py`, then
   `scripts/codegen/retired_env_contract.py` renders `contracts/json/retired_env.json`), and every writer and
   reader goes: `FOOTPRINT_ENV_KEYS` and the row in `_footprint_row` (`scripts/lib/footprint.sh:71,236`),
   `LIBRARY_ON_DEMAND`, `LIBRARY_IDLE_UNLOAD_S`, `residency_lines` and `tiers_lack_curation`'s use of them
   (`footprint.sh:238-260`), the twins in `src/config/footprint.py` (the cell, `LIBRARY_RESIDENCY`,
   `residency_for`, `triton_on_demand`, and `sequencer_enabled`, which becomes "a home footprint"),
   `scripts/test/lib/card_residency.sh:41`, `on_demand()` and the switch in `loads_on_demand`
   (`src/clients/model_residency.py:60-92`: every model of the repository loads on demand),
   `on_demand_model_names` (`src/services/models/model_readiness.py:150-159`: a required model that is not in
   the start list only has to be loadable; `MISSING`, `MISCONFIGURED` and a failed load still fail), the early
   return of `tick()` (`src/services/periodic/model_idle_unload.py:98-100`), `src/config/env_catalog.toml`
   with its generated files, the upgrade seed's expectation (`scripts/release/acceptance_phases_upgrade.sh`
   `carry_env`), the universe test's class of the old name (`tests/installer/test_env_upgrade_universe.py`,
   lane F1's file: one line), and every test and docs page that names it (`rg -l OP_MODEL_ON_DEMAND`: 28
   places in `src`, 78 in `tests`, 14 in `scripts`, 16 in `docs-site`). `OP_MODEL_IDLE_UNLOAD_S` stays: 300 on
   `tiny` and `small`, 0 on `standard`. Red test, which is also reproduction X1:
   `tests/services/test_readiness_by_set.py::test_a_required_model_outside_the_start_list_is_loadable_not_awaited`:
   with the upgrade seed's list (three of the five required models) `models_not_ready` reports nothing for
   the two that are in the repository; red today, it reports both. And `tests/test_env_surface.py` stays
   green: no file writes a retired name.
4. **One start list for every install (M2, M3, M5).** `scripts/lib/model_groups.sh`: new
   `model_start_list TIERS ENCODER FACES FREE_MIB` built from the shell twin of the table (not by subtracting
   from the compose file): the library ingest set when `FREE_MIB >= SMALL_MIN_FREE_MIB` (lane F3's constant),
   else the active text tower alone; the face and expression models leave with faces off.
   `compose_model_preload`, `compose_library_preload`, `compose_inactive_encoder_models` and
   `footprint_preload` become callers of it or go (no second rule); `docker-compose.yml:172`'s fallback is the
   list for the default encoder on a large card, kept equal by a test; `docker/test/compose.real-engine.yml:29`
   the same. **A library-only install follows the same rule** (owner decision M3 replaces plan 19's rule that
   such an install starts with the text tower alone): on a 12 GB class card or larger it starts with the nine
   models; its idle value is its footprint's (300 or 0). `config_templates/profiles/library.json`'s
   `vram_budget_mib` (5,120, sized for the old rule) and `small.json`'s are set by the coordinator from M0's
   table in one commit (4.3.4). Red tests in `tests/installer/test_model_start_list.py`: a 12 GB card gets the
   nine models; an 8 GB card gets the text tower; `--encoder mobileclip` with the `curation` tier names no PE
   model; a library-only install on a large card gets the nine; no list names a plate model, the crop encoder
   or the old detector; the compose fallback equals the function.
5. **One entry for the models of a job or request.** New `src/services/models/residency.py`:
   `async prepare(models, *, keep)` and `prepare_sync(...)`: each model is made ready through
   `ensure_loaded(model, keep=keep, make_room=...)` with lane F3's `make_room`, whose `candidates` are **every
   model the engine's index lists READY** (today the idle timer and any eviction look only at the fixed list
   `BASE_MODELS`, so an uploaded or promoted detector, once loaded, is never unloaded: red test). Wiring:
   `src/services/engine_inference.py` (`plan_models` line 291, `process_reloading` line 444, the load at line
   526), `src/services/sync_model.py:23`, and every other caller of `load_unloaded`, `call_reloading` and
   `ensure_loaded` (`rg -n "load_unloaded|call_reloading|ensure_loaded" src`): each passes its whole model list
   as `keep`, so a job never evicts its own models. `run_pass` gets the same wide `allow` and keeps its rule
   that a model of the start list or of an active region profile is not unloaded by the **timer** (it can
   still be evicted to make room). `idle_unload.py`'s module docstring is rewritten: the old rule ("only the
   allow-list; a promoted model is never unloaded") protected models that nothing loaded back; now every model
   loads on first use through this one entry, so any idle model may go. Tests in
   `tests/services/test_residency.py` with the fake engine: a library ingest with the set resident loads and
   evicts nothing; a clustering job loads the crop encoder and, on a full card, evicts the least recently used
   idle model outside its list; two jobs that alternate reload at most once per switch; and
   `tests/services/test_uploads_are_models.py`, one test body run with a built-in detector and with a registry
   row of origin `uploaded`: (a) it is in the set `detectors`, (b) it is loaded by `prepare` and evicted by
   `make_room`, (c) `build_plan` plans it beside the default detector when an ingest profile names both, (d)
   its boxes are written through `src/domain/region_boxes.py` with its own `detector` name and classes by name.
6. **The video service keeps working (the service loads its models once, at its start,
   `engine/crates/frame_engine/src/video/wiring.rs:272-287`).** Two facts make eviction safe and one gap is
   closed here. Safe: a model with a call in flight cannot be unloaded (the registry waits its grace period
   and then refuses, `RegistryError::StillLeased`, which lane F3's `make_room` skips); and a video job whose
   detector was unloaded between two videos already loads it and asks again
   (`src/services/library/video/analyse_job.py:570-592`). The gap: that retry covers the detector only, while
   the engine answers `model_not_loaded: <name>` for the face model and the encoders too
   (`engine/crates/frame_engine/src/video/analysers.rs:232-270`), and the video service's own `LoadModel`
   takes detectors only. Change `_stream_loading_model`: on `VideoEngineModelNotLoadedError` the named model
   is read from the error (`src/clients/video_engine.py:111-113`: give the error a `model` attribute parsed
   from the engine's text), the detector goes through `ports.engine.load_model` as today and any other model
   through `residency.prepare`; one retry per distinct model of the plan, then the refusal as today. Red test
   beside the video job's tests (`rg -l _stream_loading_model tests`): a fake engine that answers
   `model_not_loaded` for the face model once is loaded and the video finishes; a second refusal for the same
   model is the refusal.
7. **The GPU sequencer (`serve_claims`, `idle_unload.py:252-297`, driven by
   `src/services/periodic/home_sequencer.py`) under the new rule.** On a home footprint a train, probe or
   bake-off job reserves the card and the sequencer takes the models off it. It now takes **every READY model**
   off (the wide list of item 5: an uploaded detector holds memory like any other), still less what the claim
   needs (`needed`, empty today); when the claims end it loads the **start list** again, as today with the
   preload list. While a claim is confirmed the two queues that would load models back stay held
   (`SEQUENCER_QUEUES`, unchanged) and the idle timer waits (unchanged); an interactive call may still load a
   model, as today, and gets `model_memory_full` when the claim's process holds the card (it never waits on
   the claim). Test in the sequencer's test file (`rg -l serve_claims tests`): with a claim, an uploaded
   detector is unloaded too; without, the start list comes back and the uploaded one is left to its next call.
8. **The profile's batch for the default detector.** `scripts/lib/config.sh:69,251`: `yolo26_small_trt` keeps
   its committed largest batch (16) on every profile: one frame per photo and at most 16 workers
   (`_frame_engine_sizes_for_profile`) can never fill more; the old detector's profile rewrite stays for
   installs that still call it.
9. Docs of this lane: `docs-site/docs/operations/ingest-load-profile.mdx` (what loads at start and by set).
   `INSTALLATION.md` and `gpu-sizing.mdx` are not this lane's: it hands lane D1 the paragraphs in its report.

**Standards.** Python and shell hooks on touched files; the layering check (`src/domain` imports only `config`;
`src/clients` never imports `src.services`); `make contracts-check` (the note list and the retired contract
are generated); the twin tests of `footprint.sh` and `footprint.py`; `cargo test -p op_config` (it reads the
retired contract). **Docs read first.** Triton "Model Management" (explicit model control); Docker Compose
"Interpolation" (the `${VAR:-default}` form); plan 19 sections 2.1 and 5; PostgreSQL "Explicit Locking"
(advisory locks, as cited by `home_sequencer.py`).
**Done when** (on this lane's base, which holds lane F3's first commit):
`.venv/bin/python -m pytest tests/domain/test_model_sets.py tests/test_default_detector.py tests/services/test_readiness_by_set.py tests/services/test_residency.py tests/services/test_uploads_are_models.py tests/installer/test_model_start_list.py tests/test_footprint_tables.py tests/test_env_surface.py tests/installer/test_env_upgrade_universe.py tests/tasks/test_no_cuda_import.py -q --no-cov`
and every existing test file the lane edited (it lists them), `.venv/bin/python scripts/codegen/check_layering.py`,
`.venv/bin/python scripts/docs/check_docs_vs_code.py` and `make contracts-check` pass. Lane F3's later commits
arrive by the merge; the coordinator runs `tests/clients` and `tests/services` once on the merged head.
**Pending wave run:** `py-gpu`, `acceptance`, `acceptance-small` (section 4.7.8).

#### 4.7.5 Lane S1 `v8-model-catalog` (Sonnet, high; Opus reviews before merge; 7 h; session E1b; base: the head session E1a ends on)

Its base holds lanes F3, S0 and U0, so nothing here waits for another lane.

**Goal.** One route tells what every model is, what it costs and whether it is on; one stored setting turns a
model on or off; work that needs a model that is off is not offered, and a call that names one is refused.

1. **The catalog (commit 1 with the wire models and `make contracts`: lane S2's base).** New
   `src/schemas/model_catalog.py`, `src/services/models/model_catalog.py`, route `GET /models/catalog` in a new
   `src/routers/models_catalog.py` mounted beside `models_lifecycle` (administrators only: read
   `src/routers/_access.py`). It is deployment-wide and not paged: the list is bounded
   (`MAX_CATALOG_MODELS = 200`, the built-ins first; past it the answer says `more_not_listed`, the pattern of
   the detector catalogue's `MAX_OFFERED_DETECTORS`), which is why no cursor is needed. Per model: `name`,
   `display_name` (`src/domain/display_names.py`), `kind` (`built_in`, `add_on`, `uploaded`, `promoted`),
   `purpose` (lane S0's sentence; for an uploaded model the person's text, lane U0's column), `task` (the
   registry's, lane U0), `stages` (with the words the processing-choice screen uses), `model_set`,
   `in_start_list`, `on`, `can_turn_off` with `locked_reason` (false for a model an active ingest or region
   profile runs: the rule of `src/services/models/model_unload_guard.py`, called, not copied; false with the
   reason "off by `OP_FACES_ENABLED`" for the face models when that switch is off), `built` (weights present;
   for the TensorRT executor an engine current for this card), `state` (the engine's index: `READY`,
   `LOADING`, `UNAVAILABLE` with its reason), `disk_mib`, `vram_mib` with `vram_source` (`engine_record`:
   weights plus the largest profile's device memory of the current engine's `engine.json`; `measured`:
   `op_frame_engine_model_device_bytes` while it is loaded; `unknown`, never 0), `last_used_at` (the engine's
   statistics, lane F3a), `class_names` for a detector, `conversion` for an uploaded model (state, step,
   progress, code and words of its newest export job), and `used_by`. Once for the card: `card_total_mib`,
   `card_used_mib`, `engine_mib`, `reserve_mib`, `free_for_models_mib` (through
   `src/services/models/server_status.py`), and the other services on the card with their tier (segmenter,
   VLM) as words, no figures we do not have. Uploaded and promoted models of **every** project are listed for
   the administrator, each with its project's slug. The answer carries every word and list the screen shows.
2. **`used_by` without a query per project.** The detector catalogue is scoped to one project (row-level
   security, `src/services/models/detector_catalogue.py:1-16`); this list is deployment-wide. One new
   repository function `model_users(session, *, limit_per_model)` in a new `src/db/repos/model_usage.py`,
   run in `deployment_tx`: **one** statement that selects the active ingest-profile and region-profile
   documents of every project with the project's slug (read `src/db/repos/config_base.py` and
   `src/services/curation/ingest_detector.py` `project_ingest_profiles` for the tables; the detector names
   are parsed from the bodies in Python) plus the video default. It reads project tables outside a project
   scope, so it gets its entry in `src/db/scope_allowlist.py` with the reason, and its plan test in
   `tests/db/test_models_site_plans.py` (no sequential scan of the documents table at the test's size). At
   most 20 users are named per model, with a count of the rest.
3. **The choice: one list, no third plate switch.** A `models` section in the server settings
   (`src/services/server_settings/model.py`, `src/schemas/curation/admin_settings.py` `SECTIONS`, the `PATCH`
   of `src/routers/curation/admin_settings.py` with its `expected_revision`) with one field, `turned_off:
   list[str]` (model names; unknown names answer 422). The document is JSON, so no revision of the schema is
   needed (check `tests/db` for a frozen shape of that row first). Default of a fresh install: the two plate
   models; on an upgrade from 0.7.0 the list is empty when the install holds a supplied plate detector (it
   was in use), written by the installer's settings import (`.install/settings-import.env`). **What the other
   switches stay for:** `OP_PLATE_TEXT_MAX_MODE` is the deployment's ceiling on what plate text may be kept
   (`src/config/plate_text.py`: a privacy rule, not a model switch) and a library's own plate mode chooses
   within it; `OP_FACES_ENABLED` is the deployment's privacy switch for faces. None of them is replaced. The
   model list answers a different question (is the model allowed to hold the card), and the rule joins them:
   a stage runs only when the privacy rule allows it **and** its models are on and built. The plate add-on
   needs the detector and the OCR pair; the reader is optional, as the capability code already says
   (`plate_text_status_of`, `src/services/system_capabilities.py:250-286`: with the detector alone PP-OCR
   reads the plates): turning on the detector alone costs about 80 MiB, both about 200.
4. **From a model that is off to the stages that do not run.** `model_sets.stages_without(turned_off)` (lane
   S0) gives the stages. They reach the product through the two mechanisms that exist, not a new one:
   - the switched stages `faces` and `plates`: `deployment_allowed()`
     (`src/services/curation/stage_switches.py:52-62`) takes the off stages as an argument and leaves a
     switch out when its stage is off;
   - every other stage (`ocr`, `expressions`, `embed_crops`, `embed_frame`, `detect`, `pose`): the family's
     `built` set (`src/domain/stage_choice.py:104`; `_family`, `src/domain/processing_choice.py:210-226`,
     today `built=frozenset(STAGES)` in a module constant) becomes `STAGES` less the off stages, through a
     function `family_for(kind, stages_off)` that the callers of `FAMILIES` use. A stored choice that names
     such a stage is **not rewritten**: on a write the existing check answers `stage_not_built`
     (`check_runnable`, `stage_choice.py:236-243`); on an ingest the stage is left out of the plan exactly as
     a switched-off stage is (read `engine_branches`, `processing_choice.py:330`, and the reader of the faces
     switch for the pattern), and the photo records that analysis as not run, the state it has for a stage
     that was off. `system_capabilities.py` reports the feature off with the reason "model turned off" and
     the screen of the processing choice shows it from there.
5. **Where the setting is read, and how often.** Once per request by the dependency that already reads the
   server settings (`src/routers/curation/_server_settings_dep.py`) and once per job when its handler builds
   its plan (`deployment_tx`); never per photo, never from an in-process cache. A plan therefore never names
   a model that is off, on the API path and on the worker path alike (the worker's `ModelClient`,
   `src/clients/model_client.py:53`, only loads what the plan names). A call that names a model directly
   (`/detect?model_name=`, `POST /models/{model_name}/load`, a profile activation) goes through
   `residency.prepare(models, keep=..., off=...)`, which raises the typed error `model_disabled` (409; the
   closed vocabulary; the message names the model and the screen). Turning a model off unloads it through the
   unload route's service (the guard applies). **A job that is already running** keeps the stages it started
   with and finishes; the change holds for every job that starts after it, and the settings answer says so in
   its served words.
6. **A refusal that names what to turn off.** Lane F3's `model_memory_full` (503) gets its detail filled:
   `needed_mib`, `free_mib` and `resident`: each loaded model with its MiB, its model set and whether it could
   be evicted (in use, in the caller's list, protected). The API never picks a model to switch off by itself.
7. `docs/design/curation_api_contract.md` and `make contracts` in the commit of each wire change.

Tests, red first (each beside the existing tests of its module): the catalog with a fake engine and a temp
model folder (one row per repository model; an uploaded detector with kind `uploaded`, its purpose and its
classes; `unknown` memory, never 0); the settings section (a PATCH turns the plate detector on and the catalog
shows it; a stale revision answers 409; an unknown name 422); the stages (`stages_without` of the OCR
detector gives `ocr` and `plates`; a library ingest with it off plans no OCR model and marks the text as not
run; with the plate detector on, the `plates` stage is planned and the model loads at the first photo; turned
off again it is unloaded); `/detect?model_name=` of an off detector answers 409 `model_disabled`, the same
test body for a built-in and an uploaded one (case (e) of lane S0's `test_uploads_are_models.py`).

**Standards.** API: thin handlers, the service decides; SQL only in `src/db/repos/`, one set query, its plan
test; one session per request; contracts generated; frontend types generated from them. **Docs read first.**
FastAPI "Bigger Applications" (routers); Pydantic v2 "Models" (`extra='forbid'`, frozen); PostgreSQL 18 "Row
Security Policies"; the project's `migration-safety` rules (to confirm that no revision is needed).
**Done when:**
`.venv/bin/python -m pytest tests/services tests/routers tests/domain -q --no-cov -k "catalog or server_settings or residency or model_sets or stage or uploads_are_models"`,
`make contracts-check`, `check_layering.py` and `check_docs_vs_code.py` pass. **Pending wave run:** `py-live`
(the routes on a stack), `py-db` (the settings row, the plan test), `acceptance`, `acceptance-small`.

#### 4.7.6 Lane S2 `v8-model-screen` (Sonnet, high, 5.5 h; session E1b; base: lane S1's commit 1)

Its base holds the catalog's contract and, through session E1a's head, lane U0's upload fields.

**Goal.** A person sees every model, what it is for and what it holds, and turns it on or off; the screen
decides nothing.

1. `/admin/models` (`frontend/src/routes/admin/models/+page.svelte`): the model list first, the existing Add a
   detector page reached by a button on the same screen. Its form gains one field, "what it is for" (the
   purpose text, lane U0); the file, the name and the progress of the conversion stay as they are (the page
   follows the export job; the browser converts nothing and asks for no task: the backend reads it from the
   file and the page shows it when the job is done). An upload that finishes reloads the list, where the new
   detector is a row of kind `uploaded` with its purpose, its task, its class names and "used by"; the row's
   "Use in processing" opens the ingest profile editor of the chosen library or project with the detector
   preselected (the existing editor and its vocabulary; no second way to add a detector to a pass).
2. New `frontend/src/lib/models/modelCatalog.ts` (the client and the generated types),
   `modelCatalogController.svelte.ts`, `frontend/src/lib/components/models/ModelCatalogTable.svelte`,
   `CardMemoryBar.svelte`. A row: name, kind, purpose, the stages that use it, state, memory ("about 1.0 GB",
   or "not measured yet"), on/off. The switch is disabled with the served reason when `can_turn_off` is false.
   Groups in the served order: loaded together for the library; loaded when needed; add-ons; your detectors.
   The bar shows the card's total, what the engine holds and what is free for models, from the served
   figures. One served line says what cannot be uploaded (M8) and one that a change applies to jobs that
   start after it. A `model_memory_full` or `model_disabled` answer is shown with its served detail.
3. Tests, red first: vitest for the controller (an optimistic switch rolled back on a 409, the new revision
   read again), the table (a locked row cannot be switched; "not measured yet" for `unknown`), the upload
   form's purpose field, the contract tests (`frontend/src/lib/contract/*Contract.test.ts`,
   `wireKeys.test.ts`); `frontend/e2e/live/`: the route sweep already opens `/admin/models` (add the list's
   test id), one live test turns the plate detector on and off. Accessible names on every switch (the lesson
   of R13). US spelling. `frontend/CHANGELOG.md` entry.

**Standards.** Svelte 5 runes, TypeScript, `$lib` aliases, Prettier; no data rule in the component.
**Docs read first.** Svelte 5 "Runes" (`$state`, `$derived`); WAI-ARIA Authoring Practices, "Switch".
**Done when:** `cd frontend && npm run check` and the touched vitest files pass. **Pending wave run:**
`fe-live`, `fe-e2e`; the page opened in a browser at 1440 and 430 px in RR15's first slice; a screenshot for
lane D3.

#### 4.7.7 Lane U0 `v8-upload-as-model` (Sonnet, high; Opus reviews before merge; 6 h; session E1a; base: the GO head)

**Goal (owner, 19 Dec).** A model a person uploads works in the processing pipeline exactly like a built-in
one: the same registry, the same residency, the same pass, the same storage of results, no special case. The
backend converts and reads what the model is; the person says what it is for; the browser sends a form and
shows the state. This lane needs nothing of lanes S0 and S1 on its base: the parts that do are theirs (the
residency test body in S0's item 5, the `model_disabled` case and the catalog's fields in S1).

What exists [E] (plan 22, built): `POST /models/upload` takes a `.pt` or `.onnx` YOLO detector up to 500 MB
(`src/routers/models_export.py:85-135`); a `.pt` is loaded in the restricted mode only
(`export/weights/yolov5_pt.py:7-9,166-167`: `weights_only=True` with an allow list), so a pickle cannot run
code; the conversion is a `model_export` job of the export worker with a status route (`GET
/models/export/{task_id}`: state, step, progress, typed `error_code`, class names); the model is a row of
`models` (`src/db/models/training.py:79-113`: name, version, origin, family, task, labels by name); the
detector catalogue offers it wherever a detector is chosen (the ingest profile of a library or a project,
whose `detectors` list holds one or several, and the video choice); its boxes are stored like every
detector's (`region_boxes`, field `detector`, class found by name). Live tests cover upload, conversion, the
offer and an activated profile on the stub engine (`tests/live/test_live_models_promote.py`,
`test_live_detector_catalogue.py`). So the pass can run an uploaded detector today; what is missing is below.

Changes, each red first:

1. **The registry says what the model is for.** `Model` gains `purpose` (text, at most 256 characters, null
   for the rows that exist) and `source_sha256` (the uploaded file's digest); revision `0107_model_purpose`
   (`op.add_column`, both nullable; `downgrade()` drops them; `op.f` names), a round trip test in `tests/db/`
   (pending wave). The task is the existing column. The closed list of tasks lives in
   `src/domain/model_families.py` as `MODEL_TASKS`: `detect` is served; `classify`, `embed`, `segment` and
   `ocr` are named as not in this release, for the screen and the refusal.
2. **The backend reads the task; the person gives the purpose.** `upload_model` gains `purpose: str =
   Form(...)` (empty or longer than 256 characters: 422 `purpose_invalid`) and takes **no** task field. The
   export job reads the task from the model's head, as it already reads the family
   (`src/services/models/suppression.py` `head_of`, `src/domain/model_families.py:88-96`), stores it in the
   row, and refuses a model that is not a detector with the typed code `task_not_served`, naming the task it
   found and the served ones (today such a file is refused in words only, `models_export.py:105-106`). Class
   names are read from the file and stored by name; nobody types an index. The handler stores the bytes and
   queues the job as today: it converts nothing. The job carries `purpose` and the digest into the row;
   `ExportTaskStatus` gains `task`. `make contracts`. Tests in `tests/models/`: one per refusal; a queued
   upload's row holds the three fields after the job.
3. **A conversion makes room on a one-card install.** The export job builds its engine on the card, in the
   export worker's own process, which no eviction reaches. On a home footprint it takes a GPU claim around
   the build, the way the probe job does (`src/services/curation/probe_job.py:95-110`: `claim_cards`,
   `release_cards`, `src/tasks/runtime/gpu_claim.py`; `claims_served()` makes it a no-op where no sequencer
   runs), so the sequencer takes the engine's models off the card for the minutes of the build and puts the
   start list back after (lane S0 item 7). Test beside the export job's tests with a fake claim: claimed
   before the build, released after it and after a failure.
4. **The two acceptance phases that prove models on a real install.** New
   `scripts/release/acceptance_phases_models.sh`, both registered in `PHASES` of
   `scripts/release/acceptance_run.sh` (`models_work:0 uploaded_detector:0`, required when named in `--only`):
   - `ph_models_work` (the release requirement of section 0): read `GET /models/catalog`; for **every** row
     that is on and built, the old default detector, the pose model and the other embedding family included:
     load it through `POST /models/{model_name}/load`, wait for `READY` (bounded), call it (a detector of any
     kind through `/detect?model_name=`; the families the core routes reach through `/faces`,
     `/embed/image`, `/search/text`, `/ocr`, `/analyze` with every branch, on one public photo of
     `data/samples/coco_va` that holds a person, a face and text; a model with no route of its own is loaded
     and left at that), and check the answer holds what the family returns. A failure prints `models_work:
     <model>: <the answer>`. At the end `/ready` answers 200. On a 12 GB card this walk makes room several
     times; it reports the count of evictions it read from `/metrics`.
   - `ph_uploaded_detector`: fetch the pinned public checkpoint the upgrade seed already uses
     (`UP_CHECKPOINT_URL` and its SHA-256, `scripts/release/acceptance_phases_upgrade.sh:30-31`); `POST
     /models/upload` with a purpose; follow the job to its end (bounded); the catalog lists it as `uploaded`,
     on, with its task and class names; add it to a new library's ingest profile **beside** the default
     detector and activate the profile; ingest one public photo; the item's boxes hold at least one box whose
     `detector` is the uploaded name and whose class is one of its names, and at least one of the default
     detector; `/detect?model_name=` answers with named classes; turn it off: the same call answers 409
     `model_disabled` and the index shows it unloaded; turn it on, delete it.
   Both are written against the catalog and settings routes as section 4.7.5 fixes them. Red tests
   `tests/release/test_acceptance_models_work.py` and `test_acceptance_uploaded_detector.py` with the
   acceptance fake serving those answers: a fake that answers `/ocr` with a 503 fails `models_work` naming
   the OCR detector; a fake whose boxes carry only the default detector fails `uploaded_detector`.

**Standards.** Database (the revision; the repository function with its plan test in
`tests/db/test_models_site_plans.py`), API (the handler queues, the worker converts), Python and shell hooks.
**Docs read first.** Alembic "Operation Reference" (`add_column`); FastAPI "Request Forms and Files"; plan 22
sections 4.1 to 4.5. **Done when** (on the GO head):
`.venv/bin/python -m pytest tests/models tests/release/test_acceptance_models_work.py tests/release/test_acceptance_uploaded_detector.py -q --no-cov`
and `make contracts-check` pass. **Pending wave run:** the DB tier; both phases in tiers `acceptance` (an
A6000), `acceptance-small` (the 12 GB card) and the card tiers of section 5.4 item 6.

#### 4.7.8 The proof that a 12 GB card runs every feature by swapping (tiers of lane R3, section 5.4 item 6)

On the real 12 GB card, a fresh install with `--footprint auto`:

1. `/ready` answers with the nine models of the library ingest set `READY` and nothing else loaded.
2. A library ingest of public photos with the default preset: every stage of the set answers, and
   `op_model_evictions_total` does not move (the set stays together).
3. A text search; then the project side: send to a workspace, box vectors and clusters (the crop encoder loads),
   a training run and a promotion (the job claims the card, the sequencer takes the models off and puts the
   start list back: lane S0 item 7), the promoted detector called; the phase `uploaded_detector` (its
   conversion claims the card the same way: lane U0 item 3); the plate detector turned on through the settings
   route and an ingest with `plates` when the round has a plate detector input, else the step says so; poses.
4. The phase `models_work`: every model of the catalog is loaded and called in turn; at the end the counter of
   evictions is at least 1 and no call answered `model_memory_full`.
5. `vram-budget-small` at the ingest peak; `leak-check-small` (bar 5: each model loads at most once per cycle).

## 5. The round and the install: speed, evidence, cleanup

### 5.1 Target, measured against RR14

RR14 took 410 minutes for 18 tiers because everything waits: tests wait for all builds, stacks for all tests,
installs for all stacks, and inside the install phase one thing runs at a time (section 1.1). The change is one
idea: **a step starts when what it needs is ready** (its own build items, its card, its cores), not when a phase
ends. Plan 31 called this A7 and placed it after the next round; the owner asked to argue it again. The argument:
building "two install tracks inside phase 3" first (A6) and the scheduler later is writing the same code twice,
and the scheduler alone removes about 80 of the 410 minutes (phases 1 and 2 hide under the image build and
the installs). So the scheduler is built now, once, with the install tracks as its nodes.

Expected timeline of a full round with every lane of this section [I, from the RR14 minutes of section 1.1]:

| Step (starts when) | Start | End | RR14 |
|---|---|---|---|
| preflight | 0 | 1 | |
| images + audit (27), final scan beside the tiers (13) | 1 | 28 (scan to 41) | serial, 41 |
| nextest archives cpu (3.5) and gpu (12), beside the images | 1 | 13 | after the images, 15.5 |
| `py-offline` 20, `py-db` 39, `precommit` 21 then `rust-host` 6, `fe-unit`, `fe-e2e` 17 (need no image) | 1 | 40 | started at minute 70 |
| engines card 0 and card 1 side by side (need the images) | 28 | 30 | serial |
| `rust-gpu-device` on GPU 0 (26 with the small timing budget), `native-parity-real` | 30 | 62 | 40, from minute 70 |
| stack on GPU 1: `py-gpu`, `rust-stack`, `vram-table` 8, `py-export` | 28 | 46 | from minute 110 |
| 12 GB install track on GPU 1: install 13, `acceptance-small` about 35, `vram-budget-small` | 46 | 100 | new |
| live stack: `py-live`, `py-live-serial` 37, `py-differential`, S3 tiers (it waits for the cores of `cpu-c`: the CPU archive, then `precommit` 21, `rust-host` 6, `py-native`, `release-checks`) | 38 | 95 | from minute 110 |
| fresh install track on GPU 2: install 13, `acceptance` 22 (with the two new phases), seed 15, browser tiers 15, UI prepare 5, `example-wheel` 12, `fresh-card-24` 10, `install-trt` 16 warm, `py-install-cli` 2 | 28 | 140 | serial with the 0.7.0 chain, from minute 152 |
| 0.7.0 track on GPU 0 (after `rust-gpu-device`): restore 6, upgrade 25 warm or 80 cold, key-set check, `acceptance-upgrade` about 25, `upgrade-card-48` 10, `upgrade-card-12` 15 (on GPU 1, free from minute 100) | 62 | 145 warm, 200 cold | 128 after a 47 minute install |
| UI apply (second call, verdicts written meanwhile), verdict, cleanup | 145 | 155 | 10 |

**RR15 itself: about 3 h 30 min** (cold engine and graph caches on the 0.7.0 track unless the prewarm of
section 11.1 filled them, the final scan). **Every later round: about 2 h 30 min to 3 h.** The owner's target
was about 2 hours; the six card-size proofs and the two new acceptance phases he asked for on 19 Dec add about
25 minutes to the two install tracks, and they are the critical path. **Measured:** every per-tier figure above
is RR14's own (`status.tsv`). **Estimated:** the start times (they follow from the scheduler, which does not
exist yet), the four new card tiers (10 to 15 minutes each on a warm engine cache), `acceptance-small`. The
spread is honest doubt: more runs at once on 48 cores (RR14 already reached load 55). Two things bound it: the
pinned core sets of nodes that run together never overlap (5.4), and RR15's `load.tsv` and per-tier minutes
are compared with RR14's; a tier more than 25 % slower gets an edge that moves it off the busy window, and the
figure here is replaced by the measured one. What would take it lower and is deliberately after 0.8.0:
building the ten images side by side with `docker buildx bake` (plan 31 A12, about 10 to 15 minutes, touches
release images), and CI on the same commit standing for the CPU tiers (A13, needs a push per round head).

### 5.2 Lane R1 `v8-round-build` (Sonnet, medium, 2 h)

**Goal.** The vulnerability scan is its own build step that runs only when asked or when its inputs changed,
and the round refuses to start without an input a selected tier needs. (Running the build items side by side
is the scheduler's work, lane R3.)

1. **The scan as its own item (plan 31 A1, owner decision D1).** `scripts/test/lib/round_build.sh`:
   `build_images` (line 19) always passes `--no-scan` (the flag exists in
   `scripts/release/build_and_publish.sh`); a new item `scan` in `BUILD_ITEMS` (function `build_scan`, its own
   log and `.built/scan` marker) scans the built images. It reads the environment variable `ROUND_SCAN`
   (`always`, or unset = `changed`): with `changed`, per image, hash the scan's inputs (the requirements and
   lock files its Dockerfile copies, the Dockerfile text, the base image digests, the OS package list) and
   skip an image whose hash equals the last passing scan's, kept in the cache file the input
   `OP_R3_SCAN_CACHE` names (documented in `scripts/test/test_inputs.env.example`); the log says "scan skipped:
   inputs unchanged since <date>". Because the scan is its own item, a later call on the same `--out` with
   `ROUND_SCAN=always` scans the images already built without building again. Lane R2 adds the flag `--scan
   always` that exports the variable; **this lane's tests set the variable themselves and use no flag.**
   `scripts/test/lib/round_preflight.sh` asks for `trivy` only when a scan can run.
2. **OS refresh pinned for rounds (A2).** `build_images` passes `--os-refresh "$(input_value OP_R3_OS_REFRESH)"`
   when the input is set; with `ROUND_SCAN=always` (the final build) the pin is ignored and today's date used.
3. **A small sample budget for the timing tables (A4).** `tier_rust_gpu_device`
   (`scripts/test/lib/round_stacks.sh:112`) exports `OP_PERMODEL_BUDGET_MS=2000`; every assertion is unchanged
   (`engine/crates/frame_engine/tests/permodel_timing_device.rs:461-486` asserts answers, not times).
4. **Inputs a browser tier needs.** `round_preflight.sh`: when one of `PF_BROWSER_LIVE_TIERS` (line 370) is
   selected, `OP_R3_SEED_FACES` must name a folder holding `labels.jsonl` (R17).
5. Tests, red first, in `tests/scripts/test_round_sh.py`: the dry-run image line always carries `--no-scan`;
   the dry run lists the `scan` item once; with a cache that says unchanged the scan line of that image is
   absent, with `ROUND_SCAN=always` in the environment it is present; `--os-refresh VALUE` from the inputs; the
   timing variable on the device tier's line; a missing face set fails the preflight naming the input.

**Docs read first.** Trivy "Scanning: Container Image" (what a scan reads); Docker "Build cache" (already cited
in `round_build.sh`). **Done when** (on this lane's own base):
`.venv/bin/python -m pytest tests/scripts/test_round_sh.py -q --no-cov` and `scripts/test/round.sh --dry-run`
pass; pre-commit on touched files.

### 5.3 Lane R2 `v8-round-evidence` (Sonnet, high, 4 h)

**Goal.** A round knows its own tier list, never runs a tier that is known red, keeps the evidence of a red
before it tears anything down, and cleans up after itself. This lane also owns **every** new flag of
`round.sh`, so that no other round lane edits the argument parser: `--set NAME`, `--scan always` (exports
`ROUND_SCAN`), `--keep NAME`, `--resume-green`, `--snapshot-from DIR` (exports `ROUND_SNAPSHOT_FROM`, read by
lane R3), and `--phase` accepting, besides 0 to 4, any name registered in a new associative array
`EXTRA_PHASES` (`scripts/test/lib/round_core.sh`: phase name to the function that runs it). This lane
registers `cleanup`; lane R4 registers `speed`, `shots` and `owner-stack` in its joining commit. It merges first of the
round lanes.

1. **Named tier sets.** `scripts/test/tiers.toml` gains a `[sets]` table. This lane writes the set `rr14` (the
   18 tiers, for the record); the sets `release-0.8.0` (section 11.4) and `first-run-paths` (section 11.3) name
   tiers lane R3 creates and are added in R3's joining commit. `scripts/test/tiers.py`
   (the only reader) gets `set <name>`; `round.sh --set NAME` expands it into `ONLY`;
   `scripts/codegen/check_tier_matrix.py` refuses a set that names an unknown tier. Red test in
   `tests/dev/test_tiers.py`.
2. **The round's own tier list (lesson 6).** At start a real round writes the selected tiers to `<out>/tiers.txt`.
   A later call on the same `--out` with neither `--only` nor `--set` (`--phase 4`, `--ui-stage apply`) reads
   it into `ONLY` before the preflight, so `round.sh --phase 4 --out DIR` judges exactly what ran. Red test in
   `tests/scripts/test_round_real.py`: a fake round of two tiers, then a bare `--phase 4`, passes its preflight
   and its verdict names the two tiers.
3. **Known reds are skipped and named (lesson 5).** New committed file `scripts/test/known_red.tsv` (tier,
   reason, the lane that fixes it; empty at release; the one place, no field in `tiers.toml`). `tier_run` (`scripts/test/lib/round_core.sh:311`) writes
   `NOT RUN: known red: <reason>` and status 5 for a listed tier; `scripts/dev/gate_verdict.py` prints the tier
   as `KNOWN RED` and the verdict stays FAIL. `--scan always` (a final round) refuses to start while the file
   has a row. Red tests: dry run shows the line; the verdict of a round with one known red is FAIL and names it.
4. **Skip what is already green.** `--resume-green`: on an `--out` of the same head, a tier whose last
   `status.tsv` row is 0 and whose JUnit file exists is not run again (the log says so). Builds need nothing
   new: an `--out` keeps its `.built/<item>` markers and a resumed round does not rebuild (`item_run`,
   `round_core.sh:357-381`), and stacks and installs that are up are kept (`install_alive`). This is what lets the
   first slice of section 11.3 and the rest be one round.
5. **Evidence before teardown (lesson 3): a red never needs a second run to see its logs.** New
   `scripts/test/lib/round_evidence.sh`: `register_evidence NAME TEXT` beside `register_down`
   (`round_core.sh:415`); `evidence_collect NAME` writes into `<out>/evidence/<name>/`:
   - `docker compose -p <project> ps -a --format json`;
   - the **whole** log of the services a cause is read from (`api`, `api-py`, `frame-engine`, `db-migrate`,
     the workers of the tier) with `docker compose logs --no-color --timestamps`, and the last 20,000 lines of
     every other service, one file per service;
   - `GET /ready` (the body, also when it is not 200), `GET /models/` and `GET /models/catalog` with the
     round's owner key (an answer that is not 200 is saved as it is: the catalog route exists from lane S1 on), the front's `/metrics/front` (its counter of forward failures by kind) and the
     engine's `/metrics`;
   - for an install: the installer's own log and the newest `timings-*.tsv` of `.install/`, `.install/state.json`,
     the **key names only** of `.env` and `.install/managed.env`, the acceptance run's work folder;
   - `nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv` and
     `nvidia-smi --query-compute-apps=pid,used_memory,name --format=csv` (which process holds the card).
   It runs (a) at the end of any tier or stage with a non-zero result that `needs` an install or a harness
   stack, (b) in `teardown_all` (`round_core.sh:422`) before each recipe, green or red, also on an interrupt
   (`on_exit`, `round.sh:390`). The JUnit file of **every** tier is kept, not only of the red ones. Bounded at
   180 s per stack. Red test in `test_round_real.py` with a fake `docker`: a red tier on a fake stack leaves
   the files; an interrupt leaves them too; a green teardown leaves them too.
6. **Cleanup is part of the round (lessons 11 and 14).** New `scripts/test/lib/round_cleanup.sh`, called by
   `phase4` (`round.sh:265`) after the verdict:
   - archive the small evidence (status, load, head, verdict, tier logs, every JUnit file, UI verdicts, the
     memory table of tier `vram-table`, `evidence/` compressed) into the folder the input `OP_R3_HISTORY_DIR` names, under the round's folder name;
   - after the installs are down, hand their folders back to the user through a container (the same call as
     lane F2 item 4) and remove `<out>/inst` and `<out>/archives`;
   - remove this round's image tags, except any tag an install that is still up names in its
     `.install/state.json`, and except an image a running container uses (reported, not an error);
   - `--keep NAME` (repeatable) leaves an install and its images for the speed window, the screenshots and the
     owner stack; `round.sh --phase cleanup --out DIR` finishes the job later;
   - at the **start** of a round: remove the round tags of earlier rounds (`op-local/*:*-r3-*`) that no kept
     install names; with `--final` also stop the shared seed server when no other compose project uses its
     image. `cleanup_notes` (`round.sh:299`) is deleted: nothing is "left on purpose" unsaid.
   Red tests with a fake `docker`: an earlier round's tags are removed at start, a tag named by a kept
   `state.json` is not; a kept install survives phase 4 and goes in `--phase cleanup`.

**Docs read first.** `docker compose logs` and `docker compose ps` references; `docker image rm` (an image used
by a container is refused); bash manual `trap`. **Done when:**
`.venv/bin/python -m pytest tests/scripts/test_round_sh.py tests/scripts/test_round_real.py tests/dev/test_tiers.py -q --no-cov`,
`.venv/bin/python scripts/codegen/check_tier_matrix.py` and `scripts/test/round.sh --dry-run --set rr14` pass.

### 5.4 Lane R3 `v8-round-scheduler` (Sonnet, high; Opus reviews the scheduler before merge; 7 h)

**Goal.** The round runs every step as soon as its needs are met, on three install tracks, restoring the frozen
0.7.0 install instead of reinstalling it.

1. **The scheduler.** `scripts/test/round.sh` `run_phase` and `run_phases` (lines 199-261) become one event
   loop in the main shell. Nodes are the build items (today's `BUILD_ITEMS`, `scripts/test/lib/round_build.sh:8`,
   each already has its own log and `.built/<item>` marker) and the tracks. A node declares what it waits for
   in `scripts/test/lib/round_core.sh` (new `NODE_AFTER` beside `TRACK_PHASE`):

   | Node | Waits for | Cores (`TRACK_CORES`) |
   |---|---|---|
   | `images`, `archive-cpu`, `archive-gpu`, `archive-native-bin`, `archive-postgres-image`, `partition` | nothing (each keeps the order `needed_items` gives it today where one reads another's output: the lane reads `track_build` and `needed_items`, `round_build.sh:111-152`, and writes every such edge into the table) | unpinned (cargo jobs capped at 16) |
   | `test-images`, `engines-0`, `engines-1`, `scan` (lane R1's item; only an edge here) | `images` | |
   | `cpu-a` (`py-offline`) | nothing | 0-15 |
   | `cpu-b` (`py-db`, `py-db-events`) | `archive-postgres-image` | 16-25 |
   | `cpu-c` (`precommit`, then `rust-host`, `py-native`, `release-checks`, as today) | `archive-cpu` | 26-37 |
   | `cpu-d` (`fe-unit`, `fe-e2e`) | nothing | 38-47 |
   | `gpu0` | `archive-gpu`, `engines-0` | |
   | `stack-gpu` | `images`, `test-images`, `engines-1`, `cpu-a` (its cores) | 0-15 |
   | `stack-live`, `image` | `images`, `test-images`, `cpu-c` and `cpu-d` (their cores) | 26-47 |
   | `scale`, `mac` (the detached tracks, `DETACHED_TRACKS`) | as today: started with the CPU tracks, never waited for by another node, joined before the verdict (`wait_detached`) | `scale` 16-25 after `cpu-b` |
   | `inst-fresh` | `images`, the release bundle | |
   | `inst-v070` | `images`, the release bundle, `gpu0` (the card) | |
   | `inst-small` | `images`, the release bundle, `stack-gpu` (the card) | |

   Pinned core sets of nodes that can run at the same time never overlap: that is what the `cpu-*` edges of
   the two stacks are for (a test in this lane proves it from the table). The install tracks are containers
   and stay unpinned, as today.
   The loop starts every node whose needs are met, then blocks in `wait -n -p` (bash 5.1 and newer) and starts
   what that end unblocks: a signal, never a poll. A node whose need failed is NOT RUN with the reason. `--phase
   N` keeps meaning "the nodes of group N" (`TRACK_PHASE` stays as the grouping) so partial runs work;
   `plan_check`, the dry-run "a command line appears twice" rule and `on_exit` keep working. The dry run prints
   each node's needs.
2. **Three install tracks.** `track_inst` (`scripts/test/lib/round_install.sh:435-464`) splits into
   `track_inst_fresh` (prepare, install, key, `acceptance`, seed, `fe-live-writes`, `fe-live`, `fe-passkeys`,
   `fe-ui-acceptance` prepare, `example-wheel`, `install-trt`, `py-install-cli`),
   `track_inst_v070` (restore or install, key, upgrade through `acceptance-upgrade`, the key-set stage, the two
   card tiers of item 6) and `track_inst_small` (item 6). `tiers.toml`: the `round` of each tier names its track; `check_tier_matrix.py`
   and `plan_check` accept the names. The UI apply stage stays a second call (`--only fe-ui-acceptance
   --ui-stage apply`), now after the fresh track's last tier, so the verdicts are written while the wheel
   example and the TensorRT re-run work and no install sits idle waiting (lesson 12).
3. **The frozen 0.7.0 install (plan 31 A8).** New `scripts/test/lib/v070_snapshot.sh`: `snapshot_key` (sha256
   of v0.7.0's `SHA256SUMS`, the card's NVML name and driver major, the old installer arguments, the port base,
   the project name), `snapshot_save` (stack stopped; the install folder plus each named volume through
   Docker's documented `docker run --rm -v <volume>:/v -v <dir>:/backup ... tar` backup), `snapshot_restore`.
   `_setup_v070` (`round_install.sh:136`) restores when the key matches, else installs as today and saves. The
   snapshot lives where the input `OP_R3_V070_SNAPSHOT` says; one at a time. When the environment variable
   `ROUND_SNAPSHOT_FROM` names a folder (lane R2's flag `--snapshot-from` exports it; this lane's tests set
   the variable), an existing passing 0.7.0 install is adopted once, validated by the same key. Red test
   in `test_round_real.py` with a fake installer: the second round restores, a changed key reinstalls.
4. **Engine and graph reuse on the upgrade (lesson 7).** After the restore and before the upgrade, the track
   links the round's `prepared/` and `engines/` cache folders (lane P1, under the input `OP_R3_MODEL_CACHE`)
   into the 0.7.0 install's `./cache/`, and copies new entries back after. No product setting; the upgrade
   still proves that `./pytorch_models` moves to `./cache`.
5. **The key-set stage.** After the upgrade and with the fresh install up: stage `installs-env-diff` runs
   `scripts/release/env_keyset_diff.py` (lane F1) on the two install folders.
6. **Every card size, a fresh install and an upgrade: six named proofs (owner, 19 Dec).** The host has two
   48 GB cards and one 12 GB card and no 24 GB card, so the 24 GB cells run the profile a 24 GB card gets
   (`standard`) on a 48 GB card and are held to a 24 GB card's memory by a bar, said so in the tier's name and
   in the release notes. Each cell ends with the acceptance phase `models_work` (lane U0: every model of the
   catalog loads and answers, a failure names the model) and a memory bar (`scripts/bench/gpu_memory_budget.py`, lane V0's
   `--budget-mib`; the engine's own MiB plus the 1,024 MiB reserve must stay under the card size).

   | Cell | Tier | What it does | Card | Bar (own MiB) |
   |---|---|---|---|---|
   | fresh, 12 GB | `installs-small`, `acceptance-small`, `vram-budget-small` | a fresh 0.8.0 install with `--footprint auto`, executor `auto`, the round's caches; the walk of section 4.7.8 (the acceptance phases `layout`, `library_ingest`, `dataset_import`, the project phases, `uploaded_detector`, `models_work`); the budget of `small.json` at the ingest peak | GPU 1, the real card | `small.json` |
   | upgrade, 12 GB | `upgrade-card-12` | after `acceptance-upgrade`: the upgraded install is moved to the 12 GB card by the installer's own re-run (`--gpu-plan engine=1,...` and `--footprint auto`: the documented way to change the card), then `health`, `models_work` | GPU 1, after `inst-small` | `small.json` |
   | fresh, 24 GB class | `fresh-card-24` | the fresh install re-run by the installer with `--footprint standard --profile standard`, then `health`, `models_work` | GPU 2 | 23,040 |
   | upgrade, 24 GB class | `acceptance-upgrade` | as today: the 0.7.0 install was made with `--footprint standard --profile standard` and the upgrade keeps it; the run gains `models_work` and the bar | GPU 0 | 23,040 |
   | fresh, 48 GB | `install-trt` | as today plus `--profile full`: the fresh install re-run with the TensorRT executor at the 48 GB profile, then `health`, `models_work` | GPU 2 | 46,000 |
   | upgrade, 48 GB | `upgrade-card-48` | the upgraded install re-run with `--profile full`, then `health`, `models_work` | GPU 0 | 46,000 |

   One function `tier_card_cell INSTALL GPU FOOTPRINT PROFILE BAR` in `round_install.sh` serves the four new
   rows (`needs` of each names its install and its card); each re-run costs about 10 minutes when lane P1's
   engine cache holds that card and profile (the prewarm of section 11.1), more on a cold cache. `track_inst_small`
   holds the three tiers of the first row; `upgrade-card-48` then `upgrade-card-12` close the 0.7.0 track (the
   12 GB card is free once `inst-small` has ended: one more edge in `NODE_AFTER`); `fresh-card-24` runs before
   `install-trt` on the fresh track. If the installer refuses a re-run that changes the card or the profile of
   an install that holds data, that refusal is a release bug of this plan's standing rule (installs and
   upgrades must work): the lane stops and reports it with the installer's words; it does not work around it.
   The stack tier `vram-table` (lane V0) is a member of the `stack-gpu` track already.
7. **Small fixes in the same files.** `tier_example_wheel` (`round_install.sh:277`) passes `--job-timeout 1800`
   (a promote now includes an export and two TensorRT builds; RR14's promote finished inside the default 600 s
   on an idle card, and the bound is three times that); `_setup_fresh` passes `--require-faces` when a browser tier is selected (the flag is lane F6's; F6 merges
   before this lane, and this lane's dry-run test only checks the word on the command line).
8. Tests, red first: `tests/scripts/test_round_real.py` with fake nodes of known lengths: start order follows
   the table, no node starts before its needs, a failed need gives NOT RUN, an interrupt tears everything down
   and collects evidence; `tests/scripts/test_round_sh.py`: the dry run lists every command once and each
   node's needs.

9. **The joining commit** (the agent is resumed by the coordinator after lanes R2 and R1 have merged and this
   lane's branch is merged onto them): resolve what the merge left in `round.sh` and `round_core.sh` (this
   lane owns no argument parsing and never touches `tier_run`, `teardown_all` or `phase4`); give the `scan`
   item its edge; add the sets `release-0.8.0` and `first-run-paths` to `[sets]`; make the 0.7.0 track call
   lane R2's `register_evidence`. Then: `scripts/test/round.sh --dry-run --set release-0.8.0`,
   `--dry-run --set first-run-paths` and `.venv/bin/python scripts/codegen/check_tier_matrix.py`.

**Docs read first.** Bash manual, `wait -n -p` and job control; Docker "Back up, restore, or migrate data
volumes"; plan 31 sections 3 (A6 to A8) and 1.3 (idle capacity). **Done when** (on this lane's own base, which
has none of lane R2's flags):
`.venv/bin/python -m pytest tests/scripts/test_round_sh.py tests/scripts/test_round_real.py -q --no-cov`,
`scripts/test/round.sh --dry-run` (every tier) and `--dry-run --only acceptance-upgrade,installs-small,upgrade-card-12,fresh-card-24` and
`.venv/bin/python scripts/codegen/check_tier_matrix.py` pass. **Pending wave run:** RR15's `status.tsv` shows the start times of the table in 5.1.

### 5.5 Lane R4 `v8-round-release-tiers` (Sonnet, high, 4 h)

**Goal.** Nothing of the rehearsal is typed by hand: the speed runs, the leak runs, the screenshots and the
owner's stack are round steps.

| Manual in RR14 | Committed replacement |
|---|---|
| speed runs typed by hand, an untracked compose override for the video service | tiers `speed-image`, `speed-video`, `leak-check`, `leak-check-small` on a `speed` track run by `round.sh --phase speed --out <RR15>`; `scripts/test/lib/round_release.sh`; the video service through `docker/test/compose.video-service.yml` (first check whether the installer already has a setting for it: `rg -n OP_VIDEO_ENGINE_PORT`) |
| the quiet window agreed in chat | `needs = ["input:OP_R3_QUIET_ACK"]`: the tier refuses to start unless the input names the relay message in which the host's other sessions agreed; no wait loop |
| the owner's stack installed with typed arguments | `scripts/release/owner_stack.sh --bundle DIR --gpu N --project-name NAME [--dry-run]`; a phase `owner-stack` (`round.sh --phase owner-stack --out <RR15>`) |
| screenshots captured by hand | a phase `shots`, run on the kept fresh install after RR15 is green (`round.sh --phase shots --out <RR15>`): the three capture scripts and `render_detect_hero.py --check` (section 8) write into the round folder. It is not a tier of the round and not in a set |

Cells of `speed-image` (the preliminary numbers): two arms, `auto` and `rust` (the frame engine restarted with
`OP_FRAME_ENGINE_EXECUTOR=rust`); 500 public COCO photos; presets `full` and `photo_library`, twice each
(`scripts/bench/immich_compare/op_cmp.py run --set s1 --preset ... --label ... --run-tag ...`); one per-stage
pass per arm (`scripts/bench/stage_cost.py run --pass attribution` with `OP_FRAME_ENGINE_STAGE_SYNC=1`, then
`--pass throughput`, `table`); load, GPU clocks and the top processes recorded per cell (the tool's own gate).
`speed-video`: our pipeline only, `scripts/research/bench3/clients/video.py` with 1, 6 and 16 slots, 3 passes;
comparison rows of another video stack stay private and never enter a tracked file. The hold-and-measure
loop is the committed `scripts/research/bench3/run_hold.py`: read it and reuse it; this lane reads nothing
outside the tracked tree. Output under `artifacts_local/reports/speed_prelim_<date>/`.

Every step is a function of `round_release.sh` (`release_speed`, `release_shots`, `release_owner_stack`) that
honours `DRY=1`, so the lane tests them on its own base by sourcing the file with the round's core library, with
no flag of lane R2: tests in `tests/scripts/test_round_release.py`: the dry run of `release_speed` lists each
tool once; a missing quiet input refuses the step; the owner-stack dry run prints the installer line.
`docs/releases/RELEASE_CHECKLIST.md` names the round commands. **Done when** (own base): those tests and
`scripts/docs/check_docs_vs_code.py` pass.

**The joining commit** (agent resumed after R2 and R3 have merged): one `source` line in `round.sh`, the
entries `speed`, `shots` and `owner-stack` in `EXTRA_PHASES`, the `speed` track's rows in `tiers.toml` checked
by `check_tier_matrix.py`. Then: `scripts/test/round.sh --dry-run --phase speed`, `--phase shots` and
`--phase owner-stack`.

### 5.6 Lane P1 `v8-speed-engine-cache` (Sonnet, high; Opus reviews the cache keys; 4 h)

**Goal.** An engine build never repeats card-independent work, and never rebuilds an engine the machine already
built for the same inputs. An upgrade from 0.7.0 must build every engine once: a 0.7.0 engine is a plan of
another TensorRT build with no `engine.json`, which 0.8.0 cannot load (`scripts/lib/legacy_models.sh:6-8`, the
seed's note at `scripts/release/acceptance_phases_upgrade.sh:127`); what can go is the repeated work around
it. This is the largest single cost of an upgrade (RR14: about 70 minutes; plan 31
section 1.4: 22.6 of 32 minutes of an engine group is graph preparation thrown away after each run) and every
user who upgrades pays it.

1. **Prepared graphs.** `export/trt/build_engines.py` already has `PreparedCache` (lines 493-515): the cut
   graph of a model kept for one run in a temporary folder and deleted by `close()`. **That class is changed,
   not joined by a second cache:** its folder becomes `<model cache>/prepared/<model>/<key>/`, kept between
   runs, written through `export/onnx_cache.py` `reuse_or_build`; `close()` no longer deletes; the temporary
   folder code goes. It keeps the output of `source.prepare` (the cut ONNX and its attributes) and of
   `backend.bake_fp16` (the project's existing pattern: a stamp written last,
   removed before a rebuild). Key: the source checkpoint's sha256, the family recipe, the opt shapes,
   `tool_digest()`, the calibration file's sha256, the AutoCast parameters, the ModelOpt, onnx and onnxruntime
   versions, and the card's compute capability (the reference pass runs on the card).
2. **Built engines.** Before a build, look in `<model cache>/engines/<engine key>/` (the engine key is already
   the digest of every input that decides the plan: weights, TensorRT build, card model, build settings,
   profiles; `export/trt/engine_key.py`); on a hit whose `engine.json` verdict is current, copy it into
   `models/<name>/<version>/trt/<key>/` instead of building; after a build, copy the result into the cache. A
   corrupt or stale cache entry is deleted and rebuilt, never used.
3. **Progress.** One line per engine: "engine 4 of 15 pe_image_encoder: reused" or "built in 41 s".
4. Tests in `tests/export/test_build_engines.py` with a fake backend, red first: a second build of the same
   line calls neither `prepare` nor `bake_fp16` nor the builder; a changed calibration file, recipe text,
   capability or TensorRT version rebuilds; an interrupted cache write is not reused; a cache entry whose plan
   hash differs from its record is removed.
5. `docs/releases/upgrade_0.7.0_to_0.8.0.md`: "the upgrade builds every engine once for your card: about an
   hour for the full set on first upgrade; a later repair or reinstall reuses them" (the figure replaced by
   RR15's measured one in lane D4).

**Docs read first.** TensorRT "Optimizing TensorRT Performance" (timing cache, already used);
`export/trt/build_engines.py` docstring (ModelOpt AutoCast); `export/onnx_cache.py`.
**Done when:** `.venv/bin/python -m pytest tests/export -q --no-cov -k "build_engines or onnx_cache"` passes.
**Pending wave run:** `install-trt` under 20 minutes with no "reference pass" line for a cached model.

### 5.7 Installer speed items left for after 0.8.0

Plan 31 B2 (pull images side by side), B3 (weights while images pull), B4 (fetch the VLM weights before the
health wait), B6's two-stage engine pipeline and engine builds side by side on one card (lesson 7's "builds
in parallel per card": TensorRT times its builds on the card and a 12 GB card cannot hold two reference
passes; the two **cards** of the round do build side by side, lane R3), B7 (keep the VLM's compile cache), A9
(a re-run rebuilds only the images its tiers read: plan 31 marked it "now"; it is deferred because the scan
item, the pinned OS refresh and the kept `.built` markers already take a fix re-run's build to the warm-cache
time of about 17 minutes, and a wrong path list would test a stale image), A11 (the round's database on the
fast disk), A12, A13. Each changes install behaviour or release images with no red behind it; the scope
freeze keeps them out. Serving on the Rust executor while the TensorRT engines build is **not** in 0.8.0
(owner, 19 Dec): the requirement of this release is that the models work after an install and after an
upgrade on every supported card (section 0), proven by the tiers of section 5.4 item 6; lane P1 removes the
repeat cost of the engine build and readiness fails at once when a model cannot load.

## 6. Lane L0 `v8-leak-check` (Sonnet, medium, 3 h): a bounded memory leak check

What exists: the 30 s idle trim of the frame pool (`engine/crates/frame_engine/src/engine/idle_trim.rs`), the
gauges `op_frame_engine_frame_pool_reserved_bytes`, `ledger_bytes`, `model_device_bytes{model}`,
`weight_store_bytes`, `nvjpeg_in_use_bytes`, `slab_in_use_bytes`, `host_decode_bytes_in_use`, the counters
`model_loads`, `model_unloads`, `frame_pool_trims` (`engine/crates/frame_engine/tests/golden/metrics_families.json`),
`scripts/bench/gpu_memory_budget.py` (the engine's own MiB by PID, every gauge, the loaded models).

New `scripts/bench/leak_check.py` (header, `--help`; imports the parsers of `gpu_memory_budget.py`):

- **Cycle** (8 by default, 4 on the 12 GB run): create a throwaway project, ingest 500 public COCO photos with
  the `full` preset through the bulk ingest route, wait for the job through the job event stream (bounded by
  `--cycle-timeout`), delete the project; unload and load every on-demand model of the plan through the model
  routes; one text search; one `/detect` on a promoted model when `--promoted NAME` is given; one bounded sleep
  of the idle trim (35 s); sample.
- **Samples:** engine MiB on the card, every gauge above, the deltas of the load and unload counters, the
  engine's host RSS, the RSS of `api-py` and every worker (`docker top <container> -eo pid,rss,args`), the
  count of Celery child recycles in the window (a recycle hides a leak, so it is reported).
- **Pass bars** (cycles 1 and 2 are warm-up): (1) engine card memory at the quiet point of cycles 3 to N: range
  at most 64 MiB and least-squares slope (`statistics.linear_regression`) at most 8 MiB per cycle; (2) after
  the unload of every on-demand model `ledger_bytes` equals cycle 2's value exactly and the frame pool reserves
  0 after the trim; (3) engine host RSS slope at most 16 MiB per cycle; (4) each API and worker process slope
  at most 8 MiB per cycle; (5) each model loads at most once per cycle (the thrash check of lane F3); (6) after
  each video pass no busy video slot.
- Exit 1 with the bar and the numbers. Tests in `tests/bench/test_leak_check.py`, red first, on synthetic
  series: flat passes; +20 MiB a cycle fails bar 1; a ledger one byte off fails bar 2; a recycle is reported; a
  model loaded twice fails bar 5.

**Docs read first.** Python `statistics.linear_regression`; `docker top`. **Done when:**
`.venv/bin/python -m pytest tests/bench/test_leak_check.py -q --no-cov` passes. Runs are tiers of lane R4.

## 7. The old model server's name leaves the product

The model server of 0.7.0 is gone, but its name is still in wire fields, error codes, database columns, 1,325
places in `src`, 2,579 in `tests`, 284 in `scripts`, 147 in `frontend/src`, 124 in `contracts` [M: `rg -io`].

### 7.1 The name (decided by the owner, 19 Dec: frame engine, for now)

Two things need a word: **the server** (what loads and runs models) is the **frame engine**, the name the
compose service, the crate `frame_engine`, the 49 `OP_FRAME_ENGINE_*` settings and the docs already carry, so
no second rename follows; **a model's name as served** is `served_name`. User-visible text may keep saying
"image engine" where it does today (`src/routers/curation/_derived_send.py:70-83`): that is display text, not
a wire name. The candidates the owner weighed and set aside for now: image engine (a second rename of about
7,250 places in 1,055 files, its own release item if ever wanted), media engine (the word already names the
remux and transcode workers), no engine name on the wire, a coined brand word (needs a trademark and registry
search nobody did), imager or framer. No name was checked for trademark or registry availability; the chosen
one is a descriptive phrase.

### 7.2 What stays (the keep list, also the guard's allow list)

The `tritonclient` package (the KServe v2 gRPC client the API uses) and its `np_to_triton_dtype`; the protocol
files `engine/crates/gpu_frame/proto/grpc_service.proto` and `model_config.proto` (upstream protocol); the
`config.pbtxt` text format; the retired-variable lists and their tests; the 0.7.0 upgrade path
(`scripts/release/acceptance_phases_upgrade.sh`, `scripts/lib/retired_env.sh`, `tests/installer/test_env_upgrade*.py`);
every Alembic revision up to 0107 and `tests/db/released_schemas/v0.7.0.sql`; `CHANGELOG.md` sections before
`[0.8.0]`, `docs/releases/v0.[1-7]*`, `docs/design/**` and dated measurement sections; one public data file
name that contains the word.

### 7.3 Mapping (wire and database exact; code by the rule "server = frame engine, a model's name = served name")

| Old | New | Where |
|---|---|---|
| `triton_name`, `suggested_triton_name` | `served_name`, `suggested_served_name` | `src/schemas/train_promote.py`, `src/schemas/models.py`, the export upload form field, curation model rows, `src/services/training/job_models.py` |
| `triton_model` | `served_model` | `src/schemas/bakeoff/*`, `examples/bakeoff/*/profile.json`, the CLI flag `--triton-model` |
| `triton_status`, `triton_loaded`, `triton_unloaded`, `unloaded_from_triton`, `triton_unreachable` | `frame_engine_status`, `frame_engine_loaded`, `frame_engine_unloaded`, `unloaded_from_frame_engine`, `frame_engine_unreachable` | `src/schemas/model_admin.py`, `models.py`, `train_promote.py`, `curation/config_common.py` |
| health key, status component, model kind, detector source, analysis backend, text backend name `'triton'` | `'frame_engine'` | `src/routers/health.py`, `src/services/system_status.py`, `src/routers/curation/models.py`, `config_vocabulary.py`, `src/services/engine_inference.py`, `src/clients/pe_text_backends.py`, frontend `ModelKind` |
| error codes `triton_name_invalid`, `triton_name_reserved_separator`, `triton_deadline_exceeded`, `triton_unavailable` | `served_name_invalid`, `served_name_reserved_separator`, `frame_engine_deadline_exceeded`, and `engine_unavailable` if the meaning equals the ingest code of that name (the lane reads both sites), else `frame_engine_unavailable` | `src/core/error_handlers.py`, routers |
| columns `promotions.triton_model_name`, `triton_version`; `model_engines.triton_model_name`; `embedding_model_versions.triton_image_model`, `triton_text_model`; settings key `triton_model_residency` | `served_name`, `served_version`; `served_name`; `image_model`, `text_model`; `model_residency` | revision `0108_served_names` (`src/db/models/training.py:120-166`, `embeddings.py:41-58`, `projects.py:35`) |
| metric `op_frame_engine_triton_call_errors_total` | `op_frame_engine_model_call_errors_total` | `engine/crates/frame_engine/src/metrics.rs`, the golden `metrics_families.json`, `contracts/json/frame_engine_v1.json`, `monitoring/` |
| `TritonModelConfig` | `ServedModels` | `src/config/settings.py` and its uses |
| `TritonClientFactory`, `AsyncTritonDep`, `get_async_triton` | `FrameEngineClientFactory`, `AsyncFrameEngineDep`, `get_async_frame_engine` | `src/core/dependencies.py` |
| `TritonDeadlineError`, `TritonLoadError`, `TritonUnloadError`, `TRITON_CALL_ERRORS` | `FrameEngineDeadlineError`, `ModelLoadError`, `ModelUnloadError`, `MODEL_CALL_ERRORS` | `src/utils/retry.py`, model lifecycle |
| `ResidencyTriton`, `SequencedTriton`, `TritonTextBackend`, `check_triton_name`, `TRITON_NAME_RE`, `triton_models_dir` | `ResidencyServer`, `SequencedServer`, `FrameEngineTextBackend`, `check_served_name`, `SERVED_NAME_RE`, `engine_models_dir` (a dataclass field, `src/services/training/model_load.py:35`; not `model_repo_dir`, which is already the function of `src/config/model_repo.py:14`); `triton_on_demand` is gone by then (lane S0) | `src/config/footprint.py`, `idle_unload.py`, `pe_text_backends.py`, export and promote |

| wire field `triton_model_name` (one place in `contracts/`) | `served_name` | the lane finds its schema with `rg -n triton_model_name src/schemas` |
| code-only families the first version's table missed [M: `rg -io` over `src`]: `triton_url` (29), `*triton_pool*` (`triton_pool`, `async_triton_pool`, `get_async_triton_pool`, `open_triton_pool`, `job_triton_pool`, `triton_pool_for_job`: 72 together), `triton_client*` and `_make_triton_client` (19), `triton_reachable`, `triton_state`, `triton_ok`, `triton_detail`, `_probe_triton` (30), `triton_channels`, `triton_inflight` and their `_total` and `_floor` forms (12), `triton_unavailable_response`, `triton_unavailable_retry_after_seconds`, `triton_deadline_response`, `triton_sync_client_timeout_s` (12), `format_detections_from_triton`, `generate_triton_name`, `dedupe_triton_rows`, `_build_triton_entry` (18) | `frame_engine_url` (the function of that name exists already: the lane merges the two, it does not add a twin), `*model_pool*`, `model_client*`, `frame_engine_reachable`, `_state`, `_ok`, `_detail`, `_probe_frame_engine`, `model_channels`, `model_inflight`, `frame_engine_unavailable_response` and its siblings, `format_detections`, `generate_served_name`, `dedupe_served_rows`, `_build_served_entry` | `src/core/dependencies.py`, `src/clients/model_pool.py`, `src/config/api_pools.py`, `src/routers/health.py`, `src/services/config_store/profile_dependency_checks.py`, `src/services/curation/region_dependency_health.py`, `src/utils/retry.py` |

A name the table does not cover: the lane decides by the rule and lists it in its report. No environment
variable holds the old name outside the retired lists (checked: `src/config/env_catalog.toml` has none).

### 7.4 Lane T1 `v8-rename-backend` (Sonnet, high; Opus review; 6 h in session E1a, 1.5 h in E1b; base: the GO head)

**Two sessions.** In E1a the lane does commits 1 to 5 on its branch from the GO head, runs the touched test
folders, and stops; the branch is reviewed by Opus and **not merged**; the codemod stays in
`.claude/tmp/v8-rename-backend/` with a `README` of how to run it. In E1b, after lanes S1 and S2 have merged,
a fresh agent with this brief merges the session's head into the branch, re-runs the codemod (the catalog,
the residency module and the model screen's wire are new since), fixes what it flags, and runs the done
commands; then the merge.

Commits, in order:

1. **The guard, red first.** `scripts/codegen/check_backend_names.py` with
   `scripts/codegen/backend_names_allowlist.txt` (path glob, line regex, reason), wired into
   `.pre-commit-config.yaml` like `check_naming_leaks.py` (always run, whole tracked tree). It fails on the old
   name outside the allow list of 7.2. Test `tests/codegen/test_check_backend_names.py`: a fixture tree with
   one hit fails; an allow-listed client import passes. The first commit lists today's hits under a temporary
   reason `pending: T1/T2/T3/D1`; each later commit removes the entries it fixes; D1's last commit leaves only
   7.2.
2. **Schemas, routers, error codes**, `make contracts`, their tests (this commit is lane T2's base). A request
   that still sends an old field is refused with 422 naming the new one, through the mechanism the ingest
   flags use (`REMOVED_SWITCHES` and the validator `_a_removed_switch_names_its_replacement`,
   `src/schemas/ingest.py:36-49`); one test per renamed request field. No alias, no shim.
3. **Revision 0108** (`src/db/migrations/versions/0108_served_names.py`, `down_revision = '0107_model_purpose'`, lane U0's revision: it is not on this lane's base, so the one-head test and the round trip run on the coordinator's merged tree): `op.alter_column(...,
   new_column_name=...)` for the five columns (PostgreSQL keeps indexes, unique constraints and check
   expressions through a column rename); the settings row key and its check list (`op.f` names, the value list
   frozen inside the revision); the JSON keys in `jobs.params`, `jobs.result` and the bake-off tables
   (`jsonb - old || jsonb_build_object(new, value->old)` where the old key exists; the lane first lists every
   JSON column whose writer used an old key); `downgrade()` reverses all of it. Test
   `tests/db/test_migration_0108_served_names.py`: seed 0107 rows of each kind, upgrade, read through the
   repositories, downgrade, equal to the seed (DB tier, pending wave). `tests/db/test_migrations.py` one head.
4. **Services, clients, config, tasks, scripts, examples, tests** by a codemod the lane keeps in
   `.claude/tmp/v8-rename-backend/` and the coordinator re-runs on the merged head, then by hand where the rule
   needs judgement.
5. **The CLI flag and the example profiles.**

**Docs read first.** Alembic "Operation Reference" (`alter_column`); PostgreSQL 18 "ALTER TABLE" (RENAME
COLUMN); the project's `migration-safety` rules (frozen value lists, `op.f`). **Done when:** the guard passes
with only the pending entries of T2, T3 and D1; `make contracts-check`; the offline suite command of
`CLAUDE.md` is green **on the coordinator's merged tree** (the one full run this lane needs; the lane itself
runs the touched test folders).

### 7.5 Lanes T2 and T3

- **T2 `v8-rename-frontend`** (Sonnet, medium, 2.5 h in session E1a from T1's commit 2, the branch not merged; in E1b a fresh agent merges the head that holds S2 and T1 into it and applies the same renames to the model screen's files, 0.5 h): `types_models.ts`,
  `types_train.ts`, `types_bakeoff.ts`, `types_health.ts`, `api*.ts`, `promote.ts`, `modelStatus.ts`,
  `modelUnload.ts`, the components and stores that read them, tests and fixtures; user-visible text says
  "frame engine" or "model server" in US spelling. The contract tests
  (`frontend/src/lib/contract/*Contract.test.ts`, `wireKeys.test.ts`) prove the types match.
  `frontend/CHANGELOG.md` entry. Done: `npm run check`, the touched vitest files.
- **T3 `v8-rename-engine`** (Sonnet, medium, 1.5 h): the metric (Rust, golden file, contract JSON, Grafana
  JSON); comments in `engine/crates/**`, `models/**`, `docker/**` that call the frame engine by the old name
  (comments on protocol compatibility keep "the KServe v2 protocol"). Done: `cargo test -p frame_engine`,
  `cargo clippy -p frame_engine`, pre-commit on touched files.

## 8. README, docs site, screenshots, roadmap, changelog

### 8.1 Evidence [E unless marked]

- The README hero (`README.md:18`) is a review screenshot regenerated on 28 Oct; looked at, its wheel boxes
  sit low and wide of the wheels in both panes [M: viewed]. The README is 496 lines.
- The landing animation `docs-site/static/img/openprocessor-workflow.gif` dates from September; its alt text
  (`docs-site/site.config.ts`) names two services that 0.8.0 does not have.
- `docs-site/src/data/roadmap.json` calls 0.8.0 "no Triton, no TensorRT, one engine": wrong, 0.8.0 ships a
  TensorRT executor (plan 09). `docs-site/docs/about/roadmap.mdx` still lists 0.7.0-era items as in progress.
- 162 tracked images under `docs-site/static/img/`; the newest image commit is 12 Nov, before the library,
  workspace filters, settings and models pages of 0.8.0. `frontend/scripts/capture_docs_screenshots.py:67`
  captures at 1600 and 800 px; `capture_user_screenshots.py:222` at 1440 and 430 px.
- `docs/research/cluster_types.md` (its trigger rows at lines 24 and 68) may still describe clustering as 0.7.0
  ran it; the file marks part of itself historical, so lane D1's audit decides row by row;
  `docs/PERFORMANCE.md` opens with the old model server and is mostly a history log;
  `docs-site/docs/deployment/gpu-sizing.mdx:267` says the 12 GB peak "has not been measured yet".
- Future features live in three places: public plans in `docs/design/` (11 after-0.8.0 plans), 20 open
  GitHub issues, and the coordinator's private drafts.

### 8.2 Lane H0 `v8-hero-boxes` (Sonnet, high, 3.5 h): boxes proven on the objects

1. **Reproduce on code, not on the old picture.** Unit tests first: `BoxLayer`
   (`frontend/src/lib/components/boxes/BoxLayer.svelte`) and `SourceImageOverlay`
   (`frontend/src/lib/components/SourceImageOverlay.svelte`, which scales by the stored width and height and
   falls back to the picture's natural size) with a picture of known natural size shown `object-contain` in a container of another aspect and a
   box of known `bbox_norm`: the drawn rectangle equals the expected pixels within 0.5 px. The same for
   `CropPreviewOutline.svelte` with a served `preview_box`. If these pass, test the server side: the region-box
   frame (`src/domain/region_boxes.py` and the preview-box route's service) with a crop of known padding, and
   the segmenter's mapping back from its letterboxed input (`cargo test -p op_segment`). Fix the frame that is
   wrong, red first. If everything passes, the old capture was stale: say so.
2. **The live proof** (pending wave, tier `fe-live`): `frontend/e2e/live/test_overlay_matches_api.py`: on the
   seeded workspace, for the source pane and the crop pane, each overlay rectangle's `getBoundingClientRect()`
   against the `<img>` rect, its natural size and the item's boxes from the API: within 1 CSS px, at 1440 and
   430 px wide.
3. **The hero from `/detect`.** New `scripts/docs/render_detect_hero.py` (header, `--help`): for 6 ids of
   `scripts/datasets/manifests/coco_va_200.json` (public COCO val2017): `POST /detect` (API key through
   `scripts/lib/api_auth`), draw each box with Pillow at `round(x * W), round(y * H)` of the original file (a
   file whose EXIF orientation is not 1 is refused), class name and score; write the frames, `hero.gif` and
   `hero_boxes.json` (the API answers verbatim and the drawn rectangles). `--check DIR`: (a) every drawn
   rectangle equals the one recomputed from the stored answer; (b) each box with score at least 0.5 matches a
   COCO ground-truth box of the same class name at IoU 0.5 or more, precision at least 0.9 per image. Exit 1
   naming the image and box. Test `tests/test_render_detect_hero.py` with an httpx `MockTransport` and three
   fixture images, red first: a correct answer passes; an answer shifted by 5 % fails (b); a drawing made at
   the 640 letterbox size fails (a).
4. `scripts/docs/create-workflow-gif.sh` and `capture_backend_screens.py`: drop the frames of the two removed
   services; the landing video is made from the same frames with `ffmpeg -c:v libvpx-vp9`.

**Docs read first.** Pillow `Image.save(save_all=True)` for GIF; the ffmpeg VP9 guide; MDN `object-fit`.
**Done when:** `npm run check`, the touched vitest files and
`.venv/bin/python -m pytest tests/test_render_detect_hero.py -q --no-cov` pass.

### 8.3 Lane D1 `v8-docs-text` (Sonnet, medium, 4 h in E1a + 2.5 h in E1b): what the pages say, the models page, the roadmap, the feature index

Items 1 to 4 start at GO in session E1a and use the names of section 7.3. Items 5 and 6 are the lane's last part, in session E1b (a fresh agent with this brief and the branch): item 6 names routes that exist only when lane S1 has merged. Of item 5: the coordinator
resumes the agent when T1 has merged. The root `README.md` and `docs-site/site.config.ts` are lane D2's and
this lane does not edit them (its audit lists their stale claims for D2).

1. **Audit table first** (in the first commit's body): for every `### Changed` and `### Removed` bullet of
   `CHANGELOG.md` `[0.8.0]`, `rg` its keywords over `docs-site/docs`, `README.md`, `INSTALLATION.md`,
   `docs/ARCHITECTURE.md`, `docs/CURATION.md`, `docs/VISION_AND_GOALS.md`,
   `docs/design/curation_api_contract.md` and the READMEs outside `docs/`; list page, stale claim, code truth
   (file:line), fix. Fix every row. Present tense describes 0.8.0 only; history stays history.
2. `docs/research/cluster_types.md`: where a row describes today's behaviour, the trigger is `POST
   clusters/runs` (a `cluster_run` job) and the beat entry `op.periodic.cluster_refresh`; rows the file marks
   historical stay.
   `docs/PERFORMANCE.md`: a new title and a status block ("0.4 to 0.7 are history; the 0.8.0 numbers are in the
   first section"), an empty 0.8.0 section that lane D4 fills.
3. **One feature index.** A new section "Features: in 0.8.0 and after" in `docs/design/README.md`, one table,
   the single source the roadmap is made from:

   | Column | Content |
   |---|---|
   | Feature | a plain name |
   | Status | `shipped in 0.8.0`, `next`, `later`, `research`, `parked (failed its bar)` |
   | Theme | the release theme it belongs to (below) |
   | Plan | link to its public plan in `docs/design/` (none: "no plan yet") |
   | Issue | the open GitHub issue number when one exists already; **no new issue is opened** for a future feature (owner rule) |

   Rows come from: every `### Added` group of `CHANGELOG.md` `[0.8.0]` (shipped), the after-0.8.0 public plans
   (`training_data_feed_plan.md`, `cluster_search_makemodel_plan.md`,
   `generic_detector_and_selective_embedding_plan.md`, `memory_from_selection_plan.md`,
   `mac_desktop_processing_plan.md`, `phone_on_device_hints_plan.md`, `phone_async_ingest_plan.md`,
   `per_library_encoder_plan.md`, `auto_label_loop_plan.md`, `selectable_assist_plan.md`,
   `storage_layout_plan.md`), the 20 open issues with the action of section 13.2 per issue (the lane writes
   the rows; the coordinator closes issues at step E3.6), and this plan's section 10. A private draft appears only if the coordinator
   first turned it into a public plan; private use cases never appear. The coordinator keeps a private
   appendix for the drafts that stay private and deletes the duplicate drafts.
4. **The public roadmap, the way the owner's other project does it.** Two pages:
   - `/roadmap` (the existing `docs-site/src/pages/roadmap.tsx` and `RoadmapView`): lists and counts,
     **generated**: new `scripts/docs/build_roadmap.py` reads the feature index table and writes
     `docs-site/src/data/roadmap.json` (`--check` fails when the file is stale; wired into
     `scripts/docs/check_docs_vs_code.py`). The wrong 0.8.0 headline goes with the regeneration.
   - `docs-site/docs/about/roadmap.mdx`, rewritten as **release themes**: one theme per release (0.8.0 shipped;
     the next two or three), each with one goal sentence and three to five exit criteria that can be checked
     (a route answers, a measured bar is met), links to the public plans, no dates and no issue lists that go
     stale. Themes proposed for the owner's edit: "0.8.0: one native engine for photos, your own detectors,
     consumer cards"; "next: the labeling loop learns from the reviewer (training data feed, the assist loop's
     measured queue)"; "later: processing on the Mac and the phone"; "later: multi-host storage and scale".
   Test `tests/docs/test_build_roadmap.py` (beside the docs tests; `rg --files tests | rg docs` for the folder),
   red first: a table with one row of each status gives the expected JSON; a stale JSON fails `--check`.
5. Docs wording of the rename (section 7): every current-behaviour page; the last commit removes the guard's
   `pending` entries.
6. **Models and memory.** A new guide `docs-site/docs/guides/models.mdx`: what loads at start (the library
   ingest set) and what loads by task, in the words of section 4.7.2; the model screen; the plate add-on; how
   to add a detector (the task, what it is for) and that it then runs in a library's or a project's pass like
   a built-in one; what cannot be uploaded; the typed refusals and what to turn off. `gpu-sizing.mdx`
   rewritten around M0's table: the per-model figures, the 12 GB class (`small` from 11 GiB free), the
   comparison of section 4.3.9 in two sentences, and the stale 0.7.0 sections cut to one history note. The
   pages name only routes and settings that exist when lanes S0, S1 and U0 have merged (the docs check runs on
   the merged head).
7. Checks: `.venv/bin/python scripts/docs/check_docs_vs_code.py`; `cd docs-site && npm run build` with the
   linked `node_modules` (Docusaurus fails the build on a broken link); `check_naming_leaks.py`; pre-commit.

### 8.4 Lane D2 `v8-readme-landing` (Sonnet, high, 2 h, from GO; Opus reviews the copy)

The README, top to bottom, under about 200 lines; reference material moves to the docs site with a one-line
link each (GitHub: "A README is often the first item a visitor will see"; relative links and image paths keep
working in clones; content beyond 500 KiB is truncated):

1. Title and a **one-line value statement**, then two sentences. Draft: "Turn an existing detector into your
   own model: OpenProcessor finds the objects, you name them in your own classes cluster by cluster, and it
   trains and serves the model you need, on your own GPU. It is also a self-hosted photo library."
2. **Hero:** the checked GIF of lane H0 (public COCO photos with the boxes `/detect` returned); a repository
   GIF renders in a README, a repository video does not.
3. **What it does for you**, four bullets in the user's words.
4. **Three screenshots** from the final install (workspace cluster review, library timeline, training and
   promote), one sentence each, one phone-width shot.
5. **Quick start:** the one-line installer, the first `/detect` call, where Cropwright opens.
6. **Speed, honestly:** the preliminary table (photos per second and the per-stage line for both executors,
   the card, the date, the set, "preliminary, one host"). No number the speed run did not measure.
7. Links.

`docs-site/site.config.ts`: the tagline is the value statement; the hero is the WebM of H0 with the GIF as
fallback; `FeatureGrid` and `ScreenshotShowcase` name 0.8.0 features. Placeholders are named paths that lanes
D3 and D4 fill. Checks as D1.

### 8.5 Lane D3 `v8-docs-shots` (Sonnet, medium, 2.5 h; after RR15 is green, on the kept fresh install)

- **Data:** the seeded fresh install of RR15 (public data only). **Tools, all existing:**
  `frontend/scripts/capture_docs_screenshots.py`, `capture_user_screenshots.py`,
  `scripts/docs/capture_backend_screens.py`, `render_detect_hero.py`; run by the round's phase `shots` (lane R4).
- **Widths (owner: by best practice, not by default the browser-check widths).** What the sources say: GitHub
  documents no pixel width for a README image, only that relative paths work and the page is truncated at 500
  KiB; Docusaurus documents how images are referenced and bundled (Markdown syntax, hashed assets) and gives no
  width. So the rule is derived from where the picture is shown: a README renders in a column about 1,000 CSS
  px wide and a docs page column is narrower, and a high-density screen needs twice the pixels. **Decided
  (the owner's yes of 19 Dec):** capture desktop at a 1280 x 800 viewport with device scale factor 2 (a 2,560 px file shown at up to
  1,000 px: sharp on every screen, small enough as WebP), phone at 390 x 844 with scale factor 3 shown at 320
  px; the hero GIF 960 px wide, under 5 MB. The lane first measures the rendered width of an image in the built
  docs site and in the README preview and adjusts the viewport to it. The browser checks keep 1440 and 430:
  they test layouts, they do not make pictures.
- One scripted commit changes the capture sizes and renames every file and reference
  (`check_docs_vs_code.py`'s screenshot check proves none dangles); images of removed pages are deleted with
  their references.
- **Review:** a Sonnet vision agent opens every new image and writes one line each: boxes on the objects, no
  error toast or spinner, no private name or path, US spelling, readable at phone width, the picture shows what
  its caption says. A red goes back to D3 (re-shoot) or to a fix lane (a UI bug).

### 8.6 Lane D4 `v8-changelog` (Sonnet, medium; 2 h draft from GO, 1 h final after the speed runs)

- `CHANGELOG.md` `[0.8.0]` in Keep a Changelog 1.1.0 form (Added, Changed, Deprecated, Removed, Fixed,
  Security), led by **Highlights** (8 to 10 user-facing bullets), **Breaking changes** (the renames of section
  7 with the table, the metric; the default detector; the retired `OP_MODEL_ON_DEMAND`; the plate models as
  an add-on; a 12 GB card's profile), **Upgrade notes**; grouped by area; small fixes grouped, not listed one
  by one.
  The heading's date (today `2026-12-17`) is left for the tag step to set (section 15); the lane does not
  guess it. `frontend/CHANGELOG.md`: `[Unreleased]` folds into `[0.8.0]`.
- `docs/releases/v0.8.0.md`: highlights mirror the changelog; known limitations gain "newer card generations
  were not tested on hardware" and the measured 12 GB table.
- `docs/releases/upgrade_0.7.0_to_0.8.0.md`: the settings table of lane F1; a row per renamed wire field and
  error code ("change the call"); revisions 0107 and 0108 ("the upgrade moves the data"); the engine build time measured
  in RR15 and that a repair reuses the engines; models unload on a refusal on small cards; the timings file.
- `docs/PERFORMANCE.md` 0.8.0 section and the README speed table from the speed run; the leak verdict.
- Checks: the changelog rules of `.github/workflows/frontend.yml` (`changelog` job) run locally;
  `scripts/release/preflight.sh --version 0.8.0` in its dry form; `check_docs_vs_code.py`;
  `check_naming_leaks.py`.

## 9. Repository cleanup (lane C1 and the coordinator's list)

Owner rule: nothing is lost. A reusable script becomes committed tooling with a test, a finding goes into a live
note or a plan, and only then is the old copy deleted. The coordinator's private ledger lists every item with
its action; most of it is done (old round folders, image archives, 371 round image tags, merged-lane scratch,
moved private files). What is left:

### 9.1 Lane C1 `v8-repo-cleanup` (Sonnet, medium, 2.5 h; after RR15 is green)

The coordinator copies the private scripts named here into the lane's worktree under `.claude/tmp/v8-repo-cleanup/in/`
(a lane cannot read the main checkout's private folders by rule 1).

| Private script | Becomes | With |
|---|---|---|
| the project cleanup script and the Rust build-cache collector | `scripts/dev/op_cleanup.sh`, `scripts/dev/cargo_cache_gc.sh`: every host path becomes an argument or `git config` value (the round's `op.cargoScratch` is the model); dry run by default, `--apply` to delete; the round-tag and container rules move out, since lane R2's `round_cleanup.sh` owns them | `tests/scripts/test_op_cleanup.py`: a fake tree, the dry run lists and deletes nothing, `--apply` removes only what the rules name, a folder an open process uses is skipped |
| the lane worktree helper | `scripts/dev/lane_worktree.sh` (`add`, `remove`, `list`: worktree under `.claude/worktrees/`, links the shared environments, removes the branch and the lane's build folder on `remove`) | `tests/scripts/test_lane_worktree.py` on a temp git repository |
| the bench input makers (`make_inputs.py`, `verify_inputs.py`) | `scripts/bench/make_inputs.py`, `verify_inputs.py` with `--help`, paths as arguments, public sets only | `tests/bench/test_make_inputs.py` on a three-file fixture |
| the one-off cleanup of 19 Dec | nothing: its rules are lane R2's `round_cleanup.sh` | covered there |
| the private Mac build helpers (three files) and five more private tools (a reference checker, a lane scope checker, a schema-file regenerator, an audit-state merger, a plan-hub builder) | each is compared with its tracked counterpart (`scripts/dev/mac_build.sh`, `scripts/dev/lane_check.sh`, the codegen checks): what the tracked tool lacks is added to it with a test; a tool with no tracked use is deleted with one line of why in the ledger | the tracked tool's own tests |
| the old wave runners and merge-hunk helpers | nothing: `scripts/test/round.sh` replaced them | deleted by the coordinator after this lane merges |

A script that names a private set or a private path keeps living in the coordinator's private tools folder and
is **not** promoted (`verify_setp.py`). Checks: `shellcheck` and `shfmt` through pre-commit,
`check_naming_leaks.py`, the three tests. `CONTRIBUTING.md` gains four lines naming the tools.

### 9.2 The coordinator's own steps (no lane; a Haiku agent may do the moves from the ledger)

0. **Ledger first.** Before anything moves or goes, the private ledger (the list of every MOVE, DELETE and
   PROMOTE with its gate) is brought up to date and the owner says yes to it; only scratch, merged worktrees
   and Rust build folders need no yes. The moves of private files out of the main checkout (the old internal
   design notes, the old project data folders) were done on 19 Dec and are on the ledger's done list.

1. Carry every open item of the three superseded private notes (the old hand-off, the 10 Dec finish plan, the
   remaining-items audit) into this plan's section 10 or the live hand-off, then delete them; the same for the
   two tier audits and the speed sheet (their content is in plans 31 and 32); the four measured-result notes go
   into one private speed-baseline note first.
2. Delete the earlier finish plan and the lane briefs of 19 Dec: this plan carries their content (sections 4.6,
   5.2 to 5.5).
3. Feature drafts: dedupe against the public plans, delete the file marked duplicate, turn a draft into a
   public plan only on the owner's word, keep the rest in the private appendix of section 8.3.
4. After lane C1 merges: delete the private copies of the promoted scripts and update the memory entry that
   names the cleanup script's path.
5. Report free space before and after in one line.

### 9.3 The owner's list

The rows only the owner deletes, with their sizes, a recommendation each and the exact commands (a listing
first, then the delete), are in **Appendix A**. The coordinator runs none of them; a row the owner leaves is
kept. Nothing on the list is on the network storage.

## 10. Not in 0.8.0 (each with its reason; rows of the feature index)

| Item | Reason |
|---|---|
| Weighted box fusion for the face tile merge | Owner: later, for later testing. The current merge is the reference NMS to the bit; the earlier "misses" were FP16 score ties at the threshold (measured in lane c32). A study with WIDER FACE and the official evaluation decides after 0.8.0 |
| Kernel runs on newer card generations | needs hardware this host does not have; the release notes say which cards were tested |
| The vendor letter, the standards-kit items | outside this repository |
| Phone and iOS tiers | paused until everything here works end to end |
| Weight streaming, the upgrade that serves before its engines are built, image builds side by side, CI as the proof of the CPU tiers, the installer items of 5.7, the `vlm` service as a non-root user | each changes behaviour or release images with no red behind it |
| Soak tests, the full published benchmark, re-runs of the comparison stacks | after the release; 0.8.0 publishes preliminary numbers only |
| Writing an upload to disk as it arrives instead of reading it into memory first (`src/routers/models_export.py:128`) | unchanged by this release: the read is bounded by the 500 MB cap, checked before and after; a streaming write is a later item |
| Uploading a model that is not a YOLO detector (an embedding model, a face model, an OCR model, a classifier, a segmenter, a plate reader) | each needs a family in the engine and a place in the pass; the task list names them as future types (lane U0) |
| The segmenter loading its model on the first request and unloading it when idle | a change inside another service with its own health rule; it exists only with its tier already (4.7.2 M6) |
| One engine for the PE image and crop encoders (one copy of the weights), an FP16 text tower | new engine layouts; about 600 and 675 MiB (4.3.3) |
| Leaving the old default detector out of a fresh install | it must stay loadable for upgraded installs whose profiles name it; an install group of its own is a later item |

## 11. Order of work

Short single-purpose sessions, each started from the coordinator's hand-off file and ending by updating it.
Four sessions: E1a (the fix wave and its proof), E1b (the model catalog, the screen, the rename), E2 (the
round RR15), E3 (numbers, pictures, issues, the owner's stack).

### 11.0 What the owner provides before GO

Nothing but the word GO: every question of section 13 is decided. The coordinator fills the round inputs
itself (step E1a.0) and books the cards over the host's relay. Later, in session E3, the owner is needed
twice: to read the hand-off, and for the deletes of Appendix A, which only he runs.

### 11.1 Session E1a: the fix wave and its proof (about 11 h of wall time, lanes in parallel)

| Step | What | Clock | Machine |
|---|---|---|---|
| E1a.0 | Fill the round inputs (key names in `scripts/test/test_inputs.env.example`): `OP_R3_SEED_FACES` (the public face set, `scripts/datasets/fetch_commons_faces.py`), `OP_R3_VLM_ID` (a catalog id, so the acceptance run's `vlm_switch` and `vlm_live` phases run: issue #498), `OP_R3_HISTORY_DIR`, `OP_R3_SCAN_CACHE`, `OP_R3_V070_SNAPSHOT`, `OP_R3_MODEL_CACHE`. Start in the background: `scripts/test/round.sh --out <M0> --only py-gpu --phase 0` (the images M0 needs) | T0 | CPU |
| E1a.1 | Spawn at once, each with section 2, its own brief and nothing else: V0, F1, F2, F3, F3a, F4, F5, F6, U0, R1, R2, R3, R4, P1, L0, T1, T3, H0, D1 (items 1 to 4), D2, D4 (draft): 21 lanes. S0 when F3's commit 1 exists (about T0+1.5 h); T2 at T1's commit 2 | T0 | CPU, light |
| E1a.2 | **M0** (section 4.3.4) from lane V0's first commit: `scripts/bench/model_vram_table.sh --card 1 ...`; apply the rule; spawn F3b or record "not needed"; write the table into 4.3.7, commit the two budget values, send the numbers to the owner | about T0+2 h to T0+2.5 h | GPU 1 |
| E1a.3 | Merge in the order of section 3.1 as lanes report: V0, P1, L0, F5, F6, F4, F3a, F3 (Opus review first), F1 (Opus review first), F2, (F3b), U0 (Opus review first), R2, R1 | T0+3 h to T0+6.5 h | CPU |
| E1a.4 | **The proof wave** (reproductions X3 to X5 and X7 of section 1.4), one call on the head of E1a.3, in the background: `scripts/test/round.sh --out <PW> --only py-gpu,vram-table,py-live,fe-live-writes,fe-live,example-wheel`. About 105 minutes: builds 25 on the warm cache, the two stacks 20, the fresh install with its seed, the browser tiers and the wheel example 60. Its evidence folder holds the logs of every stack and of the install. A red goes back to its lane, which is still open, with the files | about T0+6.5 h to T0+8.3 h | GPUs 1 and 2 |
| E1a.5 | Merge H0, R3 (Opus review; its joining commit), R4 (its joining commit); Opus reviews T1's branch (not merged) and P1's keys | T0+6.5 h to T0+9 h | CPU |
| E1a.6 | **Engine prewarm**, in the background once P1 and V0 are in: for GPU 0 and GPU 2 the profiles `standard` and `full`, and for GPU 1 `small`: `scripts/test/profile_test_models.sh` then `scripts/test/build_test_engines.sh` with the round's model cache, so that RR15's installs and card tiers find their engines in lane P1's cache (if the keys of an install's engines differ from these, RR15's upgrade is cold, as budgeted) | from T0+7 h, about 60 min | GPUs 0, 1, 2, one build per card at a time, after the proof wave has left the card |
| E1a.7 | Merge S0 (Opus review first; about T0+10 h: 8 h of lane time from F3's commit 1), T3, D2, D4's draft, D1's first part. On this head: the offline suite of the touched folders (`tests/clients tests/services tests/installer tests/models tests/domain`), `make contracts-check`, `check_layering.py`, `scripts/test/round.sh --dry-run` | T0+10 h to T0+10.7 h | CPU |
| E1a.8 | Cleanup report, hand-off file (the proof wave's verdict, the branches of T1 and T2), the prompt of session E1b; push `int/v080` as a backup (owner's yes, Q8). Stop | T0+11 h | |

If lane F3b runs (M0's rule asked), it merges at about T0+7 h and lane S0's merge waits for it; the steps
after E1a.4 do not move.

### 11.2 Session E1b: the catalog, the screen, the rename (about 10.5 h)

| Step | What | Clock | Machine |
|---|---|---|---|
| E1b.1 | Spawn S1 from this session's head; spawn D1's last part (item 6, the models guide, written from the contract of section 4.7.5 and checked again when S1 has merged) | T1 | CPU, light |
| E1b.2 | S2 from S1's commit 1 (about T1+2.5 h) | T1+2.5 h | |
| E1b.3 | Merge S1 (Opus review first; about T1+7.5 h); then a fresh T1 agent on the merged head: the same brief plus "the branch `lane/v8-rename-backend` holds the work; merge this head into it, re-run its codemod, fix what the new code needs (the catalog, the residency module), run the done commands"; Opus reviews the result; merge T1 | T1+7.5 h to T1+9 h | CPU |
| E1b.4 | Merge S2 (about T1+8.2 h); a fresh T2 agent applies its branch on the head that holds S2 and T1; merge T2; D1's last part finishes (the rename wording, the guard's last pending entries, the guide checked against the merged routes); merge | T1+8.2 h to T1+9.5 h | CPU |
| E1b.5 | **Merged-tree gate:** the offline suite once (`CLAUDE.md`'s command, `-n 24`, about 20 minutes), `make contracts-check`, `scripts/test/round.sh --dry-run --set release-0.8.0`, `check_tier_matrix.py`, `check_layering.py`, `.venv/bin/pre-commit run --all-files` (21 minutes in RR14), `cd frontend && npm run check && npm run build`, `cd docs-site && npm run build`; the two frontend steps beside the Python ones | T1+9.5 h to T1+10.3 h | CPU |
| E1b.6 | Cleanup report, hand-off file, the prompt of session E2; push `int/v080` as a backup (Q8). Stop | T1+10.5 h | |

### 11.3 Session E2: one round, RR15 (about 5 h with one fix pass)

1. Book GPUs 0, 1 and 2 over the host's relay. `scripts/test/round.sh --preflight --set release-0.8.0`.
2. **The first slice: what the proof wave could not show** (it ran before lanes S0, S1, S2, R3 and T1
   merged): `scripts/test/round.sh --out <RR15> --set first-run-paths` (no scan yet): `py-gpu` and
   `vram-table` (the 12 GB stack with the new start list), the 12 GB install track (`installs-small`,
   `acceptance-small`, `vram-budget-small`), `acceptance-upgrade` from the snapshot (through readiness, every
   later phase, `models_work`), `upgrade-card-48`, `upgrade-card-12`, and on the fresh install `acceptance`
   (with `uploaded_detector` and `models_work`), `installs-fresh-seed`, `fe-live-writes`, `fe-live` (the model
   screen opened at 1440 and 430 px). About 2 hours on a warm engine cache.
3. A red here: its evidence is already in `<RR15>/evidence/`; one fix lane for all reds of the slice (briefed
   like section 4), merged. A new head is a new image tag: the round runs again on a new `--out`, rebuilding
   on the warm build cache (about 17 minutes, RR11's figure), restoring the 0.7.0 snapshot and reusing the
   engine caches; budget 60 to 90 minutes for that pass, once. A second fix pass is a new session, and the
   hand-off says so.
4. A green slice continues as the same round on the same `--out`: `scripts/test/round.sh --out <RR15> --set
   release-0.8.0 --scan always --resume-green --keep inst-op-r3-inst`. The build items are kept by their
   markers; only the `scan` item runs now (lane R1), so the final dated scan covers exactly the images the
   slice tested.
5. The UI judge (a Sonnet agent) writes the verdicts while the fresh track finishes; then `--only
   fe-ui-acceptance --ui-stage apply` and `--phase 4`. Verdict, archive, cleanup run by the round.
6. Write RR15's per-step times beside section 5.1's table (the "after" of the speed lanes) and each lane's
   measured saving. Push `int/v080` as a backup (Q8). Hand-off file, the prompt of session E3. Stop.

### 11.4 RR15's tier set `release-0.8.0`

`py-offline`, `py-db`, `py-db-events`, `precommit`, `release-checks`, `rust-host`, `py-native`, `fe-unit`,
`fe-e2e`, `rust-gpu-device`, `native-parity-real`, `py-gpu`, `vram-table`, `rust-stack`, `py-export`,
`py-live`, `py-live-serial`, `py-differential`, `py-image`, `py-live-s3`, `rust-s3`, `acceptance` (its phases
`models_work`, `uploaded_detector`, `vlm_switch` and `vlm_live` named as required), `acceptance-upgrade`,
`upgrade-card-48`, `upgrade-card-12`, `example-wheel`, `fresh-card-24`, `install-trt`, `py-install-cli`,
`transcript-real`, `fe-live`, `fe-live-writes`, `fe-passkeys`, `fe-ui-acceptance`, `installs-small` with `acceptance-small` and
`vram-budget-small`. In no set, with the reason: the phone tiers `ios-*` and `android-*` (paused), `db-scale`
(no query of the scale set changes; lane T1 confirms the renamed columns are not on its paths), `fe-mutation`
(a trend), `py-live-burn` (its feature is off), `video-engine-ctest` (only comments change there),
`py-host-data`, `rust-host-data`, `py-families` (inputs and code untouched; the coordinator confirms with the
tier matrix). `scripts/test/known_red.tsv` is empty.

### 11.5 Session E3: numbers, pictures, issues, the owner's stack (about 5 h)

| Step | What | Machine |
|---|---|---|
| E3.1 | `round.sh --phase shots --out <RR15>` on the kept fresh install; D3 reviews and commits the pictures (vision review), the model screen among them | CPU, browser |
| E3.2 | Ask the host's other sessions for a quiet window over the relay; when they agree: `round.sh --phase speed --out <RR15>` (image speed about 75 min, leak check 20, video 30, 12 GB leak check 15). No number outside an agreed window | GPU 2, GPU 1 |
| E3.3 | D4 final: the speed table, the leak verdict, the 12 GB table, the measured engine build time; D2's placeholders filled; docs checks; merge D3 and D4; C1 spawned and merged | CPU |
| E3.4 | These merges come after RR15. The coordinator lists the images whose build context holds a changed path (`scripts/release/audit_image_files.py`) and rebuilds only those; a tested image that changed gets its tiers again with `--only`, and lane C1's new scripts get their own tests plus `precommit` | CPU |
| E3.5 | The owner's stack: `round.sh --phase owner-stack --out <RR15>` runs `scripts/release/owner_stack.sh` with RR15's bundle on an **A6000** (owner's choice), local images and model cache, its own project name and ports, kept running; then `round.sh --phase cleanup --out <RR15>` | GPU 0 or 2 |
| E3.6 | **Issues** (section 13.2): run each row's evidence check; close the issues whose check holds, with the note that names the head and the tier; the others stay open and the hand-off says why | CPU |
| E3.7 | Section 9.2. Hand-off report: the verdict, the stack's address and where its key is, the speed tables, the leak verdict, the 12 GB table, the round's time against section 5.1, the issues closed, Appendix A for the owner, what section 15 needs. **STOP** | |

**Critical path.** E1a: lane S0 (8 hours from F3's first commit, then its review) ends the session; the proof
wave and R3 (7 hours plus its joining) fit beside it. E1b: lane S1 (7 hours and its review), then the
rename's re-run and the gate. The install tracks bound RR15; the quiet window bounds E3. **Total from GO:
about 31 to 32 hours of wall time in four sessions** (11, 10.5, 5 and 5), of which about 3.5 are the round.
All lane sizes are estimates; the first version of this plan said 19 hours in three sessions. The difference
is the model catalog, the per-set loading, the upload work and the six card-size proofs the owner put into
0.8.0 on 19 Dec, an honest count of the reviews and merges after the last lane, and the rule that a lane's
done commands run on a base that holds what they call (S1 and S2 therefore start in their own session).

## 12. Traceability

### 12.1 The 15 lessons of RR14

| # | Lesson | The change that carries it | Lane |
|---|---|---|---|
| 1 | Upgrades need a settings migration table | the class table and the generated per-name table (4.1.2), the universe test, the reset class, the key-set check of the two installs | F1, R3 |
| 2 | Every wait fails fast with a reason | a model outside the start list no longer blocks readiness at all (S0); a model that cannot load ends the wait naming it and the repair (F1); the stall bound; health waits that stop on a dead container; the seed check; the waiter that cannot spin | S0, F1, F2, F6 |
| 3 | Capture evidence before teardown | `round_evidence.sh`: whole logs of the services a cause is read from, `/ready`, the model states, the metrics, setting names, the installer's log, on every red and before every teardown, green or red; every JUnit file kept | R2 |
| 4 | Short real checks of first-run paths before the full round | the reproductions of section 1.4 and the proof wave in session E1a; then the tier set `first-run-paths`, run first with `--resume-green` making it part of RR15 | E1.4, R2, R3, 11.2 |
| 5 | Do not run a tier with a known open red | `scripts/test/known_red.tsv`, `KNOWN RED` in the verdict, refused on a final round | R2 |
| 6 | The round records its own tier list | `<out>/tiers.txt`, read by a bare `--phase 4`; named sets | R2 |
| 7 | Engine rebuild is the biggest single cost | prepared-graph and engine caches, progress per engine, the round reuses them on the upgrade and builds the two cards' sets side by side, the prewarm, the time documented for users. Builds side by side on **one** card are deferred with the reason (5.7) | P1, R3, D4 |
| 8 | Timing-dependent tests fail under load | four tests rebuilt without timing or fixed ports, proven under load | F5 (and R6 in F3) |
| 9 | The 12 GB card needs a budget, not a fixed reserve | the engines of the test stack follow the card; M0's per-model table and rule; models load by task and make room; the library ingest set resident; the 12 GB install track with a budget tier | V0, S0, F3, F3b, R3 |
| 10 | Containers write root-owned files | uninstall and the round hand folders back through a container; no `sudo` step | F2, R2 |
| 11 | Rounds pile up images | the round removes earlier rounds' tags at start and its own at the end, keeping what a kept install names | R2 |
| 12 | UI acceptance: preflight the host rule, apply early | the preflight exists (`pf_veth_rule`); the apply stage is the fresh track's last step with the verdicts written meanwhile | R3 |
| 13 | The round's critical paths | the scheduler: a tier starts when its needs are met (the CPU tiers at minute 1, not 70; the stacks when the images exist); three install tracks. `rust-host` stays behind `precommit`: it is off the critical path now | R3 |
| 14 | Cleanup is part of the round | `round_cleanup.sh`: archive, installs, archives, tags, the seed server | R2 |
| 15 | Short single-purpose sessions | section 11: four execution sessions of 5 to 11 hours, each from the hand-off file; no lane's agent has to outlive its session; briefs a Sonnet lane executes alone | this plan |

### 12.2 Every red of RR14

| Red (section 1.2) | Cause | Lane | Proven by |
|---|---|---|---|
| R1 | verified | F1 | `acceptance-upgrade` |
| R2, R3 | verified in code; X1 | S0 (the residency, the retired switch), F1 (the wait, the settings) | X1 offline; `acceptance-upgrade` in the first slice |
| R4 | verified | F6 | `example-wheel` in the proof wave |
| R5 | verified: the harness's engines (X3), then the product gaps | V0, F3a (the three `INTERNAL` ones), F3, S0, (F3b) | M0; `py-gpu`, `vram-table` in the proof wave; `vram-budget-small` |
| R6 | verified | F3 | `py-offline` |
| R7, R8, R9 | verified | F5 | `py-offline`, 20 runs under load |
| R10 | verified | F5 | `py-live` |
| R11, R12, R13, R14, R15 | verified | F4 | `py-db`, `fe-live` in the proof wave |
| R18 | unknown; X4 | F4 | the new live test in the proof wave, then the seeded install |
| R19, R21 | verified (R19), read in a trace (R21) | F4 | X6, X7 |
| R16 | inferred; X5 | F6 | the offline test, then the proof wave's seed check |
| R17 | verified | F6 (R1 for the preflight) | the proof wave's seed check |
| R20 | verified | F2 | the installer tests; `acceptance` reads the modes |
| `py-offline` 5 | | R6 to R9 | |
| `py-gpu` 11 | | R5 | |
| `py-live` 1 | | R10 | |
| `fe-live` 14 | | R11 (2), R12 (2), R13 (1), R14 (1), R15 (1), R16 (4), R17 (2), R18 (1) | |
| `installs-fresh-seed` | | R11, R16, R17, R18 | |

### 12.3 Every decision and request of the owner (19 Dec)

| The owner's words | Where it is carried |
|---|---|
| The server's name: frame engine, for now | 7.1, 7.3; lanes T1 to T3, D1 |
| The 12 GB card must work for ingest and processing with the full model set; what takes the memory? | 4.3.1 (the answer, per model), 4.3.3, M0, lanes V0, F3, F3a, S0, (F3b); the tiers of 5.4 item 6 and 4.7.8 |
| No 4-hour round to get logs again | 1.4 (X1 to X7), the proof wave (E1a.4), lane R2's capture |
| The models must work; upgrades and installs must work | section 0; `models_work` (U0); the six card cells (R3, 5.4 item 6); readiness (S0, F1) |
| Close the issues the plan completes | 13.2, step E3.6 |
| Give me the delete commands | Appendix A |
| One detector, YOLO26 | M1; lane S0 item 2 |
| MobileCLIP and PE never both loaded | M2; lane S0 item 4 |
| The library set loaded together: detector, faces, expressions, OCR, one embedding family | M3; lane S0 items 1 and 4; 4.7.8 step 1 and 2 |
| Everything else by task, swapped; not everyone has a 48 GB card | M4; lanes S0, F3; 4.7.8 |
| Plates are an add-on, turned on as needed like other models; plate reading can be done with OCR | M5; lanes S0, S1, S2; the reader is optional in the add-on (4.7.5 item 3) |
| The segmenter only for project-space segmentation | M6; the catalog shows it; section 10 for the load on first request |
| The user selects in the UI which models are on; all of it in 0.8.0 | M7; lanes S1, S2 |
| An uploaded model works in the pipeline like any other; the backend converts and reads the task, the user says what it is for | M8; lanes U0 (registry, form, conversion, the phase), S0 (the same residency and pass: one test body for both), S1, S2; phase `uploaded_detector` in RR15's set |
| Issue #507 is not needed any more | 13.2: closed as not planned at the hand-off |
| An Opus review, and a plan Sonnet agents can execute end to end | section 3 (each lane's base, joining commits, reviews); Appendix B part 2 (every blocker and fix of the Opus review) |
| An A6000 for the owner's stack; weighted box fusion later; README and docs by best practice; the round smart, not serial | E3.5; section 10; section 8; section 5 |
| Fable plans, Sonnet builds; the review by a stronger reader | section 3 (Opus reviews of the risky lanes; this plan reviewed twice) |

## 13. The owner's questions: all decided

| Id | Question | Decided (19 Dec) |
|---|---|---|
| Q1 | The name for the server in wire, code and database | **Frame engine, for now**; a model's name is `served_name` (7.1) |
| Q2 | An upgrade with a person's short start list: complete it or stop? | **The upgrade must work.** With lane S0 every model loads on first use, so the list is kept as it is and nothing is refused (4.1.2) |
| Q3 | The prepared-graph and engine caches (lane P1) during the freeze | **Yes** |
| Q4 | If the full model set does not fit 12 GB | **No model leaves the set.** The library ingest set is resident together; if M0 says it does not fit, the reductions of 4.3.3 apply in their order and the owner is told the numbers |
| Q5 | Screenshot sizes (8.5) | **Yes** |
| Q6 | The public roadmap as release themes (8.3) | **Yes** |
| Q7 | Serve before the engines are built | **Not in 0.8.0.** The requirement is that the models work after an install and after an upgrade on every supported card (section 0, 5.4 item 6) |
| Q8 | Push `int/v080` as a backup after the merges of sessions E1a and E1b and after RR15 | **Yes** (every pre-push hook still runs) |
| Q9 | Which issues to close | **Those this work completes**, at the hand-off, each with its evidence (13.2) |
| Q10 | The owner's delete list | **He runs the deletes himself** from Appendix A; the coordinator runs none of them |
| Q11 | A 12 GB card on the `small` profile with OCR loaded at start | **Yes**, and more: the whole library ingest set (4.7.2 M3) |
| Q12 | Model selection, loading by task and uploads as ordinary models: split across releases? | **No split: all in 0.8.0** (4.7) |
| Q13 | Issue #507, the optional CUDA MPS overlay | **Not needed: close as not planned** (13.2) |

### 13.1 Decisions this plan took where the owner's words leave room

He can overturn any of them at the hand-off:
the old default detector stays installed and loads on demand (existing profiles may name it); an upgraded
install follows the new default detector unless a person chose another; the plate add-on is on after an
upgrade when the install holds a supplied plate detector, off on a fresh install; the default embedding family
stays PE-Core; the 24 GB card is proven by its profile and a memory bar on a 48 GB card, because the host has
no 24 GB card; loading the segmenter's model on first request is after 0.8.0 (it is a service of its own tier
already).

**No question is open.** Issue #507 (an optional CUDA MPS overlay) is closed as not planned at the hand-off
(owner, 19 Dec: it is not needed any more; its premise, time slicing between several model-server instances,
does not exist with one engine process). What remains the owner's is not a question of this plan: the word
GO, and for each row of Appendix A whether he runs its delete.

### 13.2 The open issues (20 on 19 Dec): what this plan completes, and the commands

Read with `gh issue view` (read only). Plan 21 section 2.1 holds the earlier triage and the wording of each
closing note; the notes below follow it. A note is public: no private name, no lane code.

| Issue | Asks | Carried by | Evidence check before closing (step E3.6) | Action |
|---|---|---|---|---|
| #510 small GPU profile on a 12 GB card | the live suite and `tests/gpu` pass on a 12 GB card with the small profile; the memory table on the sizing page | V0, F3, S0, R3, D1 | RR15: `py-gpu`, `installs-small`, `acceptance-small`, `vram-budget-small` green; the table is in `docs-site/docs/deployment/gpu-sizing.mdx` | close |
| #498 live check of a real catalog VLM | a labeling pass and a budgeted loop on a catalog model on the final images | the acceptance phases `vlm_switch` and `vlm_live` (built; skipped in RR14 because `OP_R3_VLM_ID` was unset) | RR15's `acceptance` log shows `PASS vlm_live` | close |
| #513 audit evidence items | FE-6 (pager memory), T-6 (a timing test); OS-8 is obsolete (commented) | built in earlier lanes of 0.8.0 | `fe-e2e` green with `frontend/e2e/stubbed/library/test_pager_memory.py` in its JUnit file; the T-6 test of plan 24 found by name (`rg -n "T-6" docs/design/v080_rust/24_repo_quality_plan.md`) and green in `py-offline` | close |
| #497 who changed a revisioned config | a save through each config route stores the actor | built in earlier lanes (the config store keeps the signed-in account) | `rg -l updated_by_user_key tests` names a route-level test and it is green in RR15 | close |
| #490 model sharing names its consumers | a new project starts with no shares; the upgrade keeps effective shares | built in earlier lanes (`model_shares` rows) | the two DB tests of plan 21's card F13 found by name and green in `py-db` | close |
| #509 processing plans P2 to P4 | `/analyze` and core `/ingest` on the plan; legacy flags removed | built in earlier lanes (`REMOVED_SWITCHES`, `src/schemas/ingest.py`) | `py-offline` and `py-live` green; the upgrade notes show the old and the new request | close |
| #84 car-wheel example end to end | train, promote, compare on public COCO; the loop runs from a clean project | F6 (the promote step), tier `example-wheel` | `example-wheel` green through `promote`, `compare`, `infer`; the wheel guide holds the small table | close |
| #512 assist-loop review queue and measured rate | routes with contracts, a live test, numbers in `docs/research/` | the queue and the metrics route are built | **the note of numbers it names (`docs/research/assist_loop_rate.md`) is not in the tree**: close only if the E3 check finds the measured rate in a tracked file | stays open unless found |
| #483 S3-compatible storage | contract tests on both backends, a two-host install, the move of an install | the backend, the S3 tiers and `storage move` are built | `py-live-s3` and `rust-s3` green; a record of the two-host run in a tracked file (`rg -n "two-host" docs docs-site`) | close only if the record exists |
| #507 optional CUDA MPS overlay | its own rule: close when no time-slicing gap remains | nothing: the premise is gone (one engine process, 4.3.1) | none: the owner decided on 19 Dec | close as not planned |
| #506 public benchmark ladders | the 1M ladder and subsets | after the release (section 10) | | stays open |
| #514, #367 | training more model families; a second segmenter backend | later (plan 21) | | stay open |
| #406, #400, #398, #365, #348, #347, #346 | research | none is done (plan 21 section 2.1a) | | stay open |

To run only after RR15 is green and each row's check holds; `<head>` is the head RR15 ran on:

```bash
gh issue close 510 --comment "Verified on a 12 GB card with the 0.8.0 images at <head>: the GPU tests and the acceptance run pass with the small profile, every model of the library set is loaded together, and the per-model memory table is on the sizing page. Closing."
gh issue close 498 --comment "Done: the release acceptance run on the 0.8.0 images at <head> switched to a catalog VLM, labeled public COCO items with it and ran a budgeted assist loop to its end; the budget stop, the recorded states and the lock rule held. Closing."
gh issue close 513 --comment "FE-6 and T-6 are done in 0.8.0 (a memory bar on the long-scroll pager and a deterministic timing for the first-come-first-served test), both green in the release round at <head>; OS-8 was obsolete. Closing."
gh issue close 497 --comment "Done in 0.8.0. A config revision records who saved it: the config store keeps the signed-in account with each revision; automated writes show the system label. A route-level test covers it, green at <head>. Closing."
gh issue close 490 --comment "Done in 0.8.0. Sharing a promoted model names each consumer project; a project created later starts with no shares. Tests cover each rule, green at <head>. Closing."
gh issue close 509 --comment "Done in 0.8.0. /analyze and the core /ingest routes take a processing choice; the legacy request flags are removed with no compatibility period, and the upgrade notes show the old and the new request for each route. Closing."
gh issue close 84 --comment "Done in 0.8.0. The car-wheel example runs end to end from a clean project on a small public COCO subset (labels from the segmenter, a one-class export, a short training run, promotion, comparison on a held-out set, a detection request); the release round runs it at every release, green at <head>. Closing."
# only if the checks of the table hold:
gh issue close 512 --comment "Done in 0.8.0: the review queue, the metrics route and the measured numbers (see docs/research). Closing."
gh issue close 483 --comment "Done in 0.8.0: the S3 backend ships and is tested in the live S3 tiers, an install's local store moves into a bucket with a verify, and a two-host run is recorded. Closing."
# decided by the owner (19 Dec):
gh issue close 507 --reason "not planned" --comment "Closing as not planned: 0.8.0 runs every model in one engine process, so the time slicing between model-server instances this overlay was meant for no longer exists."
```

No new issue is opened for a future feature (owner rule); the feature index of section 8.3 carries them.

## 14. Risks

| Risk | Likelihood | What bounds it |
|---|---|---|
| The model work (S0, S1, U0, S2) is new product surface in the last wave: a route, a settings section, a screen, a changed default detector, a retired switch, a last-use time in the engine | **high** | the owner decided it; each lane is red first and its done commands run on a base that holds what they call; Opus reviews F3, S0, S1 and U0; the same test body runs a built-in and an uploaded detector; the 12 GB walk of 4.7.8 and both acceptance phases run on an A6000 and on the real 12 GB card; one fix pass is in E2's budget; a second one would be a new session, said in the hand-off |
| Changing the default detector moves results that tests or pictures pinned | medium | tests that mean the old detector call it by name and it stays installed; the lane proves the two label sets equal; the hero check (lane H0) recomputes against ground truth; RR15's full set |
| Loading on first use costs seconds at the first photo or the first task switch | medium | the library ingest set is loaded at start on a 12 GB class card and larger; `standard` never unloads on a timer; the leak check's bar 5 counts reloads; the speed run reports the first-photo time |
| The rename (T1) breaks something far from its tests (about 4,000 lines), now on top of the model lanes | medium | the mapping table with the missed families added, the codemod re-run on the merged head, the guard, contract tests on both sides, the migration round trip, the Opus review, the full offline suite of the gate (E1b.5) and every tier of RR15 |
| Five lanes edit the installer script, four the round's shell files | medium | function-level ownership (3.1) and a fixed merge order; lane R2 owns every flag; each lane's done commands work on its own base; R3 and R4 are resumed for one joining commit each; the dry run and the fake-node tests after every merge |
| The scheduler runs more at once and load makes tests red | medium | lane F5 removes the known timing tests; `load.tsv` is read after RR15; the node table can serialize a pair by one edge; a red is fixed in the test, never by the scheduler |
| Eviction thrashes (load, evict, load) on a small card, or two processes evict against each other | low to medium | the `keep` set of a task, the 30 s floor counted from the load too, no remembered state, the typed refusal with `Retry-After`, the leak check's bar 5, the 12 GB track |
| M0 shows the library ingest set does not fit after every reduction | low (the estimate leaves 2.5 GiB) | the order of 4.3.3; the owner sees the table before row 7 |
| An installer re-run that changes card or profile fails on an install that holds data (the card tiers) | medium: never run before | it is the release requirement, so a failure is a release bug with its evidence; found in the first slice, not at the end |
| The seed's map and rejected-region cause is inferred, the 502's is unknown | medium | both are reproduced in the proof wave of session E1a with the logs kept |
| The frozen 0.7.0 snapshot hides a real install problem | low | 0.7.0 is frozen and pinned by digest; the key covers card, driver and arguments; a full 0.7.0 install still runs when the key changes |
| The engine cache serves a wrong engine | low | the cache key is the engine's own digest, the reader's verdict is checked on every hit, a mismatch deletes the entry; `rust-gpu-device` and the stacks prove the engines |
| A quiet GPU window is not agreed in session E3 | medium | the speed and leak tiers refuse to start; the hand-off then says "numbers pending" and nothing else waits |
| Session E1a runs up to 23 lanes at once on a shared host for about 11 hours | medium | lanes run light checks only; the heavy runs (M0, the proof wave, the prewarm) are the coordinator's, in the background; lane sizes are estimates, and a lane that runs long moves its merge, not another lane's base |
| Eviction takes a model the video service or a running job needs | low | a model with a call in flight cannot be unloaded (the engine refuses, `make_room` skips it); a video job loads any model the engine reports missing and asks again (S0 item 6); a train, probe or bake-off job and a conversion hold the card through the sequencer's claim (S0 item 7, U0 item 3) |
| Turning a model off leaves photos without that analysis, and people do not notice | medium | the stage shows as off with its reason in the processing choice and the capabilities; a stored choice is never rewritten; the photo records the analysis as not run, so a reprocess after turning the model on fills it |
| Scope during the freeze | high by the owner's own decision | every product change here has a red or an owner decision behind it (12.2, 12.3); section 10 names what stays out |

## 15. After the hand-off (only on the owner's explicit yes; not part of the four sessions)

1. Merge `int/v080` into `main` with a merge commit; annotated tag `v0.8.0`; `main` merged back.
2. Re-read the dependency alert list (102 alerts on `main` at 0.7.0: 8 critical, 40 high); fix what the release
   still carries or record why not; close the superseded Dependabot pull requests (5 open on 19 Dec).
3. The dated full vulnerability scan of the final images is RR15's (`--scan always`); a changed image is
   scanned again.
4. Push the images; publish the release immediately (no draft) with the notes of lane D4.
5. One install exactly as a new user: from the registry and the published installer, on a clean folder.
6. File the upstream reports the coordinator collected, each on the owner's yes. (The issues of section 13.2
   are closed at the hand-off, step E3.6, as the owner decided.)

## 16. Documents read for this plan

- Triton Inference Server, "Model Management" (explicit model control: "all model load and unload actions must
  be initiated explicitly by using the model control protocol"; a loaded model is unloaded before an updated
  version is loaded), the model repository extension, as linked from `src/clients/engine_control.py`, and
  "Model Configuration" (`instance_group`: "the number of execution instances"; `max_batch_size`).
- NVIDIA TensorRT, "How TensorRT Works": build-phase memory (`setMemoryPoolLimit`, the `kWORKSPACE` limit
  applies at build time only); runtime memory (engine weights, a context's persistent and enqueue memory);
  user-managed device memory (`setDeviceMemoryV2`), one enqueue buffer shared by contexts that do not run
  concurrently. The C++ API reference, `ICudaEngine` (`getDeviceMemorySizeForProfileV2`: "Return the maximum
  device memory required by the context for a profile") and `IExecutionContext`. "Working with Dynamic
  Shapes". "Weight Streaming" (build flag, run-time budget, latency cost).
- CUDA Programming Guide, "Lazy Loading" ("As of CUDA 12.3, lazy loading is enabled by default on all
  platforms").
- The other self-hosted photo app, read 19 Dec 2026: its documentation pages "Hardware-Accelerated Machine
  Learning" (backends; "each GPU must be able to load all models"; no memory figure), "Environment Variables"
  (`MACHINE_LEARNING_MODEL_TTL` 300, `MACHINE_LEARNING_WORKERS` 1, the preload variables), "Requirements" (RAM
  and CPU only), the default configuration file (the default models), and its repository's
  `machine-learning` sources (the ONNX Runtime session options and the batch caps). ONNX Runtime, "CUDA
  Execution Provider" (`gpu_mem_limit`, `arena_extend_strategy`).
- GitHub Docs, "About READMEs" (first thing a visitor sees; relative links and image paths; 500 KiB
  truncation). Docusaurus, "Assets" (three ways to reference an image, hashed assets, themed images).
- gRPC, "Name Resolution" (`unix:path`, `unix:///absolute_path`).
- FastAPI, "Server-Sent Events" (`EventSourceResponse`, the 15 s keep-alive comment; the page says nothing on
  client disconnects, hence lane F4's reading of the source), "Request Forms and Files".
- Docker: `docker compose logs`, `ps`, "Bind mounts", "Back up, restore, or migrate data volumes", Compose
  "Interpolation".
- Keep a Changelog 1.1.0. Bash manual (`wait -n -p`, `EPOCHREALTIME`). GNU coreutils `cp`.
- In the repository: plans 19, 20, 21 (section 2.1, the issues), 22 (uploaded detectors), 29 and 31;
  `scripts/lib/retired_env.sh`; `export/trt/engine_key.py`; `engine/crates/gpu_runtime/src/governor.rs`;
  `engine/crates/frame_engine/src/models/trt/range.rs`, `trunk.rs`, `engine_json.rs`; the engine records of the
  test model repository (private files, figures only).

## Appendix A. The owner's delete list: commands only he runs

Paths are relative to the main checkout's root. Each row: first the listing (nothing is deleted), then the
delete. The coordinator runs none of these. Sizes are of 19 Dec. Nothing on the list is on the network
storage; the one link into it (`artifacts_local/pe_text_export`) is a link only and is not touched. Total if
every row is run: about 15.5 GB now and 9.9 GB more after RR15.

| # | What | Size | Why it can go | Recommendation |
|---|---|---|---|---|
| 1 | generated image sets of an old GPU baseline | 7.7 GB | made from public pins; the result files beside them stay | delete |
| 2 | raw outputs of one research question | 2.3 GB | its summaries are in the research notes | delete after a look at the listing |
| 3 | image copies of a near-duplicate study | 0.85 GB | regenerable from its manifests; the result files stay | delete |
| 4 | old gate, lane and chapter report folders | 2.2 GB | superseded by the round's archive | delete |
| 5 | old screenshot folders, all but the last acceptance set | about 0.4 GB | superseded by RR15's pictures | delete |
| 6 | old gate outputs, sweep logs, UI-acceptance runs | 0.52 GB | superseded | delete |
| 7 | the kept 0.7.0 install | 9.9 GB | the frozen snapshot replaces it | **only after** lane R3's snapshot exists and one round restored from it |
| 8 | the stale work ledger | under 1 MB | two tracked files still cite it by name | keep until the coordinator has removed the two citations |
| 9 | the private research data on memories | 0.36 GB | private evidence | keep |
| 10 | Docker images and volumes | | the published 0.7.0 images are what the upgrade test installs; the local video-engine image is what the speed run uses; the other volumes belong to other projects | listing only; delete nothing before the release |
| 11 | the open Dependabot pull requests | | superseded by the release's own dependency pass | after section 15 step 2 |

```bash
# 1
du -sh artifacts_local/baselines/gpu_b4_1110/data
rm -rf -- artifacts_local/baselines/gpu_b4_1110/data
# 2
du -sh artifacts_local/research/ch10_RQ4/raw; ls artifacts_local/research/ch10_RQ4
rm -rf -- artifacts_local/research/ch10_RQ4/raw
# 3
du -sh artifacts_local/near_dup/fresh_rw4/copies
rm -rf -- artifacts_local/near_dup/fresh_rw4/copies
# 4
du -sh artifacts_local/reports/gates artifacts_local/reports/lanes artifacts_local/reports/ch14
rm -rf -- artifacts_local/reports/gates artifacts_local/reports/lanes artifacts_local/reports/ch14
# 5 (keeps the last acceptance set)
for d in artifacts_local/screens/*/; do [[ $d == */final_e2e_1110/ ]] || echo "$d"; done
for d in artifacts_local/screens/*/; do [[ $d == */final_e2e_1110/ ]] || rm -rf -- "$d"; done
# 6
du -sh artifacts_local/gates artifacts_local/sweeps artifacts_local/ui_acceptance
rm -rf -- artifacts_local/gates artifacts_local/sweeps artifacts_local/ui_acceptance
# 7 (only after the snapshot exists and one round restored from it)
du -sh artifacts_local/rounds/v070-install-kept-2026-12-18
rm -rf -- artifacts_local/rounds/v070-install-kept-2026-12-18
# 10 (listing only)
docker images --format '{{.Repository}}:{{.Tag}}\t{{.Size}}' | sort
docker volume ls
docker images -f dangling=true
# 11 (after section 15 step 2; N is each number the first line prints)
gh pr list --state open --author "app/dependabot"
gh pr close N --delete-branch
# afterwards
df -h .
```

If the kept 0.7.0 install has files a container wrote as root (its `cache` folder), the delete of row 7 stops
with "Permission denied"; then hand the folder back first, without `sudo`:
`docker run --rm --user 0 -v "$PWD/artifacts_local/rounds/v070-install-kept-2026-12-18:/d" --entrypoint chown davidamacey/openprocessor-postgres:0.7.0 -R "$(id -u):$(id -g)" /d`.

No reusable script is lost by these rows: the scripts worth keeping are promoted with tests by lane C1
(section 9.1) before their private copies go, and the coordinator's ledger lists each private tool with
"promoted", "replaced by a tracked tool" or "kept private".

## Appendix B. Changes in this pass (the independent second pass, 19 Dec 2026)

1. **R5's cause corrected.** The 12 GB refusal of RR14 came from a test stack whose engines were sized for a
   48 GB card; shown from the engine records and the two sets of configs. New lane V0; M0 is now one committed
   command of minutes; the first version's lazy-loading measurement is dropped (already the default).
2. **A per-model memory table** (4.3.1) from TensorRT's own figures, a ranked list of reductions with their
   documents (4.3.3), and an honest comparison with the other photo app (4.3.9), whose documentation gives no
   memory figure.
3. **Models by task** (4.7), the owner's decisions of 19 Dec: one detector, one embedding family, the library
   ingest set loaded together, everything else by task, plates as an add-on, a model catalog and a selection
   screen, uploaded detectors as ordinary models. New lanes S0, S1, U0, S2. `OP_MODEL_ON_DEMAND` is retired,
   which removes R2's failure at its root and shrinks lane F1.
4. **Every unverified cause has a short reproduction** (1.4) and session E1 has a proof wave; lane R2's
   capture keeps whole logs, `/ready`, the metrics and every JUnit file, on green teardowns too.
5. **"The models must work"** is the release requirement: the acceptance phase `models_work` and six named
   card-size proofs (5.4 item 6); the 24 GB cells are stated as a profile and a bar on a 48 GB card.
6. **Questions:** all decided (13); one is left (issue #507). Q4, Q7 and Q11 rewritten to the owner's words.
7. **Issues:** the first version named three candidates; the code and plan 21 give ten rows with evidence
   checks and the exact closing commands (13.2). Missed requirements found in the issue bodies and added: the
   round input that turns the real-VLM phases on (#498), `tests/gpu` on the small profile and the table on the
   sizing page (#510).
8. **The rename mapping** gained the names it missed (one wire field and seven code families, about 190
   places); the rename's revision is 0108 behind the new 0107.
9. **Holes closed in the briefs:** a third whole-GiB profile test in the installer (`_profile_for_free_gb`);
   the eviction and idle candidates that left out uploaded and promoted detectors; the expression models
   missing from `plan_models`; the plate reader resident on installs with no plate detector; lane F3's wiring
   moved to one entry point; the docs page ownership; the private Mac build helpers and five more private
   tools that lane C1's table did not name.
10. **Schedule:** totals (first 23 hours in three sessions; corrected in part 2 to about 31 to 32 hours in
    four sessions; a round of about 2.5 to 3 hours), what is
    measured and what is estimated, the seam, the prewarm, what the owner provides before GO (nothing but GO).
11. **Appendix A:** the owner's delete commands, listing first, with sizes; one row removed (the caches it
    named are 5 MB, not gigabytes).

### Part 2: the Opus review of that pass (19 Dec 2026), every blocker and fix resolved

Each point was checked against the code before it was written in.

| Review item | Resolution, and where |
|---|---|
| B1 the engine gives no idle signal | One mechanism: the engine reports a last-use time (the last answered call, or the load when none since) in the statistics field it left empty; lane F3a adds it (Rust, no new metric family), lane F3's `make_room` reads it and nothing else, so "30 s floor" and "no database" both hold (4.3.5 items 2 and 3, 4.3.6) |
| B2 the video service loads its models once | No exclusion list. A model in use cannot be unloaded (the engine refuses, `make_room` skips); the video job's existing retry is widened from the detector to any model the engine reports missing (4.7.4 item 6) |
| B3 the GPU sequencer | It takes every READY model off the card for a claim and puts the start list back; `sequencer_enabled` no longer depends on the retired switch; the old "promoted models are never unloaded" rule is reversed with its reason; a conversion takes a claim too (4.7.4 items 5 and 7, 4.7.7 item 3) |
| B4 the retirement order | `OP_MODEL_ON_DEMAND` is retired in lane S0, in the one commit that removes every writer and reader; lane F1 no longer touches the name (4.7.4 item 3, 4.1) |
| B5 bases | Every brief names its base. S0 starts from F3's commit 1; U0 from the GO head with nothing of S0 or S1; S1 and S2 run in their own session on a head that holds F3, S0 and U0; no joining commit is needed for them (section 3, 4.7.4 to 4.7.7) |
| B6 the plate switches and the stages of a model that is off | One list of models that are off; the privacy switches stay and are joined by a rule; a model that is off removes its stages through the two existing mechanisms (the switches, the family's `built` set); a stored choice is never rewritten; the default change for plates is said and goes to the changelog (4.7.2 M5, 4.7.5 items 3 to 5) |
| FIX-1, FIX-2 | The view removes each config before one is written, copies the tracked config, deletes the backups, checks the filesystem; the wrapper passes `--tag` and `--cache`; the preflight file is not touched; V0's first commit is budgeted at 2 hours (4.3.8) |
| FIX-3 | 3,240 MiB and 2.3 GiB; the M0 rule uses the card's free memory at start (4.3.1, 4.3.3, 4.3.4) |
| FIX-4 | Three callers; `config.sh` and `contracts/` in F3's row; a refused unload is skipped; the sync client's three calls named (4.3.5, 3.1) |
| FIX-5 | One set query in a new repository module, in the scope allow list, with a plan test; bounded; every project's models listed for the administrator (4.7.5 items 1 and 2) |
| FIX-6 | The setting is read once per request and once per job; the plan never names a model that is off, on both paths; a running job finishes with its stages (4.7.5 item 5) |
| FIX-7 | The backend reads the task from the file; the form has the purpose only; "model set" and "task" are two words now (4.7.7 item 2, 4.7.4) |
| FIX-8 | A conversion takes a GPU claim on a home footprint; training already does; the 12 GB walk names both (4.7.7 item 3, 4.7.8) |
| FIX-9 | `models_work` loads and calls every row of the catalog, written once against the catalog, owned by lane U0 (4.7.7 item 4) |
| FIX-10, FIX-11 | One merge order, in 3.1, and section 11 follows it; the shared test files, `config.sh`, the generated files (regenerated by the coordinator after every merge) and the docs pages declared; the models guide moved to D1's last part |
| FIX-12 | A library-only install follows the one rule; its budget is set from M0 (4.7.4 item 4, 4.3.4) |
| FIX-13, FIX-15 | The second M0 run is budgeted; M0 lands at about T0+2.5 h and F3b's effect on S0's merge is stated (4.3.4, 11.1) |
| FIX-14 | Four sessions: E1a 11 h, E1b 10.5 h, E2 5 h, E3 5 h; about 31 to 32 hours in all (11) |
| FIX-16 | The live stack starts at about minute 38 (5.1) |
| FIX-17 | #507 closes as not planned; the plate reader is optional in the add-on (13, 13.2, 4.7.5 item 3) |
| FIX-18 | Gone with B4 |
| Nits | S2 is 5.5 h everywhere; the lane counts agree; the catalog is bounded, not paged, with the reason; the renamed field is `engine_models_dir`; the restricted `.pt` load is cited; the in-memory upload read is listed in section 10 |

Not taken as written, with the reason: the review's B2 asked for a keep set read from the video status; the
code already refuses to unload a model in use and already retries a missing detector, so the smaller change
(widen that retry) keeps one rule for every caller. The review's FIX-14 put E1 at 17 to 18 hours; counted
lane by lane with the bases of B5 it is about 21.5.
