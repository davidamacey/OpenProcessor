# Plan 32: finishing 0.8.0

Status: **plan only, nothing built.** Rewritten 19 Dec 2026 after round RR14 (head `5f7b6cb60f`, verdict FAIL),
against `int/v080` at `a740f7a11f`. Every file, function and line named here was read in that tree; every RR14
root cause was checked against the round's own logs and JUnit files (the coordinator's private archive
`.claude/work/rounds_history/v080-RR14/`) where the archive holds them; where it does not, the row says so. No code, test, Docker, GPU or install was run for this plan.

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
numbers; the owner's stack running on an A6000.

**HARD STOP: no `v0.8.0` tag (not even local), no merge to `main`, no image push, no publish.** Those need the
owner's explicit yes after the hand-off. Section 15 lists what happens then.

A lane brief depends on nothing private: the coordinator's archive, its notes and the host's relay are named
only in coordinator steps.

**How to use this file.** Section 1 is the evidence. Section 2 holds the rules pasted into every lane brief.
Section 3 lists the lanes. Sections 4 to 10 are the lane briefs: a Sonnet agent with no memory of this session
executes a lane from its brief and section 2 alone. Section 11 is the order of work. Section 12 maps every lesson
and every red to its change. Sections 13 and 14 are the owner's questions and the risks.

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
| **Total** | | **410 (6 h 50 min)** | target for a full round: about 2 h 20 min (section 5.1) |

### 1.2 Every red, its verified root cause, and the lane that fixes it

| # | Tier | Red | Root cause (verified against the log and the code) | Lane |
|---|---|---|---|---|
| R1 | acceptance-upgrade | `upgrade_seed` HTTP 422 `share_slug_needs_password` | **Harness.** `scripts/release/acceptance_phases_upgrade.sh:230` posts a share link with `slug` and no `password` to the **0.7.0** install. The rule is not new: v0.7.0 already refuses it (`src/services/sharing/links.py` at tag `v0.7.0`), so no 0.7.0 data holds such a link and the upgrade has nothing to migrate | F1 |
| R2 | acceptance-upgrade | `models READY 3 of 5: waiting for scrfd_10g_bnkps_uint8, arcface_w600k_r50_uint8 (UNAVAILABLE)`, ended by hand after 2,100 s of a 3,600 s wait | **Product, two defects, read in the code [E]; the readiness lines themselves are from the coordinator's notes, the archive holds neither the installer's wait output nor the engine log, so lane F1's first red tests are the proof and the first slice of RR15 captures the real lines (lane R2).** (a) The seed writes a person's `OP_TRITON_PRELOAD` (four models plus three legacy ones, `acceptance_phases_upgrade.sh:35,132`); the upgrade renames it with its value (`scripts/lib/retired_env.sh:75`); `.env` wins over `.install/managed.env`; `docker-compose.yml:172` gives the engine exactly that list; the installer writes `OP_REQUIRED_MODELS` with the face pair (`setup-openprocessor.sh:5189`); on `standard` (`OP_MODEL_ON_DEMAND=false`) nothing ever loads a required model that is not in the list. Nothing checks that the list covers the required models. (b) `/ready` reports such a model `UNAVAILABLE` with no reason and `_api_ready_failed` (`scripts/lib/api_ready.sh:57-66`) treats that as "keep waiting" | F1 |
| R3 | acceptance-upgrade | the acceptance phases after readiness never ran on the upgraded install | consequence of R2 | RR15 |
| R4 | example-wheel | `FAILED step promote: wheel_example is not listed ready by GET /models/` | **Example.** `scripts/examples/wheel_example_live.py:403-408,434-436,489` look for `cfg.model_name`; outside the `default` project the served name is `<slug>__<name>` (`src/config/projects.py:211`) | F6 |
| R5 | py-gpu (12 GB card) | 10 errors + 1 failure, one card-full condition in two shapes: 7 setup errors are `RESOURCE_EXHAUSTED` (`paddleocr_det_trt_uint8 workspace: 1513349200 bytes requested but the device reports 2345074688 free, of which ... 1073741824 must stay free`); the 3 `test_gpu_line_reader` setup errors are `INTERNAL` (`TensorRT createExecutionContext(kUSER_MANAGED) failed: ... weights: 2048 bytes requested ... of which 1513349200 are leased`); `/analyze` answers 500 | **Product.** The first load was 231 MiB short (2,236 MiB free minus the 1,024 MiB reserve leaves 1,212 MiB against the 1,443 MiB asked). Nothing unloads an idle model when an on-demand load is refused (`src/clients/model_residency.py:150-166`). The same governor refusal met while TensorRT creates a context leaves the engine as `INTERNAL`: `over_budget` (`engine/crates/frame_engine/src/repository/native.rs:403-408`) knows only `LoadError::Vram`, and the context call wraps the refusal in a TensorRT call error (`engine/crates/gpu_trt/src/context.rs:97-114`). Also: `/analyze` turns the refusal into a bare 500 (`src/routers/analyze.py:124-128` lets only three error types through), and `footprint_preload small` adds OCR "from 12 GB" by whole GiB (`scripts/lib/footprint.sh:177`), which a 12 GB card (12,206 MiB free) never reaches | F3, F3a |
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
| R16 | fe-live (4 tests), seed check | no `verify_rejected` region, the workspace serves no map | **Seed.** [I] The seed sends library photos the workspace already holds (the workspace step's own `send_to_project` phase ran first), and a duplicate gets no place and is not processed again (`round_seed.py:15-18`). To be proven on a live seed by lane F6 | F6 |
| R17 | fe-live (2 tests), seed check | people list empty in the seed library | **Harness.** The seed folder was built with `"faces": 0`: the input `OP_R3_SEED_FACES` gave no face photo and nothing refuses that (`round_install.sh:66-70`, `round_seed.py:189`) | F6 |
| R18 | fe-live (1 test), seed check | `GET .../ingest_profiles` answers 502 from the front (`engine/crates/op_api/src/forward/mod.rs:185`, "The API did not answer correctly") | **Unknown.** The API log was not kept. Lane F4 reproduces it with the evidence capture of lane R2 | F4 |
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
| Database | F4 (vehicles SQL), T1 (revision 0107) | SQL stays in `src/db/repos/`; the query-plan test of the changed statement (`tests/db/test_vehicle_analyst_plans.py` family) in the DB tier; one Alembic head (`tests/db/test_migrations.py`); the round trip test of 0107 |
| API | F1 (`/ready`), F3 (error mapping), F4, T1 | thin handlers; `make contracts-check`; frontend contract tests (`frontend/src/lib/contract/*`) |
| Python | every Python lane | `ruff`, `mypy`, `bandit` and the ratchets through pre-commit on touched files |
| Rust | F3b, T3 | `cargo fmt`, `clippy`, `test`, `deny` hooks scoped to `^engine/` |
| Svelte | F4, T2, H0 | `npm run check`, vitest, Prettier hook; the page opened in a browser in the test wave |
| Shell | F1, F2, R1 to R4 | `shellcheck`, `shfmt` hooks; every wait bounded and signal based |
| Docker | R1 (build order), F2 | the image audit, smoke and size budgets of `scripts/release/build_and_publish.sh`; Trivy on the final build |

## 3. The lanes

One coding wave, then one test wave. Sizes are agent wall time [I].

| Lane | Branch `lane/...` | Goal in one line | Model, effort | Size | Starts |
|---|---|---|---|---|---|
| F1 | `v8-fix-upgrade-settings` | The upgrade migrates every setting by a table, readiness fails fast naming the gap | Sonnet, high | 5 h | GO |
| F2 | `v8-fix-installer-waits` | Step timings, health waits that stop on a dead container, config files at 0644, no root-owned leftovers | Sonnet, medium | 3 h | GO |
| F3 | `v8-fix-12gb` | A refused on-demand load makes room and retries; the full model set runs on a 12 GB card | Sonnet, high; Opus review | 5 h | GO |
| F3a | `v8-fix-12gb-refusal` | The engine reports every card-full refusal with one status | Sonnet, high | 2 h | GO |
| F3b | `v8-fix-12gb-engine` | Engine-side memory cuts, only if the measurement says so | Sonnet, high; Opus review | 4 h | after M0 |
| F4 | `v8-fix-product-reds` | Vehicles list, video tile, badge, event-stream log, the 502, the two harness lines | Sonnet, high | 4 h | GO |
| F5 | `v8-fix-load-tests` | Four tests made deterministic under host load | Sonnet, medium | 2.5 h | GO |
| F6 | `v8-fix-seed-examples` | Wheel example served name, seed gaps, waiters that cannot spin | Sonnet, high | 4 h | GO |
| R1 | `v8-round-build` | Scan as its own step and only when its inputs change, pinned OS refresh, small timing budget | Sonnet, medium | 2 h | GO |
| R2 | `v8-round-evidence` | Every new round flag, named tier sets, the round's own tier list, known reds skipped, evidence before teardown, cleanup in the round | Sonnet, high | 4 h | GO; merges first of the round lanes |
| R3 | `v8-round-scheduler` | A dependency scheduler, three install tracks, the frozen 0.7.0 snapshot, engine reuse | Sonnet, high; Opus review | 6 h + 0.5 h joining | GO |
| R4 | `v8-round-release-tiers` | Speed runs, leak runs, screenshots and the owner stack as committed round steps | Sonnet, high | 4 h + 0.5 h joining | GO |
| P1 | `v8-speed-engine-cache` | Prepared ONNX and FP16 graphs kept between engine builds | Sonnet, high; Opus review of the key | 4 h | GO |
| L0 | `v8-leak-check` | A bounded memory leak check with pass bars | Sonnet, medium | 3 h | GO |
| T1 | `v8-rename-backend` | The old model server's name leaves wire, code and database (Python side) | Sonnet, high; Opus review | 6 h | GO, after the owner picks the name |
| T2 | `v8-rename-frontend` | The same in the frontend | Sonnet, medium | 2.5 h | T1's commit 2 |
| T3 | `v8-rename-engine` | The same in the Rust engine, dashboards, Docker files | Sonnet, medium | 1.5 h | GO |
| H0 | `v8-hero-boxes` | Box overlay proven right; the README hero made from `/detect` and checked | Sonnet, high | 3.5 h | GO |
| D1 | `v8-docs-text` | Docs site and READMEs say what 0.8.0 does; roadmap and the feature index | Sonnet, medium | 4 h + 1 h after T1 | GO; its last part when T1 has merged |
| D2 | `v8-readme-landing` | The README and the landing page as the front door | Sonnet, high; Opus reviews the copy | 2 h | GO |
| D3 | `v8-docs-shots` | Every screenshot re-shot from the final install and looked at | Sonnet, medium (+ a Sonnet vision review) | 2.5 h | RR15 green |
| D4 | `v8-changelog` | CHANGELOG, release notes, upgrade notes | Sonnet, medium | 2 h draft + 1 h final | GO (draft); final after the speed runs |
| C1 | `v8-repo-cleanup` | Reusable private scripts become committed tooling with tests | Sonnet, medium | 2.5 h | RR15 green |

No Opus lane. Opus reviews: F3 (eviction policy), F3b (if it runs), R3 (scheduler), P1 (cache key), T1 (schemas,
migration, error codes), the README copy.

**Joining.** R3 and R4 are written against the head at GO, where lane R2's flags do not exist yet. Their own
done commands use nothing of R2 (stated in each brief). After R2 has merged, the coordinator resumes the R3
agent and then the R4 agent for one joining commit each on the merged head; the commands of that step are in
the brief too. The docs lanes D1, D2 and D4 start at GO with the names of section 7.3 (the owner's answer to Q1
is known at GO); only D1's last part waits for T1. Haiku: the mechanical file moves of section 9.2 (coordinator's own, not a lane).

### 3.1 Who touches what, and the merge order

| Lane | Files it owns | Shared with | Rule |
|---|---|---|---|
| F1 | `scripts/lib/retired_env.sh`, `scripts/lib/model_groups.sh` (new `preload_cover_required`), `scripts/lib/api_ready.sh` (`_api_ready_failed`, `_api_ready_assess`, `api_ready_wait`), `setup-openprocessor.sh` (only the lines named in 4.1), `src/services/models/model_readiness.py`, `src/services/models/model_wait.py`, `src/routers/health.py`, `src/config/retired_env.py`, `contracts/json/retired_env.json`, `src/config/env_catalog.toml` with its generated `docs-site/docs/configuration/environment-reference.mdx` and `scripts/lib/env_managed_keys.sh` (one row, `OP_READY_STALL_S`), `scripts/release/acceptance_phases_upgrade.sh`, `scripts/release/acceptance_run.sh` (one rule), `scripts/release/env_keyset_diff.py` (new), `tests/installer/test_env_upgrade*.py`, `tests/installer/test_api_ready.py`, `tests/test_model_wait.py`, `tests/release/test_acceptance_upgrade.py` | F2 and F3 (`setup-openprocessor.sh`: other lines), F2 (`api_ready.sh`: other function), F3b (`env_catalog.toml` and its generated files: another row), T1 (`health.py`) | merge order F3, F1, F2; F3b regenerates the catalog outputs on the merged head |
| F2 | `setup-openprocessor.sh` (`log_step`, `run_health`, the summary), `scripts/lib/api_ready.sh` (`wait_http`), `scripts/lib/model_setup.sh` (`retry_step`), `scripts/lib/config.sh`, the uninstall path, new `tests/installer/test_wait_http.py` and `test_install_timings.py` (never `test_api_ready.py`, which is F1's) | F1, F3 | after F1 |
| F3 | `src/clients/model_residency.py`, `src/clients/model_client.py`, `src/clients/engine_control.py`, `src/services/models/idle_unload.py`, `src/services/engine_inference.py`, `src/services/sync_model.py`, `src/routers/analyze.py`, `src/core/error_handlers.py`, `src/schemas/curation/config_common.py`, `scripts/lib/footprint.sh`, `src/config/footprint.py`, `setup-openprocessor.sh` (the two callers of `footprint_env_lines` and the plan line, about lines 2562 and 2587), `config_templates/profiles/small.json`, `tests/clients/**`, `tests/test_footprint_tables.py`, `tests/scripts/test_card_residency.py`, `scripts/test/lib/card_residency.sh` | F1, F2 (`setup-openprocessor.sh`), T1 (renames inside the same files) | before F1 and T1 |
| F3a | `engine/crates/gpu_trt/src/context.rs`, `errors.rs`, `engine/crates/frame_engine/src/repository/native.rs`, `engine/crates/frame_engine/src/models/trt/**` (only where a context is created), their tests | F3b, T3 (comments) | before F3b and T3 |
| F3b | `engine/crates/frame_engine/src/models/trt/range.rs`, `engine/crates/ppocr_rs/src/buckets.rs`, `engine/crates/frame_engine/src/models/config.rs`, `src/config/env_catalog.toml` and its generated files (one row) | F1 (catalog), F3a, T3 (comments) | after F3a and F1, before T3 |
| F4 | `src/db/repos/library_vehicle_reads.py`, `frontend/src/lib/components/library/PhotoTile.svelte`, `frontend/src/lib/components/CropCard.svelte`, new `src/core/stream_disconnect.py` and its mount in `src/app/factory.py` (or the two `requirements` pins), `src/services/library/tiles.py`, `src/domain/video_words.py`, `frontend/e2e/fixtures/live_routes.py`, `scripts/dev/gate_skips.txt`, their tests | T1, T2 | before T1 and T2 |
| F5 | `tests/test_gpu_core_routes_inputs.py`, `tests/gpu/conftest.py`, `tests/curation/test_bulk_ingest_preflight.py`, `tests/test_triton_reconnect.py` (renamed, see 4.5), `tests/live/test_live_derived_files.py` | T1 (the renamed test file) | before T1 |
| F6 | `scripts/examples/wheel_example_live.py`, `scripts/release/acceptance_phases.sh`, `scripts/test/lib/round_seed.py`, `scripts/test/lib/round_seed_workspace.py`, `scripts/validation/ch4_live_api.py`, their tests | T1 (`triton_name` in the example) | before T1 |
| R1 | `scripts/test/lib/round_build.sh` (`build_images`, new `build_scan`, `BUILD_ITEMS`), `round_stacks.sh` (`tier_rust_gpu_device`), `round_preflight.sh`, `scripts/test/test_inputs.env.example`, `scripts/release/build_and_publish.sh` (a scan-only mode) | R3 (`round_build.sh`: `track_build` only; `round_preflight.sh`: new track names) | R2, then R1, then R3 |
| R2 | `scripts/test/round.sh` (**all** argument parsing: `--set`, `--scan`, `--keep`, `--resume-green`, `--snapshot-from`, the named phases; `phase4`, `verdict_args`, `cleanup_notes`, `on_exit`), `round_core.sh` (`tier_run`, `teardown_all`, `register_down`, new `EXTRA_PHASES`), new `lib/round_evidence.sh`, new `lib/round_cleanup.sh`, new `scripts/test/known_red.tsv`, `scripts/test/tiers.py`, `tiers.toml` (`[sets]` only), `scripts/codegen/check_tier_matrix.py`, `scripts/dev/gate_verdict.py` | R1, R3, R4 | **first** of the round lanes |
| R3 | `scripts/test/round.sh` (`PHASE_TRACKS`, `run_phase`, `run_phases`, `wait_detached`, `plan_check`; no argument parsing), `round_core.sh` (`TRACK_PHASE`, `TRACK_CORES`, `DETACHED_TRACKS`, `kill_tracks`, new `NODE_AFTER`), `round_build.sh` (`track_build`), `round_install.sh`, new `lib/v070_snapshot.sh`, `tiers.toml` (`round` and `needs` of install tiers, the three new tiers) | R1, R2, R4 | after R2 and R1; then its joining commit |
| R4 | new `scripts/test/lib/round_release.sh`, new `scripts/release/owner_stack.sh`, new `docker/test/compose.video-service.yml`, `tiers.toml` (new rows only), `docs/releases/RELEASE_CHECKLIST.md`; in its joining commit one `source` line in `round.sh` and its two entries in `EXTRA_PHASES` | R2, R3 (`tiers.toml` rows) | after R3; then its joining commit |
| P1 | `export/trt/build_engines.py`, `export/onnx_cache.py`, `tests/export/test_build_engines.py` | none | any time |
| L0 | new `scripts/bench/leak_check.py`, new `tests/bench/test_leak_check.py` | none | any time |
| T1 | `src/**`, `tests/**` (Python), `scripts/**`, `examples/**`, `contracts/**` | everyone | **last**; its codemod is re-run on the merged head |
| T2 | `frontend/src/**` | F4, H0 | after F4, H0 and T1 |
| T3 | `engine/**` (one metric, comments), `models/**` comments, `docker/**`, `monitoring/**` | F3b | after F3b |
| H0 | overlay components and tests, `scripts/docs/render_detect_hero.py` (new), `scripts/docs/create-workflow-gif.sh`, `scripts/docs/capture_backend_screens.py` | T2 | before T2 |
| D1, D2, D4 | docs (section 8). The root `README.md` and `docs-site/site.config.ts` are D2's alone; `CHANGELOG.md`, `frontend/CHANGELOG.md` `[0.8.0]` and `docs/releases/**` are D4's alone (a fix lane adds its line under `[Unreleased]` of `frontend/CHANGELOG.md` only); everything else is D1's | each other only through links | D2, D4 draft, then D1's last part |
| D3, C1 | section 8.5, section 9 | none | after RR15 |

**Merge order (all `--no-ff`, one at a time, hash checked, the offline guard tests after each):**
P1, L0, F5, F6, F4, F3, F3a, F1, F2, (F3b), T3, H0, R2, R1, R3 (+ joining), R4 (+ joining), D2, D4's draft,
D1's first part, then T1 (codemod re-run, Opus review first), T2, then D1's last part. After each merge: `git worktree remove`, branch delete, `.claude/tmp/<lane>` removed,
`cargo clean` of a Rust lane's target.

## 4. The fix wave: one lane brief per group of reds

### 4.1 Lane F1 `v8-fix-upgrade-settings` (Sonnet, high, 5 h)

**Goal.** An upgrade from 0.7.0 carries every setting by a written rule, leaves the engine loading every model
readiness requires, and a readiness wait that cannot end fails within one poll, naming the gap.

#### 4.1.1 Root causes [E]

- R2a: no code checks that the effective preload list covers the required models. The pieces:
  `RETIRED_RENAMED_ENV` (`scripts/lib/retired_env.sh:73-88`, entry `OP_TRITON_PRELOAD|OP_MODEL_PRELOAD`),
  `migrate_retired_env` (`retired_env.sh:401`, called at `setup-openprocessor.sh:4986`), the write of
  `OP_REQUIRED_MODELS` (`setup-openprocessor.sh:5189`, from `model_setup_required_models`,
  `scripts/lib/model_groups.sh:165`), the compose default (`docker-compose.yml:172`, read by
  `compose_preload_default` in `scripts/lib/compose_files.sh:136`).
- R2b: `on_demand_model_names` (`src/services/models/model_readiness.py:150-159`) returns nothing when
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
| **rename** | same meaning, new name; the value moves under the new name in the file that held it | `RETIRED_RENAMED_ENV` (14 names) | 14 |
| **drop** | configured a part that no longer exists; the line is deleted, nothing is lost | `RETIRED_STRIPPED_ENV` | 32 today, 36 after this lane |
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
| `OP_MODEL_PRELOAD` (was `OP_TRITON_PRELOAD`) | yes | no | **rename + reset** | Renamed as today. Then the reset rule: an installer-computed value (equal in `.env` and `managed.env`, or only in `managed.env`) is dropped from `.env` and computed again for the footprint. A person's value is kept and **completed**: every model of `OP_REQUIRED_MODELS` it lacks is added while `OP_MODEL_ON_DEMAND` is off; the install summary and the log name each added model and why |
| `OP_MODEL_ON_DEMAND`, `OP_MODEL_IDLE_UNLOAD_S`, `OP_MODEL_REPO` (were `OP_TRITON_*`) | when set | no | rename | unchanged rule |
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
4. **The cover check.** New function `preload_cover_required` in `scripts/lib/model_groups.sh` (beside
   `model_setup_required_models`; `footprint.sh` is lane F3's): arguments the effective preload list (the `.env` or `managed.env` value, else
   `compose_preload_default`), the required list and the on-demand switch; prints the required models the list
   lacks. `setup-openprocessor.sh`, directly after line 5189: when on-demand is off and the function prints
   names, a person's list in `.env` gets them appended through `upsert_env_var` (never `env_set`, which would
   move the key), with `log_warn` per model and a line in the install summary; a computed list that lacks one is
   a bug: `die` naming both lists (fail closed). The completion only appends required models; names the
   person listed stay, and a legacy 0.7.0 model the engine cannot load is still taken out and put back by
   `scripts/lib/legacy_models.sh` as today. Tests in `tests/installer/test_env_upgrade.py`:
   `test_a_persons_preload_list_is_completed_with_the_required_models_on_upgrade` (red: the face pair is
   missing), `test_a_computed_preload_list_is_replaced_not_kept`,
   `test_an_on_demand_install_keeps_a_short_preload_list`.
5. **Readiness says why.** `src/services/models/model_readiness.py` `models_not_ready`: new argument
   `preloaded: Collection[str] | None`; a required model that is not READY, not in `on_demand`, not in
   `unloaded_ok`, and not in `preloaded` (when the list is set) is reported with state `NOT_PRELOADED` and the
   reason "not in OP_MODEL_PRELOAD and OP_MODEL_ON_DEMAND is off: the engine will not load it; add it to
   OP_MODEL_PRELOAD or run the installer again". `src/routers/health.py` `_probe_required_models` (line 146)
   passes `model_residency.preloaded_models()`. `scripts/lib/api_ready.sh` `_api_ready_failed`: `NOT_PRELOADED`
   joins `MISSING | MISCONFIGURED`; the same in the job-side wait, `will_not_load`
   (`src/services/models/model_wait.py:147`), with a test in `tests/test_model_wait.py`. Tests: `tests/services/` beside the existing readiness tests
   (`rg -l models_not_ready tests`): `test_a_required_model_outside_the_preload_list_is_not_preloaded`;
   `tests/installer/test_api_ready.py`: `test_a_model_the_engine_will_never_load_fails_the_wait_at_once` (a fake
   `/ready` answering the new state: the wait returns within one step, red today: it waits the bound).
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
   The preload expectations of `carry_env` (`acceptance_phases_upgrade.sh:397-404`) gain: every model of
   `OP_REQUIRED_MODELS` is in the effective preload list. And one rule in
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
**Pending wave run:** `acceptance-upgrade` from the frozen 0.7.0 snapshot reaches `ready` and runs every later
phase. The first slice must also capture what RR14 lost: the installer's readiness lines, `GET /ready`'s body and
the frame engine's log of the upgraded install (lane R2's evidence folder); if they contradict root cause R2,
the coordinator stops and re-reads before any further fix.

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

### 4.3 Lane F3 `v8-fix-12gb`: the full model set on a 12 GB consumer card

#### 4.3.1 Evidence

- RR14 `py-gpu` on the 12 GB card (R5). The harness stack runs the residency an install of that card picks
  (`scripts/test/lib/card_residency.sh`): footprint `small`, `OP_MODEL_ON_DEMAND=true`, preload = detector,
  SCRFD, ArcFace, PE image, PE text. OCR is **not** preloaded although `footprint_preload` says "from 12 GB":
  the test is `((free >= 12))` on whole GiB (`scripts/lib/footprint.sh:177`; the same test at line 155) and the callers pass
  `free_mib / 1024` (`card_residency.sh:36`, `setup-openprocessor.sh:2562`), 11 for a 12 GB card. The GPU
  profile has the same test (`footprint_gpu_profile`, `footprint.sh:149-163`): a 12 GB card gets the profile
  `minimal` (the 8 GB one), never `small`. [E]
- The load was refused by the device check of the engine's governor
  (`engine/crates/gpu_runtime/src/governor.rs:161-166`): `free - pending - headroom >= requested`. Free 2,236
  MiB, headroom `OP_FRAME_ENGINE_VRAM_RESERVE_MIB` 1,024 (a fixed default,
  `engine/crates/frame_engine/src/models/config.rs:208`), requested 1,443 MiB: **231 MiB short.** [M]
- What the OCR detector asks for is the lease of a TensorRT range engine (`RangePlan::lease`,
  `engine/crates/frame_engine/src/models/trt/range.rs:278-282`): one arena sized for the range's largest shape
  and batch, one input buffer, and `max_contexts * 4 MiB` for the execution contexts the caps allow
  (`CONTEXT_BYTES`, `range.rs:80`; `MAX_LAZY_DET = 64` lazy shapes, `engine/crates/ppocr_rs/src/buckets.rs:81`,
  so about 260 MiB of the lease is contexts that mostly never exist). [E]
- The engine never unloads by itself ("the policy lives in Python and calls load and unload",
  `governor.rs:3-6`). The Python policy unloads only on a timer (`run_pass`,
  `src/services/models/idle_unload.py:179`, after `OP_MODEL_IDLE_UNLOAD_S` 300 s). A load that is refused while
  idle models hold the card fails the call (`ensure_loaded`, `src/clients/model_residency.py:150-166`). [E]
- The reserve is not obviously too large: plan 19 section 1.2 measured 1.67 GiB on the card that no gauge names.
  Lowering it without a measurement trades a clear refusal for a driver out-of-memory. [M, plan 19]
- The card held 8.8 of 12 GiB after the tier with at most eight models resident. Which model holds what on this
  card has never been measured (issue #510). [M]

#### 4.3.2 What the official documents offer (read for the pinned versions)

| Source | What it says | Use here |
|---|---|---|
| Triton "Model Management", explicit model control (the protocol the frame engine serves, `src/clients/engine_control.py:3-9`) | after start every load and unload is an explicit request; a loaded model must be unloaded before it is loaded again | the on-demand design is the documented pattern; eviction is the client's job |
| KServe / Triton model repository extension | index `state` and `reason` are free text | `NOT_PRELOADED` (F1) is our own readiness state, not an engine state |
| TensorRT "How TensorRT Works", runtime memory | a context has persistent memory and **enqueue memory**; with `ExecutionContextAllocationStrategy::kUSER_MANAGED` the application supplies the enqueue buffer (`setDeviceMemoryV2`, size from `getDeviceMemorySizeV2`) and "share it between multiple contexts that are not running concurrently" | already used inside one range engine; **F3b option 2**: one enqueue block for the OCR detector and recogniser |
| same page, "bounding runtime memory" | own the enqueue buffer from a capped pool, check headroom before another context, verify with `cudaMemGetInfo`; the `kWORKSPACE` pool limit "applies only at build time" | the governor already does this; capping the builder workspace does **not** lower run-time memory, so the notes' `setMemoryPoolLimit` idea is not a fix |
| same page, CUDA lazy loading | `CUDA_MODULE_LOADING=LAZY` can lower peak GPU and host memory; "measure" | **M0 measures it** (one environment variable, no code) |
| TensorRT "Weight Streaming" | a build flag plus a run-time budget keeps part of the weights on the host; each context needs extra scratch; latency cost | not for 0.8.0: needs engines rebuilt with the flag and a speed study; on the after-0.8.0 list |
| TensorRT "Working with Dynamic Shapes" | enqueue memory is sized for the profile's largest shapes | **F3b option 1**: a smaller largest shape or batch for the `small` footprint shrinks the arena |
| Triton "Rate Limiter" (cited by `governor.rs`) | a request names what it needs and is granted or refused | unchanged |

#### 4.3.3 Decision

On a 12 GB card every default model must load and every workload must run, one after the other, without a
refusal. The order of measures, each only as far as the measurement needs it:

1. **One status for a full card (always; lane F3a).** Every refusal of the governor leaves the engine as
   `RESOURCE_EXHAUSTED`, also the one met while TensorRT creates a context.
   **Make room on refusal (always; lane F3).** When an on-demand load is refused with that status, unload
   idle models the current call does not need, least recently used first, and retry.
2. **Say the truth on a refusal that stands (always; lane F3).** A typed 503 with the engine's figures, never a
   bare 500.
3. **Preload and profile by what the card holds (lane F3 for the units, M0 and the owner for the values).**
   Thresholds in MiB, not whole GiB. Lane F3 changes the unit and keeps today's behaviour (12,288 and 8,192
   MiB). Moving a 12 GB card from the `minimal` profile to `small` (a 10,752 MiB budget on a card with 12,206
   MiB free) and preloading OCR on it are **behaviour changes the owner sees** (Q11): the coordinator applies
   them as one commit after M0, with M0's numbers in the commit body and a row in the upgrade notes.
4. **Shrink what OCR reserves (lane F3b, only if M0's rule says so).** Fewer reserved contexts, a smaller
   ceiling, or one shared enqueue block.

#### 4.3.4 M0: the measurement (coordinator, 45 min of the 12 GB card, at GO while the lanes code)

Book the card over the relay first. Build only the images the GPU harness stack needs with the existing
`scripts/release/build_and_publish.sh --dry-run --only <api, server, frame engine, postgres>` at the GO head
(about 20 min warm), bring the harness stack up exactly as tier `py-gpu` does (`_gpu_stack_up`,
`scripts/test/lib/round_stacks.sh:135`) and record with `scripts/bench/gpu_memory_budget.py --profile-json
config_templates/profiles/small.json` at each point:

1. engine ready (preload only); 2. each on-demand model of the `full` preset loaded alone, then unloaded (its
own bytes: `op_frame_engine_model_device_bytes{model}` and the lease); 3. all of them asked for in the order
`/analyze` needs them (the first refusal and its figures); 4. the same with `CUDA_MODULE_LOADING=LAZY`;
5. 360 s idle.

Output: a per-model table (weights, workspace lease, measured device bytes), the unnamed memory (card used
minus the ledger), written into section 4.3.7 of this file and into `docs-site/docs/deployment/gpu-sizing.mdx`
by lane D1.

**Decision rule, written before the measurement.** Let `S` = the largest sum of device bytes any one call needs
at once (the `keep` set of `/analyze` with every branch on, or of a `full` preset ingest), `U` = the unnamed
memory at point 3, `C` = the card's total.

- `S + U + 512 MiB <= C`: lane F3 alone is enough. `small.json` `vram_budget_mib` becomes point 3's figure rounded
  up to 128; the reserve stays 1,024 unless `U` at point 1 is under 512 MiB for both lazy settings, in which case
  the `small` and `tiny` footprints set `OP_FRAME_ENGINE_VRAM_RESERVE_MIB=768` (a footprint cell, twin in
  `src/config/footprint.py`).
- else F3b, in this order until the rule holds: the detector's reserved lazy contexts 64 to 16 on `small` and
  `tiny` (about 190 MiB); the OCR pair on one enqueue block (the smaller of the two arenas); the OCR detector's
  largest batch halved on `small` (an engine rebuild of that one model, its key already includes the profile,
  `export/trt/engine_key.py`).
- If the rule still fails: the owner is asked (Q4). Nothing is documented as "needs 16 GB" before that.

`CUDA_MODULE_LOADING=LAZY` is adopted for the frame engine (one line in `docker-compose.yml`, the `frame-engine`
service) only if point 4 shows at least 100 MiB less and the tier `rust-gpu-device` stays green in RR15.

#### 4.3.5 Lane F3 brief (Sonnet, high; Opus reviews before merge; 5 h)

**Goal.** A refused on-demand load makes room and retries, on the API path and the worker path; a refusal that
stands is a typed 503; the card thresholds are in MiB; two concurrent loaders never race.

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
     `src/clients/model_client.py:53`) gets the same two arguments with the sync twin.
   - `src/services/models/idle_unload.py`: new `make_room(control, wanted, keep)` beside `run_pass`, reusing
     its parts (`use_from_statistics`, the marker store): candidates are the `BASE_MODELS` (line 57) that are
     READY, not in `keep`, not named by an active region profile (the `protected` rule of `run_pass`), and
     idle for at least 30 s by the later of their last inference and their load time; least recently used
     first; one unload per call through the existing unload path. Unlike `run_pass` (line 196) a **preloaded**
     model is a candidate on an on-demand install; the next call that needs it loads it back.
     Never on an install with on-demand off.
   - The wiring, in services only: `src/services/engine_inference.py` (`plan_models` line 291,
     `process_reloading` line 444, the load at line 526) passes `idle_unload.make_room`;
     `src/services/sync_model.py:23` builds the sync client with the sync twin (`ModelClient` gains the
     constructor argument).
3. **No lock.** A session advisory lock held across a load is ruled out: the opt-in PgBouncer overlay is
   transaction pooling (`deploy/compose/docker-compose.pgbouncer.yml`), where session locks are not valid, and
   `src/db/schema_upgrade.py:76-90` records why a blocking advisory lock held across a wait deadlocks. None is
   needed: the engine already loads one model at a time and refuses a second load of a loading model, and the
   30 s floor (counted from the load time too) means a model one caller just loaded can never be another
   caller's candidate. Two callers that race end READY, or one gets the typed refusal of item 4 with a
   `Retry-After` and comes back. Every eviction reads the engine's index and statistics again; nothing is
   decided from a remembered state. `make_room` touches no database.
4. **A refusal that stands.** When `make_room` returns nothing `ensure_loaded` raises `EngineControlError` with
   the engine's text plus "unloaded: a, b; still short". `src/routers/analyze.py:124`: `RetryExhaustedError` joins
   the tuple that is re-raised, so the handler of `src/core/error_handlers.py:41` answers 503; that handler
   gains a branch for a status containing `RESOURCE_EXHAUSTED` with the typed error `model_memory_full` and a
   `Retry-After` (add the code to the closed error vocabulary in `src/schemas/curation/config_common.py`, run
   `make contracts`). Test: `/analyze` with a fake engine that refuses answers 503 `model_memory_full`, not 500.
5. **A counter.** `op_model_evictions_total{model}` on the API's `/metrics` (the existing Prometheus registry
   in `src/core/metrics.py`), incremented by the services-side `make_room`.
6. **Thresholds in MiB, behaviour unchanged.** `footprint_preload FOOTPRINT FREE_MIB` and
   `footprint_gpu_profile FOOTPRINT FREE_MIB` (`scripts/lib/footprint.sh:149-184`) take MiB and compare with
   named constants (`SMALL_FULL_MIN_MIB=12288`, `SMALL_MIN_MIB=8192`: today's rule to the MiB); their callers
   (`footprint_env_lines`, `card_residency.sh:36`, `setup-openprocessor.sh:2562` and the plan line at 2587) and
   the Python twin `src/config/footprint.py`; `tests/test_footprint_tables.py` keeps them equal. Red test in
   `tests/scripts/test_card_residency.py`: the two constants decide (12,288 MiB preloads OCR and picks
   `small`; 12,206 MiB does neither **today**). The value change is the coordinator's commit after M0 (4.3.3
   item 3), whose test flips the 12,206 MiB case.
7. Tests for 2 to 4 in `tests/clients/test_model_residency_make_room.py` (new; the policy tests beside the
   existing idle-unload tests, `rg -l run_pass tests`), all offline with the fake engine and a fake statistics
   source: a refused load unloads the least recently used idle model and succeeds; a model in `keep`, busy in
   the last 30 s or loaded in the last 30 s is never unloaded; two concurrent callers wanting different models
   never unload each other's fresh load and each ends READY or with the typed refusal; a preloaded model that
   was evicted loads back on its next call, and a run of ingest calls with the detector in `keep` unloads the
   detector zero times; the sync path makes room the same way; nothing to unload raises with the figures;
   on-demand off never evicts; `ensure_loaded` with no `make_room` behaves as today.
   `.venv/bin/python scripts/codegen/check_layering.py` and `tests/tasks/test_no_cuda_import.py` stay green.

**Docs read first.** Triton model management and the model repository extension (links in
`src/clients/engine_control.py:6-8`); PgBouncer "Features" (what transaction pooling does not support);
`prometheus_client` Counter.

**Done when:**
`.venv/bin/python -m pytest tests/clients tests/tasks/test_no_cuda_import.py tests/test_footprint_tables.py tests/scripts/test_card_residency.py -q --no-cov`
and `.venv/bin/python scripts/codegen/check_layering.py` pass and `make contracts-check` is clean. **Pending wave run:** tier `py-gpu` on the 12 GB card (all 97
tests); a new row in `tests/gpu/`: with the `full` set resident, load a model that needs room and assert one
eviction and a READY model; tier `vram-budget-small` (lane R3).

#### 4.3.6 Lane F3a `v8-fix-12gb-refusal` (Sonnet, high, 2 h): one status for a full card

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

**Docs read first.** TensorRT `NvInferRuntime.h`, `IGpuAllocator` and `createExecutionContext`. **Done when:**
`cargo test -p gpu_trt -p frame_engine` (host tests) and `cargo clippy -p gpu_trt -p frame_engine` pass.

#### 4.3.7 Lane F3b `v8-fix-12gb-engine` (conditional; Sonnet, high; Opus review; 4 h)

Only the options M0's rule selects, in its order. Files: `engine/crates/ppocr_rs/src/buckets.rs`
(`MAX_LAZY_DET` becomes a value the session is built with, default 64, read from a new engine setting
`OP_FRAME_ENGINE_OCR_DET_LAZY` in `engine/crates/frame_engine/src/models/config.rs`, a footprint cell and a
row of `src/config/env_catalog.toml`, whose generated files are rendered again on the merged head);
`engine/crates/frame_engine/src/models/trt/range.rs` (`max_contexts`, `lease`); for the shared block
`engine/crates/frame_engine/src/models/trt/device.rs` and `ocr.rs` (one lease of the larger arena, the detector
and recogniser run one after the other on one stream under one guard, as the TensorRT page allows for contexts
that never run at the same time). Tests: a host test that the lease falls by the expected bytes; device leg
(pending wave): OCR lines byte-equal on the public text set before and after. Measured result written here:

| Point | Own MiB | Card MiB | Note |
|---|---|---|---|
| (filled by M0) | | | |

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
5. **The 502 (R18).** Not reproducible from the archive. Steps: read `list_ingest_profiles`
   (`src/routers/curation/ingest_profiles.py:257-287`) and `store.refresh()`; write an offline test that calls
   the route in a workspace whose active profile reference names a profile made by the seed
   (`frontend/e2e/fixtures/live_seeds.py` `INGEST_PROFILE`) and by the acceptance run together; if it fails,
   fix the cause. If it passes, the lane reports "not reproduced offline" and the coordinator's seed check in
   the test wave captures the API log (lane R2's evidence) for a follow-up fix in the same wave. The front is
   right to answer 502 (`forward/mod.rs:161-187`); do not change it.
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
   the workspace holds fails the step.

**Docs read first.** Python `urllib.request` timeouts; the project's own `docs/design/release_acceptance_plan.md`.

**Done when:**
`.venv/bin/python -m pytest tests/scripts/test_wheel_example_dry_run.py tests/scripts/test_round_seed.py tests/release -q --no-cov -k "wheel or seed or cluster or acceptance"`
passes. **Pending wave run:** the first slice of RR15 (`installs-fresh-seed` check with nothing missing,
`example-wheel` through `promote`, `compare`, `infer`).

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
| stack on GPU 1: `py-gpu`, `rust-stack`, `py-export` | 28 | 38 | from minute 110 |
| 12 GB install track on GPU 1: install, `acceptance-small`, `vram-budget-small` | 38 | 85 | new |
| live stack: `py-live`, `py-live-serial` 37, `py-differential`, S3 tiers | 28 | 85 | from minute 110 |
| fresh install track on GPU 2: install 13, `acceptance` 18, seed 15, browser tiers 15, UI prepare 5, `example-wheel` 12, `install-trt` 16 warm, `py-install-cli` 2 | 28 | 125 | serial with the 0.7.0 chain, from minute 152 |
| 0.7.0 track on GPU 0 (after `rust-gpu-device`): restore 6, upgrade 25 warm or 80 cold, key-set check, `acceptance-upgrade` about 25 | 62 | 120 warm, 175 cold | 128 after a 47 minute install |
| UI apply (second call, verdicts written meanwhile), verdict, cleanup | 125 | 135 | 10 |

**RR15 itself: about 3 h** (cold engine and graph caches on the 0.7.0 track, the final scan).
**Every later round: about 2 h 15 to 2 h 45 min.** The spread is honest doubt: the table keeps each tier's RR14
minutes although more now runs at once on 48 cores (RR14 already reached load 55). Two things bound it: the
pinned core sets of nodes that run together never overlap (5.4), and RR15's `load.tsv` and per-tier minutes
are compared with RR14's; a tier more than 25 % slower gets an edge that moves it off the busy window, and the
figure here is replaced by the measured one. What would take it to 2 h and is deliberately after 0.8.0: building
the ten images side by side with `docker buildx bake` (plan 31 A12, about 10 to 15 minutes, touches release
images), and CI on the same commit standing for the CPU tiers (A13, needs a push per round head).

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
   18 tiers, for the record); the sets `release-0.8.0` (section 11.3) and `first-run-paths` (section 11.2) name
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
   first slice of section 11.2 and the rest be one round.
5. **Evidence before teardown (lesson 3).** New `scripts/test/lib/round_evidence.sh`: `register_evidence NAME
   TEXT` beside `register_down` (`round_core.sh:415`); `evidence_collect NAME` writes into
   `<out>/evidence/<name>/`: `docker compose -p <project> ps --format json`; `docker compose -p <project> logs
   --no-color --timestamps --tail 20000` one file per service; the model states (`GET /models/` with the
   round's owner key); the **key names only** of `.env` and `.install/managed.env`; `.install/state.json` and
   the newest `timings-*.tsv`; `nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv`. It runs
   (a) at the end of any tier or stage with a non-zero result that `needs` an install or a harness stack, and
   (b) in `teardown_all` (`round_core.sh:422`) before each recipe, also on an interrupt (`on_exit`,
   `round.sh:390`). Bounded at 120 s per stack. Red test in `test_round_real.py` with a fake `docker`: a red tier
   on a fake stack leaves the files; an interrupt leaves them too.
6. **Cleanup is part of the round (lessons 11 and 14).** New `scripts/test/lib/round_cleanup.sh`, called by
   `phase4` (`round.sh:265`) after the verdict:
   - archive the small evidence (status, load, head, verdict, tier logs, the JUnit of red tiers, UI verdicts,
     `evidence/`) into the folder the input `OP_R3_HISTORY_DIR` names, under the round's folder name;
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

### 5.4 Lane R3 `v8-round-scheduler` (Sonnet, high; Opus reviews the scheduler before merge; 6 h)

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
   `track_inst_v070` (restore or install, key, upgrade through `acceptance-upgrade`, the key-set stage) and
   `track_inst_small` (below). `tiers.toml`: the `round` of each tier names its track; `check_tier_matrix.py`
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
6. **The 12 GB track.** `track_inst_small` on the 12 GB card: `installs-small` (fresh 0.8.0, `--footprint
   auto`, executor `auto`, the round's caches), `acceptance-small` (the acceptance phases `layout`,
   `library_ingest`, `dataset_import` with the `full` preset, one promote), `vram-budget-small`
   (`scripts/bench/gpu_memory_budget.py --profile-json config_templates/profiles/small.json` at the ingest peak;
   exit 3 over budget fails the tier). `needs = ["install:op-r3-small", "gpu:1"]`.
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
`scripts/test/round.sh --dry-run` (every tier) and `--dry-run --only acceptance-upgrade,installs-small` and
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
freeze keeps them out. An idea worth its own plan: the upgrade starts serving on the Rust executor at once and
builds the TensorRT engines afterwards (the `auto` executor already falls back per model); question Q7.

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

### 7.1 The name: candidates for the owner (Q1)

Two different things need a word: **the server** (what loads and runs models) and **a model's name as served**.
The second is `served_name` in every candidate. For the server:

| # | Name for the server | In wire and code | For | Against | Extra rename surface |
|---|---|---|---|---|---|
| A | **frame engine** | `frame_engine_status`, `frame_engine_unavailable` | It is already the name everywhere: the compose service `frame-engine`, the crate `frame_engine`, 49 `OP_FRAME_ENGINE_*` settings, the docs; describes what it does (one decoded frame, every model from it) | "frame" suggests video to a newcomer; photos are the main use | none |
| B | **image engine** (photos) beside the **video engine** | `image_engine_status`; the crate and service renamed `image_engine` / `image-engine` | The user-facing errors already say it (`image_engine_busy`, `image_engine_unavailable`, `src/routers/curation/_derived_send.py:41-42,70-83`); pairs naturally with the existing `video-engine`; plain words | The frame engine also holds the native video path, so the pair blurs later; renames the crate, the service, 49 settings (each a retired-variable entry and an upgrade rule), the metric prefix `op_frame_engine_*` and every dashboard | about 7,250 places in 1,055 files [M] |
| C | **media engine** | `media_engine_*` | one word for photos and video; survives the native video path becoming the default | generic; "media" already names the remux and transcode workers (`MEDIA_GPU_ID`, `media-*-worker`), a real confusion | as B |
| D | neutral wire words, no engine name on the wire: `model_status`, `models_unavailable`, `served_name`; the server keeps the name frame engine in code and docs | `model_*` | the wire never has to be renamed again whatever the server is called; shortest fields | error codes lose the "which part failed" hint; `engine_unavailable` (ingest) already exists and stays | none |
| E | a coined name in the family of Cropwright (for example "Framewright") | brand word | memorable, unique in search | says nothing about what it is; needs a trademark, registry and domain search that this plan did not do; a rename of everything as B | as B |
| F | "imager" / "framer" (the owner's own examples) | `imager_*` | short | reads as a device or a picture-framing tool; no gain over A or B | as B |

**Recommendation: A for the server, with D's rule for model state** (`served_name`, `served_model`; server
state `frame_engine_*`). It costs no new rename, matches the crate names, and the user-facing words "image
engine" stay as display text. B is the honest alternative if the owner wants photo-first words everywhere; it is
a second rename of the size of this one and should then be its own release item. **No name was checked for
trademark or registry availability**; A, B, C, D and F are descriptive phrases, E would need that check.

The rest of this section is written for the recommendation. If the owner picks another server word, the
coordinator replaces `frame_engine` in the mapping below before T1 starts; the lanes do not change.

### 7.2 What stays (the keep list, also the guard's allow list)

The `tritonclient` package (the KServe v2 gRPC client the API uses) and its `np_to_triton_dtype`; the protocol
files `engine/crates/gpu_frame/proto/grpc_service.proto` and `model_config.proto` (upstream protocol); the
`config.pbtxt` text format; the retired-variable lists and their tests; the 0.7.0 upgrade path
(`scripts/release/acceptance_phases_upgrade.sh`, `scripts/lib/retired_env.sh`, `tests/installer/test_env_upgrade*.py`);
every Alembic revision up to 0106 and `tests/db/released_schemas/v0.7.0.sql`; `CHANGELOG.md` sections before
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
| columns `promotions.triton_model_name`, `triton_version`; `model_engines.triton_model_name`; `embedding_model_versions.triton_image_model`, `triton_text_model`; settings key `triton_model_residency` | `served_name`, `served_version`; `served_name`; `image_model`, `text_model`; `model_residency` | revision `0107_served_names` (`src/db/models/training.py:120-166`, `embeddings.py:41-58`, `projects.py:35`) |
| metric `op_frame_engine_triton_call_errors_total` | `op_frame_engine_model_call_errors_total` | `engine/crates/frame_engine/src/metrics.rs`, the golden `metrics_families.json`, `contracts/json/frame_engine_v1.json`, `monitoring/` |
| `TritonModelConfig` | `ServedModels` | `src/config/settings.py` and its uses |
| `TritonClientFactory`, `AsyncTritonDep`, `get_async_triton` | `FrameEngineClientFactory`, `AsyncFrameEngineDep`, `get_async_frame_engine` | `src/core/dependencies.py` |
| `TritonDeadlineError`, `TritonLoadError`, `TritonUnloadError`, `TRITON_CALL_ERRORS` | `FrameEngineDeadlineError`, `ModelLoadError`, `ModelUnloadError`, `MODEL_CALL_ERRORS` | `src/utils/retry.py`, model lifecycle |
| `triton_on_demand`, `ResidencyTriton`, `SequencedTriton`, `TritonTextBackend`, `check_triton_name`, `TRITON_NAME_RE`, `triton_models_dir` | `model_on_demand`, `ResidencyServer`, `SequencedServer`, `FrameEngineTextBackend`, `check_served_name`, `SERVED_NAME_RE`, `model_repo_dir` | `src/config/footprint.py`, `idle_unload.py`, `pe_text_backends.py`, export and promote |

A name the table does not cover: the lane decides by the rule and lists it in its report.

### 7.4 Lane T1 `v8-rename-backend` (Sonnet, high; Opus review; 6 h)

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
3. **Revision 0107** (`src/db/migrations/versions/0107_served_names.py`): `op.alter_column(...,
   new_column_name=...)` for the five columns (PostgreSQL keeps indexes, unique constraints and check
   expressions through a column rename); the settings row key and its check list (`op.f` names, the value list
   frozen inside the revision); the JSON keys in `jobs.params`, `jobs.result` and the bake-off tables
   (`jsonb - old || jsonb_build_object(new, value->old)` where the old key exists; the lane first lists every
   JSON column whose writer used an old key); `downgrade()` reverses all of it. Test
   `tests/db/test_migration_0107_served_names.py`: seed 0106 rows of each kind, upgrade, read through the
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

- **T2 `v8-rename-frontend`** (Sonnet, medium, 2.5 h; from T1's commit 2): `types_models.ts`,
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

### 8.3 Lane D1 `v8-docs-text` (Sonnet, medium, 4 h + 1 h): what the pages say, the roadmap, the feature index

Items 1 to 4 start at GO and use the names of section 7.3. Item 5 is the lane's last part: the coordinator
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
   first section"), an empty 0.8.0 section that lane D4 fills. `gpu-sizing.mdx`: the 12 GB section from M0.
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
   `storage_layout_plan.md`), the 20 open issues (the coordinator hands the lane their numbers and titles and,
   per issue, "done in 0.8.0: close with a note" or "still valid"; the lane writes the rows, the coordinator
   closes issues at publish time), and this plan's section 10. A private draft appears only if the coordinator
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
6. Checks: `.venv/bin/python scripts/docs/check_docs_vs_code.py`; `cd docs-site && npm run build` with the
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
  px wide and a docs page column is narrower, and a high-density screen needs twice the pixels. **Proposal
  (Q5):** capture desktop at a 1280 x 800 viewport with device scale factor 2 (a 2,560 px file shown at up to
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
  7 with the table, the metric), **Upgrade notes**; grouped by area; small fixes grouped, not listed one by one.
  The heading's date (today `2026-12-17`) is left for the tag step to set (section 15); the lane does not
  guess it. `frontend/CHANGELOG.md`: `[Unreleased]` folds into `[0.8.0]`.
- `docs/releases/v0.8.0.md`: highlights mirror the changelog; known limitations gain "newer card generations
  were not tested on hardware" and the measured 12 GB table.
- `docs/releases/upgrade_0.7.0_to_0.8.0.md`: the settings table of lane F1; a row per renamed wire field and
  error code ("change the call"); revision 0107 ("the upgrade moves the data"); the engine build time measured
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

### 9.3 The owner's list (nothing here is deleted without a yes per row)

Regenerable image sets of an old GPU baseline (7.7 GB); raw outputs of one research question (2.3 GB); copies
made for a near-duplicate study (0.85 GB); old gate, lane and chapter report folders (about 2.2 GB); old
screenshot folders except the last acceptance set (0.4 GB); old sweep logs and UI-acceptance runs (0.25 GB);
caches of one cluster-search run (1 to 2 GB); a stale work ledger; the private research data on memories
(kept unless the owner says otherwise); the kept 0.7.0 install (deleted once lane R3's snapshot exists and one
round restored from it); Docker images and volumes not created by a round; the 12 open Dependabot branches
(section 15).

## 10. Not in 0.8.0 (each with its reason; rows of the feature index)

| Item | Reason |
|---|---|
| Weighted box fusion for the face tile merge | Owner: later, for later testing. The current merge is the reference NMS to the bit; the earlier "misses" were FP16 score ties at the threshold (measured in lane c32). A study with WIDER FACE and the official evaluation decides after 0.8.0 |
| Kernel runs on newer card generations | needs hardware this host does not have; the release notes say which cards were tested |
| The vendor letter, the standards-kit items | outside this repository |
| Phone and iOS tiers | paused until everything here works end to end |
| Weight streaming, the upgrade that serves before its engines are built, image builds side by side, CI as the proof of the CPU tiers, the installer items of 5.7, the `vlm` service as a non-root user | each changes behaviour or release images with no red behind it |
| Soak tests, the full published benchmark, re-runs of the comparison stacks | after the release; 0.8.0 publishes preliminary numbers only |

## 11. Order of work

Short single-purpose sessions, each started from the coordinator's hand-off file and ending by updating it.

### 11.1 Session E1: the coding wave (about 10 h of wall time, lanes in parallel)

| Step | What | Clock | Machine |
|---|---|---|---|
| E1.0 | The owner's answers to section 13 (at least Q1). Fill the round inputs: `OP_R3_SEED_FACES` (the public face set), `OP_R3_HISTORY_DIR`, `OP_R3_SCAN_CACHE`, `OP_R3_V070_SNAPSHOT` | T0 | |
| E1.1 | Spawn at once: F1, F2, F3, F3a, F4, F5, F6, R1, R2, R3, R4, P1, L0, T1, T3, H0, D1 (items 1 to 4), D2, D4 (draft): 19 lanes; each gets section 2, its own brief and nothing else | T0 | CPU, light |
| E1.2 | **M0** (section 4.3.4) on the 12 GB card, booked over the host's relay; apply the decision rule; spawn F3b or record "not needed"; report the numbers to the owner (Q11 is answered yes) | T0 to T0+1.5 h | GPU 1 |
| E1.3 | Merge in the order of section 3.1 as lanes report; the offline guard tests after each merge; T2 starts from T1's commit 2 | T0+2 h to T0+7 h | CPU |
| E1.4 | After R2 and R1 merged: merge R3, resume its agent for the joining commit; then the same for R4 | about T0+6.5 h to T0+7.5 h | CPU |
| E1.5 | Opus reviews (F3, R3, P1's keys, T1, F3b if it ran) before their merges; T1's codemod re-run on the merged head; merge T1, T2 | T0+7 h to T0+8 h | |
| E1.6 | D1's last part (the rename wording, the guard's last pending entries) on the merged head; the coordinator's 12 GB value commit (Q11 is yes; it lands only if M0's rule holds) | T0+8 h to T0+9 h | |
| E1.7 | **Merged-tree gate:** the offline suite once (`CLAUDE.md`'s command, `-n 24`), `make contracts-check`, `scripts/test/round.sh --dry-run --set release-0.8.0`, `check_tier_matrix.py`, `check_layering.py`, `.venv/bin/pre-commit run --all-files`, `cd frontend && npm run check && npm run build`, `cd docs-site && npm run build` | T0+9 h to T0+10 h | CPU |
| E1.8 | Cleanup report, hand-off file, the prompt of session E2. Stop | T0+10 h | |

If the session must end sooner, the seam is after E1.3 (every lane merged except T1, T2 and D1's last part):
the hand-off names the lanes still running and E1.4 to E1.8 become a session of their own.

### 11.2 Session E2: one round, RR15 (about 4.5 h with one fix pass)

1. Book GPUs 0, 1 and 2 over the host's relay. `scripts/test/round.sh --preflight --set release-0.8.0`.
2. **The first slice: the paths that ran end to end for the first time in RR14, and every tier that was red**
   (lesson 4): `scripts/test/round.sh --out <RR15> --set first-run-paths` (no scan yet), the set being `py-gpu`
   (the 12 GB stack), `installs-small` with `acceptance-small` and `vram-budget-small`, `acceptance-upgrade`
   (from the snapshot, through readiness and every later phase), `py-live`, and on the fresh install
   `installs-fresh-seed` (the check with nothing missing), `fe-live-writes`, `fe-live`, `example-wheel`. About
   110 minutes; the builds are RR15's own (`py-offline` runs in the gate of E1.7).
3. A red here: its evidence is already in `<RR15>/evidence/`; one fix lane for all reds of the slice (briefed
   like section 4), merged. A new head is a new image tag: the round runs again on a new `--out`, rebuilding
   on the warm build cache (about 17 minutes, RR11's figure), restoring the 0.7.0 snapshot and reusing the
   engine caches; budget 60 to 90 minutes for that pass, once.
4. A green slice continues as the same round on the same `--out`: `scripts/test/round.sh --out <RR15> --set
   release-0.8.0 --scan always --resume-green --keep inst-op-r3-inst`. The build items are kept by their
   markers; only the `scan` item runs now (lane R1), so the final dated scan covers exactly the images the
   slice tested.
5. The UI judge (a Sonnet agent) writes the verdicts while the fresh track finishes; then `--only
   fe-ui-acceptance --ui-stage apply` and `--phase 4`. Verdict, archive, cleanup run by the round.
6. Write RR15's per-step times beside section 5.1's table (the "after" of the speed lanes) and each lane's
   measured saving. Hand-off file, the prompt of session E3. Stop.

### 11.3 RR15's tier set `release-0.8.0`

`py-offline`, `py-db`, `py-db-events`, `precommit`, `release-checks`, `rust-host`, `py-native`, `fe-unit`,
`fe-e2e`, `rust-gpu-device`, `native-parity-real`, `py-gpu`, `rust-stack`, `py-export`, `py-live`,
`py-live-serial`, `py-differential`, `py-image`, `py-live-s3`, `rust-s3`, `acceptance`, `acceptance-upgrade`,
`example-wheel`, `install-trt`, `py-install-cli`, `fe-live`, `fe-live-writes`, `fe-passkeys`,
`fe-ui-acceptance`, `installs-small` with `acceptance-small` and `vram-budget-small`. In no set, with the
reason: the phone tiers `ios-*` and `android-*` (paused), `db-scale` (no query of the scale set changes; lane
T1 confirms the renamed columns are not on its paths), `fe-mutation` (a trend), `py-live-burn` (its feature is
off), `video-engine-ctest` (only comments change there), `py-host-data`, `rust-host-data`, `py-families`
(inputs and code untouched; the coordinator confirms with the tier matrix). `scripts/test/known_red.tsv` is
empty.

### 11.4 Session E3: numbers, pictures, the owner's stack (about 4.5 h)

| Step | What | Machine |
|---|---|---|
| E3.1 | `round.sh --phase shots --out <RR15>` on the kept fresh install; D3 reviews and commits the pictures (vision review) | CPU, browser |
| E3.2 | Ask the host's other sessions for a quiet window over the relay; when they agree: `round.sh --phase speed --out <RR15>` (image speed about 75 min, leak check 20, video 30, 12 GB leak check 15). No number outside an agreed window | GPU 2, GPU 1 |
| E3.3 | D4 final: the speed table, the leak verdict, the 12 GB table, the measured engine build time; D2's placeholders filled; docs checks; merge D3 and D4; C1 spawned and merged | CPU |
| E3.4 | These merges come after RR15. The coordinator lists the images whose build context holds a changed path (`scripts/release/audit_image_files.py`) and rebuilds only those; a tested image that changed gets its tiers again with `--only`, and lane C1's new scripts get their own tests plus `precommit` | CPU |
| E3.5 | The owner's stack: `round.sh --phase owner-stack --out <RR15>` runs `scripts/release/owner_stack.sh` with RR15's bundle on an **A6000** (owner's choice), local images and model cache, its own project name and ports, kept running; then `round.sh --phase cleanup --out <RR15>` | GPU 0 or 2 |
| E3.6 | Section 9.2. Hand-off report: the verdict, the stack's address and where its key is, the speed tables, the leak verdict, the 12 GB table, the round's time against section 5.1, what section 15 needs. **STOP** | |

**Critical path:** T1 (6 h), then D1's last part and the gate, bound session E1; R3 (6 h plus its joining) runs
beside T1; the fresh install track bounds RR15; the quiet window bounds E3. Total from GO: **about 19 hours of
wall time in three sessions**, of which about 3 are the round. This is not shorter than the previous plan's 18
hours: it carries one more fix wave (21 reds), the round lanes and the rename, and it is split so no session
is longer than about 10 hours.

## 12. Traceability

### 12.1 The 15 lessons of RR14

| # | Lesson | The change that carries it | Lane |
|---|---|---|---|
| 1 | Upgrades need a settings migration table | the class table and the generated per-name table (4.1.2), the universe test, the reset class, the key-set check of the two installs | F1, R3 |
| 2 | Every wait fails fast with a reason | `NOT_PRELOADED` in `/ready` and the installer's wait; the stall bound; health waits that stop on a dead container; the seed check; the waiter that cannot spin | F1, F2, F6 |
| 3 | Capture evidence before teardown | `round_evidence.sh`: logs, model states, setting names, state, on every red and before every teardown | R2 |
| 4 | Short real checks of first-run paths before the full round | the tier set `first-run-paths` (every first-run path and every tier that was red), run first with `--resume-green` making it part of RR15 | R2, R3, 11.2 |
| 5 | Do not run a tier with a known open red | `scripts/test/known_red.tsv`, `KNOWN RED` in the verdict, refused on a final round | R2 |
| 6 | The round records its own tier list | `<out>/tiers.txt`, read by a bare `--phase 4`; named sets | R2 |
| 7 | Engine rebuild is the biggest single cost | prepared-graph and engine caches, progress per engine, the round reuses them on the upgrade and builds the two cards' sets side by side, the time documented for users. Builds side by side on **one** card are deferred with the reason (5.7) | P1, R3, D4 |
| 8 | Timing-dependent tests fail under load | four tests rebuilt without timing or fixed ports, proven under load | F5 (and R6 in F3) |
| 9 | The 12 GB card needs a budget, not a fixed reserve | M0's per-model table and decision rule; make room on refusal; thresholds in MiB; the engine cuts if the rule says so; a 12 GB install track with a budget tier | F3, F3b, R3 |
| 10 | Containers write root-owned files | uninstall and the round hand folders back through a container; no `sudo` step | F2, R2 |
| 11 | Rounds pile up images | the round removes earlier rounds' tags at start and its own at the end, keeping what a kept install names | R2 |
| 12 | UI acceptance: preflight the host rule, apply early | the preflight exists (`pf_veth_rule`); the apply stage is the fresh track's last step with the verdicts written meanwhile | R3 |
| 13 | The round's critical paths | the scheduler: a tier starts when its needs are met (the CPU tiers at minute 1, not 70; the stacks when the images exist); three install tracks. `rust-host` stays behind `precommit`: it is off the critical path now | R3 |
| 14 | Cleanup is part of the round | `round_cleanup.sh`: archive, installs, archives, tags, the seed server | R2 |
| 15 | Short single-purpose sessions | section 11: three execution sessions, each from the hand-off file; briefs a Sonnet lane executes alone | this plan |

### 12.2 Every red of RR14

| Red (section 1.2) | Lane | Proven by |
|---|---|---|
| R1, R2, R3 | F1 | `acceptance-upgrade` in the first slice and in RR15 |
| R4 | F6 | `example-wheel` |
| R5 | F3a (the three `INTERNAL` ones), F3, (F3b) | `py-gpu`, `vram-budget-small` |
| R6 | F3 | `py-offline` |
| R7, R8, R9 | F5 | `py-offline`, 20 runs under load |
| R10 | F5 | `py-live` |
| R11, R12, R13, R14, R15, R18, R19, R21 | F4 | `py-db`, `fe-live`, the seed check |
| R16, R17 | F6 (R1 for the preflight) | `installs-fresh-seed`, `fe-live` |
| R20 | F2 | the installer tests; `acceptance` reads the modes |
| `py-offline` 5 | R6 to R9 | |
| `py-gpu` 11 | R5 | |
| `py-live` 1 | R10 | |
| `fe-live` 14 | R11 (2), R12 (2), R13 (1), R14 (1), R15 (1), R16 (4), R17 (2), R18 (1) | |
| `installs-fresh-seed` | R11, R16, R17, R18 | |

## 13. Questions for the owner (each with a recommendation)

| Id | Question | Recommendation | Owner's answer (19 Dec) |
|---|---|---|---|
| Q1 | The name for the server in wire, code and database (section 7.1): A frame engine, B image engine, C media engine, D neutral model words, E a coined name, F imager or framer? | **A, with `served_name` for a model's name.** No new rename, matches the crates; "image engine" stays as display text. B only as its own later item | **OPEN (needed before T1 and D1 start).** Candidates A to F above |
| Q2 | The upgrade completes a person's preload list with the models readiness requires and says so (4.1.2), instead of stopping and asking? | yes: an upgrade must work; the summary names every added model | **Yes** (owner, 19 Dec). The upgrade must work |
| Q3 | The prepared-graph and engine caches (lane P1) are a product change during the freeze. In? | yes: it is the fix for the hour every upgrading user pays, and it changes no result (the keys are digests of every input) | **Yes** (owner, 19 Dec) |
| Q4 | If the full model set still does not fit 12 GB after lane F3 and every option of F3b: ship "`full` runs in two model groups on 12 GB" in 0.8.0, or document `photo_library` as the 12 GB default? | decide on M0's numbers; RR14's shortfall was 231 MiB, so this is unlikely to be needed | **OPEN, leaning two groups.** The owner's rule (Q11) is that a 12 GB card runs ingest and processing with the full set, so the fallback is "two model groups", never a smaller documented default |
| Q5 | Screenshot sizes (8.5): 1280 x 800 at scale 2 and 390 x 844 at scale 3, hero GIF 960 px, renaming every picture file? | yes; the lane measures the rendered widths first and adjusts | **Yes** (owner, 19 Dec) |
| Q6 | The public roadmap as release themes with goals and exit criteria, generated lists from the one feature index, no dates (8.3). The four proposed themes? | yes; edit the theme sentences freely | **Yes** (owner, 19 Dec) |
| Q7 | After 0.8.0: let an upgrade serve on the Rust executor at once and build the TensorRT engines afterwards? | yes as a plan after the release; not now (new install behaviour) | **OPEN, recommendation: after 0.8.0.** What the question is: see 13.1 |
| Q8 | May `int/v080` be pushed again as a backup after session E1's merges and after RR15? | yes to both (each push still runs every pre-push hook) | **Yes** (owner, 19 Dec): after E1's merges and after RR15 |
| Q9 | Which open issues to close as done in 0.8.0: the coordinator proposes a list per issue at session E3 | approve the list then | **OPEN, answered at E3.** The candidate list is in 13.1 |
| Q10 | The rows of section 9.3 | answer per row at the hand-off | **OPEN, per row at the hand-off.** Each row with its recommendation is in 13.1 |
| Q11 | A 12 GB card today gets the 8 GB profile (`minimal`) and no OCR preload, because the rule compares whole GiB. After M0: move it to the `small` profile and preload OCR (4.3.3 item 3)? | yes if M0's rule holds with the `small` budget; it is what "the full model set on a consumer card" means, and it goes into the upgrade notes | **Yes** (owner, 19 Dec: the 12 GB card must be usable for ingest and processing). M0 still has to show that the rule holds with the `small` budget; if it does not, F3b and Q4 apply, not a smaller default |

Already answered and built into this plan: the owner's stack runs on an A6000; the 12 GB goal is the full model
set; weighted box fusion is later; README and docs follow best practice; RR14 documented the errors; the round
must be smart, not serial; the scheduler is argued for now (5.1).

### 13.1 What the open questions mean

- **Q1, the server's name.** One word is needed for "the thing that loads and runs the models" in error codes,
  wire fields and the database. Six candidates (7.1): A frame engine (today's name in the code, the compose
  service and the 49 settings, so no second rename), B image engine, C media engine, D no engine name on the
  wire at all, E a coined brand word, F imager or framer. Whatever is chosen, a model's own name becomes
  `served_name`. A and D cost nothing extra; B, C, E and F are a second rename of about 7,250 places.
- **Q4, if the full set still does not fit 12 GB.** After F3 (evict idle models to make room) and F3b (memory
  cuts), RR14's shortfall of 231 MiB may be gone. If M0 still shows the whole set cannot be resident at once, the
  choices are: (a) the `full` set runs as two model groups on a 12 GB card, swapping groups as work changes, so
  every feature works but a group switch costs a load; (b) document `photo_library` (fewer models) as the 12 GB
  default. The owner's rule that a 12 GB card is usable for ingest and processing points to (a).
- **Q7, serve before the engines are built.** After an upgrade today, the TensorRT engines are rebuilt and
  nothing answers until the hour is over. Lane P1 removes the repeat cost (an engine cache). Q7 asks whether, in a
  later release, an upgraded stack should answer at once on the Rust executor (the `auto` executor already falls
  back per model) while the engines build in the background. It is a new install behaviour, so it is not in 0.8.0.
- **Q9, issues to close.** 19 issues are open and almost all are future features that stay open (the owner's
  rule: no new issues for future features). The only ones 0.8.0 may finish are
  #510 (verify the small GPU profile on a 12 GB card: M0 and RR15's `installs-small` do exactly this) and
  possibly #498 (live check of the VLM path on the final images) and #513 (remaining audit evidence items). The
  coordinator checks each against RR15's evidence at E3 and proposes the list; nothing is closed before the
  owner's yes.
- **Q10, the owner's delete list (9.3).** Each row is data only the owner may delete. Recommendation per row:
  regenerable GPU-baseline image sets, near-duplicate study copies, old report and screenshot folders, old sweep
  logs, cluster-search caches and the stale ledger: delete (all regenerable or already summarized in a plan);
  raw outputs of the one research question: keep until its result is in a plan, then delete; the private memories
  research data: keep; the kept 0.7.0 install: delete only after R3's snapshot exists and one round restored
  from it; Docker images and volumes not made by a round: the owner reviews the list at the hand-off; the 12
  Dependabot branches: close after the alert re-read in section 15.

The owner's standing rule for this release, 19 Dec: **an install and an upgrade from 0.7.0 must work.** Lanes F1,
F2, R3 and the first slice of RR15 (`acceptance-upgrade`, `installs-fresh-seed`) carry it; a red there stops the
round before anything else runs.

## 14. Risks

| Risk | Likelihood | What bounds it |
|---|---|---|
| The rename (T1) breaks something far from its tests (about 4,000 lines) | medium | the mapping table, the codemod re-run on the merged head, the guard, contract tests on both sides, the migration round trip, the Opus review, the full offline suite in E1.5 and every tier of RR15 |
| The scheduler runs more at once and load makes tests red | medium | lane F5 removes the known timing tests; `load.tsv` is read after RR15; the node table can serialize a pair by one edge; a red is fixed in the test, never by the scheduler |
| Four round lanes edit the same shell files | medium | lane R2 owns every flag and merges first; function-level ownership (3.1); each lane's done commands work on its own base; R3 and R4 are resumed for one joining commit each; the dry run and the fake-node tests after every merge |
| Eviction thrashes (load, evict, load) on a small card, or two processes evict against each other | low to medium | the `keep` set, the 30 s floor counted from the load too, no remembered state, the typed refusal with `Retry-After`, the leak check's bar 5, the 12 GB track |
| M0 shows the set does not fit after every option | low | Q4; the release still ships with a clear, typed refusal and the measured table |
| The seed's map and rejected-region cause is inferred, the 502's is unknown | medium | both are in the first slice with evidence capture; one fix pass is in E2's budget |
| The frozen 0.7.0 snapshot hides a real install problem | low | 0.7.0 is frozen and pinned by digest; the key covers card, driver and arguments; a full 0.7.0 install still runs when the key changes |
| The engine cache serves a wrong engine | low | the cache key is the engine's own digest, the reader's verdict is checked on every hit, a mismatch deletes the entry; `rust-gpu-device` and the stacks prove the engines |
| A quiet GPU window is not agreed in session E3 | medium | the speed and leak tiers refuse to start; the hand-off then says "numbers pending" and nothing else waits |
| The docs lanes describe a name the owner changes later | low | Q1 is answered before T1 and D1 start |
| Session E1 runs 19 lanes at once on a shared host | medium | lanes run light checks only; the one heavy run (E1.5) is the coordinator's |
| Scope creep during the freeze | medium | every product change here has a red or an owner decision behind it; section 10 names what stays out |

## 15. After the hand-off (only on the owner's explicit yes; not part of the three sessions)

1. Merge `int/v080` into `main` with a merge commit; annotated tag `v0.8.0`; `main` merged back.
2. Re-read the dependency alert list (102 alerts on `main` at 0.7.0: 8 critical, 40 high); fix what the release
   still carries or record why not; close the 12 superseded Dependabot branches.
3. The dated full vulnerability scan of the final images is RR15's (`--scan always`); a changed image is
   scanned again.
4. Push the images; publish the release immediately (no draft) with the notes of lane D4.
5. One install exactly as a new user: from the registry and the published installer, on a clean folder.
6. Close the issues of Q9 with a note; file the upstream reports the coordinator collected, each on the owner's
   yes.

## 16. Documents read for this plan

- Triton Inference Server, "Model Management" (explicit model control: "all model load and unload actions must
  be initiated explicitly by using the model control protocol"; a loaded model is unloaded before an updated
  version is loaded) and the model repository extension, as linked from `src/clients/engine_control.py`.
- NVIDIA TensorRT, "How TensorRT Works": build-phase memory (`setMemoryPoolLimit`, the `kWORKSPACE` limit
  applies at build time only); runtime memory (engine weights, a context's persistent and enqueue memory);
  `kUSER_MANAGED` with `setDeviceMemoryV2` and `getDeviceMemorySizeV2`, one enqueue buffer shared by contexts
  that do not run concurrently; bounding runtime memory; `CUDA_MODULE_LOADING=LAZY`. "Weight Streaming" (build
  flag, run-time budget, extra scratch per context, latency cost). "Best Practices" (the production checklist:
  cap builder workspace and runtime device memory, track device memory).
- GitHub Docs, "About READMEs" (first thing a visitor sees; relative links and image paths; 500 KiB
  truncation). Docusaurus, "Assets" (three ways to reference an image, hashed assets, themed images).
- gRPC, "Name Resolution" (`unix:path`, `unix:///absolute_path`).
- FastAPI, "Server-Sent Events" (`EventSourceResponse`, the 15 s keep-alive comment; the page says nothing on
  client disconnects, hence lane F4's reading of the source).
- Docker: `docker compose logs`, `ps`, "Bind mounts", "Back up, restore, or migrate data volumes".
- Keep a Changelog 1.1.0. Bash manual (`wait -n -p`, `EPOCHREALTIME`).
- In the repository: plans 19, 20, 29 and 31; `scripts/lib/retired_env.sh`; `export/trt/engine_key.py`;
  `engine/crates/gpu_runtime/src/governor.rs`; `engine/crates/frame_engine/src/models/trt/range.rs`.

