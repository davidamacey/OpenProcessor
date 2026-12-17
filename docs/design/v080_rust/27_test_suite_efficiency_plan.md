# Plan 27: test-suite efficiency (the offline tier and the database tier)

Status: **built and merged on `int/v080` (waves a and b); its timings (C1) come from step R of plan 21.** Written 15 Dec 2026 by lane `v8-test-audit` against `int/v080` at `983fcb65b1`. No test and no code was changed by this lane. Ten fix lanes are carded in section 8 (seven in wave a, three in wave b) and four coordinator steps in section 6. Master plan and order of the release: [21_release_finish_plan.md](21_release_finish_plan.md). The test tiers and the round script: [20_test_integrity_plan.md](20_test_integrity_plan.md). The earlier database speed plan, which this plan continues and corrects with measurements: [../db_test_speed_plan.md](../db_test_speed_plan.md).

Marks: **[M]** measured by this lane on 15 Dec 2026 (one process, host load 11 to 20 unless said); **[J]** read from a JUnit file of an earlier round (a loaded host, older tree: shares are reliable, absolute seconds are not); **[E]** read in the code at `983fcb65b1`; **[P]** this plan's design; **[U]** unknown until the coordinator's quiet-host pass (step C1) or the lane measures it.

## 1. The user's job, what was asked, the targets

An existing detector finds the objects; the user labels them in their own classes, cluster by cluster, and trains a model. The tests are how every lane proves it did not break that. A test pass that takes hours is run less often, runs beside other work, and fails for load reasons, so slow tests cost correctness, not only time.

The owner asked for fast passes with only the tests we need. Today's pass on a loaded host: the offline tier (`py-offline`, 45,797 tests, `-n 16 --dist worksteal`) took 50 minutes; the database tier (`py-db`, 6,994 tests, `-n 12`, seed server) took 86 minutes and the seed cache grew to 130 GB.

| Target (quiet host) | Today | After this plan (section 5) |
|---|---|---|
| Offline tier ≤ 20 min | 50 min loaded; about 25 min expected quiet at `-n 16` [U] | 16 to 19 min at `-n 16` on a host loaded like 13 Dec; less when quiet |
| Database tier ≤ 30 min | 86 min loaded, cache cold | warm 15 to 20 min; cold 22 to 37 min (the low end needs `-n 16` and question OQ-1) |
| Seed cache bounded | 118 GiB of seeds, cap 200 GB, nothing pruned between runs | about 86 GiB working set, cap 110 GB, pruned to near zero between rounds |
| No coverage lost | | every removed or merged test has a ledger row naming the test or hook that keeps its proof (section 7) |

## 2. How it was measured

- **Logs of today's pass:** `.claude/work/round_2026-12-15_g1/offline.log` (with `--durations=25`) and `db.log` (no durations; 36 stack dumps of tests still running after 300 s).
- **JUnit files of earlier rounds** (per-test seconds): offline `.claude/work/round_2026-12-13/T1.xml` (44,923 tests, 21,115 s of test time, run at `-n 24` with the default `load`); database `.claude/work/round_2026-12-13b/T5.xml` (6,555 tests, 40,671 s, `-n 12`, seed server) and `.claude/work/round_2026-12-12/T5.xml` (6,199 tests, 22,661 s, `-n 2`, no seed server).
- **Collection only** at `983fcb65b1`: 46,040 offline tests in 2,784 files; 7,042 `db` tests in 949 files; `--setup-plan -m db` for the fixtures of every database test.
- **Small timed runs**, one file at a time, with a timeout: one schema file, one route file, two installer files, eight converter tests, one profiled collection, one installer run under `strace -f`.
- **The seed server**, read only: `fixtures.seed_server status` and `SELECT` on its registry.
- Nothing was deleted and no full suite was run. Scratch stayed in `.claude/tmp/` of the lane's worktree.

The seconds marked [J] come from loaded hosts. They rank the causes; they do not predict the quiet-host time. Step C1 gives the real base before any lane's gain is claimed.

## 3. Official pages relied on

- pytest-xdist, "Running tests across multiple CPUs" (<https://pytest-xdist.readthedocs.io/en/stable/distribution.html>): `--dist worksteal`: "Initially, tests are distributed evenly among all available workers. When a worker completes most of its assigned tests ... an attempt is made to reassign ('steal') a portion of tests from some other worker's queue"; it "should handle tests with significantly differing duration better". `--dist loadfile`: "Tests are grouped by their containing file ... This guarantees that all tests in a file run in the same worker". `--dist loadgroup`: "Tests are grouped by the `xdist_group` mark".
- pytest-xdist, "How-tos" (<https://pytest-xdist.readthedocs.io/en/stable/how-to.html>): "each worker process will perform its own collection and execute a subset of all tests"; "Making session-scoped fixtures execute only once" (a file lock and `tmp_path_factory.getbasetemp().parent`); the `PYTEST_XDIST_WORKER` variable.
- pytest, "How to use fixtures", scope (<https://docs.pytest.org/en/stable/how-to/fixtures.html#scope-sharing-fixtures-across-classes-modules-packages-or-session>): "Fixtures requiring network access depend on connectivity and are usually time-expensive to create"; a `module` or `session` scope creates the fixture once for the tests that share it.
- pytest, "Profiling test execution duration" (`--durations`, `--durations-min`, <https://docs.pytest.org/en/stable/how-to/usage.html#profiling-test-execution-duration>) and "Creating JUnitXML format files" (`junit_duration_report`, <https://docs.pytest.org/en/stable/how-to/output.html#creating-junitxml-format-files>).
- pytest-split (<https://github.com/jerry-git/pytest-split>): `--store-durations`, `--durations-path`; the format `tests/fixtures/db_xdist_grouping.py` reads.
- FastAPI, "Testing Dependencies with Overrides" (<https://fastapi.tiangolo.com/advanced/testing-dependencies/>): `app.dependency_overrides` "is a simple `dict`"; "you can reset your overrides (remove them) by setting `app.dependency_overrides` to be an empty `dict`".
- PostgreSQL 18, "Write Ahead Log" settings (<https://www.postgresql.org/docs/18/runtime-config-wal.html>): `fsync`: "it is only advisable to turn off `fsync` if you can easily recreate your entire database from external data"; safe examples include "a read-only database clone which gets recreated frequently and is not used for failover". `synchronous_commit = off` "does not create any risk of database inconsistency".
- PostgreSQL 18, `CREATE DATABASE` (<https://www.postgresql.org/docs/18/sql-createdatabase.html>): a database is copied from a template of the same server; `STRATEGY FILE_COPY` and `WAL_LOG`.
- pre-commit, "Temporarily disabling hooks" (`SKIP`, <https://pre-commit.com/#temporarily-disabling-hooks>).

## 4. Findings

### 4.1 Offline tier: where the time is

[J] 13 Dec: 21,115 s of test time. 3,308 tests of one second or more hold 19,285 s (91%); 864 tests of five seconds or more hold 13,280 s (63%). The other 41,600 tests are 9% of the time.

| Folder | Seconds [J] | Share | Tests |
|---|---|---|---|
| `tests/installer` | 8,077 | 38% | 1,677 |
| `tests/curation` | 4,839 | 23% | 7,629 |
| `tests/*.py` (root) | 1,691 | 8% | 3,487 |
| `tests/auth` | 1,470 | 7% | 807 |
| `tests/export` | 903 | 4% | 995 |
| `tests/compose`, `tests/scripts`, `tests/library`, `tests/domain`, `tests/release`, `tests/codegen` | 651, 603, 481, 378, 320, 301 | 13% | |

| Id | Evidence | Cause | Fix (lane) |
|---|---|---|---|
| O1 | [M] one run of `setup-openprocessor.sh` under the test shims takes 10.4 to 12.2 s and starts 3,959 processes (`strace -f`: `awk` 444, `chmod` 330, `dirname` 313, `mv` 306, `mkdir` 197, `cp` 175, `mktemp` 132). [M] the 16 tests of `test_upgrade_resume.py` and `test_tls_dir.py` took 474 s alone (25 to 43 s each: two to four installer runs per test). [J] 430 installer tests of 5 s or more hold 7,708 of the folder's 8,077 s. [E] `install(shimmed, ...)` is called at 179 places, in most tests as the first step; the session fixture `installed` of `tests/installer/conftest.py` (one install, never started, copied per test) already exists and one test file uses it | The same first install is run again by every test that needs an installed directory | a snapshot of the finished install, built once per run and copied per test (T3) |
| O2 | [M] `tests/curation/test_classes_router.py`: 42 tests, 98 s, 2.5 to 2.7 s in the call of each. Profile of 27 of them: 88 of 101 s inside `fastapi/routing.py` `_populate_api_route_state`, 18,360 calls (680 routes per test), on the first request to a new app. [E] 129 test files and 10 helper files build a new `FastAPI()` per test through `mount_curation_routers` or `curation_test_app` (`tests/_curation_app.py`); 105 of the test files are in `tests/curation`. [J] those files: 1,474 tests, 2,916 s | FastAPI 0.165 builds the state of every route of an app at its first request; a new app per test pays it per test | one built app per worker, its overrides reset per test (T1) |
| O3 | [E] `tests/auth/conftest.py` `client`: `TestClient(create_app())` per test; 22 more files outside `tests/auth` call `create_app()` per test. [J] `tests/auth`: 807 tests, 1,470 s (1.8 s a test); the 22 files: 307 tests, 319 s | the same first-request cost on the full app [U: the lane profiles one file first] | one app per worker where the test changes no setting the app reads when built (T2) |
| O4 | [M] one AST parse of `src` and `scripts` (3,745 files): 5.9 s; reading the same files and testing a substring: 0.33 s. [E] 56 test files outside `tests/installer` and `tests/codegen` walk the tree and call `ast.parse`; `tests/test_vlm_construction_sites.py` parses the whole tree once per test and twice in one test. [J] those 56 files: 1,690 s; the worst: `test_vlm_construction_sites.py` 203 s for 5 tests, `tests/projects/test_no_frozen_project_config.py` 94 s, `tests/curation/test_no_capture_reader_pool.py` 80 s, `tests/library/test_library_photo_writers.py` 80 s. Commit `4d5167eb78` fixed two such scans today (23 s and 14 s to 1.4 s) | every guard parses the tree again, and parses files that cannot match | one cached index per worker and a substring filter before the parse (T4) |
| O5 | [J] seven tests run a whole-repo checker that a pre-commit hook also runs on every file in the `precommit` tier: `tests/codegen/test_check_frontend_complexity.py::test_the_committed_baseline_matches_the_tree` (95 s; 295 s today), `test_check_vulture.py::test_the_real_repo_passes` (40 s), `test_check_parity_ledger.py::test_the_committed_ledger_directory_is_valid` (33 s), `test_check_layering.py::test_the_real_repo_passes` (21 s), `test_file_locks_zero.py::test_the_real_tree_passes` (20 s), `test_check_process_state.py::test_the_real_tree_passes_with_the_committed_baseline` (11 s), `test_check_rls_leakproof.py::test_the_real_tree_passes_with_the_committed_baseline` (4 s): 224 s | the same check twice per round and per CI run | delete the seven twins with a ledger row that names the hook (T5, question OQ-2) |
| O6 | [E] `tests/curation/test_vlm_dns_pin.py::test_the_selection_routes_answer_promptly_with_dns_failing` starts a second pytest over `test_vlm_selection_paths.py`, once per mode. [J] 105 and 97 s; 168 and 169 s today. Other tests that start pytest again: `tests/test_db_marker_policy.py` (32 s, collects `tests/db`), `tests/test_order_pollution_regression.py`, `tests/test_timeout_budgets.py`, `tests/test_db_xdist_grouping.py` | each nested run imports the whole test configuration (about 20 s of CPU) | one nested run that covers both modes (T5) |
| O7 | [M] eight converter tests: 78.6 s wall and 239 s of CPU with default threads; 71.5 s and 161 s with `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` at 1. [E] nothing in the harness caps the threads; 51 test files import torch, onnxruntime or ultralytics. Today `test_legacy_onnx_export_converts_and_verifies_against_onnx_runtime[yolov5u-p6]` took 400 s (27 s on 13 Dec) | 16 workers each start a thread per core | cap the numeric libraries at one thread per worker (T5) |
| O8 | [M] collection takes 155 to 195 s in each process, so in every xdist worker (xdist how-to: each worker collects). 48 s of it is the fixture closure of 33,386 test functions: 38 fixtures are set up per test, 27 of them function-scoped autouse fixtures of `tests/conftest.py`. [M] 1,960 pure schema tests run in 22.5 s, about 8 ms of fixed cost a test | a fixed 3 to 3.5 minutes per run, and about 6 minutes of worker time for the per-test cost | not carded: section 12 |
| O9 | [J] `tests/curation/test_item_filter_routes.py::test_openapi_declares_the_shared_filter_on_the_route`: 8 cases, 111 s. [E] its fixture `served_openapi` is module-scoped and builds a new app and its OpenAPI document | under xdist each worker that receives one of the cases builds the app and the document again [U] | the shared app, and the document cached per process (T1, step 4) |

### 4.2 Database tier: where the time is

[J] 13 Dec (second round): 40,671 s of test time in 6,555 tests; 177 tests of a minute or more hold 29,351 s (72%). `tests/db` holds 35,143 s (86%). The run packed its 12 workers well (the work divided by 12 is 92% of the 3,693 s of wall time), so the tier is slow because of the amount of work, not because of idle workers.

| Id | Evidence | Cause | Fix |
|---|---|---|---|
| B1 | [J] the same 102 seeded modules cost 10,778 s on 12 Dec (no seed server: each worker builds in its own PostgreSQL with data in RAM and `fsync` off, `-n 2`) and 27,567 s on 13 Dec (seed server, cache cold, `-n 12`). The other files did not change (11,884 s and 10,846 s). [M] today all but one of the 36 dumps of tests past 300 s are inside a seed build, a seed copy or the wait for a peer's build | a cold build on the seed server costs about 2.6 times a build without it: the server is one durable PostgreSQL on disk (`fsync=on`, `full_page_writes=on`, `shared_buffers=512MB`, `docker/test/compose.seed.yml`) that twelve builders share | steps C2 and question OQ-1; D1 |
| B2 | [E] `SEED_MAX_AGE` is 6 hours (`tests/fixtures/seed_policy.py`). The rounds of 13 Dec ended at 12:38 and began at 19:29; today's began on an empty server. [M] the registry holds two base keys from one day (a migration merged between two runs) | every round so far ran cold: the cache has only helped a re-run within the same six hours and the same schema | fewer and cheaper builds (D2 to D4, C2); question OQ-3 for the age |
| B3 | [E] 129 `Seed(...)` declarations; the recipe id is the recipe function's module and name (`seed_cache.py` `Seed.recipe_id`), so a module that wraps a shared builder in its own `_seed` gets its own cached database. 14 modules are only `return search_world_seed(conn)`, 7 are only `return seed_video_world(conn)`, 2 are only `seed_library_query(conn)`. [M] registry: 8 video databases of 2.87 to 2.93 GiB and 14 search-world databases of 1.01 GiB. [J] the slowest test of each (the build): 3,964 s for 6 video modules (274 to 771 s each), 1,891 s for 10 search-world modules. Precedent for sharing: `tests/db/_site_world.py` `item_world_seed` and `tests/db/_site_plan.py` `LIBRARY_SEED`, used by 52 files | the same world is built and stored once per module that reads it | one `Seed` per world, imported (D2) |
| B4 | [E] 34 more seeded modules call a shared builder (`search_world_seed`, `seed_video_world`, `seed_people`, `seed_library_query`, `seed_library_photos`, `seed_library_organise`, `seed_plan_world`, `seed_gallery`, `seed_library`) and then add rows of their own (for example `tests/db/test_video_reanalysis_plans.py`: the video world, one `INSERT`, one `VACUUM`). [J] their builds: 8,057 s. 22 slow plan files have no recipe at all and build `seed_library_query` (9 files), `seed_library` (10), `seed_people` (1) or a world of their own (2) in a module fixture in every run: 2,674 s | six worlds are built about 75 times per run | a recipe that starts from another recipe's cached database (D1), then the modules (D3, D4) |
| B5 | [J] `tests/db/test_kept_originals_plans.py`: 6 cases, 420 s (each case seeds; named in `db_test_speed_plan.md` section 2.2 and still open); `tests/db/test_sidecar_marks_plans.py`: 2 tests, 400 s | a seed per test | D4 |
| B6 | [J] long tests that are not seeds: `tests/library/test_albums.py` (352 s), `tests/db/test_sum_timeline_group_by.py` (224 s), `tests/db/test_tallies_property.py` (218 s), `tests/records/test_operation_retention.py` (183 s), `tests/curation/test_assist_loop_kill_resume.py` (181 s), `tests/db/test_today_pick.py` (140 s), `tests/db/test_library_advanced_folds.py` (115 s), `tests/db/repos/test_storage_apply.py` (114 s); `tests/curation/cross_project_leak/test_every_scoped_route_sweep.py` ran past 300 s today | a thousand acts and a recount; every scoped route against two projects | kept as they are: they are the proof of the folds and of isolation, and one file of five minutes does not set the floor of a 15 minute tier |
| B7 | [J] database tests outside `tests/db` that go through a route: `tests/curation` 1,247 s for 437 tests, `tests/projects` 818 s for 321, `tests/library` 1,661 s for 1,049 | partly finding O2 (8 files of `tests/db`, 4 of `tests/projects`, 3 of `tests/library` are on T1's list) [U] | T1 |

### 4.3 The seed cache on disk

[M] 15 Dec, after one run: 126 entries, 117.8 GiB, built between 06:40 and 08:38 UTC; two base databases of 25 MB; 11 GB of WAL; no copy and no build left over. The folder is 130 GB.

- **It is not stale seeds of old schemas.** The 126 entries belong to 122 recipes; four entries are second and third builds of two recipes, from a second base or a changed recipe file. The 118 GiB is the working set of one run: 126 seeds at 0.93 GiB on average.
- **Nothing prunes it between runs.** Eviction runs once, at the first seeded module of the next run (`SeedCache._start`). Six hours after a run every entry is too old to be used, and the 118 GiB stays on the disk until the next run drops it and builds it again.
- **The cap is provisional.** `DEFAULT_CACHE_GB = 200.0` "is above any working set, so the cache evicts by age only" (`tests/fixtures/seed_cache.py`). Two bases inside six hours can hold twice the working set before the cap acts; with 32 GB of WAL allowed (`max_wal_size`) and twelve copies in flight the worst case today is about 270 GB.
- **A quarter of it is duplicates** (B3): 6 of the 7 identical video databases, 13 of the 14 search-world databases and one library database, 32 GiB.

Bound after this plan [P]: the working set falls to about 86 GiB (D2); the cap becomes 1.25 times the measured working set, about 110 GB (D1, from C1's size log); `make test-seed-prune` drops every entry that is past the age limit or belongs to a base no current checkout migrates to, then checkpoints so the WAL is recycled (D1); the coordinator's cleanup calls it after each round. Worst case during a run: 110 GB + 32 GB of WAL + copies in flight (12 workers, 3 GiB at most each). Between rounds: the WAL and the two 25 MB bases.

### 4.4 Distribution under xdist

| Id | Evidence | What is wrong | Fix |
|---|---|---|---|
| X1 | [E] `scripts/test/lib/round_host.sh` `tier_py_offline` runs `-n 16` with no `--dist`; `make test` passes `--dist worksteal`. CONTRIBUTING.md, "Parallel runs": with the default `load` "the installer folder ended up on two workers while the other fourteen were idle; one run took 86 minutes" | the round runs the offline tier in the mode the project measured as twice as slow | `--dist worksteal` in the tier function (T5) |
| X2 | [E] `tests/fixtures/db_xdist_grouping.py` turns xdist's reorder off and sorts files by `.test_durations_db`; "without the durations file the order is unchanged". No such file is tracked (`git ls-files '.test_durations*'` prints `.test_durations` only). [M] today seven of the last ten 300 s dumps (62 to 66% of the run) are the video world, being built by seven workers at once | files run in collection order, so the heaviest seeds start late and together | C1 stores the file; D1 orders one file per recipe first |
| X3 | [E] `tier_py_db` runs `-n 8`; `make test-db` runs `DB_WORKERS` (12) | the round uses fewer workers than the documented run | one variable, default 12 (T5) |
| X4 | [E] `.test_durations` (the file CI's four offline shards balance on) is from 11 Dec and lists tests that no longer exist | uneven CI shards | C1 stores it again and runs `scripts/dev/prune_test_durations.py` |

### 4.5 Duplicate and overlapping tests

- **Whole-repo checker twins:** finding O5, seven tests.
- **The same world built per module:** findings B3 and B4. This is the large duplicate of the suite, and it is duplicate setup, not duplicate proof: every test stays.
- **Byte-identical test bodies in different files** [M: AST comparison]: 34 groups, 106 tests (for example `test_each_new_project_table_is_closed_by_forced_row_level_security` in five `tests/storage/test_*_schema_offline.py` files, `test_an_unknown_field_is_refused` in ten `tests/schemas/test_*_wire.py` files). Each copy runs over its own module's table list, so each proves a different table. They cost milliseconds. Not a speed finding; folding the copies into shared helpers is a tidy-up for plan 24, not carded here.
- **Plan tests do not overlap** [M]: of 519 statement names the plan tests under `tests/db` reference, 16 are referenced by two files.
- **Offline schema tests and database schema tests** (`tests/storage/test_library9_schema_offline.py` and `tests/db/test_library9_schema.py`) check the same tables twice by design: once from the migration's text with no Docker, once in the real catalog. Kept.

### 4.6 Parametrizations

Wide parametrizations are not where the time is. [J] offline: 46 test functions with 50 cases or more hold 6,857 tests and 162 s (0.8% of the tier). The cost is in a few functions whose every case is expensive:

| Function | Cases | Seconds [J] | Why, and the fix |
|---|---|---|---|
| `tests/db/test_kept_originals_plans.py::test_h4_...` | 6 | 420 | a seed per case (B5, D4) |
| `tests/export/test_yolo_converter.py::test_planted_wrong_segment_or_pose_tensor_fails_the_numeric_check` | 24 | 146 | a full conversion per planted tensor; kept (each case is a different tensor of a different head), cheaper under O7 |
| `tests/curation/test_item_filter_routes.py::test_openapi_declares_the_shared_filter_on_the_route` | 8 | 111 | O9 (T1) |
| `tests/installer/test_cli_network.py::test_lan_address_must_be_a_lan_address_of_this_computer`, `::test_unknown_usage_exits_2_and_runs_nothing` | 6, 6 | 98, 72 | an install per case (O1, T3) |
| six `test_each_*_statement_uses_its_index...` functions of `tests/db` (20 to 34 cases) | 142 | 1,324 | the first case carries the module's seed build (B3, B4); the cases themselves are one `EXPLAIN` each |

No case is cut by this plan.

### 4.7 Database-marked tests that need no database

[M] `--setup-plan -m db`: 152 of the 7,042 tests have no PostgreSQL fixture in their closure. 81 of them are the ten `tests/curation/dataset_import` files, which take their database through `request.getfixturevalue('import_database')` (`tests/curation/dataset_import/conftest.py`), so they do use one. About 70 remain: whole files (`tests/db/test_seed_cache.py` 12 tests, `test_engine_binding.py` 7, `test_connect_timeout.py` 4, `test_seeded_project.py` 3, `test_fixture_policy.py` 2, `test_no_direct_scope_settings.py` 2, `test_models_import_light.py` 1, `tests/auth/test_rate_limits_valkey.py` 1, which starts a Valkey container) and single static tests inside database modules. [J] together under 200 s, less than 1% of the tier, and a worker starts its PostgreSQL only at its first test that asks for it. The marker policy (`tests/fixtures/db_marker_policy.py`) puts every test under `tests/db` in the tier on purpose. **No action:** moving them saves nothing measurable.

### 4.8 Tests of code that no longer exists

- Every test file imports at `983fcb65b1` (46,040 collected, no error). Today's 12 collection errors were a helper name (`_fakes`) that two folders both defined, fixed before this lane started.
- `tests/db/test_records_site_plans.py` pins the query plan of `list_holdout_freezes`, a statement no route or task runs (finding H2 below): a plan test of a statement the product never executes.
- `tests/curation/test_metrics.py` increments `OP_WORKER_SKIP_HUMAN_WON` itself; the whitelist line says "nothing in the workers does" (`scripts/codegen/vulture_whitelist.py`). The same file lists six more metrics that "nothing increments". These belong to plan 26's dead-code lanes, not to a speed lane; listed here so they are not lost.
- `tests/opensearch/` holds one live test, `test_db_migrate_catalog_sync.py`, about the embedding catalog; the product has no search service. The folder name is wrong, the test is needed: it moves to `tests/embedding_spaces/` (T6).
- `tests/_msearch_fake.py` fakes a multi-search call and has one user, `tests/curation/test_review_tabs_text_filter.py` [U: T6 reads whether `tab_filters` still has a caller that sends such a request; if not, the fake and that part of the test go with a ledger row].
- The 41 `test_no_*` files guard against the return of removed code. They are needed and cheap once O4 is fixed.

### 4.9 Test-only helpers in product code

Left on the vulture whitelist by plan 26's lane A4 with the reason "moving it into tests/ is a follow-up". [E] each has no caller in `src`, `scripts`, `export` or `docker` beyond its definition.

| Id | Helper | Callers | Where it goes (T6) |
|---|---|---|---|
| H1 | `src/services/projects/lifecycle.py` `create_project` (claim, then build, in the calling process; "the create route queues the `project_create` job instead") | 13 test files | new `tests/_project_factory.py` `create_project`, three lines over `claim_project`, `build_project` and `get_row`, which the product does call |
| H2 | `src/db/repos/records.py` `list_holdout_freezes` | 5 test files, one of them the plan test | a read helper in `tests/records/_holdout_rows.py`; the plan test of the statement is deleted (ledger: `gone:` the statement is no longer run by the product) |
| H3 | `scripts/curation/bakeoff/backends/registry.py` `registered_backends` | 2 test files | the tests read the registry mapping the module already holds [U: its name; if it is private, a `tests/curation/bakeoff_harness/` helper] |
| H4 | `src/domain/processing_choice.py` `effects`, `needed_by`, `preset_named`, `preset_stages` (one-line wrappers over `src/domain/stage_choice.py` with `FAMILIES[kind]`) | `tests/test_processing_choice.py`, `tests/test_processing_expressions.py` | the tests call `stage_choice.<name>(FAMILIES[kind], ...)`; the wrappers and their whitelist lines go. `effects`: the whitelist says the routes "use the same table through `resolve_choice`" [U: the lane confirms no route calls `effects` before deleting it] |

### 4.10 Tiers that run twice

| Id | Evidence | What repeats | Fix |
|---|---|---|---|
| R1 | [E] the hook `standards-guard-tests` (pre-push) runs `tests/codegen`, `tests/test_tooling_config.py`, `tests/test_no_legacy_region_scalars.py` and `tests/test_no_request_fan_out.py`; tier `py-offline` names it in `covers_hooks`, the round passes `SKIP` (`round_host.sh` `covered_hooks`) and CI's `pre-commit` job skips it. Today's pass ran `pre-commit run --all-files` and the pre-push stage by hand, without `SKIP` (`commit.log`, `push.log`: 35 and 18 minutes, with the `cargo test` hook and the guard tests) | the guard tests and the cargo hooks ran in their tier and again as hooks | the coordinator runs a part round through `scripts/test/round.sh --only py-offline,py-db,py-db-events,precommit`, never the hooks by hand beside a tier (C1) |
| R2 | finding O5 | seven checkers run as a hook and as a test in one round | T5 |
| R3 | [E] `round_host.sh` `_pytest` and `ids_collect_text`: each pytest tier of the round collects its ids in a process of its own before its run (`scripts/dev/gate_collect_ids.sh`): about 3 minutes for `py-offline`, 1.5 for `py-db`, and again for each of `py-db-events`, `py-native`, `py-families`, `py-host-data`, `py-image` | one collection per tier beside the tier's own | not carded: section 12 |
| R4 | [E] CI's `docs-tests` job runs only when no code changed (`needs.changes.outputs.code != 'true'`), so it never runs beside the `pytest` job | nothing | none |

### 4.11 What is not a lever

Checked and set aside, so no lane spends time on it: wide parametrizations (4.6); the per-test fixed cost of the autouse fixtures (O8: 8 ms a test); database-marked tests without a database (4.7); byte-identical test bodies (4.5); the migration tests (`db_test_speed_plan.md`: 236 s for 25 files); CI's `docs-tests` job (R4).

## 5. Expected effect

Seconds are test time summed over workers, from the JUnit files of section 2 (loaded hosts). Wall time is that sum divided by the workers and by 0.9 for packing, plus collection. Each gain is confirmed, or corrected, by the wave run of step C3 against the base of step C1.

### 5.1 Offline tier (base 21,115 s [J])

| Lever | Lane | Seconds saved | Basis |
|---|---|---|---|
| One built app per worker for route tests | T1 | 2,300 to 2,500 of 2,916 | [M] 87% of a route test's time is the first-request route state |
| One app per worker for the sign-in tests | T2 | 700 to 1,300 of 1,789 | [U] same mechanism; the lane profiles first |
| Installer snapshots | T3 | 2,500 to 3,500 of 8,077 | [M] 10 to 12 s per install; about 250 to 300 tests begin with the same one |
| Cached scan index | T4 | 1,100 to 1,500 of about 1,880 | [M] 5.9 s per whole-tree parse against 0.33 s |
| Hook twins, nested pytest | T5 | 300 to 450 | [J] |
| **Total** | | **6,900 to 9,250** | **11,900 to 14,200 s remain** |

At `-n 16`: 12.5 to 15 minutes of tests plus 3 to 3.5 minutes of collection: **16 to 19 minutes** on a host loaded like 13 Dec. With `worksteal` in the round (X1) the round's offline tier stops being the slowest track. The thread cap (O7) lowers CPU use, not test seconds, so it is not in the table.

### 5.2 Database tier (base 40,671 s [J], cache cold)

| Lever | Lane | Seconds saved | Basis |
|---|---|---|---|
| One recipe per world (23 modules) | D2 | 5,200 to 6,600 | [J] builds of the 18 timed modules less one build per world; five more modules exist since |
| Recipes layered on a shared world (34 seeded modules) | D1, D3, D4 | 4,000 to 5,500 of 8,057 | [P] the shared part becomes a copy; the module's own rows are still written |
| The 22 unseeded plan files and the per-test seeds | D4 | 1,300 to 1,900 of 2,674 | [P] same |
| Route tests on one app | T1 | 500 to 1,500 | [U] |
| **Total, cold** | | **11,000 to 15,500** | **25,200 to 29,700 s remain** |
| Faster cold builds (C2, OQ-1) | D1 | about 6,000 more | [J] the 2.6 times of finding B1, applied to the builds that remain; confirmed or refuted by C2 |

| Case | `-n 12` | `-n 16` |
|---|---|---|
| Cold, lanes only | 39 to 46 min | 29 to 34 min |
| Cold, with faster builds | 29 to 37 min | 22 to 27 min |
| Warm (a second run on the same schema inside the age limit): about 12,000 to 13,000 s | 19 to 20 min | 14 to 15 min |

So the 30 minute target is met warm, and cold only with `-n 16` and the faster builds of OQ-1. These figures come from loaded hosts; a quiet host lowers all of them [U].

### 5.3 Seed cache

118 GiB to about 86 GiB (D2); cap 200 GB to about 110 GB; near zero between rounds after the prune (D1).

## 6. Coordinator steps

**C1. The quiet-host measurement pass (before wave a merges).** One part round on `int/v080`, nothing else heavy on the host: `scripts/test/round.sh --only py-offline,py-db,py-db-events,precommit` after T5's two-line fix of X1 and X3 (or, before it, the two commands of CONTRIBUTING.md by hand with `--dist worksteal`). Add to both pytest runs `--durations=0 --durations-min=1.0` and `--store-durations --durations-path <file>` (`.test_durations` for the offline tier, `.test_durations_db` for the database tier); set `OP_TEST_DB_SIZE_LOG=<round folder>/seed_sizes.tsv`. Then run the database tier a second time at once: that is the warm number. Record wall time, the JUnit files, `uptime` at start and end, `du -sh .claude/cache/test-seed-pg` and `fixtures.seed_server status` after each run. Commit `.test_durations` (after `scripts/dev/prune_test_durations.py`) and `.test_durations_db`. Give each lane the rows of its files.

**C2. The seed build pilots (before D1's step 6).** Three recipes built alone with `--seed-warm -p no:xdist`, three times each: `tests/db/test_video_plans.py` (2.9 GiB), `tests/db/test_vector_search.py` (1.0 GiB), `tests/db/test_library9_stage3_plans.py` (2.3 GiB), under: (a) `OP_TEST_SEED_SERVER_URL` unset (the worker's own server, data in RAM); (b) the seed server as it is, after `fixtures.seed_server reset`; (c) a second seed server under its own compose project and port, data under `.claude/tmp/`, with `fsync=off` and `full_page_writes=off`; (d) as (b) with `shared_buffers=16GB`. Then (b) and (c) again with four builds at once. Remove the pilot server and its folder at the end. The table of seconds decides OQ-1 and D1's step 6.

**C3. The wave run.** After each wave merges: the same part round as C1, compared per file with C1's JUnit; `scripts/codegen/check_parity_ledger.py --between <wave base> HEAD` green; the numbers written into this file's status line. A lever that saved less than half of its low estimate goes back to its lane with the per-file rows.

**C4. Phase-exit review.** A strong reviewer checks the test pipeline as a whole after wave b (global rule): duplicate runs, repeated collections, waits instead of signals; findings R3 and O8 are its first two items.

## 7. Rules for every lane

Every lane: one agent, its own worktree under `.claude/worktrees/`, branch `lane/<name>` from the current `int/v080`, one commit per concern, hooks on, never `--no-verify`, never push, merge or stash, the main checkout's `.venv` by absolute path (no install in a worktree). Read [`docs/development/code_standards.md`](../../development/code_standards.md) and the pages of section 3 named on the card first, and cite them in the hand-back. Light checks only: the touched test files with `-q --no-cov -p no:cacheprovider` (and `--durations=0` before and after, both numbers in the hand-back), `ruff`, `mypy`, `shellcheck` and `shfmt` where a shell file changed, `scripts/dev/lane_check.sh` green. **No database, compose, container or full-suite run in a lane**; database tests a lane changes are listed as "pending wave run". No `sleep` or polling loop; every wait is bounded. Lanes do not edit `CHANGELOG.md`. The hand-back answers the corner-cut checklist of [plan 23](23_feature_lane_cards.md), section 1.

**No coverage lost.** These lanes change how tests are set up, not what they assert:

- An assertion is never removed, weakened or skipped to save time. A test that turns red is reported, not edited to pass.
- A test function that is deleted, merged or renamed gets one row in the lane's own file `tests/parity/ledger/<lane>.tsv` (`scripts/codegen/check_parity_ledger.py`): `python: <test id>` naming the test that keeps the proof, `gone:` with the reason when the behavior itself went, or `hook: <hook id>` once T5 has added that form. The `check-parity-ledger` hook refuses a deletion without a row.
- A shared fixture must give each test the state a fresh build gave it. Every lane that shares one writes, red first, the test that proves it: the snapshot equals a fresh install (T3), a request after another test's override sees no override (T1, T2), the cached index equals a fresh walk (T4), a shared or layered seed holds the rows the old recipe wrote (D2 to D4, pending wave run).
- A test whose subject is the thing being shared keeps building it itself (the keep-list of each card).

## 8. Lane cards

### T1 `v8-t-app-once`: one built app per worker for the curation route tests (Sonnet, effort high; 6 to 8 h)

- **Findings:** O2, O9, B7.
- **Owns:** `tests/_curation_app.py`; new `tests/test_curation_app_shared.py`; every file that `rg -l 'mount_curation_routers\(|curation_test_app\(' tests -g '*.py'` prints at `983fcb65b1` (129 test files and 10 helper files: `tests/curation/**` 105 test files and the helpers `_cluster_cards_helpers.py`, `activation/conftest.py`, `auto_label_fixtures.py`, `bakeoff_router/conftest.py`, `crops_fixtures.py`, `crops_route_fakes.py`, `label_ops_env.py`, `picture_world.py`, `region_profile_app.py`, `train_router/conftest.py`; 8 files of `tests/db`, 4 of `tests/projects`, 3 of `tests/library`, 2 of `tests/records`, 2 of `tests/config_store`, one each of `tests/training`, `tests/integration`, `tests/examples`, `tests/embedding_spaces` and `tests/classes`); `tests/parity/ledger/v8-t-app-once.tsv` if a test is merged.
- **Read first and cite:** the FastAPI page and the pytest fixture-scope page of section 3; `fastapi/routing.py` `_populate_api_route_state` in the installed 0.165.0.
- **Steps:**
  1. Red first, in `tests/test_curation_app_shared.py`: two requests through two clients of the shared app, where the first test set a dependency override, an `app.state` attribute and an exception handler: the second sees none of them. And a timing guard without a clock: the second client's first request makes no call of `_populate_api_route_state` (count the calls with a patch).
  2. `tests/_curation_app.py`: `shared_curation_app(*routers)` returns one `FastAPI` per process and per router tuple (`functools.cache`), mounted exactly as `mount_curation_routers` mounts it; each call first resets `app.dependency_overrides` to what `sign_in` installed, clears `app.state` and restores the exception handlers to the mounted set. `mount_curation_routers(app, ...)` stays for the tests of the keep-list.
  3. In each owned file replace `app = FastAPI()` plus `mount_curation_routers(app, <routers>)` (and `curation_test_app(<routers>)`) by `app = shared_curation_app(<routers>)`. A fixture that only needs one sub-router passes that sub-router. Module attributes patched with `monkeypatch` need no change: they are read at call time.
  4. `tests/curation/test_item_filter_routes.py`: `served_openapi` reads the document from `shared_openapi(<routers>)` in `tests/_curation_app.py`, cached per process, so a worker builds it once whatever cases it receives.
  5. `tests/curation/test_class_sources.py` is also a tree scan: add the substring filter before its `ast.parse`, as commit `4d5167eb78` did (T4 does not own this file).
- **Keep-list:** a test that adds middleware, includes another router, mounts a sub-application or changes `app.router` keeps a private app (9 files of `tests/curation` match `add_middleware|app\.state\.|include_router\(`: read each); a test whose subject is mounting (`src/routers/curation/_mounting.py`, route order, route uniqueness, the OpenAPI document of a fresh app) keeps a fresh app; `sign_in` stays the only way the owner principal is installed; no test is merged or deleted for speed.
- **Light checks:** the new test; every touched file once, in batches of at most 20 files, `-n 4` allowed for the offline ones; `ruff`, `mypy`; `scripts/dev/lane_check.sh`. Report seconds before and after for `tests/curation/test_classes_router.py` (98 s today).
- **Pending wave run:** `py-offline`; `py-db` for the `db`-marked files of the list (listed in the hand-back).

### T2 `v8-t-auth-app`: one app per worker for the sign-in and full-app tests (Sonnet, effort high; 4 to 5 h)

- **Finding:** O3.
- **Owns:** `tests/auth/**`; `tests/backup/test_maintenance.py`, `tests/config/test_served_version.py`, `tests/core/test_database_role_unavailable_maps_503.py`, `tests/core/test_engine_unavailable_handler.py`, `tests/core/test_log_context.py`, `tests/curation/test_activation_response_models.py`, `tests/curation/test_query_model_routes.py`, `tests/curation/test_services_narrow_excepts.py`, `tests/curation/test_unload_guard_other_projects.py`, `tests/models/test_export_naming_and_command.py`, `tests/models/test_export_routes_db.py`, `tests/models/test_export_start_job.py`, `tests/promote/test_promote_no_wait_mode.py`, `tests/sharing/test_email_settings.py`, `tests/test_model_removal_routes_guarded.py`, `tests/test_nginx_not_served_namespaces.py`, `tests/test_response_serialization.py`, `tests/test_share_refusal_cache_control.py`, `tests/test_timing_middleware_scope.py`, `tests/test_upload_limits.py`, `tests/test_wire_id_handler.py`.
- **Read first and cite:** the FastAPI and pytest pages of section 3; `src/app/factory.py` `create_app` (what it reads when it builds the app, what it reads per request).
- **Steps:**
  1. Measure first: profile `tests/auth/test_sign_in.py` (24 tests, 94 s [J]) with `cProfile`; write the share of `_populate_api_route_state` into the hand-back. If it is under half of the time, stop and report: the cause is elsewhere and this card is wrong.
  2. List every setting `create_app()` reads at build time (CORS, upload limits, the version, middleware switches). A test that changes one of them before it builds the app keeps its own app.
  3. Red first: the isolation test of T1's step 1, for the full app (one test's override, cookie jar and `app.state` do not reach the next).
  4. `tests/auth/conftest.py`: `client` returns a new `TestClient` over one app per process, reset per test; `world` stays function-scoped (its dictionaries are the state). The 21 other files: the same where step 2 allows it.
- **Keep-list:** `real_auth` tests (they build their own app on purpose, `pyproject.toml` marker); tests of the lifespan (`tests/test_app_lifespan.py` and its neighbors are not owned); the argon2 profile `world` sets; every test that asserts on a header, a limit or a middleware the build reads.
- **Light checks:** the touched files, `-n 4` allowed; `ruff`, `mypy`; `scripts/dev/lane_check.sh`.
- **Pending wave run:** `py-offline`; `py-db` for `tests/models/test_export_routes_db.py`.

### T3 `v8-t-installer-snapshots`: an installed directory is built once per run (Sonnet, effort high; 6 to 8 h)

- **Finding:** O1 (and the two installer rows of 4.6).
- **Owns:** `tests/installer/**` (104 test files, `conftest.py`, `installer_harness.py`, `shims/`); `tests/parity/ledger/v8-t-installer-snapshots.tsv` if a test is merged.
- **Read first and cite:** the xdist how-to "Making session-scoped fixtures execute only once" (the pattern `fake_release` already uses); the pytest fixture-scope page; the docstring of the fixture `installed`.
- **Steps:**
  1. In `installer_harness.py`: `snapshot(key, build)` builds a `Shimmed` host once per run under `tmp_path_factory.getbasetemp().parent / 'installer_snapshots' / key` behind a file lock, and `restore(key, shimmed)` copies its `inst/`, `state/`, `home/` and `shim.log` into the test's own `Shimmed`. The key is the argument list and the flags of the build.
  2. Red first: `test_a_restored_snapshot_equals_a_fresh_install`: for each key, the restored tree, shim state and shim log equal a fresh run's file by file (owner, mode, content; times aside), and no file of the snapshot contains the path it was built in.
  3. Snapshots, in this order, each converting the tests that begin with exactly that state: (a) the default `install(shimmed)` of `test_lifecycle.py` (installed and started, tiers `core`); (b) the same with the flag `postgres_container`; (c) `_interrupted_upgrade` of `test_upgrade_resume.py` (installed, two releases added, the upgrade stopped); (d) further states only where five tests or more share one. A test converts only when its first acts are the snapshot's build with nothing before it.
  4. `test_cli_network.py`: the cases that only check argument refusal run the CLI against snapshot (a) instead of installing first.
- **Keep-list:** every test whose subject is the first install itself (its output, its exit code, its log lines, its ownership and modes, its dry run, an interrupted or failed first install) runs the installer as today; `test_harness_bounded.py`; `test_bootstrap.py` and every piped-script test; the fixture `shimmed`'s check that no test edits the shared release; the 120 s and 400 s time limits; no shim is changed.
- **Light checks:** the new test; each converted file once (`-n 8` allowed, the folder is this lane's own); `shellcheck` and `shfmt` if a shim is touched (it should not be); `ruff`, `mypy`; `scripts/dev/lane_check.sh`. Hand-back: the count of converted tests per snapshot and the seconds before and after of `test_upgrade_resume.py` (474 s with `test_tls_dir.py` today).
- **Pending wave run:** `py-offline`; `acceptance` and `acceptance-upgrade` are untouched (the product installer does not change).

### T4 `v8-t-scan-index`: guard scans read one cached index (Sonnet, effort medium; 5 to 6 h)

- **Finding:** O4.
- **Owns:** `tests/_scan.py`, `tests/test_scan_helper.py`; the 56 scan files and 9 text-scan files of appendix A.
- **Read first and cite:** commit `4d5167eb78` (the pattern); `functools.cache` in the Python library reference; the docstring of `tests/_scan.py` (a scan that matches nothing fails).
- **Steps:**
  1. `tests/_scan.py` gains, each cached per process: `sources(*tops, pattern='*.py')` (the sorted paths, raising `EmptyScanError` when empty, as `scanned` does), `text(path)`, and `parsed(path)` (one `ast.parse` per file per process). `spelling(needle, *tops)` yields only the files whose text contains `needle`.
  2. Red first in `tests/test_scan_helper.py`: the cached list equals a fresh `rglob`; a file written after the first call is seen by a new `sources.cache_clear()`; `parsed` returns the same object twice; an empty match still raises.
  3. Each owned file: the tree walk becomes `sources(...)`; a scan that looks for a name parses only `spelling(<name>)` files; a scan that needs every tree uses `parsed`. A module-level walk done at import (for `parametrize` ids) uses the same cache: `tests/compose/test_store_write_policy.py` spends 6.5 s at import in every worker [M].
  4. For each converted guard, prove it still bites: plant the violation in a temporary tree (most of these files already have such a test; where one is missing, add it) and watch it fail before the conversion and after.
- **Keep-list:** every allowlist and every rule text; the scope of each scan (the same roots, the same suffixes: a narrower scan is a weaker guard); `EmptyScanError`; `tests/curation/test_class_sources.py` (T1's), `tests/codegen/**` and `tests/installer/**` (T5's and T3's).
- **Light checks:** the owned files, `-n 4` allowed; `ruff`, `mypy`; the `check-test-assertions` hook ("no unchecked repo scan"); `scripts/dev/lane_check.sh`. Hand-back: seconds before and after for `tests/test_vlm_construction_sites.py` (203 s [J]).
- **Pending wave run:** `py-offline`; the pre-push hook `standards-guard-tests` (two of the files are in it).

### T5 `v8-t-round-harness`: the round's flags, the hook twins, the nested runs, the thread cap (Sonnet, effort medium; 4 to 5 h)

- **Findings:** X1, X3, O5, O6, O7, R2.
- **Owns:** `scripts/test/lib/round_host.sh` (`tier_py_offline`, `tier_py_db`); `Makefile` (the `test` target, lines 310 to 314); `scripts/codegen/check_parity_ledger.py`, `tests/codegen/test_check_parity_ledger.py`; the seven test functions of finding O5 in `tests/codegen/`; `tests/curation/test_vlm_dns_pin.py` and `tests/curation/nodns_plugin.py`; `tests/scripts/test_round_sh.py` (the test of the round's dry run); `tests/parity/ledger/v8-t-round-harness.tsv`.
- **Read first and cite:** the xdist distribution page; CONTRIBUTING.md, "Parallel runs"; the pre-commit `SKIP` page; the docstring of `check_parity_ledger.py`; the PyTorch and OpenMP notes on `OMP_NUM_THREADS`.
- **Steps:**
  1. X1, X3, red first: a test over `scripts/test/round.sh --dry-run` asserts the `py-offline` command carries `--dist worksteal` and the `py-db` command takes its worker count from `ROUND_DB_WORKERS` (default 12) and names no `--dist` (the plugin picks `loadfile`). Then the two lines.
  2. O7: `make test` and both tier functions export `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. Run `tests/export`, `tests/research`, `tests/research_scripts` and `tests/clustering` (offline parts) once with them: a test that turns red under one thread is reported with its numbers, and the cap is then left off that folder, not forced.
  3. O6: `test_vlm_dns_pin.py`: one nested pytest run covers both modes (`nodns_plugin.py` runs the file's tests once per mode and prints one `MAX_SLEEP_S` per mode); the assertion per mode stays. `tests/curation/test_vlm_selection_paths.py` is T4's and is not edited here.
  4. O5, only after the answer to OQ-2: `check_parity_ledger.py` learns the form `hook: <hook id>`: the id must be a hook of `.pre-commit-config.yaml` that runs in the stage `pre-commit` or `pre-push` (not `manual`) and tier `precommit` must exist in `scripts/test/tiers.toml`; planted cases in its test (unknown id, manual-stage hook). Then delete the seven twins, one ledger row each. The unit tests of each checker (planted violation fails, clean tree passes) stay.
- **Keep-list:** every other test of `tests/codegen`; the hook list of `standards-guard-tests`; `covers_hooks` of every tier; `SLEEP_BUDGET_S` and both DNS modes; the `-m` expressions, which come from `scripts/test/tiers.py` only.
- **Light checks:** `bash -n`, `shellcheck`, `shfmt`; `scripts/test/round.sh --dry-run`; the touched tests; `ruff`, `mypy`; `scripts/dev/lane_check.sh`.
- **Pending wave run:** `py-offline`, `precommit`. **Hand-back sentence for D1** (which owns CONTRIBUTING.md): the round runs the offline tier with `worksteal` and one thread per numeric library.

### D1 `v8-t-seed-harness`: layered recipes, build order, the prune and the cap, timings (Sonnet, effort high; 7 to 9 h; independent review before the merge)

- **Findings:** B1, B2, B4, X2, section 4.3.
- **Owns:** `tests/fixtures/seed_cache.py`, `seed_policy.py`, `seed_server.py`, `db_xdist_grouping.py`, `postgres.py`; `tests/test_seed_cache_offline.py`, `tests/test_seed_policy.py`, `tests/test_db_xdist_grouping.py`, `tests/db/test_seed_cache.py`; `docker/test/compose.seed.yml`; `Makefile` (the database targets, lines 320 to 352); CONTRIBUTING.md (the test sections); `docs/design/db_test_speed_plan.md` (status line).
- **Read first and cite:** `db_test_speed_plan.md` sections 5.3 and 5.4 (the design this extends); the PostgreSQL pages of section 3; the xdist distribution page; pytest-split's durations format.
- **Steps:**
  1. **Layered recipe**, red first in the offline tests with the fake connection they already use: `Seed(recipe, on=<Seed>)`. The build makes sure the parent's cached database exists (hit or build, under the parent's own lock), creates the build database from it instead of from the base, and calls `recipe(conn, parent_handle)`. The seed key gains the parent's database name, so a rebuilt parent makes its children stale. Deferred foreign keys apply to the child's own tables only. The per-run path (CI, no seed server) uses the same code.
  2. **One file per recipe first** (X2): in `db_xdist_grouping.py`, after the duration sort, move to the front one file for each recipe id that no earlier file declares (a layered recipe counts under its parent until the parent has a file), heaviest first; every other file keeps its place behind them. The order is a pure function of the collected items, so every worker computes the same one. Red first: a planted collection of five files over two recipes.
  3. **Timings:** the line `OP_TEST_DB_SIZE_LOG` appends per module gains `hit|miss`, the build seconds and the copy seconds.
  4. **Prune and cap:** `fixtures.seed_server prune` (SQL only, as `reset`): drops entries past `SEED_MAX_AGE`, entries whose base key is not the newest-used one when the total is over the cap, orphan `op_t_*` and `*_build` databases by the rules of the sweep, then `CHECKPOINT`. `make test-seed-prune` runs it; `make test-seed-server` runs it after the server is healthy. `DEFAULT_CACHE_GB` becomes 1.25 times the working set C1's size log shows after D2 (expected about 110).
  5. `make test-db` passes `--durations-path .test_durations_db` so the order of step 2 uses the committed file.
  6. **Server settings, only as C2's table says:** `shared_buffers` of the seed server if (d) beat (b) by 15% or more; the durability of OQ-1 only with the owner's answer.
  7. CONTRIBUTING.md: the database section says what a warm and a cold run are, the 6 hour limit, the prune, the cap, and T5's sentence.
- **Keep-list:** the base key and its catalog fingerprint; the boot check and the orphan sweep; every lock deadline (`LOCK_DEADLINE_S` < `SEED_SETUP_TIMEOUT_S` < `BUILD_STALE`); the gate's seeded-database path (`OP_CH2_SEED_DATABASE`, `SEED_FIXTURES`); `PERSISTENT_COPY_STRATEGY`; the rule that a recipe writes only rows of its own database; `reset` deleting no file; one code path for CI and local runs.
- **Light checks:** the four offline test files; `ruff`, `mypy`; `docker compose -f docker/test/compose.seed.yml config -q` (renders only, starts nothing); `scripts/dev/lane_check.sh`.
- **Pending wave run:** `py-db` cold and warm, `py-db-events`; `tests/db/test_seed_cache.py`.

### D2 `v8-t-seed-share`: one recipe per world (Sonnet, effort medium; 3 to 4 h)

- **Finding:** B3.
- **Owns:** `tests/db/_vector_world.py`, `tests/db/_library_query_seed.py`; the search-world modules `test_box_vector_stream.py`, `test_core_candidates_plan.py`, `test_item_filter_site_plans.py`, `test_item_vector_states_plans.py`, `test_near_dup_filter.py`, `test_near_dup_keys.py`, `test_policy_preview_plans.py`, `test_region_fp_pool.py`, `test_reindex_reads_site_plans.py`, `test_vector_search.py`, `test_vector_search_site_plans.py`, `test_vector_state_counts.py`, `test_vector_stream.py`, `test_vectors_site_plans.py`, `test_pool_count_plans.py`; the video modules `test_video_plans.py`, `test_video_moment_list_plans.py`, `test_video_object_search_plans.py`, `test_video_places_plans.py`, `test_video_prompt_plans.py`, `test_video_reads_plans.py`, `test_video_site_plans.py`; `test_core_ingest_reads_plans.py`, `test_library_places_plans.py` (all under `tests/db/`).
- **Read first and cite:** `tests/db/_site_world.py` and `tests/db/_site_plan.py` `LIBRARY_SEED` (the pattern); `db_test_speed_plan.md` section 5.3 ("The seed key").
- **Steps:**
  1. `tests/db/_vector_world.py`: `SEARCH_WORLD_SEED = Seed(search_world_seed, defer_foreign_keys=WORLD_TABLES)` and `LATE_WORLD_SEED` for `late_world_seed`. Each of the 14 modules: `PG_SEED = SEARCH_WORLD_SEED`, its local `_seed` deleted. Before each swap, check that the module's `defer_foreign_keys` equals the shared one; a module that differs is reported, not forced.
  2. `tests/db/test_video_plans.py`: `VIDEO_WORLD_SEED = Seed(seed_video_world)`; the seven modules set `PG_MODULE_OWN_SEED = video_plans.VIDEO_WORLD_SEED`; the docstring that says the cache keys a seed by the declaring module is corrected (it keys by the recipe function).
  3. `tests/db/_library_query_seed.py`: `LIBRARY_QUERY_SEED` over a recipe that returns `{'project': ...}` as the two modules return it today; the two modules use it.
  4. Each module's own tests are not touched: same fixtures, same handle keys.
- **Keep-list:** every handle key a test reads; `pg_module_own` for the video modules (each still gets its own copy to write to); the sizes of the worlds (`db_test_speed_plan.md`: seeds are never shrunk); `test_video_reanalysis_plans.py` and every module that adds rows (D3's and D4's).
- **Light checks:** `tests/test_seed_cache_offline.py`; `--collect-only -m db` on the 25 modules (they import and declare a `Seed`); a small script in the hand-back that prints the recipe id of every owned module and shows 3 ids for 23 modules; `ruff`, `mypy`; `scripts/dev/lane_check.sh`.
- **Pending wave run:** `py-db` (all 25 modules); expected registry after it: about 105 entries, about 86 GiB.

### D3 `v8-t-seed-layer-vector`: modules layered on the search, video and plan worlds (wave b; Sonnet, effort high; 5 to 6 h)

- **Finding:** B4. **Starts when:** D1 and D2 are merged.
- **Owns (all under `tests/db/`):** `_item_read_support.py` (the shared `PLAN_WORLD_SEED` over `seed_plan_world` only); on the search world: `test_field_presence_plans.py`, `test_label_op_reads_plans.py`, `test_near_dup_visibility_plans.py`, `test_raw_labels.py`, `test_rerun_reads_site_plans.py`, `test_vchord_index.py`, `test_vlm_work_list_plans.py`; on the video world: `test_video_reanalysis_plans.py`; on the plan world: `test_audit_reads.py`, `test_cohort_counts.py`, `test_fold_rebuild.py`, `test_item_reads.py`, `test_label_writes.py`, `test_project_counts_plans.py`, `test_review_region_status_plans.py`, `test_training_set_export_plans.py`, `test_training_set_plans.py`.
- **Read first and cite:** D1's layered recipe (its docstring and offline tests); the recipe of each module.
- **Steps:**
  1. A module converts only when its recipe (a) calls the shared builder first, (b) with the arguments of the shared `Seed`, and (c) writes its own rows after, reading the world through the builder's return value. Its recipe becomes `Seed(_extras, on=<shared>)` with `_extras(conn, handle)` holding the lines that followed the builder call, unchanged.
  2. A module that passes other arguments (`seed_plan_world(conn, detector_scored=True)` in `test_item_reads.py`) stays as it is unless three modules or more share those arguments; then they get a shared seed of their own.
  3. Per converted module, the hand-back lists the rows of step 1 and the handle keys before and after.
- **Keep-list:** every `VACUUM ANALYZE` a recipe runs after its own rows (the plan tests read those statistics); `session_replication_role` where a recipe sets it; the handle keys; world sizes.
- **Light checks:** `tests/test_seed_cache_offline.py`; `--collect-only -m db` on the owned modules; `ruff`, `mypy`; `scripts/dev/lane_check.sh`.
- **Pending wave run:** `py-db`; the size log's `miss` build seconds of each converted module against C1's.

### D4 `v8-t-seed-layer-library`: modules layered on the library worlds, and the unseeded plan files (wave b; Sonnet, effort high; 6 to 7 h)

- **Findings:** B4, B5. **Starts when:** D1 and D2 are merged.
- **Owns (all under `tests/db/`):** the shared seeds in `_library_people_seed.py`, `_library_seed.py`, `_library_photos_seed.py`, `_library_organise_seed.py`, `_library_gf_seed.py`; on `seed_people`: `test_body_link_plans.py`, `test_core_library_plans.py`, `test_core_people_plans.py`, `test_exclusion_plans.py`, `test_exclusion_sweep_plans.py`, `test_face_identity_plans.py`, `test_library_people_plans.py`, `test_sidecar_marks_plans.py`; on `seed_library_query`: `test_calendar_album_plans.py`, `test_library_timeline_plans.py`, `test_prints_plans.py`, `test_stack_plans.py`, `test_tradition_plans.py`, and the unseeded `test_theme_plans.py`, `test_cleanup_plans.py`, `test_exposure_plans.py`, `test_meanings_build_plans.py`, `test_memory_plans.py`, `test_featured_plans.py`, `test_memory_facts_plans.py`, `test_meanings_plans.py`, `test_library_albums_plans.py`; on `seed_library`: `test_erasure_copy_plans.py`, `test_library_index_plans.py`, and the unseeded `test_camera_clock_plans.py`, `test_library_tracks_plans.py`, `test_library_scan_plans.py`, `test_library_sidecar_plans.py`, `test_library_metadata_plans.py`, `test_media_scan_plans.py`, `test_video_playables_plans.py`, `test_video_highlight_plans.py`, `test_video_prepare_plans.py`, `test_memory_clip_plans.py`; on `seed_library_photos`: `test_library_photos_plans.py`, `test_memory_subjects_plans.py`, `test_memory_timeline_plans.py`; on `seed_library_organise`: `test_library_organise_plans.py`, `test_library_send_plans.py`; on `seed_gallery`: `test_erasure_plans.py`, `test_gallery_load_plans.py`; `test_kept_originals_plans.py`, `test_library_video_plans.py`.
- **Read first and cite:** as D3; for the unseeded files, the merge message of the `v8-db-*` lane that left each on a local build (`git log --merges --grep v8-db`): its reason decides whether the file may become a recipe (`db_test_speed_plan.md` section 5.3, "Hazards").
- **Steps:**
  1. As D3's steps 1 to 3 for the seeded modules.
  2. An unseeded file becomes a recipe only when the reason it was left out no longer holds (it writes no file, reads no environment and no fixture parameter inside the seed, uses no client tool of the test container); else it stays and the hand-back names the reason.
  3. `test_kept_originals_plans.py`: one module recipe that holds the rows of all six cases, when the cases' rows do not contradict each other [U]; if they do, the cases stay and the hand-back shows the conflict.
- **Keep-list:** as D3; the clock: a test that compares against `now()` beside an exact count stays off the cache (`db_test_speed_plan.md`, "Hazards").
- **Light checks:** as D3.
- **Pending wave run:** `py-db`.

### T6 `v8-t-helpers-out`: test-only helpers leave the product code (wave b; Sonnet, effort medium; 3 to 4 h)

- **Findings:** H1 to H4, section 4.8. **Starts when:** T1 is merged (five of this lane's test files are T1's in wave a).
- **Owns:** `src/services/projects/lifecycle.py` (`create_project` only), `src/db/repos/records.py` (`list_holdout_freezes` and its `__all__` line), `scripts/curation/bakeoff/backends/registry.py` (`registered_backends`), `src/domain/processing_choice.py` (the four wrappers); `scripts/codegen/vulture_whitelist.py` (lines 171 to 174 and 182 to 184); new `tests/_project_factory.py`, `tests/records/_holdout_rows.py`; the 13 test files that call `lifecycle.create_project`, the 5 of `list_holdout_freezes`, the 2 of `registered_backends`, `tests/test_processing_choice.py`, `tests/test_processing_expressions.py`; `tests/opensearch/` (moved to `tests/embedding_spaces/test_db_migrate_catalog_sync.py`); `tests/_msearch_fake.py` and `tests/curation/test_review_tabs_text_filter.py` (T1's in wave a, this lane's in wave b); `tests/parity/ledger/v8-t-helpers-out.tsv`.
- **Read first and cite:** plan 26, card A4 and its keep-list; the vulture README, "Handling false positives".
- **Steps:**
  1. For each helper: `rg -w <name> src scripts export docker engine frontend/src docs/design/v080_rust` first; a name a v080 plan card still needs is reported, not moved.
  2. H1 to H4 as the table of 4.9 says, one commit each; the whitelist line goes in the same commit; the vulture hook stays green with an empty baseline.
  3. The plan test of `list_holdout_freezes` in `tests/db/test_records_site_plans.py` is deleted with a `gone:` row; the hook "Every SQL site of src/db is named by a plan test" must stay green (the site is gone with the function).
  4. The folder move is a `git mv` with the names unchanged (not a deletion for the ledger).
  5. `_msearch_fake.py`: read who sends a multi-search request in `src` and `scripts` (`rg -n msearch src scripts`); if no code path of `tab_filters` does, delete the fake and the part of the test that only exercises it, with a `gone:` row; else leave both and say so.
- **Keep-list:** plan 26 A4's keep-list in full (the contract tables, the test reset hooks, `encode_branch_status`); `claim_project`, `build_project`, `validate_create`, `start_project_create`; every route and wire field.
- **Light checks:** the touched offline tests; `ruff`, `mypy`; the vulture, layering and SQL-site hooks; `make contracts-check`; `scripts/dev/lane_check.sh`.
- **Pending wave run:** `py-offline`, `py-db` (the holdout and project tests).

## 9. Waves, shared files, hours

| Wave | Lanes (parallel) | Starts when |
|---|---|---|
| a | T1, T2, T3, T4, T5, D1, D2 | now; C1 runs beside them and feeds their numbers |
| b | D3, D4, T6 | D1, D2 and T1 merged, wave a's run (C3) read |

File sets are disjoint inside a wave. The points to watch:

- `Makefile`: T5 owns lines 310 to 314, D1 lines 320 to 352; merge T5 first.
- `tests/curation`: T1 owns the 105 test files and 10 helpers that mount the app; T2 owns four named files that call `create_app`; T4 owns six named scan files; T5 owns `test_vlm_dns_pin.py` and `nodns_plugin.py`. `tests/curation/test_class_sources.py` is on both T1's and T4's lists: it is T1's.
- `tests/db`: T1 owns the 8 files that mount the app (none declares a `Seed`); D2, D3 and D4 own disjoint module lists; D1 owns `tests/db/test_seed_cache.py`.
- `tests/codegen`: T5 only. `tests/installer`: T3 only. `tests/conftest.py`, `pyproject.toml`, `.pre-commit-config.yaml`, `scripts/test/tiers.toml`: no lane of this plan edits them.
- Lanes of plans 21 to 26 that are coding now own product files; these lanes own test files. T6 is the one lane that edits `src/` and `scripts/` (four functions); the coordinator checks its four files against the open lanes before it starts.

| Lane | Model, effort | Hours |
|---|---|---|
| T1 `v8-t-app-once` | Sonnet, high | 6 to 8 |
| T2 `v8-t-auth-app` | Sonnet, high | 4 to 5 |
| T3 `v8-t-installer-snapshots` | Sonnet, high | 6 to 8 |
| T4 `v8-t-scan-index` | Sonnet, medium | 5 to 6 |
| T5 `v8-t-round-harness` | Sonnet, medium | 4 to 5 |
| D1 `v8-t-seed-harness` | Sonnet, high | 7 to 9 |
| D2 `v8-t-seed-share` | Sonnet, medium | 3 to 4 |
| D3 `v8-t-seed-layer-vector` | Sonnet, high | 5 to 6 |
| D4 `v8-t-seed-layer-library` | Sonnet, high | 6 to 7 |
| T6 `v8-t-helpers-out` | Sonnet, medium | 3 to 4 |
| **Ten lanes** | | **49 to 62 lane hours; about 9 hours wall clock for wave a and 7 for wave b, plus two wave runs** |

D1 changes the harness every database test stands on and T3 the harness of 1,700 installer tests: each gets an independent review (Sonnet) before its merge. No lane needs Opus or Haiku. Step C4's review is the one Opus task.

## 10. Open questions

| Id | Question | Recommendation | Who |
|---|---|---|---|
| OQ-1 | May the seed server run without durability (`fsync=off`, `full_page_writes=off`), with the rule that after an unclean stop `make test-seed-server` deletes the cache folder and starts an empty server? PostgreSQL's page allows it for "a read-only database clone which gets recreated frequently"; the cost is that the harness, not the owner, deletes `.claude/cache/test-seed-pg` after a crash. The alternative with the same speed is the folder on a RAM disk (about 90 to 120 GiB of the host's 503 GiB while a cache is held) | yes, if C2 shows (c) at least 1.5 times faster than (b); else leave the server as it is | owner |
| OQ-2 | Delete the seven whole-repo twins (O5) with a new ledger form `hook:`? Without it the twins stay and only their scan gets cheaper | yes: the hook runs on every commit, in the `precommit` tier and in CI; the test adds no proof | coordinator |
| OQ-3 | Keep `SEED_MAX_AGE` at 6 hours? A longer age makes a next-day round warm when no migration merged, but seeds write times relative to `now()` and 37 files under `tests/db` read the clock | keep 6 hours for 0.8.0. If C3 shows that rounds stay bound by cold builds, one more lane (about 4 h) classifies the recipes whose tests read no clock and lifts the age for those only | coordinator, after C3 |
| OQ-4 | `setup-openprocessor.sh` starts 3,959 processes per run (O1). Replacing `dirname`, `awk` and `mktemp` in its loops by shell built-ins would make every installer test and every real install faster | not in 0.8.0 (scope freeze; the upgrade path is tested by acceptance): a GitHub issue with the `strace` counts | owner |

## 11. Standards that apply, and how they are checked

- **Python** (`ruff`, `mypy`, the ratchets): hooks on every commit and `scripts/dev/lane_check.sh` before each hand-back. **Shell** (T5): `shellcheck`, `shfmt`. **Docker** (D1): the compose file renders (`config -q`); no image changes.
- **Database:** the harness SQL lives in `tests/fixtures/`; T6 removes one test-only statement from `src/db/repos/records.py`, and the SQL-site hook proves no site is left without a plan test. No product query changes.
- **API:** no route changes. T6 runs `make contracts-check`.
- **Tests:** red first for every new harness behavior (section 7); the parity ledger for every deleted or merged test; the `check-test-assertions` and `check-test-skips` hooks unchanged and green; no skip is added (`OP_GATE_STRICT`).
- **No dead code, no duplicate:** `mount_curation_routers` keeps its callers (the keep-list of T1) or is deleted; the local `_seed` wrappers are deleted when a module shares a seed; whitelist lines go with their functions.
- **Docs and libraries first:** each card names the pages to read; nothing here is hand-rolled where pytest, xdist, pytest-split, FastAPI or PostgreSQL already has the mechanism.
- **Pipeline as a whole:** step C4.

## 12. Not adopted

- **Fewer autouse fixtures in `tests/conftest.py`** (O8): folding 27 autouse fixtures into a few would cut about 40 s of collection per process and about 6 minutes of worker time per run, at the price of touching the fixture every test depends on, days before the release. Recorded for after 0.8.0.
- **One collection for all pytest tiers of the round** (R3): the id lists feed the verdict, and `tests/_tiers.py` deselects by environment; deriving every tier's list from one collection would need that logic twice. A few minutes of CPU on parallel tracks. For the C4 review.
- **Indexes built after the load** (`db_test_speed_plan.md`, L10): still not adopted for the reason given there (a freshly built index is smaller than one grown row by row, so the planner's choices would not be the product's).
- **Smaller seeds:** never (`db_test_speed_plan.md` section 5.3).
- **Migrating a cached seed in place when the schema changes:** the seed would be rows written under the old schema and migrated, not rows written under the new one; the plan tests must read what the product writes today.
- **Moving the static tests out of the database tier** (4.7): under 1% of the tier.
- **The `slow` marker and a commit tier** (`db_test_speed_plan.md`, L8 and L9): unchanged and still open there; this plan makes the full tier fast instead of selecting a part of it.

## Appendix A. T4's files

Tree scans that parse (56): `tests/test_vlm_construction_sites.py`, `tests/projects/test_no_frozen_project_config.py`, `tests/curation/test_no_capture_reader_pool.py`, `tests/library/test_library_photo_writers.py`, `tests/curation/test_vlm_selection_paths.py`, `tests/storage/test_no_curation_search_path.py`, `tests/test_class_label_single_writer.py`, `tests/test_no_search_service.py`, `tests/test_no_cluster_id_namespace.py`, `tests/test_jobs_single_entry.py`, `tests/test_dockerfile_hygiene.py`, `tests/test_no_legacy_region_scalars.py`, `tests/test_scope_allowlist_callers.py`, `tests/library/test_motion_clip_writers.py`, `tests/test_runtime_import_closure.py`, `tests/compose/test_role_secret_consumers.py`, `tests/domain/test_outbound_registry.py`, `tests/curation/test_region_state.py`, `tests/test_no_model_name_literals.py`, `tests/services/test_face_identity_one_path.py`, `tests/curation/test_no_embedding_field_literals.py`, `tests/test_stable_parametrize_ids.py`, `tests/tasks/test_task_routes_complete.py`, `tests/test_hub_downloads_pinned.py`, `tests/library/test_caption_writers.py`, `tests/storage/test_deployment_setting_keys_offline.py`, `tests/domain/test_model_families.py`, `tests/compose/test_vector_role_consumers.py`, `tests/scripts/test_script_actor.py`, `tests/domain/test_accepted_formats.py`, `tests/test_no_revoke_terminate.py`, `tests/library/test_gpu_media_guard.py`, `tests/test_no_adhoc_id_parse.py`, `tests/library/test_library_settings.py`, `tests/test_dependency_manifest.py`, `tests/test_one_file_digest_and_tool_runner.py`, `tests/classes/test_resolve_single_path.py`, `tests/core/test_sse_holds_no_pool_connection.py`, `tests/library/test_media_kind_reads.py`, `tests/core/test_engines_hide_parameters.py`, `tests/test_lifespan_no_event_hub.py`, `tests/test_library_no_source_writes.py`, `tests/test_error_messages.py`, `tests/curation/test_script_api_prefix.py`, `tests/test_router_5xx_bodies_generic.py`, `tests/test_no_module_level_async_locks.py`, `tests/library/test_locked_folder.py`, `tests/test_no_absolute_paths_in_db.py`, `tests/library/test_no_python_pixels.py`, `tests/curation/test_bulk_item_errors_reported.py`, `tests/test_no_request_fan_out.py`, `tests/test_entry_points_bind_engine.py`, `tests/library/test_calendar_purge.py`, `tests/sharing/test_share_pictures_burned.py`, `tests/phone/test_phone_uploads_single_writer.py`. (`tests/curation/test_class_sources.py`, the 56th of the measurement, is T1's.)

Text scans (9): `tests/test_us_spelling.py`, `tests/storage/test_counted_writers.py`, `tests/compose/test_store_volume.py`, `tests/compose/test_store_write_policy.py`, `tests/test_no_competitor_framing.py`, `tests/test_no_load_profile_left.py`, `tests/test_no_plate_line_rule.py`, `tests/privacy/test_video_box_writers.py`, `tests/test_no_python_frame_engine.py`.

Before it starts, the lane prints both lists again with the two `rg` commands of finding O4 (`rg -l 'ast\.parse' tests -g 'test_*.py'` joined with `rg -l 'rglob\(|os\.walk\(|ls-files|scanned\(' tests -g 'test_*.py'`): a file that joined since belongs to it unless another card names it.
