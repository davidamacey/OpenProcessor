# Fast database test tier: plan

> Since 30 Dec 2026 the seed server keeps its data in memory and has no data folder; `CONTRIBUTING.md`, "The seed server", describes it.

Status: **partly built** (planned 2026-12-12, revised the same day after an independent review: section 12; checked
against the code on 14 Dec 2026, `int/v080` at `b426208575`). Built and merged: L2 scheduling
(`tests/fixtures/db_xdist_grouping.py`), L3a seed cache (`tests/fixtures/seed_cache.py`), L3b seed server
(`tests/fixtures/seed_server.py`, `docker/test/compose.seed.yml`, the `make test-db` seed path) and the recipe
conversions of L4 to L7 (the `v8-db-*` lanes; some files stay on a local build, with reasons in their merge
messages). Open: L9 (the commit-tier selection measurement), L8 (`scripts/dev/db_tier.py`, `make test-db-commit`,
the wider `slow` marker and its list: none exists) and L10 (indexes after load, only if cold runs still miss the
goal); the full-tier numbers come from the test round (plan 21). Plan 27 lanes D1 to D4 merged on `int/v080` for 0.8.0; the open items L8 to L10 stay open (a follow-up, not part of this release). Plan 27 lane D1 (15 Dec 2026) added layered recipes
(`Seed(recipe, on=...)`), one file per recipe first in the file order, per-module timings in the size log, `make
test-seed-prune` with a 110 GiB cap, and a non-durable seed server (`fsync` and `full_page_writes` off, cleared after an
unclean stop): where section 5.3 and 5.4 below say the server is durable, this paragraph replaces them.
Owner's words on 12 Dec: "3 hours to run a database test is NOT something that is dev cycle or repeatable
for a commit or PR, so this needs to be fixed properly; sounds like duplicated work and wasted time and
computer."

## 1. The developer's job and the targets

A developer needs **fast feedback on a change** (did I break the database code I touched?) and **full
proof on each PR and each merged wave** (does every database test still pass?). Today both mean the whole
tier, `pytest tests/ -m db`: 6,199 tests in 795 files against PostgreSQL 18 with VectorChord. On 12 Dec it
took **3 h 10 min** at `-n 2`.

| Run | What it runs | Commitment | Goal |
|---|---|---|---|
| Full tier, seed cache warm (`make test-db`) | every db test | **≤ 20 min** at `-n 16` on a quiet host | 15 min |
| Full tier, seed cache cold (first run after a migration, or after the cache aged out) | every db test | set after the wave 1 smoke (the cold seed times are estimates until the pilots run) | ≤ 25 min at `-n 16` on a quiet host |
| Commit tier (`make test-db-commit`) | the db test files the change can reach, `slow` tests left out | set from the L9 measurement over the last 50 merges (section 7, wave 2) | ≤ 5 min (p90) for single-area merges at `-n 8` |
| CI `db` job | 8 shards, as the main-sync lane brings them | every shard faster than on 9 Dec (record the times) | |

Where the numbers come from (sections 2 and 6): about 12,500 worker-seconds stay with a warm cache.
At 16 workers with 90% packing that is 12,500 / 16 / 0.9 = **14.5 min**. Heaviest-first ordering
overlaps the longest file (about 8 min) with the rest. The T5 times were taken at `-n 2`. At `-n 16`
the host runs 16 servers and 16 Python processes on 48 threads, and per-test times will rise, so the
commitment keeps a margin over the 14.5 min estimate. Under the external load of 12 Dec (28 to 50),
expect up to about 25 min at `-n 12`. That is recorded, not promised.

Rules this plan keeps (repo `CLAUDE.md`, `docs/VISION_AND_GOALS.md`, global rules): no test is deleted,
skipped or weakened; every assertion stays; no shim, no dead code; one code path for CI and local runs;
the official docs of each tool are the basis, cited in section 9.

## 2. Measured baseline (12 Dec 2026)

Sources: the round's run `T5` (`.claude/work/round_2026-12-12/T5.log`, `T5.xml`: `pytest tests/ -q -n 2 -m db
--no-cov`, worktree `int-v080`), and small samples run by the planner at `-n 1`, `nice -n 10`, on the
same host (load 38 to 45, one run per variant).

| Measure | Value |
|---|---|
| Tests, files | 6,199 tests, 795 files (38 failed, 8 errors: the round's reds, not this plan) |
| Wall time | 11,450 s (3 h 10 min) at `-n 2` |
| Sum of test times (JUnit `time`, setup + call + teardown) | 22,661 worker-seconds (6.3 h) |
| Tests under 0.5 s | 3,314 tests, 395 s in total |
| Tests over 60 s | 117 tests, 12,696 s in total (56% of all time) |
| Half of the time | is in 69 files; 80% is in 173 files |
| Migrating the per-worker template | 5.2 s per worker |
| Copying the bare template per module | about 0.1 s create + 0.05 s drop (server statement log) |
| Copying a 1.1 to 1.4 GB seeded database, idle server, `fsync = off` | 1.4 to 1.9 s with `STRATEGY FILE_COPY`, 2.2 to 3.4 s with `WAL_LOG` |
| A connection (SCRAM, 4,096 iterations) | 16.2 ms to connect and run one statement |
| The same with the password set under `scram_iterations = 1` | 6.6 ms |
| A statement on an open connection | 0.25 ms |

### 2.1 Where the time goes, by kind

| Kind | Worker-seconds | Share | Files |
|---|---|---|---|
| **Plan seeds**: a module (or one test) writes 100,000 to 1,000,000 rows so a plan test reads its index at product size | ~8,800 | 39% | ~107 (section 7, L4 to L7) |
| **Long property and sweep tests**: a thousand acts, then a recount; every scoped route against two projects; kill and resume | ~2,500 | 11% | about a dozen tests (section 7, L8) |
| **Everything else**: route and service tests, ~5,800 tests at a median of 1.07 s | ~11,100 | 49% | ~680 |
| Migration tests (downgrade and upgrade) | 236 | 1% | 25 |

The first guess, "migrations run more than once", is **not** a sink: the template is migrated once per
worker in 5 s, and all 25 migration test files together cost 236 s.

### 2.2 Top 10 time sinks

1. **Plan seeds, built from scratch in every run** (~8,800 s). Median 81 s, p90 165 s, max 218 s
   (`tests/db/test_score_pages.py`: 100,000 items beside a 400,000-item neighbour). Each seed is
   built once per run already (`--dist loadfile`, lane c-dbspeed), but it is built again in **every**
   run although the schema changed in only 62 of the last 1,170 merges (5%).
2. **Foreign-key checks while seeding** (inside 1). Each inserted row fires a row-level referential
   check, which is an index probe and a row lock on the parent. Measured on the `score_pages` seed: 197 s
   as it is; 125.6 s with the secondary indexes added after the load; 60.6 s with the indexes **and**
   the 71 foreign keys added after. The foreign keys alone were not measured on their own. An estimate
   from the two runs is about 130 s, and the wave 1 smoke measures it.
3. **Write-ahead log volume** (inside 1, not attributed). With `wal_level = minimal` and
   `maintenance_work_mem = 1GB` together, one run of the same seed took 164 s against 197 s. That was a
   single run per variant on a loaded host, with two settings changed at once. The docs say `minimal`
   skips row WAL only for relations created or rewritten in the same transaction (index builds,
   `TRUNCATE`, `CREATE TABLE`), not for inserts into the migrated tables. So the gain is not claimed.
   The smoke attributes it (three runs per single setting).
4. **Password hashing on every connection**: the services under test open a new connection per
   transaction (`NullPool`, `src/db/engine.py`, as in production). The 1,000-move album test opened 3,637
   connections, about 61 s of its 280 s (22%). The two route files profiled spent 34 s of 189 s (18%)
   connecting. So connecting is an estimated 1,600 to 2,400 s of the run. SCRAM with 4,096 iterations is
   9.6 ms of each 16.2 ms connection, so setting the passwords under `scram_iterations = 1` saves about
   **950 to 1,400 s**.
5. **`tests/curation/cross_project_leak/test_every_scoped_route_sweep.py`** (600 s, 4 tests, one worker):
   the longest single file, so the floor of every parallel run.
6. **Thousand-step property tests** (~1,500 s): `tests/library/test_albums.py` (2 tests, 461 s),
   `tests/db/test_library_advanced_folds.py` (191 s), `tests/db/test_today_pick.py` (174 s),
   `tests/db/test_sum_timeline_group_by.py` (155 s), `tests/db/test_tallies_property.py` (139 s),
   `tests/records/test_operation_retention.py` (138 s), `tests/db/repos/test_storage_apply.py` (117 s,
   prints a rate), `tests/library/test_annotations.py` (110 s), `tests/library/test_keyword_rename.py`
   (52 s). They prove the folds over many acts. They belong in the full tier, not in a quick check.
7. **`tests/curation/test_assist_loop_kill_resume.py`** (267 s, 16 tests of ~17 s each) and
   `test_assist_loop_pause_cycles.py` (59 s).
8. **The tail of the run** (wall time, not work): pytest-xdist 3.8 sorts `loadfile` work by the
   **number of tests per file** (`--loadscope-reorder` is on by default, `xdist/plugin.py`;
   `xdist/scheduler/loadscope.py` `schedule()`), so heavy files with few tests are handed out last. In
   T5 the last 2% of the tests took about 45 min with one worker idle.
9. **Too few workers**: `-n 2` on a 48-thread host. With per-worker servers, wall time is the work divided
   by the worker count.
10. **Per-test seeds that could be per-module** (inside 1): `tests/db/test_kept_originals_plans.py`
    (6 tests, 402 s: every test seeds), `tests/db/test_library9_plans.py` (69 tests, 326 s),
    `tests/db/test_vector_state_counts.py` (266 s), `tests/db/test_video_reanalysis_plans.py` (177 s, one
    test), `tests/db/test_core_candidates_plan.py` (217 s, one test).

What is already done and stays: a container per worker with its data in RAM (`tmpfs`), `fsync = off`,
`full_page_writes = off` (`tests/fixtures/postgres.py`, commits d748c936d5 and 4c97ac3597); a migrated
template per worker, copied per module (`pg`) or per test (`pg_own`); `--dist loadfile` when `db`
tests are selected (`tests/fixtures/db_xdist_grouping.py`, lane c-dbspeed); the chapter 2 gate's
seeded-database path (`OP_CH2_SEED_DATABASE`, `SEED_FIXTURES` in `tests/fixtures/postgres.py`). On
`main`, not yet in `int/v080`, are the CI `db` job in 8 shards (`--dist loadfile` passed explicitly,
`duration_based_chunks` over `.test_durations_db`) and `max_wal_size = 1GB`. They come in with the
coordinator's main-sync lane. `.test_durations_db` does not exist on `main` either; this plan creates it.

## 3. Options weighed

| Option | Docs | Verdict |
|---|---|---|
| **Per-test transaction rollback** (an outer transaction and a `SAVEPOINT` per test; SQLAlchemy "Joining a Session into an External Transaction") | PostgreSQL `SAVEPOINT`; SQLAlchemy 2.0 session transactions | **Rejected.** The code under test opens its own connections (3.4 per album act), runs `TestClient` on a portal thread, races two sessions, takes advisory locks, binds the scope with `SET LOCAL` per transaction, runs `VACUUM` and `CREATE INDEX CONCURRENTLY` (both refuse a transaction block) and DDL in the migration tests. One outer transaction cannot span those connections. And isolation is not where the time goes: the per-module copy costs about 0.15 s, 0.5% of the run. |
| **Seed once, keep it, copy it**: each plan seed is built into a template database, marked read-only, and later runs copy it with `CREATE DATABASE ... TEMPLATE` | PostgreSQL `CREATE DATABASE` (`STRATEGY`), "Template Databases", advisory locks. Prior art: pytest-postgresql's `DatabaseJanitor` (a template database filled by a `load` callable) | **Adopted** (L3a, L3b, L4 to L7). Copying a 1.4 GB seed takes 1.5 s against 60 to 220 s to build it. The seeds differ per module, so the gain is across runs, which needs a server that outlives the run (5.4). The schema changed in 5% of merges. `DatabaseJanitor` makes a template per session but has no cache across runs and no key per recipe, which this needs, so the cache is custom and stated as such. |
| **Load-friendly seeding**: drop the loaded tables' foreign keys during the seed and re-add them validated after | PostgreSQL "Populating a Database": "Remove Foreign Key Constraints" | **Adopted** (L3a; applied by L4 to L7). It changes no index or row. The size of its gain is measured in the smoke (2.2 item 2). |
| **Indexes built after the load** | same page: "Remove Indexes" | **Not adopted by default.** Measured 3.25x together with the foreign keys, but a freshly built index is about 25% smaller (1,086 MB vs 1,376 MB) than one grown row by row, so the planner's cost of an index changes and a plan near its tipping point can flip. With the cache a cold seed is rare; this stays a measured experiment (L10). |
| **Non-durable settings** for the per-worker servers | PostgreSQL "Non-Durable Settings", `wal_level`, `scram_iterations`, `maintenance_work_mem` | **Partly done already** (tmpfs, `fsync`, `full_page_writes`). **Adopt** `scram_iterations = 1` (measured), `maintenance_work_mem = 1GB` and `wal_level = minimal` with `max_wal_senders = 0` (harmless, gain to be attributed in the smoke) (L3a). **Keep** `synchronous_commit = on` (the fixture's measured reason: `VACUUM` must see the load committed to set the visibility map). Unlogged tables: rejected, since plans and the visibility map must be those of a logged table. The **seed server** is the exception: it is durable (5.4). |
| **xdist distribution**: keep `loadfile`, turn off the test-count sort, hand out the heaviest files first by measured duration | pytest-xdist "Distributing tests" (`loadfile`, `loadgroup`, `worksteal`); `--loadscope-reorder` in xdist 3.8 `plugin.py`; pytest-split's durations file | **Adopted** (L2). xdist 3.8 has no duration ordering (the reorder is by test count only), so a small hook sorts the collection and reuses pytest-split's file format. `loadgroup` stays out: lane c-dbspeed found xdist 3.8 writes the group into `item._nodeid` and pytest 9.2 ignores it. `worksteal` would split a module's tests over workers and rebuild its seed. |
| **Commit tier by changed files** | pytest-testmon (coverage per test, "v1.4 with xdist support"); pytest-cov "Contexts" | **Adopted after a measurement.** A two-level import scan is too wide (a change to `src/config/project_context.py` reaches 376 of 797 db files, about 12 min at `-n 8`). L9 measures testmon, a pytest-cov context map and the import scan over the last 50 merges before L8 writes the mapping once (no write-then-rewrite). |
| **Merge duplicated tests** | repo parity ledger (`tests/parity/ledger/`) | **Not a lever.** No duplicate large enough to matter was found: migration tests are 1%, and the big costs are seeds and long loops, which prove distinct things. If a lane merges two tests, it keeps every assertion and writes a ledger line. |
| **More workers** | pytest-xdist `-n` | **Adopted** (L3b): `-n 12` by default in `make test-db`, `-n 16` in an exclusive host window. Each per-worker server holds 3 to 4 GB of RAM at most; the host has 503 GB. |

## 4. Isolation that must still hold

- Every module still gets **its own fresh database**: a copy of the bare template, or now a copy of its
  cached seed. No module ever sees another module's rows.
- A cached seed database is **never connected to after it is built**: `ALLOW_CONNECTIONS false` and
  `IS_TEMPLATE true` (PostgreSQL "Template Databases"). `CREATE DATABASE ... TEMPLATE` still copies it,
  as it does `template0`.
- A cache entry is used only when everything it was built from is unchanged: the migrated base (checked
  against a base migrated in this run), the server and image, the code and data the recipe read, and an
  age limit (5.3).
- The seed server is durable (`fsync = on`). After any crash recovery it discards every entry (5.4).
- With `OP_CH2_SEED_DATABASE` or `OP_CH2_SEED_PROJECT` set (the chapter 2 gate), the cache is not used at
  all. `pg` and the module fixtures behave exactly as today.
- Proof tests (section 8) fail when any of these breaks.

## 5. Design

### 5.1 Per-worker server settings (L3a)

`SERVER_COMMAND` in `tests/fixtures/postgres.py` (the per-worker server and the events server, through
`_ContainerHolder`) gains:

```
-c scram_iterations=1                         # passwords set from now on are hashed with 1 iteration
-c maintenance_work_mem=1GB                   # VACUUM and CREATE INDEX in seeds (populate.html)
-c wal_level=minimal -c max_wal_senders=0     # no row WAL for relations created or rewritten in the same
                                              # transaction (index builds, TRUNCATE); inserts into existing
                                              # tables are still logged (runtime-config-wal)
```

- `scram_iterations` applies only when a password is set; it "has no effect on existing passwords".
  The app, owner and vector roles get theirs from `src/db/roles.py` (`... PASSWORD`, hashed by the server)
  and so get 1-iteration verifiers. The superuser `op_super` is made by the image's entrypoint with
  4,096, and every `pg.conninfo('super')` and `_run_as_super` uses it. So `pg_server` sets the
  superuser's password again (`ALTER ROLE op_super PASSWORD ...`), same value, right after it verifies a
  container of its own. It never does this on a server named by `OP_TEST_DATABASE_URL`.
- Authentication stays on (`scram-sha-256` in the image's `pg_hba.conf`): a wrong password is still refused.
- `wal_level = minimal` needs `max_wal_senders = 0`, or the server refuses to start. Nothing under `tests/`,
  `src/` or `scripts/` uses replication, slots, `archive_*`, `pg_basebackup` or logical decoding. The only
  WAL function used, `pg_current_wal_lsn()` (`scripts/bench/_pgm_rows.py`), works at `minimal`, and
  backups use `pg_dump`.
- **Size log.** At each module database's teardown, `_database_copy` appends one JSON line `{module,
  database, bytes}` (`pg_database_size` just before the drop) to `$OP_TEST_DB_SIZE_LOG` when that
  variable is set. The wave 1 sweep uses it to measure every seed before the cache cap is chosen
  (5.3, "Eviction").

### 5.2 Scheduling (L2)

pytest-xdist collects in the **workers**, and each worker runs with `config.option.dist = "no"`
(`xdist/remote.py` `setup_config`). The controller only schedules what the workers report. So
`tests/fixtures/db_xdist_grouping.py` changes two things in two places:

1. **Controller** (`pytest_configure`, as today): when `selects_db(config.option.markexpr)` and `dist` is
   `load` (switch to `loadfile`, as today) **or already `loadfile`** (CI passes `--dist loadfile`
   explicitly), set `config.option.loadscopereorder = False`. xdist then keeps the order the workers
   collected, and CI runs the same code path as a local run.
2. **Every process that collects** (`pytest_collection_modifyitems`, `trylast=True`), gated on
   `selects_db(config.option.markexpr)` only, never on `dist`: sort the items **by file**, heaviest first,
   by the file sums of `.test_durations_db` (pytest-split's JSON: test id to seconds). Order inside a file
   is kept. A file with no timing is placed at the median file duration. Every worker reads the same file
   and sorts the same way, so the collections stay identical (xdist refuses differing ones). With no
   durations file the order is unchanged. pytest-split also uses `trylast` and keeps relative order when
   it picks a shard (`pytest_split/plugin.py`), so the order survives in CI whichever hook runs first.

`.test_durations_db` is written **once, after wave 2**, by a **cold** full-tier run (`--store-durations
--durations-path .test_durations_db`), because CI is always cold and its shards split on this file. A
warm local run then schedules converted seed files slightly early, which costs little and is accepted.
`scripts/dev/prune_test_durations.py --durations .test_durations_db` prunes it.

### 5.3 The seed cache (L3a)

**A recipe.** A plan module declares its seed as data, not as a fixture body:

```python
# tests/db/test_score_pages.py
def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'sp-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    ...                                   # the same SQL the module fixture runs today, unchanged
    for table in ('items', 'item_state', *RESULT_TABLES):
        conn.execute(f'VACUUM ANALYZE {table}')
    return {'project': str(project)}     # everything the tests read, as JSON

PG_SEED = Seed(_seed, defer_foreign_keys=('photos', 'items', 'item_state', 'detections'))

@pytest.fixture(scope='module')
def world(pg):
    with psycopg.connect(pg.conninfo('super'), autocommit=True,
                         cursor_factory=psycopg.ClientCursor) as conn:
        yield conn, uuid.UUID(pg.seed['project'])
```

- `Seed` lives in the new `tests/fixtures/seed_cache.py`. A recipe gets one superuser connection
  (autocommit, `ClientCursor`, `jit = off` as the application role has it) on the database being built. It writes only rows in that database: no
  files, no environment reads, no subprocess, nothing outside it. It returns a JSON-serialisable mapping,
  the **handle**.
- `pg` reads `PG_SEED` and `pg_module_own` reads `PG_MODULE_OWN_SEED` from `request.module`. The database
  yielded is a copy of the cached seed, with the handle on the new field `PgDatabase.seed` (a read-only
  mapping; empty when unseeded). Order of precedence in `pg`: the gate's seeded database
  (`OP_CH2_SEED_DATABASE`) first, as today; then `PG_SEED`; then the bare template. When
  `OP_CH2_SEED_DATABASE` or `OP_CH2_SEED_PROJECT` is set, `PG_SEED` is ignored, and a module fixture
  that reads `OP_CH2_SEED_PROJECT` keeps its gate branch as it is. The five gate fixture names (`planner`,
  `planned`, `plan_world`, `plan_project`, `plans`; `SEED_FIXTURES`) are never renamed.
- `defer_foreign_keys` names tables. Before the recipe, every foreign key with `conparentid = 0` (a
  partition child's cloned constraint cannot be dropped alone) whose `conrelid` or `confrelid` is one of
  them is saved (`conname`, table, `pg_get_constraintdef`, which keeps `DEFERRABLE` and `NOT ENFORCED`) and
  dropped. After the recipe they are re-added with the same names. Re-adding checks every row, so the
  guarantee is the one the row checks gave. The harness asserts that the count of foreign keys on those
  tables is the same before and after. A recipe that breaks a reference in either direction fails to
  build, and no entry is written.
- A seed that today runs with `SET session_replication_role = replica` (about 32 files under `tests/db`)
  keeps doing so inside its recipe. That switch also skips the statement triggers (the size counters),
  which `defer_foreign_keys` does not, so the lanes never swap one for the other.

**Where cached seeds live.** `CREATE DATABASE ... TEMPLATE` copies only within one server:

- `OP_TEST_SEED_SERVER_URL` set (a local run with the seed server up, 5.4): **seeded modules** build,
  cache and copy on that server. Every other module keeps its per-worker container, unchanged.
- Unset (CI, or the server is down): the worker's own `pg_server` is the cache for that run only. **The
  code path is the same**: build into a template, then copy. CI proves the copy path on every run, at a
  cost of about 2 s per seeded module.
- The first line of the run says which (`pytest_report_header`): `db seed cache: persistent <url>, image
  <id>` or `db seed cache: per run (OP_TEST_SEED_SERVER_URL unset)`.

**The base key.** The migrated base a seed starts from is checked against ground truth on every run,
not against a list of source files:

- `catalog fingerprint`: sha256 over the base's `pg_get_functiondef` of every non-system function,
  `pg_get_indexdef`, `pg_get_constraintdef`, `pg_get_triggerdef`, `pg_get_viewdef`, the policies
  (`pg_policies`), the column definitions (`pg_attribute` with `format_type`, defaults), the extension
  versions, and the rows of every table of the base. Rows are hashed as text, ordered, **without** columns
  of type `uuid`, `timestamp` and `timestamptz`, which the upgrade fills at random or from the clock.
  This catches the parts of the base that come from outside the migration folder: `src/db/models`
  constants, `src/db/sql/txt_search.sql`, `src/db/search_config.py`, and the rows `migrate.upgrade`'s
  `post_upgrade` writes (`sync_catalog`, `seed_builtin_engines`, `bootstrap_default_project`,
  `ensure_core_library`).
- Each run computes the fingerprint of **its own freshly migrated per-worker template** (`_pg_template`,
  5 s, built every run anyway) and of the cached base. If they differ, the base and every seed on it are
  stale.
- `base key` = sha256(catalog fingerprint, `SERVER_COMMAND` (the settings shared with the per-worker
  servers, not the seed server's durability settings), `SELECT version()`, the image id of the server
  that holds the cache). If the seed server's container image id differs from the current
  `POSTGRES_IMAGE` id, the persistent cache is refused for the run (per-run cache instead), and the header
  says why.

**The seed key.** A row is `(recipe id, base key, files hash)`. Several rows per recipe may coexist
(two worktrees with different recipe code or schemas do not evict each other). The database name is
`op_seed_<sha256(recipe id, base key, files hash)[:20]>`.

| Part | What it is |
|---|---|
| recipe id | `f'{module.__name__}:{recipe.__qualname__}'` |
| files | recorded while the recipe runs. (a) Every repository file in which code started (`sys.monitoring` `PY_START`, tool id 3 or 4 through `use_tool_id`, a named error if neither is free; 0, 1, 2 and 5 are the debugger, coverage, profiler and optimizer by convention). (b) Every repository file opened (an audit hook on the `open` event: `.sql`, `.json` data). (c) The repository modules named in the import statements of each file in (a), one level (AST): this catches constants-only modules. Each file is stored with its size, mtime and sha256. A lookup re-hashes only files whose size or mtime changed |
| files hash | sha256 over the sorted `(path, sha256)` list |
| age | `built_at` plus a maximum age `SEED_MAX_AGE = timedelta(hours=6)`, one constant in `seed_cache.py`. Seeds write `now()`-relative times (`tests/db/_plan_seed.py`), so an entry older than that is not used |

**The registry.** On the cache server, database `op_seed_registry`:

- `seed_cache_entries(db_name text primary key, recipe_id text, base_key text, files_hash text, files jsonb,
  handle jsonb, size_bytes bigint, built_at timestamptz, last_used_at timestamptz)`;
- `seed_runs(run_id text primary key, host text, pid int, started_at timestamptz, heartbeat_at timestamptz)`;
- `seed_server_boots(postmaster_start timestamptz primary key, recovered bool)`.

It sits outside the copied databases, so no test ever sees it (the alembic `check` tests would refuse
an extra table).

**Locks, all bounded.** `pg_try_advisory_lock` (and the `_shared` form) is retried with a deadline of 1,200 s,
below the seed setup limit. On timeout the worker fails with a named error,
`SeedBuildBusy(recipe, holder)`, where the holder is read from `pg_locks` and the holder's
`application_name` (which carries the run id). Builders and evictors take the recipe's key
**exclusive**. A worker copying a hit takes it **shared**, so copies run in parallel and an eviction
cannot drop a template mid-copy.

**The seed setup limit.** While a module's seed is looked up, built and copied, pytest-timeout's timer runs
with `SEED_SETUP_TIMEOUT_S = 1500` (`tests/fixtures/seed_timeout.py`, through pytest-timeout's own
`pytest_timeout_cancel_timer` / `pytest_timeout_set_timer` hooks) instead of the test's 400 s, and the test's
own timer starts again after it. A cold build at product size under twelve workers ran past 400 s (153 setups
in the round of 13 Dec). The limits nest: lock deadline < setup limit < `BUILD_STALE` (30 min).

**The flow for one seeded module:**

1. On the first use per run (once per process): register the run in `seed_runs`, then do the boot check
   (5.4), the orphan sweep and the eviction below.
2. Make sure the base exists: `op_seed_base_<base key[:16]>`, migrated with `migrate.upgrade` under its own
   exclusive key.
3. Look up rows for `(recipe id, base key)` that are younger than `SEED_MAX_AGE` and whose files still
   hash to `files hash`. On a **hit**, take the key shared, copy, set `last_used_at`, release.
4. On a **miss**, take the key exclusive. Run `DROP DATABASE IF EXISTS <name>_build WITH (FORCE)`, then
   `CREATE DATABASE <name>_build TEMPLATE <base>`. Defer the foreign keys, run the recipe under the
   recorder, re-add the keys and check the count. Close the connection. Then `ALTER DATABASE ... RENAME TO
   <name>`; `ALTER DATABASE <name> WITH ALLOW_CONNECTIONS false IS_TEMPLATE true`; insert the row last.
   Then copy as for a hit.
5. The copy is `CREATE DATABASE op_t_<run>_<worker>_<n> TEMPLATE <name> STRATEGY <S>`, where `<S>` is
   `FILE_COPY` on a run's own server (RAM, no fsync: measured faster) and `WAL_LOG` on the seed server
   (`FILE_COPY` forces two checkpoints per copy, and on that durable shared server they flushed every
   builder's pages: 406 checkpoints in 58 min in the round of 13 Dec). `CREATE` and `RENAME` retry up to 10 times, 0.5 s apart, on SQLSTATE
   55006 ("being accessed by other users"): a client's `close()` returns before its backend has exited.
6. Yield the copy as today (row-level-security guard registered, dropped at module end). Each copy
   updates the run's `heartbeat_at`.

**Orphan sweep** (step 1, under a global exclusive key; only one process does it):

- drop every `op_t_*` database whose run id is not in `seed_runs`, or whose run's `heartbeat_at` is older
  than 2 h, or whose run is on this host with a pid that is not alive;
- drop every `*_build` database older than 30 min (its name carries no row);
- drop every `op_seed_base_*` and `op_seed_*` database that has no registry row, and delete rows whose
  database is gone.

**Eviction** (step 1, same key): drop entries older than `SEED_MAX_AGE`, then the least recently used
while the total exceeds `OP_TEST_SEED_CACHE_GB`. A drop runs `IS_TEMPLATE false` and then `DROP DATABASE`.
The default cap is **set from the wave 1 size log** and is never below the working set: at least 1.25
times the sum of all seed sizes for one base. Every full run touches every seed once, so with LRU a cap
below the working set gives a 0% hit rate. If that sum is too large for the disk, the owner decides.
Seeds are never shrunk, because that would weaken a plan test.

**Hazards the conversion lanes handle:**

- A random value made at import and used by both the seed and the tests (`KEY_BASE =
  secrets.randbelow(...)`, a fixed `uuid4()`) would differ between the build run and a later run. Every
  such value moves into the recipe and comes back through the handle.
- A test that reads the Python clock (`datetime.now`, `date.today`, `time.time`; 28 files under `tests/db`
  do) next to an exact count over a time window can turn red from seed age alone. The lane checks each
  such test and puts the file on the exception list if age could matter.
- A seed that writes files, reads `tmp_path`, reads the environment inside the seed, spawns a process,
  or depends on a fixture parameter is not a recipe. It stays as it is and goes on the exception list
  with the reason.
- A module that uses `tests/db/_pg_client_tools.py` (the PostgreSQL client tools run inside the test
  server's container) cannot use the seed server, which has no `container`. The guard refuses
  `PG_SEED` in such a module.
- A module with several worlds (`tests/db/test_sharing_plans.py`) gets one recipe that builds them all
  and returns one handle per world.

### 5.4 The seed server for local runs (L3b)

`docker/test/compose.seed.yml`, always run with `docker compose -p op-test-seed`:

- service `seed-pg`, image `${POSTGRES_IMAGE}` (the tag the fixture builds), `restart: unless-stopped`, a
  `pg_isready` healthcheck, `shm_size: 16gb` (a parallel index build takes a `maintenance_work_mem`
  segment of 1 GB from `/dev/shm`, and twelve workers build at once: 1gb failed in the round of 13 Dec),
  published on `127.0.0.1:${OP_TEST_SEED_SERVER_PORT:-4620}`
  (4620 is free on the host and unused in the repository; it goes into the port list of `CLAUDE.md`);
- command: the shared settings of `SERVER_COMMAND` **with durability on**: `fsync = on`,
  `full_page_writes = on`, `synchronous_commit = on`. Seeds are built rarely, so durability costs little.
  A cache that outlives the run must not hold a seed damaged by a crash. `max_wal_size = 32GB`, not the
  workers' 1GB (their WAL is RAM): on disk at 1GB twelve builders checkpointed every few seconds, each
  checkpoint made every next page change log a full page, and builds ran past the test timeout;
- data in a bind mount, `<main checkout>/.claude/cache/test-seed-pg/` (the main checkout is found with
  `git rev-parse --git-common-dir`, so every worktree shares one cache). It is on the NVMe drive, never a
  Docker volume: Docker's data root on this host is a network drive. Seeded modules therefore run on
  disk-backed data, not RAM as in the rest of the harness (`tests/fixtures/postgres.py`, the server
  comment). The smoke measures their test times against a per-worker run;
- `user: "${UID}:${GID}"` with `/etc/passwd:/etc/passwd:ro` mounted, as the postgres image's "Arbitrary
  --user Notes" require (initdb otherwise fails with "could not look up effective user ID"). The files
  then belong to the developer;
- `.claude/cache/` goes in `.gitignore` next to `.claude/worktrees/`.

`tests/fixtures/seed_server.py` (argparse) has `url`, `status` (the cache size, the entry count, and the
image ids of the running container and of the current `POSTGRES_IMAGE` tag) and `reset`. `reset` drops
every `op_seed_*` and `op_t_*` database and empties the registry, through SQL. It deletes no files.
Removing the folder itself is an owner-run clean-up.

**Boot check (crash detection).** PostgreSQL resets all cumulative statistics when it starts from an
unclean shutdown, and keeps them across a clean one (PostgreSQL "The Cumulative Statistics System",
27.2.1). On the first use per server start, which is a `pg_postmaster_start_time()` not yet in
`seed_server_boots`, the harness reads `stats_reset` of `pg_stat_checkpointer`. If it is not older than
the postmaster start and the registry already holds entries, the server recovered from a crash. Then
every entry is dropped (rebuilt on demand) and the boot is recorded with `recovered = true`. With
`fsync = on` the data is consistent after recovery anyway, but a build that was in flight is discarded
this way, and the rule fails closed.

`make test-seed-server` starts it, and `make test-seed-warm` runs `pytest tests/ -m db --seed-warm`. That
option, from `seed_cache.py`, builds the seed of every selected `PG_SEED` module and runs no test, so a
morning run can start warm. `make test-db` sets `OP_TEST_SEED_SERVER_URL` from `seed_server.py url` when
the service is healthy. Nothing in pytest starts a container that outlives the session.

### 5.5 Tiers and who runs them (L8, after L9)

**Full tier** (`make test-db`): `pytest tests/ -q -n ${DB_WORKERS:-12} -m db --no-cov`. Every test runs,
`slow` included. It is **the proof**:

- for a PR, the CI `db` job (8 shards) is the gate;
- for a merged batch, the coordinator's wave sweep is the gate (global rules: one sweep per wave on the
  integration branch).

The Makefile takes no host lock. The coordinator takes the host's private lock wrapper around a sweep,
under that wrapper's rules (it is not in the repository).

**Commit tier** (`make test-db-commit`, new `scripts/dev/db_tier.py --commit`): a **partial** run.

1. Changed files are `git diff --name-only $(git merge-base HEAD @{u})` plus the working tree (`--base REF`
   overrides the base).
2. **Full-tier triggers** (the runner says so and runs the full tier): any change under
   `src/db/migrations/`, `src/db/models/`, `src/db/sql/`, `src/db/session.py`, `src/db/engine.py`,
   `src/db/roles.py`, `src/db/search_config.py`, `scripts/db/`, `tests/conftest.py`, `tests/fixtures/`,
   `docker/postgres/`, `pyproject.toml`, `requirements*.txt`.
3. **Isolation sweep trigger**: a change under `src/routers/`, `src/core/auth.py` or
   `src/routers/_access.py` always selects `tests/curation/cross_project_leak/`, `slow` or not.
4. Otherwise the selected files are: changed test files that carry `db` tests; db test files that import
   a changed test helper (a static AST scan of `tests/**`; helpers are imported by bare name from
   `tests/db`, `tests/library`, `tests/storage`, see `tests/conftest.py`); and the db test files mapped from
   changed `src` files **by the method L9 picks**.
5. It runs `-m 'db and not slow'` on those files at `-n 8`. It prints the selection, the reason for each
   file and the stored duration total. It writes its JUnit with the test-suite name `db-commit-PARTIAL`,
   and its last line says `PARTIAL: the full tier is the proof`.
   `scripts/dev/gate_verdict.py` refuses a `db-commit-PARTIAL` JUnit as db proof.

**Who runs the commit tier.**
- A person at the keyboard, after a change.
- The coordinator, checking a single-area fix before it goes into the next wave.
- Never a lane. The owner decided on 12 Dec to keep the global rule "No database ... runs in a lane,
  not even a short one" (section 12). Lanes list their db tests as pending, and the coordinator runs the
  commit tier on them at merge time.
- Never per commit inside a wave, and never instead of the wave sweep.

**`slow` marker.** The existing marker (`pyproject.toml`: "waits out real time for more than a minute")
is widened to "takes more than a minute on a quiet host: waits out real time, or runs a thousand-step
property or a whole-route sweep". L8 puts it on the tests of 2.2 items 5 to 7. The native tier selects by
`-m native`, so the wider meaning changes nothing there.

## 6. Expected effect

| Step | Worker-seconds after (from 22,661) | How it was estimated |
|---|---|---|
| `scram_iterations` (5.1) | about −950 to −1,400 | 59% of the profiled connect share |
| Seed cache warm (L3a, L4 to L7) | seeds ~8,800 → ~250 (about 107 copies of ~2 s; more if the copy is slower under contention, measured in the smoke) | measured idle `FILE_COPY` |
| Seed cache cold | seeds ~8,800 → **unconfirmed**, between ~5,500 (foreign keys deferred, estimated) and ~8,800 | measured in the smoke on the three pilots |
| L2 ordering + more workers | wall ≈ work / workers / 0.9, with the longest file (~8 min) overlapped | xdist scheduling |
| **Total, warm** | **~12,500** | 14.5 min at `-n 16`, 19 min at `-n 12` on a quiet host |
| **Total, cold** | **~17,500 to 20,000** (unconfirmed) | 20 to 23 min at `-n 16` |

What stays is the "everything else" bucket: product round trips (a new connection per task
transaction; `config_store.ensure_fresh` per request: 8.6 s of 189 s in the profiled route files).
Changing those is product work, out of scope here (0.8.0 scope freeze). Section 10 keeps the profiles
for a later issue.

## 7. Lanes

The rules of the global `CLAUDE.md` apply. One lane is one worktree under `.claude/worktrees/<lane>`
with its own branch. Lanes write code and run **light checks only**: offline unit tests, ruff, mypy, the
hooks on touched files. **No database or container run in a lane.** The db tests a lane writes are
listed as "pending wave run". The coordinator merges with `--no-ff`, runs the smoke and the sweeps,
and sends reds back to one lane. Python is the main checkout's `.venv` by absolute path. Each brief
carries the 8-line corner-cut checklist and its card only. **One writer per file per wave.** In wave 1,
`tests/fixtures/postgres.py` belongs to L3a and the `Makefile`, `CONTRIBUTING.md`, `CLAUDE.md`,
`.gitignore`, the docs-site page and `scripts/docs/check_docs_vs_code.py` belong to L3b. In wave 3 the
`Makefile`, `CONTRIBUTING.md`, `pyproject.toml` and docs belong to L8.

### Prerequisite

**main-sync merged.** The coordinator's main-sync lane merges v0.7.0 and `main` into `int/v080` and
renumbers the colliding migrations. It brings the 8-shard CI `db` job, `max_wal_size = 1GB`,
`scripts/dev/ci_resource_sampler.sh` and `tests/test_ci_db_job.py`. Wave 1 lanes branch from the tree with
main-sync merged. Nothing is cherry-picked.

### Wave 1 (three lanes in parallel)

**L2 scheduling** (Sonnet, effort medium). Files: `tests/fixtures/db_xdist_grouping.py`,
`tests/test_db_xdist_grouping.py`. Nothing else.
- Change as in 5.2: the controller turns `loadscopereorder` off for `load` and `loadfile`; the sort hook
  runs in every collecting process, gated on `selects_db` only.
- Tests (offline, each seen red first): extend the existing subprocess test, which runs real xdist on a
  planted tree. With a planted `.test_durations_db`, each worker logs the files in the order it received
  them, and the log shows the heaviest file first. The same holds with `--dist loadfile` passed
  explicitly. With no durations file the order is the collection order. A run without `db` is untouched.
  A faked config is not enough: it passed while the real run would stay unordered.

**L3a seed cache core** (Sonnet, effort high: the riskiest card). Files: new `tests/fixtures/seed_cache.py`;
`tests/fixtures/postgres.py` (5.1 settings, the `op_super` re-password, the size log, `pg` and
`pg_module_own` honouring the declarations with the gate path first, `PgDatabase.seed`, `_database_copy`);
`tests/test_pg_container_holder.py`; `tests/test_pg_seed_database.py` (its `_Request` stub answers only
`_pg_template`, so extend it and keep its assertions that the gate path neither copies nor drops); new
`tests/codegen/test_seed_recipes.py` (the guard); the three pilots `tests/db/test_score_pages.py`,
`tests/db/test_review_queue.py`, `tests/db/test_understand_plans.py`.
- **Guard** `tests/codegen/test_seed_recipes.py` (offline). For every module that declares `PG_SEED` or
  `PG_MODULE_OWN_SEED`: the recipe takes one parameter; no module-level name built from `secrets`,
  `random`, `uuid4` or `os.environ` is used inside the recipe; the module does not import
  `_pg_client_tools` or `subprocess`.
- **Offline tests** (red first). The catalog-fingerprint SQL leaves out `uuid` and time columns. The base
  key changes with `SERVER_COMMAND` and with the image id. The recorded-file check misses when a recorded
  file, an opened data file or a one-level imported constants module changes, and hits when none does
  (a recipe module written under `tmp_path`). A handle that is not JSON is refused. Eviction drops entries
  over `SEED_MAX_AGE` first, then least recently used, until under the cap (a pure function over rows).
  The orphan selection picks copies of dead or stale runs and old `_build` databases (a pure function).
  The retry on 55006 stops after 10 tries. `SERVER_COMMAND` holds the four new settings and no
  `synchronous_commit` (it stays on).
- **db tests** (pending the smoke), `tests/db/test_test_server_settings.py`: `SHOW wal_level` is `minimal`;
  the app role's and `op_super`'s `rolpassword` start with `SCRAM-SHA-256$1:`; a wrong app-role password
  raises `psycopg.OperationalError`.
- **db tests** (pending the smoke), `tests/db/test_seed_cache.py`. Each one names how it was seen red,
  in the smoke:
  1. **Two copies are independent.** Copy A writes a marker row; copy B does not see it; a third copy
     still has the recipe's 1,000 rows. Red: point B at A.
  2. **The template refuses connections.** `psycopg.connect` to the cached database raises. Red: leave
     out `ALLOW_CONNECTIONS false`.
  3. **A copy plans like the original.** For a 100,000-row recipe (`_plan_seed.library`), the `EXPLAIN`
     text of one index read is the same on the build database (before it closes) and on a copy. Red:
     `DELETE FROM pg_statistic` on the copy.
  4. **Deferred foreign keys are checked, both ways.** A recipe that inserts an `items` row with no
     photo fails to build, and so does one that deletes a referenced photo. Neither writes a row.
  5. **Concurrent lookups build once.** Two threads ask for one recipe: one build, two copies.
  6. **A stale base is caught.** A cached base whose fingerprint differs from this run's template is not
     used.
  7. **An orphan is swept.** A planted `op_t_<dead run>_gw0_1` and a planted `<name>_build` are dropped
     on the first use.
  8. **A crash is detected.** After `pg_ctl stop -m immediate` and a restart of a scratch container
     (`pg_stat_reset_shared` cannot fake it), every entry is dropped.

**L3b seed server, Makefile and docs** (Sonnet, effort medium). Files: new `docker/test/compose.seed.yml`;
new `tests/fixtures/seed_server.py`; `Makefile` (`test-seed-server`, `test-seed-warm`, and `test-db` with
`-n $(DB_WORKERS)` default 12 and the `OP_TEST_SEED_SERVER_URL` pass-through; drop the explicit
`--dist loadfile`, which the plugin sets); `.gitignore` (`.claude/cache/`); `CLAUDE.md` (port 4620 in
the port list, the db tier commands); `CONTRIBUTING.md` (the db tier paragraph);
`scripts/docs/check_docs_vs_code.py` (add `tests/fixtures/seed_cache.py` and `tests/fixtures/seed_server.py`
to `_TEST_ENV_FILES`, so the new `OP_TEST_*` names in the docs resolve); the docs-site page that
describes the test tiers (`rg -l "test-db" docs-site/docs`).
- Offline tests (red first), `tests/scripts/test_seed_server.py`: `url` builds the URL from the port and
  the test superuser; `status` formats size, count and both image ids; `reset` emits only `DROP DATABASE`
  and registry statements (a recorded fake connection).

**Wave 1 smoke (coordinator, before any full sweep; gates wave 2).** With the seed server up:

1. `tests/db/test_test_server_settings.py` and `tests/db/test_seed_cache.py`, with each red shown as its
   card says.
2. The three pilots: cold, then warm. Record build and copy times per seed. Also run the `score_pages`
   seed three times per single change (`defer_foreign_keys` alone, `wal_level=minimal` alone,
   `maintenance_work_mem=1GB` alone) and attribute each gain.
3. **Contention.** 12 processes copy one seed and drop their copies, five rounds each, once with
   `FILE_COPY` and once with `WAL_LOG`, on the seed server (`fsync = on`). Record wall time per copy. Pick
   the strategy for 5.3 step 5 from that.
4. The pilots' test times on the seed server against a run with `OP_TEST_SEED_SERVER_URL` unset.

**Wave 1 sweep (coordinator, after the smoke):** the full tier at `-n 12` with `OP_TEST_DB_SIZE_LOG` set,
`--junitxml`, and `gate_verdict.py --ids` from `gate_collect_ids.sh`. From the size log, report the size of
every seed and their sum, then set the default of `OP_TEST_SEED_CACHE_GB` (5.3, "Eviction") in a small
follow-up commit by L3a.

### Wave 2 (after the smoke is green; the full sweep need not be finished)

**L4 to L7 recipe conversions** (Sonnet, effort medium each). For each file:
- turn the module seed into a recipe and `PG_SEED` (or `PG_MODULE_OWN_SEED`);
- list the loaded tables in `defer_foreign_keys` (the tables of the big `INSERT ... SELECT generate_series`
  statements);
- move import-time random values into the handle;
- keep a gate branch (`OP_CH2_SEED_PROJECT`) exactly as it is;
- check clock reads next to exact counts (5.3);
- leave every test body and assertion as it is.

A file that cannot be a recipe stays as it is, with one line in the lane report ("file: reason"). A
per-test seed (marked `fn`) becomes a module recipe only when each test only reads it. Run the guard
`tests/codegen/test_seed_recipes.py` (from L3a), ruff, mypy and the hooks on the touched files. Every db
run is pending the wave. Shared seed helpers (`tests/db/_plan_seed.py`, `_vector_world.py`,
`_item_read_support.py`, ...) are **not edited** by L4 to L7, which only call them. A needed helper change
goes to the coordinator first. The numbers below are T5 seed seconds.

- **L4** (25 files): `tests/db/test_kept_originals_plans.py` (402, fn), `tests/db/test_accounts_plans.py` (27), `tests/db/test_box_vector_stream.py` (136, fn), `tests/db/test_calendar_album_plans.py` (96), `tests/db/test_combine_record.py` (86), `tests/db/test_core_people_plans.py` (104), `tests/db/test_draw_writes.py` (32), `tests/db/test_exclusion_sweep_plans.py` (167), `tests/db/test_export_manifest.py` (37), `tests/db/test_folder_plans.py` (68), `tests/db/test_item_text_words.py` (40), `tests/db/test_label_writes.py` (66), `tests/db/test_library9_plans.py` (324, uses `pg_module_own` too), `tests/db/test_library_organise_plans.py` (81), `tests/db/test_library_photos_plans.py` (97), `tests/db/test_library_timeline_plans.py` (76), `tests/db/test_near_dup_filter.py` (110), `tests/db/test_plate_text_library_plans.py` (155), `tests/db/test_plate_text_pass_plans.py` (45), `tests/db/test_plate_text_purge_plans.py` (87), `tests/db/test_project_counts_plans.py` (56), `tests/db/test_region_impact_reads.py` (58), `tests/db/test_storage_row_level_security.py` (69), `tests/db/test_tradition_plans.py` (92), `tests/sharing/test_album_authz.py` (49, fn).
- **L5** (27 files): `tests/db/test_core_candidates_plan.py` (217, fn), `tests/db/test_vector_state_counts.py` (266), `tests/db/test_automation_plans.py` (38), `tests/db/test_capture_record_plans.py` (61), `tests/db/test_graph_places_plans.py` (93), `tests/db/test_item_provenance_plans.py` (86), `tests/db/test_library9_stage3_plans.py` (265), `tests/db/test_library_index_plans.py` (68), `tests/db/test_meanings_build_plans.py` (105), `tests/db/test_memories8_plans.py` (30), `tests/db/test_memory_timeline_plans.py` (111), `tests/db/test_near_dup_keys.py` (70, fn), `tests/db/test_phone_plans.py` (140), `tests/db/test_photo_refresh_plans.py` (130), `tests/db/test_plate_text_count_plans.py` (32), `tests/db/test_plate_text_group_plans.py` (51), `tests/db/test_region_box_edits.py` (76), `tests/db/test_region_writes.py` (66), `tests/db/test_staged_analysis_plans.py` (46), `tests/db/test_training_candidates.py` (97), `tests/db/test_training_protection_plans.py` (40), `tests/db/test_training_set_export_plans.py` (82), `tests/db/test_training_set_plans.py` (56), `tests/db/test_vector_stream.py` (96), `tests/db/test_video_plans.py` (165), `tests/db/test_video_playables_plans.py` (88, fn), `tests/db/test_video_reanalysis_plans.py` (177, fn).
- **L6** (26 files): `tests/db/test_video_object_search_plans.py` (211), `tests/db/test_video_moment_list_plans.py` (154), `tests/db/test_body_link_plans.py` (166), `tests/db/test_cluster_run_end_to_end.py` (28, fn), `tests/db/test_cohort_counts.py` (77), `tests/db/test_core_ingest_reads_plans.py` (95), `tests/db/test_core_library_plans.py` (177), `tests/db/test_erasure_copy_plans.py` (97), `tests/db/test_exclusion_plans.py` (141), `tests/db/test_export_counts.py` (47), `tests/db/test_face_identity_plans.py` (134), `tests/db/test_ingest_record_plans.py` (38), `tests/db/test_item_reads.py` (58), `tests/db/test_library_people_plans.py` (107), `tests/db/test_library_send_plans.py` (86), `tests/db/test_memory_cleanup.py` (62, fn), `tests/db/test_near_dup_visibility_plans.py` (102), `tests/db/test_prints_plans.py` (91), `tests/db/test_raw_labels.py` (83), `tests/db/test_region_text_plans.py` (54), `tests/db/test_rerun_plans.py` (67), `tests/db/test_row_level_security.py` (68), `tests/db/test_stack_plans.py` (118), `tests/db/test_video_prepare_plans.py` (76, fn), `tests/events/test_listener_fanout.py` (37, fn), `tests/library/test_cleanup_merge.py` (41, fn), `tests/library/test_memory_catalogue.py` (19, fn). (`tests/db/test_score_pages.py` and `tests/db/test_understand_plans.py` are L3a's pilots.)
- **L7** (26 files): `tests/db/test_video_prompt_plans.py` (166), `tests/db/test_audit_reads.py` (69), `tests/db/test_erasure_plans.py` (166), `tests/db/test_export_region_clusters.py` (52), `tests/db/test_field_presence_plans.py` (146), `tests/db/test_fold_rebuild.py` (196), `tests/db/test_gallery_load_plans.py` (135), `tests/db/test_holdout_freeze.py` (97), `tests/db/test_ingest_reads_plans.py` (75), `tests/db/test_label_op_reads_plans.py` (108), `tests/db/test_library_places_plans.py` (79), `tests/db/test_memory_subjects_plans.py` (92), `tests/db/test_path_repair_plans.py` (64), `tests/db/test_plate_text_library_search_plans.py` (39), `tests/db/test_project_predicate_plans.py` (112), `tests/db/test_query_audit_plans.py` (47), `tests/db/test_region_eval_reads.py` (30), `tests/db/test_region_row_pages.py` (42), `tests/db/test_review_region_status_plans.py` (57), `tests/db/test_sharing_plans.py` (95, several worlds), `tests/db/test_state_plans.py` (83), `tests/db/test_vchord_index.py` (193), `tests/db/test_vector_search.py` (104, fn), `tests/db/test_vlm_work_list_plans.py` (66), `tests/db/test_vote_result_plans.py` (86), `tests/library/test_person_pin.py` (24, fn).

`tests/records/test_operation_retention.py` is a property test, not a seed. L8 marks it `slow`, and no
conversion lane touches it.

**L9 commit-tier selection measurement** (Sonnet, effort high). It writes no repository code. Its output
is a dated note in `.claude/work/` that the coordinator folds into this plan.
- Compare three ways to map changed `src` files to db test files over the **last 50 merges**:
  (a) the two-level AST import scan;
  (b) a file map from one coordinator run with `--cov=src --cov-context=test` (pytest-cov contexts,
      reduced to test file per `src` file);
  (c) pytest-testmon in a scratch copy under `.claude/tmp/`.
- Report, for each: the selected-file count and estimated time distribution (p50, p90 at `-n 8`, from T5
  file times); the share of merges that fall back to the full tier; recall against the reds of past
  rounds (`.claude/work/round_*/REDS.md` and the commits that fixed them).
- Note the known limits: code run in a module fixture is charged to the module's first test in (b) and
  (c); a migration or data change is seen by none of them, which is why the triggers exist.

**Wave 2 sweep (coordinator):**
1. With the seed server up, `seed_server.py reset`, then a **cold** full tier at `-n 12` with
   `--store-durations --durations-path .test_durations_db`. Commit `.test_durations_db`.
2. Right after, a **warm** full tier at `-n 12`, then once at `-n 16` in an exclusive host window (the
   private lock wrapper, agreed with the peer sessions) for the quiet-host number.
3. Record wall time, the JUnit sum, `uptime` at start and end, and `seed_server.py status`.

### Wave 3

**L8 tiers and markers** (Sonnet, effort medium; starts after L9's note and after L4 to L7 merge). Files:
- new `scripts/dev/db_tier.py` (header, `--help`, `--commit`, `--full`, `--base`, `--dry-run` printing the
  selection, with the `src` mapping L9 picked);
- `tests/scripts/test_db_tier.py`;
- `scripts/dev/gate_verdict.py` and its test (refuse a `db-commit-PARTIAL` JUnit as db proof);
- `Makefile` (`test-db-commit`);
- `pyproject.toml` (the wider `slow` description);
- `@pytest.mark.slow` on: `test_every_scoped_route_stays_inside_the_bound_project`,
  `test_a_thousand_inserts_into_one_gap_never_refuse_and_undo_restores_the_order`,
  `test_a_reorder_stays_stable_over_a_thousand_moves`,
  `test_a_thousand_random_memory_claims_rebuild_to_the_same_rows`,
  `test_a_thousand_days_keep_every_rule_of_the_pick`,
  `test_the_month_counts_equal_a_group_by_of_photo_state_after_acts_undo_and_rebuild`,
  `test_every_summary_equals_a_recount_after_every_act`,
  `test_rule_runs_and_import_batches_never_evict_a_persons_bulk_act`,
  `test_one_hundred_thousand_claims_are_appended_and_the_rate_is_printed`,
  `test_the_month_counts_equal_a_group_by_after_1000_random_acts_and_an_undo`, the 10,000-photo test of
  `tests/library/test_keyword_rename.py`, and every test of `tests/curation/test_assist_loop_kill_resume.py`
  and `tests/curation/test_assist_loop_pause_cycles.py`;
- `CONTRIBUTING.md` and the docs-site test page (both tiers, who runs them, their measured times, the
  partial nature of the commit tier).

Offline tests (red first):
- a migration change selects the full tier;
- a router change selects the isolation sweep although it is `slow`;
- a changed test helper selects every file importing it;
- the L9 mapping selects the expected files on a fake tree under `tmp_path`;
- a change that reaches no db file selects nothing and says so;
- the command line holds `-m 'db and not slow'`;
- the JUnit suite name is `db-commit-PARTIAL`;
- `gate_verdict.py` refuses it.

**Wave 3 measurement (coordinator):** the commit tier on the last 50 merges (`--base <merge>^1`, timed
with `--dry-run` plus T5 file times, and run for real on 10 of them). Report the distribution and the
full-tier fallback share, then set the commit-tier commitment in section 1.

**L10 indexes after load** (Sonnet, effort medium; only if cold runs still miss their goal). Add
`defer_indexes` to `Seed` (same names, from `pg_get_indexdef`), run every plan file on it in one wave, and
adopt it only if no plan test changes outcome **and** a sample of 20 `EXPLAIN` texts is identical. Any
flip means no.

## 8. Verification

1. **Nothing lost.** `scripts/dev/gate_collect_ids.sh db <out> tests/ -m db` before and after: the same ids
   (plus the new tests by name). No test moves from passed to skipped or deselected.
   `scripts/dev/gate_verdict.py --junit <out> --ids db=<ids>` exits 0 or names only the round's known reds.
2. **Same pass set.** Every id that passed in T5 passes after (a 10-line comparison of the two JUnit files
   in the sweep notes; the round's reds are fixed by their own lanes, not here).
3. **Isolation holds.** `tests/db/test_seed_cache.py` 1 to 8 pass, each seen red as written in L3a. The
   existing guards keep passing: `tests/db/test_migrations.py` (one head, `alembic check`), the
   row-level-security scope guard in `tests/fixtures/postgres.py`, `tests/curation/cross_project_leak/`, and
   `tests/test_pg_seed_database.py` (the gate path neither copies nor drops).
4. **Timed.** The wave 2 numbers against section 1. The sweep note records the host load and the
   worker count. A commitment missed under load is re-measured in an exclusive host window before anyone
   calls it missed.
5. **Cache size.** Report the sum of all seed sizes (wave 1 size log) and the warm cache size (wave 2).
   The cap is at least 1.25 times the working set. If that does not fit the disk, the owner decides.
   Seeds are never shrunk.

## 9. Docs consulted

- PostgreSQL 18, "CREATE DATABASE" (`STRATEGY WAL_LOG | FILE_COPY`; `FILE_COPY` "forces the system to
  perform a checkpoint both before and after"; template sessions): https://www.postgresql.org/docs/18/sql-createdatabase.html
- PostgreSQL 18, "Template Databases" (`datallowconn`, `datistemplate`): https://www.postgresql.org/docs/18/manage-ag-templatedbs.html
- PostgreSQL 18, "Non-Durable Settings": https://www.postgresql.org/docs/18/non-durability.html
- PostgreSQL 18, "Populating a Database" (remove foreign keys, remove indexes, `maintenance_work_mem`):
  https://www.postgresql.org/docs/18/populate.html
- PostgreSQL 18, "Write Ahead Log" (`wal_level`: minimal "logs no row information for permanent relations
  in transactions that create or rewrite them"; "will not even start in this mode if `max_wal_senders` is
  non-zero"): https://www.postgresql.org/docs/18/runtime-config-wal.html
- PostgreSQL 18, "Connections and Authentication" (`scram_iterations`, no effect on existing passwords):
  https://www.postgresql.org/docs/18/runtime-config-connection.html
- PostgreSQL 18, "The Cumulative Statistics System" 27.2.1 (statistics kept across a clean shutdown,
  "all statistics counters are reset" after an unclean one; `pg_stat_checkpointer.stats_reset`):
  https://www.postgresql.org/docs/18/monitoring-stats.html
- PostgreSQL 18, "SAVEPOINT": https://www.postgresql.org/docs/18/sql-savepoint.html ; "Advisory Locks":
  https://www.postgresql.org/docs/18/explicit-locking.html#ADVISORY-LOCKS
- SQLAlchemy 2.0, "Joining a Session into an External Transaction (such as for test suites)":
  https://docs.sqlalchemy.org/en/20/orm/session_transaction.html#joining-a-session-into-an-external-transaction-such-as-for-test-suites
- pytest-xdist, "Distributing tests across multiple CPUs": https://pytest-xdist.readthedocs.io/en/stable/distribution.html ;
  installed 3.8.0 source: `xdist/plugin.py` (`--loadscope-reorder`, default on), `xdist/remote.py`
  (`setup_config` sets `dist = "no"` in workers), `xdist/scheduler/loadscope.py` (`schedule()` sorts scopes by
  test count)
- pytest, "How to use fixtures", scope: https://docs.pytest.org/en/stable/how-to/fixtures.html
- pytest-split (`--store-durations`, `--durations-path`, `duration_based_chunks`): https://github.com/jerry-git/pytest-split
- pytest-postgresql (`DatabaseJanitor`, template plus `load`): https://github.com/dbfixtures/pytest-postgresql
- pytest-testmon: https://testmon.org/ ; pytest-cov contexts: https://pytest-cov.readthedocs.io/en/latest/contexts.html
- Python 3.12 `sys.monitoring` (PEP 669): https://docs.python.org/3.12/library/sys.monitoring.html ; audit
  events (`open`): https://docs.python.org/3.12/library/audit_events.html
- Docker official `postgres` image, "Arbitrary --user Notes": https://hub.docker.com/_/postgres
- Docker Compose, `restart`, `healthcheck`: https://docs.docker.com/reference/compose-file/services/

## 10. Evidence kept for later

- Profiles of 12 Dec (planner scratch, not committed):
  - the 1,000-move album test: 280 s; 3,637 connections at 17 ms; 50,203 statements, about 50 per move;
  - the two route files: 189 s; 34 s connecting; `config_store.ensure_fresh` 8.6 s over 1,904 calls.
- Seed bench (the `score_pages` world: one project of 100,000 and a neighbour of 400,000, with detections
  and region results), same host, load 38 to 44, **one run per variant**:

  | Variant | Load | Index build | VACUUM | Total | Size |
  |---|---|---|---|---|---|
  | as it is | 187.7 s | — | 9.3 s | 197.0 s | 1,376 MB |
  | `wal_level=minimal` and `maintenance_work_mem=1GB` together | 157.8 s | — | 6.7 s | 164.5 s | 1,376 MB |
  | secondary indexes after | 101.2 s | 16.9 s | 7.5 s | 125.6 s | 1,086 MB |
  | indexes and 71 foreign keys after (keys re-added in 3.0 s) | 28.6 s | 23.1 s | 8.9 s | 60.6 s | 1,087 MB |

- T5 per-file table: `.claude/work/round_2026-12-12/T5.xml` (the coordinator keeps it until wave 2 has run).

## 11. Risks

| Risk | Guard |
|---|---|
| A stale cached seed hides a regression | The base is compared with a template migrated in this run (catalog fingerprint); the server and image ids are in the key; recipe files are recorded three ways; an age limit applies; test 3 proves a copy plans like the original; test 6 proves a stale base is refused; CI never reuses across runs |
| A recipe reads something the recorder misses (a constant two imports away) | The one-level import rule, the guard, the recipe rules; the catalog check covers the whole base. Residual and documented |
| One shared seed server couples the seeded modules (the reason per-worker servers came in) | Only seeded modules use it; copies take a shared lock and run in parallel; the copy strategy is chosen under 12-way contention in the smoke; the fallback is to stop the seed server (same code path, per-run cache) |
| Crashed runs leak databases on the persistent server | The orphan sweep (runs, heartbeats, `_build` age, rows without databases); test 7 |
| A crash damages a cached seed | `fsync = on`, `full_page_writes = on` on the seed server; the boot check drops every entry after a recovery; test 8 |
| A peer's long build looks like a hang | Bounded lock waits (1,200 s), then `SeedBuildBusy` naming the holder |
| Disk use on the local data drive | The cap is sized from the measured working set in wave 1; the size is reported in wave 2; removing the cache folder is an owner-run clean-up |
| The commit tier misses a break | It is labelled PARTIAL on screen and in the JUnit; `gate_verdict.py` refuses it as proof; the triggers cover migrations, fixtures and the isolation sweep; the CI job and the wave sweep are the gates; L9 measures recall |
| Lanes running db commit tiers in parallel load the host | Lanes never run it (owner, 12 Dec); the coordinator runs the commit tier at merge |
| `wal_level=minimal` changes a tested behaviour | No test uses replication (checked); the L3a db test pins it; the wave sweep is the proof |
| Seed helpers edited by four lanes at once | L4 to L7 must not edit shared helpers; changes go through the coordinator |

## 12. Review resolution

The independent review of 12 Dec (`.claude/work/reviews/db_test_speed_review_2026-12-12.md`) found 5
blocking, 11 should-fix and 9 nit items. Each is resolved below. Coordinator decisions of the same day are
marked (C).

| Item | Change in this plan |
|---|---|
| B1 sort hook inert in workers | 5.2 rewritten: the sort runs in every collecting process, gated on `selects_db` only; the controller turns `loadscopereorder` off for `load` and `loadfile`, so CI's explicit `--dist loadfile` uses the same path; L2's test runs real xdist and checks the order each worker received |
| B2 incomplete cache key | 5.3 "The base key": the catalog fingerprint of the base is compared with a template migrated in this run (it covers model constants, `.sql` files and `post_upgrade` rows); server version, extensions, `SERVER_COMMAND` and image id are in the base key; the recipe recorder adds opened files and one-level imports; with the gate variables set the cache is off, so no environment read enters a key; test 6 |
| B3 Step 0 breaks the migration chain | (C) Step 0 removed. The plan depends on "main-sync merged" (the coordinator's lane renumbers the migrations); nothing is cherry-picked; `.test_durations_db` is created here (it does not exist on `main`) |
| B4 no clean-up on the persistent server | 5.3 "Orphan sweep" (`seed_runs` with heartbeats, `_build` age, rows without databases), `DROP DATABASE IF EXISTS ... WITH (FORCE)` before a build; offline test of the selection; test 7 |
| B5 lane cards not executable | The guard moved to L3a (it exists before L4 to L7 start); L3 split into L3a (core, tests, pilots, all `postgres.py` edits) and L3b (server, Makefile, docs); a coordinator smoke runs L3a's db tests, the pilots cold and warm, and the contention test before any full sweep, and gates wave 2 |
| S1 `wal_level` justification | Wording fixed in 2.2 item 3, 5.1 and the table in 10 (one run, two settings at once); the gain is not claimed; the smoke attributes each setting with three runs |
| S2 `scram_iterations` narrower | 5.1: `pg_server` sets `op_super`'s password again on its own containers; the db test checks the app role and `op_super`; the saving is corrected to 950 to 1,400 s (2.2 item 4, section 6) |
| S3 shared-server contention | Smoke step 3: 12 processes, `FILE_COPY` against `WAL_LOG`, on the durable seed server; bounded retry on 55006 (5.3 step 5); copies under a shared lock |
| S4 day is the wrong unit | `SEED_MAX_AGE = 6 h` on `built_at`; clock-read check in L4 to L7; `make test-seed-warm` (`--seed-warm`) for a warm morning |
| S5 commit tier | Its commitment is set from L9's measurement over 50 merges (section 1); router and auth changes select the isolation sweep despite `slow`; who runs it is stated (5.5, with C); PARTIAL in the JUnit name and last line, refused by `gate_verdict.py`; the CI job and the wave sweep are named as the gates |
| S6 registry thrash | Rows keyed by `(recipe id, base key, files hash)`, several per recipe, eviction by age and LRU only |
| S7 seeded-database harness | Precedence written in 5.3 (gate path first, cache off with either gate variable set); the five fixture names are frozen; `tests/test_pg_seed_database.py` is in L3a; `tests/test_db_xdist_grouping.py` is in L2; the gate branches of the converted files stay; `_pg_client_tools` users are refused by the guard |
| S8 durations file | Written once after wave 2 from a cold run, since CI is cold; the warm-order cost is accepted; the prune tool takes `--durations .test_durations_db`; CI keeps `--dist loadfile` and still gets the sort (B1) |
| S9 seed server | Compose file with restart, healthcheck and `-p`; `seed_server.py` shrinks to `url`, `status`, `reset`; `/etc/passwd` mounted for `--user`; (C) `fsync = on` with crash detection (boot check, test 8); bounded lock waits with `SeedBuildBusy`; the mode is printed in the header; port 4620 goes into `CLAUDE.md`; `status` prints both image ids and a mismatch refuses the persistent cache |
| S10 targets | Section 1: commitment ≤ 20 min warm at `-n 16` quiet, goal 15; the cold figure is unconfirmed until the smoke; section 6 uses one formula (14.5 min) |
| S11 lane structure | One writer per file per wave (section 7 header); `test_operation_retention.py` removed from L4 (L8 marks it); L9 measures before L8 writes the mapping once; `defer_foreign_keys` uses `conparentid = 0`, keeps `DEFERRABLE` and `NOT ENFORCED`, asserts the count; test 4 covers both directions |
| N1 | "about 32 files under `tests/db`" |
| N2 | Tool id 3 or 4 with a named error (5.3 table) |
| N3 | Size and mtime first, hash only on change (5.3 table) |
| N4 | Image id in the base key |
| N5 | L3b adds the two new fixture files to `_TEST_ENV_FILES` in `scripts/docs/check_docs_vs_code.py` |
| N6 | pytest-postgresql `DatabaseJanitor` cited as prior art, with why the cache is custom; xdist ordering justified (section 3) |
| N7 | Cap sized from the measured working set, never below it (5.3 "Eviction", 8.5) |
| N8 | A hit copies under a shared lock, so copies run in parallel |
| N9 | Disk-backed data on the seed server stated in 5.4, and the smoke measures its effect |

**Where this plan does not simply follow the instructions given, and why:**

- **Lanes running the commit tier (C).** Applied as written in 5.5, with a condition. The owner's global
  rule says "No database ... runs in a lane, not even a short one". It was written after parallel lane
  db runs choked the host (load 50 to 70, 2026-11-12). The owner answered on 12 Dec: keep the rule.
  The coordinator, or a person at the keyboard, runs the commit tier, at merge time for lane work.
- **The review's fix for B2 (record files during the base build).** Replaced with the catalog
  fingerprint against a base migrated in the same run. The run builds that template anyway (5 s), so the
  check is exact and covers `post_upgrade` rows and data files without trusting a file list.
- **Seed age.** The review suggested 4 to 8 h. The plan takes 6 h as one constant, and the clock check in
  L4 to L7 is the guard against an exact count turning red from age.
