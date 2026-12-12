# Plan 18: the SQL and API speed audit for 0.8.0

Status: **plan only; nothing here is built or measured.** Written 12 Dec 2026 on `int/v080` (head `320a05a889`)
from the owner's request of 12 Dec 2026 and a read of the code at that head. A fresh implementation agent runs it
from this file plus the files it names. Paths are relative to the repository root; find code by symbol, line
numbers drift.

Marks: **[E]** read in the code or measured (source given), **[P]** this plan's design or arithmetic, **[U]**
unknown until a lane reads it or a run measures it. Codes are local to this file: tooling lanes SQ1 to SQ4,
measurement runs M1 and M2, fix lanes SQF1 to SQF8, budget classes A to J. Plan 15's lanes are PV*, plan 17's CQ*,
plan 14's TK*.

## 0. The job, and the owner's request

OpenProcessor and Cropwright are a self-hosted photo library and an image-labelling and model-training workspace
on one engine. An existing detector finds the objects; the user labels them in their own classes, cluster by
cluster, and trains a model. Two workloads set the scale: a photo library of 500,000 photos and more (timeline,
search, map, people, memories), and a project of millions of vehicle photos with several boxes each, where a
person reviews clusters, labels pages of crops, runs the auto-label and assist loops, exports and trains.

**Owner's request, 12 Dec 2026:** "A full SQL and database query speed check to ensure the API calls and database
queries are as fast as possible with our dataset and practices and task at hand." **Scope addition, same day:**
the audit covers the whole app; the project (curation) side gets the same depth as the library, with its own
route classes, seed scales and fix lanes; every statement of both sides is mapped in the inventory.

It is an improvement to existing features, inside the 0.8.0 scope freeze. The tooling lanes code now. The
measurement runs after the current coding waves settle (lanes PV*, CQ* and TK* still add migrations 0078 to
0084) and before the release benchmarks (the Immich and three-stack comparison, step #204 of the coordinator's
list), so those benchmarks run on the fixed queries.

**Not in scope:** the speed of the test suite itself (a separate plan, `docs/design/db_test_speed_plan.md`, being
written by another planner). This plan touches tests only to add guards that keep product queries fast.

## 1. What exists today [E]

The repository already holds most of the instruments. This plan reuses them and fills the gaps; it adds no
profiler of its own where a standard one exists.

| Instrument | Where | What it gives |
|---|---|---|
| `pg_stat_statements`, `auto_explain` (plain EXPLAIN over 500 ms), `track_io_timing`, `log_lock_waits`, `pg_stat_statements.max=10000` | `docker-compose.yml` service `postgres`; the live harness `docker/test/compose.yml` preloads the same | per-statement totals, the plan of slow statements, lock-wait log lines |
| `jit = off`, `statement_timeout 30s`, `lock_timeout 2s` for the application role | `APP_ROLE_SETTINGS` in `src/db/roles.py` | short OLTP statements never compile; a lock wait answers 503 `database_busy` |
| Bounded request pool (`max_overflow=0`, short wait mapped to 503), size `total // (workers x replicas)` | `src/db/engine.py` (`_pool_options`), `src/config/api_pools.py` (`db_pool_size`) | the pool rule of the database standard |
| Pool wait histogram `op_db_pool_wait_seconds` | `src/db/pool_metrics.py` | how long a request waited for a connection |
| Per-route latency `http_request_duration_seconds` (method, route template, status) | `src/core/metrics.py` (Python API, buckets 5 ms to 30 s); `engine/crates/op_api/src/metrics.rs` (the Rust front, `/metrics/front` on its internal listener) | server time per route; front minus Python API is the forwarding cost |
| Plans as the application role under row-level security, JIT refused | `tests/db/_app_plan.py` (`as_app`, `app_explain`, `scanned`, `rows_read`); 141 test files call `app_explain` 170 times | the plan test every statement must have |
| Why plans run as `op_app`, the leakproof rules, the patterns | `docs/performance/rls_and_query_plans.md`; ratchet `scripts/codegen/check_rls_leakproof.py` | the known RLS traps and their fixes |
| The query audit of 2026-12-05 and its multi-project world | migration `0055_query_indexes.py`, `tests/db/_query_audit_world.py`, `tests/db/test_query_audit_plans.py`, `tests/db/_db_audit_plan.py`; earlier `0053_autovacuum_tuning.py`, `0054_vchord_indexes.py` | foreign-key indexes, hot work-list indexes; the lesson that a single-project world hides plans |
| Top statements and their plans, with a verdict | `scripts/bench/live_checks/run.py` row `db_top` (`rows_db.py`, `verdict.py`): reset, workload, report; EXPLAIN ANALYZE with a params file or `GENERIC_PLAN` | fails on a seq scan above `--seq-min-rows` or a nested loop above `--loops-max` |
| Vector search timing and recall | `scripts/bench/live_checks/rows_vchord.py`, `scripts/bench/vectordb/vchord_product.py` | vchordrq p50/p95 and recall@10 against an exact read |
| Library read budgets at 500k and 5M | `docs/design/photo_library/00_photo_library_plan.md` section 10; `scripts/bench/library_bench_budgets.py` (`BUDGETS`) | p95 per budgeted read, EXPLAIN (ANALYZE, BUFFERS) per row |
| Library scale replica | `scripts/bench/library_build_scale_replica.py` | grows a real ingested library to millions of rows by `COPY` |
| Project seed at gate scale | `scripts/validation/ch2_seed_rows.py` and `ch2_gate.sh` (1M or 10M photos, claims, vectors, region boxes; `OP_CH2_SEED_DATABASE` runs listed plan tests against the seeded database, `tests/fixtures/postgres.py`) | plan tests at the size the product must hold |
| Probes | `scripts/bench/list_paging_probe.py`, `cluster_list_probe.py`, `label_op_probe.py`, `serialization_bench.py`, `pg_measure_first.py`, `host_pressure.py` | depth, list, label-op and serialisation timings |
| GPU-free stack under its own name | `docker/test/compose.yml` (stub frame engine, fake VLM, fake segmenter, trainer), `docker/test/compose.scale.yml` (N workers, M replicas) | a full product stack with no GPU |
| Rust statement registry | `engine/crates/op_db/src/statement.rs` (`Statement`, `ALL`), 28 `Statement::new` constants (op_db 2, op_jobs 26); `op_jobs/src/db_proofs.rs` | every Rust SQL text is a named constant, prepared against the schema head in the db tier |

What is missing, and what this plan adds:

1. **No inventory** maps each statement to the routes and jobs that run it, or says which statements have a plan
   test. About 1,943 `text(` call sites live in `src/db` and 125 more in `src/services`, `src/tasks` and
   `src/clients`, beside SQLAlchemy Core builders, SQL files and definer functions [E: `rg -c`].
2. **No seed of the project side at realistic shape:** `ch2_seed_rows.py` makes 1M photos with about 1.25 boxes
   each, eight classes' worth of variety, one space's vectors drawn from a pool of 4,096, and no partitions,
   near-duplicate groups, holdout, label operations, jobs or events at scale [E].
3. **No scripted load of the real UI paths** for either side, and no per-request statement count anywhere in the
   product (only single tests capture statements, for example `tests/library/test_today_route.py`) [E].
4. **No budgets for the project side.** The library has section 10 of its plan; the cluster, review, labelling,
   job and stream paths have none [E].
5. **No guard that keeps a statement count or a rows-read bound**, and no guard against `OFFSET` or SQL outside
   the repository layer [E: `scripts/codegen/` has neither].

## 2. Standards this plan applies, and how each is checked

| Standard (global `database.md` and `api.md`) | How it is checked here |
|---|---|
| SQL only in the repository or query layer | SQ1's inventory flags every site outside `src/db`; SQ4 adds a ratchet whose baseline only shrinks; SQF8 moves the hot-path ones |
| Read by set, never one query per row | SQ1's capture counts statements per request; SQ4's fixture asserts the count does not grow with rows; M1 reads `calls` per request |
| Keyset paging, never `OFFSET` | SQ1 flags `OFFSET` other than the `OFFSET 0` planner fence; SQ4 ratchet; SQF3 removes the one found (section 10) |
| An index and a plan test per query, measured at product size | SQ1's coverage report (statement to plan test, by query identifier); M1's generic plans of every statement on the scale database; SQ4 coverage ratchet |
| Bounded pool, one session per request, no session held across a network call | M1 reads pool waits, transactions per request and `idle in transaction` time; SQF6 fixes |
| Handlers never block; large answers paged | M1's CPU profile of the API workers (py-spy) shows blocking and serialisation; class B and C budgets bound page size |
| Integer keys inside, public ids outside, the id resolved once | SQ1 flags a statement that joins on a public id column, and a resolve inside a loop |
| Format, lint, type checks and hooks are commit gates | every lane: hooks on, never `--no-verify`; new scripts carry `--help`, a header and offline tests |

Every lane brief starts with: find the documented pattern or library, read its docs at the pinned version, cite
the pages in the commit body, and justify any custom code against it.

## 3. Method A: the statement inventory, generated (lane SQ1)

The inventory is produced by scripts, never written by hand. It has a static half (every place the code can
issue SQL) and a dynamic half (what actually ran, from where, and what was explained), joined in one database by
PostgreSQL's own query identifier.

### 3.1 Static scan: `scripts/bench/sqlaudit/inventory_static.py`

Python `ast` over `src/` (not `src/static/`) and over the worker entry points of `scripts/curation/`; a plain
reader over SQL files and the Rust crates. One row per **site** (`file:qualname:line`), fields: kind, SQL text or
template, tables named, enclosing function, module layer, flags.

| Kind | Found as |
|---|---|
| `text` | a call of `text(...)` / `sa.text(...)`; a literal, a module constant (resolved through the `Name`), or a template (an f-string or `.format`, recorded with its placeholders; such sites carry `# nosec B608` today) |
| `core` | `select(`, `insert(`, `update(`, `delete(`, the PostgreSQL `insert(` with `on_conflict_*`, executed by `session.execute`; record the models and columns |
| `driver` | `exec_driver_sql`, and psycopg `execute` with a string inside `src/` (bootstrap, roles, backup) |
| `sql_file` | `src/db/sql/*.sql` and the function bodies created by migrations (the `txt` schema, `schema_0024/definer_reads.py` and later); their inner statements show at run time through `auto_explain.log_nested_statements` and `pg_stat_statements.track=all` |
| `rust` | every `Statement::new(name, sql)` under `engine/crates/`, with its crate and whether a shipped binary links it (from `cargo metadata`: today `op_server` depends on `op_api`, which depends on neither `op_db` nor `op_jobs`, so these 28 statements are not on the product path yet [E]) |

Flags (each a precise text or AST rule, with an offline test of a positive and a negative case):
`outside_repo` (site not under `src/db`), `offset` (an `OFFSET` that is not `OFFSET 0`), `select_star` (`SELECT *`
or `alias.*` in a list read), `orm_entity_list` (`select(Model)` whose result is a list, not a key lookup),
`public_id_join` (a join or `ANY` on a `*_id uuid` public column inside a statement that also reads integer keys),
`loop_site` (the site's function call is awaited inside a `for`/`while` body whose iterable is not a `range` of
chunks: the AST rule already prototyped for this plan, section 10), `unbounded_list` (a list read with no `LIMIT`
and no `ANY(:keys)` driver), `count_uncapped` (`count(*)` over a project table with no cap or summary table).

### 3.2 Dynamic capture: `scripts/bench/sqlaudit/capture_plugin.py`

A pytest plugin (loaded with `-p scripts.bench.sqlaudit.capture_plugin --sqlaudit-out PATH`) that listens on
SQLAlchemy's `before_cursor_execute` at the `Engine` class, as `tests/fixtures/postgres.py` already does for its
unscoped-read guard (SQLAlchemy 2.x Core Events, `ConnectionEvents.before_cursor_execute`). Per statement it
records:

- the text as sent, its parameter style converted to `$n` (the server's form);
- the **entry**: the outermost frame under `src/routers/` (mapped to its route through the app's route table:
  endpoint module and qualname to method and path template), else under `src/tasks/` (the Celery task name from
  the app registry), else `src/services/events/listener.py` (`sse`), else a `scripts/curation/` worker entry,
  else `direct:<test node id>`;
- the **site**: the innermost frame inside `src/` that issued it, matched to a static site by file and function;
- whether it was **explained**: a text that begins with `EXPLAIN` is stripped of its options and recorded as
  plan-tested by that test node id (this catches every `app_explain` call without touching the tests);
- a per-call counter: statements per entry call, so a route test that pages 10 rows and one that pages 200 show
  whether the count grows.

Frames are walked with `sys._getframe` (cheap); nothing in `src/` changes. The capture rides the coordinator's
**existing** db-tier wave run (one run with the plugin added, never a second run of the suite).

### 3.3 Resolve and report: `scripts/bench/sqlaudit/resolve.py`, `report.py`

- For every distinct captured or static text, in the scale database of M1, as `op_app` under the scope of the big
  project (`tests/db/_app_plan.as_app`), run `EXPLAIN (VERBOSE, GENERIC_PLAN, FORMAT JSON)`. `VERBOSE` prints the
  **query identifier** when `compute_query_id` is on (it is, `auto` with `pg_stat_statements` loaded;
  https://www.postgresql.org/docs/18/sql-explain.html, https://www.postgresql.org/docs/18/runtime-config-statistics.html).
  The identifier depends on object ids, so captured texts from the test database and the measured statements are
  joined only inside the one scale database [P]. A text that does not plan (an ambiguous parameter type) is
  listed `unresolved` with the error, never dropped. Lane SQ1 proves the identifier match on a test of three
  statements (pending wave).
- The report joins: static sites, capture rows, resolved identifiers, `pg_stat_statements` of M1, plan tests,
  and the generic plan at scale. Output `artifacts_local/sqlaudit/<run>/inventory.json` (machine) and
  `inventory.md` (one table per area, sorted by total time), with these columns: statement name (site), entry
  points (routes and tasks), budget class (section 8), calls per request, plan test (node id or **none**), index
  used at scale (or **seq scan of N rows**), flags.
- **Gaps lists**, each a section of the report: statements with no plan test; statements whose generic plan at
  scale reads a large table sequentially; statements seen under load but in no static site (dynamic SQL the scan
  missed); routes and tasks never exercised against PostgreSQL by any test (the entries of the contract with no
  capture row); sites never run by tests or load (dead or untested).

## 4. Method B: the measurement stack and the seeds (lanes SQ2, SQ3; run M1)

### 4.1 The stack

The GPU-free live harness, under its own compose project name, with a measurement overlay that SQ3 adds:

```bash
docker compose -p op-sqlaudit -f docker/test/compose.yml -f docker/test/compose.scale.yml \
  -f docker/test/compose.sqlaudit.yml up -d --wait
```

In the harness, service `api` is the Python API and `front` is the Rust front. `docker/test/compose.sqlaudit.yml`:

- **PostgreSQL settings as an install sets them.** The harness runs `max_connections=100` and default memory; the
  overlay gives the product's command (`max_connections` 400, `random_page_cost` 1.1, the preload list) with the
  values `postgres_memory_for_host` (`scripts/lib/host_sizing.sh`) gives a **64 GB host** (container 16 GB,
  `shared_buffers` 4 GB, `effective_cache_size` 12 GB, `work_mem` 32 MB, `maintenance_work_mem` 1 GB), the
  realistic box for a 500k library or a million-photo project. One confirmation row runs the 16 GB default
  (`OP_PG_SHARED_BUFFERS` 1 GB) at the small scales. CPU caps (`cpus: 8` for PostgreSQL, the API workers sized
  as `api_workers_for_host` gives that host) make runs repeatable on a shared machine [P].
- **Data on the fast local disk.** `PGDATA` is a bind mount under the checkout's git-ignored `artifacts_local/sqlaudit/`
  (the entrypoint owns it before it drops to the postgres user), never the Docker root, which may sit on slower
  storage.
- **Measurement-only logging**, in two passes (section 4.4): `pg_stat_statements.track=all` (statements inside
  functions), `pg_stat_statements.track_planning=on` (planning time, the generic-plan question), `log_temp_files=0`
  (every sort or hash that spills), `deadlock_timeout=100ms` so `log_lock_waits` reports waits over 100 ms, and
  the `auto_explain` settings of pass B. All of these are in the overlay only; the product compose is unchanged
  unless a fix lane proves a change.
- `cap_add: [SYS_PTRACE]` on `api` only in this overlay, for py-spy (section 5.3).
- `WEB_CONCURRENCY` and `OP_API_REPLICAS` as `compose.scale.yml` reads them, so the pool share is the install's.

Secrets: the harness makes its own under `VERIFY_DATA_DIR`; set `VERIFY_COMPOSE_PROJECT=op-sqlaudit` and a
`VERIFY_CONTAINER_PREFIX` of the same name so nothing touches the live stack (`docker/test/README.md`).

### 4.2 Scales [P]

The audit runs every scale in **one database with neighbours**: the query audit of 2026-12-05 showed that a
single-project world hides plans that a project between other projects gets (`tests/db/_query_audit_world.py`).

| Code | What | Rows (target) |
|---|---|---|
| L100k, L500k, L1M | one library at each size (three databases, or one database grown in steps with a snapshot per step); L5M optional, only the rows of the library plan's 5M column | photos, `photo_state`, capture, places, search text, membership, faces, people, events, memories, albums, keywords |
| P1 | one vehicle project: 1M photos, 2.5M items (boxes), 300 classes (20 merged, 10 deprecated), item and box vectors in vchordrq | claims about 6M; vectors 3.5M `halfvec(1024)` (about 7 GB plus index) |
| P2 | the same at 4M photos, 10M items, item-space vectors only | for the statements whose cost grows with project size (counts, summaries, review totals, cluster cards, claims fold); optional if disk or time is short |
| N | neighbours: 20 small projects (1k to 10k items), one mid project (100k), one more library (50k) | exposes generic plans and RLS filters that read other projects' rows |

### 4.3 The seed tools (lane SQ2)

**Library side.** The source is a real library ingested once from a public set (the 50,000-photo footprint list,
`scripts/bench/footprint_photos_50000.txt`, or op-bench-v1), dumped with `pg_dump -Fc` into
`artifacts_local/sqlaudit/source/`. If no dump exists, one ingest in a GPU window makes it (the only GPU step of
this plan, recorded as a precondition of M1). The measurement stack restores the dump and grows it with
`library_build_scale_replica.py` (`--copies` = target / source). SQ2 reads which tables the replica fills [U: its
docstring names photo rows, state, capture, places, search, membership; faces, people, events, memories and
albums are shared or absent] and extends it so the people, memories and event pages hold rows in proportion
(faces copied with their photos; person entities scaled by a fixed share; memories and events rebuilt by the
product's own jobs on the replica, so they are real outputs of real code). Every report is labelled "replica".

**Project side.** `scripts/bench/sqlaudit/seed_project.py` imports the helpers of `ch2_seed_rows.py` (`copy_rows`,
`seed_core`, `seed_vectors`, `seed_region_boxes`, `plan_item`; no copy of them) and adds, with one fixed seed:

| Part | Shape [P] | Written by |
|---|---|---|
| Boxes | 1 to 6 boxes per photo, mean 2.5, all four box states | `COPY`, then the product's `rebuild_states` |
| Classes | 300, power-law use, 20 merged, 10 deprecated, hotkeys on 26 | `COPY` into `project_classes` |
| Claims | detector result on every box; VLM opinion on half; human `class_set` on 10 %; human excluded on 1 %; region box edits on 2 %; import-validated on 5 %; a mix of machine results over human claims that the lock rule must keep | `COPY` claims, then the fold through `rebuild_states` |
| Frozen holdout | 5 % of photos | the product's holdout freeze service |
| Vectors | item and box spaces, from real public embeddings (COCO crops exported by `scripts/bench/vectordb/export_embeddings.py`) replicated with small noise, never a pool of 4,096 (a vchordrq index over repeated vectors times nothing real) | `COPY` into the `vec` tables, then the product's index build (`relist` sizes the lists) |
| Partitions | three per space: serving, pending, retired; about 20,000 clusters, power-law sizes; review state on 30 % of clusters | the product's partition fill and summary writers (`sum_cluster_card`) |
| Near-duplicate groups | 5 % of items in groups of 2 to 5 | the product's near-dup writers |
| Label operations | 20,000 with their job items; 500 undone | the label-op service in a seed transaction |
| Jobs and events | 200,000 finished, failed and cancelled jobs, 50 open; 2M events | `COPY` (statistics like a year of use) |
| Config documents | 50 with revisions; one active VLM endpoint and region profile | the config store |
| Imports, exports, training, bake-off | 3 imports (one of 100,000 entries), 10 exports, 20 training runs, 10 bake-off runs | `COPY` of the record rows |

After seeding: `VACUUM ANALYZE` of every table, `rebuild_tallies` and compaction (the summaries must be true),
and a row-count report kept with the run. The seeder refuses a project slug that does not start with `bench-` and
a database that holds a project not made by it (the same guard as the replica).

### 4.4 The two passes of a measurement run

- **Pass A, timing (product settings).** `auto_explain` exactly as the product (plain EXPLAIN over 500 ms).
  `pg_stat_statements_reset()` after a 3-minute warm-up, then 15 minutes of the load (section 5). Collected: the
  Locust CSVs, a Prometheus scrape of the Python API `/metrics` (inside the network) and the front's
  `/metrics/front` (internal listener) at start and end, a `pg_stat_statements` snapshot, deltas of
  `pg_stat_user_tables`, `pg_stat_user_indexes`, `pg_statio_user_tables`, `pg_stat_database` and `pg_stat_io`
  (https://www.postgresql.org/docs/18/monitoring-stats.html), a 1 s sample of `pg_stat_activity`
  (`wait_event_type`, `state`, `backend_type`; `idle in transaction` counted), the pool wait histogram, the
  host's CPU, memory and load average (`scripts/bench/host_pressure.py`).
- **Pass B, plans (measurement settings).** `auto_explain.log_analyze=on`, `log_buffers=on`, `log_timing=off`
  (the docs: timing every node costs the most), `log_nested_statements=on`, `log_format=json`,
  `log_min_duration=20ms`, `log_parameter_max_length=-1` (the bound values of a slow plan) and 5 minutes of the
  same load. Its timings are not used; its plans are.
- **Per statement at scale:** `scripts.bench.live_checks.run --rows db_top --since-reset` (the existing verdict),
  and SQ1's resolver over the whole inventory (a generic plan for every statement, run or not).
- **Background jobs**: the GPU-free jobs run once each on P1 while the load runs: a cluster run (the assigner over
  the seeded vectors), a near-duplicate run, a relabel label operation of 50,000 items and its undo, a dataset
  import of a 10,000-entry COCO file, a combine of a 10k neighbour into P1, a YOLO export, an auto-label loop and
  an assist loop against the fake VLM, the reaper and every beat task's tick. Their step times come from the
  `jobs` rows and `pg_stat_statements`.
- **Ingest writes**: two folder ingests through the stub frame engine (the write path without the GPU), one into
  P1 and one into a 1k neighbour, so the DB cost per photo is compared between a small and a full project.

## 5. Method C: the scripted load of the real UI paths (lane SQ3)

### 5.1 Tool

Locust (https://docs.locust.io/en/stable/), headless, with `--csv` output (per-request percentiles and failures),
a fixed `--users`, `--spawn-rate` and `--run-time`, and one `User` class per persona with weighted tasks. It is
the maintained Python load tool, it walks a cursor chain the way a person scrolls (a task reads `next_cursor` from
the last answer), and it needs no product change. It goes in `requirements-bench.txt` (bench-only, never in an
image), installed once by the lane that adds the pin. The existing probes (`list_paging_probe.py`,
`cluster_list_probe.py`) stay for their depth questions; SQ3 does not copy them.

`scripts/bench/sqlaudit/load/locustfile.py` with the scenarios below; the route set is read from
`contracts/openapi/curation.json` at start, and a scenario that names a route the contract does not hold refuses
to start. The API key comes from a file (never a command line). Wire ids come from the seeds' known ids or from
the first page of each list, never from the database.

### 5.2 Scenarios (personas and weights [P])

**Library person (weight 4).** Open: `{L}/today`, `{L}/timeline/buckets`, `{L}/timeline/photos` (first month).
Scroll ten pages by cursor; scrub to a random month (buckets, then photos). Search: `{L}/search` text with 0 to 3
filters, then page 2; `{L}/search/understand`. Map: `{P}/library/map/cells` at zooms 2, 8 and 14; place lists.
People: `{L}/people`, then pages of `{L}/people/{person_id}/photos`. Memories: the list, one memory, its timeline.
`{L}/facets`, `{L}/smart_albums/preview`, `{L}/folders` and one folder's photos. Photo detail with metadata and
history. Writes: favourite, add to album, keyword, one batch annotation of 200 photos per 50 sessions.

**Project labeller (weight 4).** Clusters: `{P}/clusters` (the card list), `{P}/clusters/representatives` pages,
`{P}/clusters/{cluster_uid}` and its facets, the members through `{P}/crops` filtered by cluster, then a
`{P}/crops/batch_label` of 50 to 200 crops, single `{P}/crops/{crop_id}/label`, exclude, and one undo per 20
labels. Review: the tab totals, `{P}/review/{tab}` pages by cursor, resolve. Crops: scroll by cursor, a crop's
detail and history, `{P}/crops/{crop_id}/regions/{box_id}` and geometry edits. Near duplicates: groups and one
group. Classes: list and one class's crops. Label operations list. Search: `{P}/search`, image search, the core
`/search/text` and `/query/image/{image_id}`. Stats, cohorts, selection summary, `{P}/export/yolo/preview`, the
training set view.

**Operator (weight 1).** `/jobs` and `{P}/jobs` lists, a job's detail, `{P}/events` pages, `/models`, config
documents (prompt packs, region profiles, VLM activation), embedding spaces, `/clusters/stats/{index}`, starting
and cancelling a job (class G). `/analyze` is left out: it needs the models, and the stub engine answers it with
canned output, so it measures no SQL worth a row.

**Streams.** Each persona holds one `{P}/events` stream and the global status stream open for the whole run, so
the listener's catch-up statements (one per stream per wake-up or 2 s tick, `src/services/events/listener.py`)
load the database as a busy install's would.

**Concurrency [P].** 10 library persons, 10 labellers, 2 operators, the two ingests and the jobs of section 4.4,
on `WEB_CONCURRENCY` as `api_workers_for_host` gives the 64 GB host and one replica. A second, short run with two
replicas through `compose.scale.yml` checks pool waits and the per-process pool share.

### 5.3 CPU profile of the API

py-spy (https://github.com/benfred/py-spy) `record` on two API worker processes for 60 s of pass A, speedscope
format: the share of time in SQLAlchemy result processing, in Pydantic and orjson serialisation
(`src/core/wire_json.py`, `src/services/curation/wire.py`), in the event loop waiting on the database, and in
blocking calls inside `async def` handlers. `scripts/bench/serialization_bench.py` then measures a single
serialisation case in isolation when the profile names one.

## 6. What to look for, how each is detected, and the standard fix

| # | Problem | Detected by | Standard fix (docs) |
|---|---|---|---|
| 1 | Seq scan of a large table | `pg_stat_user_tables.seq_tup_read` delta; plans with `Seq Scan` over 10,000 rows (`verdict.py --seq-min-rows`); generic plans of the inventory | the index the statement names, matching its `WHERE` and `ORDER BY` (https://www.postgresql.org/docs/18/indexes-multicolumn.html, `indexes-partial.html`) |
| 2 | RLS defeating an index | op_app plan with the user qual in `Filter` beside the policy qual, not in `Index Cond`; cost ratio op_app to superuser | the patterns of `docs/performance/rls_and_query_plans.md` (plain-column probes, explicit `project_id`, bounds as parameters, definer key functions; https://www.postgresql.org/docs/18/ddl-rowsecurity.html) |
| 3 | N+1, a query per row | statements per request (capture), `calls` per route request (M1), SQ4 fixture at two sizes | one read by set (`= ANY(:keys)`), a `LATERAL` probe, or a join |
| 4 | `OFFSET` paging | static flag | keyset on the index's own columns, `a >= :a AND (a > :a OR b > :b)` (the RLS doc's form) |
| 5 | Sort or hash spilling to disk | `temp_blks_written` in `pg_stat_statements`; `log_temp_files`; `external merge` in plans | an index that yields the order, a smaller select list, or `work_mem` for the role that needs it (https://www.postgresql.org/docs/18/runtime-config-resource.html) |
| 6 | Missing partial or covering index | `Rows Removed by Filter` far above rows kept; `Heap Fetches` in an index-only scan; lossy bitmap rechecks | a partial index matching the filter, `INCLUDE` columns (https://www.postgresql.org/docs/18/indexes-index-only-scans.html); vacuum for the visibility map |
| 7 | JIT on a short query | `jit_functions > 0` in `pg_stat_statements`; `app_explain` refuses JIT already | `jit = off` per role is set for op_app; check every other role a request or job connects as |
| 8 | Generic plan instability | psycopg prepares a statement after 5 executions (`prepare_threshold`, https://www.psycopg.org/psycopg3/docs/advanced/prepare.html), then the server may pick a generic plan (`plan_cache_mode=auto`, https://www.postgresql.org/docs/18/sql-prepare.html); with a 2.5M-item project beside 1k projects, `project_id = $1` estimates differ. M1 compares, for the top 50 statements, `EXPLAIN (GENERIC_PLAN)` against custom plans with the big and a small project's values; `total_plan_time` from `track_planning` gives the planning cost | per statement or per role `plan_cache_mode=force_custom_plan` (one definer function already does, `src/db/phone_marks.py`) when the generic plan is worse and planning is cheap; measured both ways first |
| 9 | Lock waits | `log_lock_waits` over 100 ms; `wait_event_type='Lock'` samples; 503 `database_busy` counts | shorter transactions, row locks in a fixed order, `SKIP LOCKED` for work lists (https://www.postgresql.org/docs/18/explicit-locking.html) |
| 10 | Pool waits | `op_db_pool_wait_seconds`; 503 from pool timeouts | fewer transactions per request; the pool share; PgBouncer (`docker-compose.pgbouncer.yml`) with `max_prepared_statements` (https://www.pgbouncer.org/config.html) measured as one row |
| 11 | Chatty round trips | statements and transactions per request (capture; `xact_commit` delta over requests); each `project_tx` begins with `op_bind_scope` | one transaction per unit of work; merge reads into one statement (`FILTER` aggregates, CTEs) |
| 12 | JSON serialisation cost | py-spy share; `serialization_bench.py` | serialise straight to bytes (the `WireRoute` path), smaller pages, no second validation |
| 13 | Over-fetching columns | `EXPLAIN VERBOSE` output list and width on list reads; `select_star`/`orm_entity_list` flags; buffers per row returned | select the columns the page serves; keep large `jsonb` and vectors out of list reads |
| 14 | Vector search | `rows_vchord.py` and `vchord_product.py` at P1 and L1M: p95, recall@10, probes in effect; prefilter vs post-filter plans | VectorChord's documented knobs (`vchordrq.probes`, `vchordrq.epsilon`, prefilter; https://vchord.pgsty.com/docs/vchord/usage/indexing/, https://vchord.pgsty.com/docs/vchord/usage/filtering/) |
| 15 | Text search through definer functions | nested statements in pass B; `pg_stat_statements` with `track=all` | the `txt` schema's index paths (`src/db/sql/txt_search.sql`) |
| 16 | Write-heavy table health | `n_dead_tup`, `n_tup_hot_upd` ratio and autovacuum runs on `claims`, `jobs`, `events`, `item_state`, `box_state` during the write load | the per-table autovacuum settings of 0053, `fillfactor` for HOT updates (https://www.postgresql.org/docs/18/routine-vacuuming.html) |
| 17 | Indexes no statement uses | `pg_stat_user_indexes.idx_scan = 0` after the capture run, the load and the jobs, cross-checked with the inventory's index names | drop it only when no statement of the inventory names it; every index costs every write |

## 7. Measurement reading rules

- p50, p95 and p99 per route from the Locust CSV (client side, exact) beside the server histograms (bucketed: a
  p99 read from 5 ms to 30 s buckets is a range, reported as such). A budget verdict uses the client p95 minus
  the measured client overhead on `/live`.
- Three repetitions of pass A at the reference scale; the verdict is the worst repetition. One repetition at the
  other scales.
- A run with the host's 1-minute load average above 16 at any sample is marked noisy and repeated (the probes'
  rule). Every report carries the hardware, the PostgreSQL settings, the scale and "replica" or "seeded".
- A number from an older run is re-measured before it gates a decision.

## 8. Budgets, registered before any measurement [P]

Server time at the front, warm, one API replica, at the **reference scales L500k and P1** with neighbours, under
the concurrency of section 5.2. Where the library plan's section 10 already has a row, that row stands and is not
moved; this table fills everything else. A statement inherits the strictest class of the routes that run it.
"Growth" is p95 at the large scale over p95 at the small one (L1M / L100k, P1 / 10k neighbour): a hardware-free
check that keyset reads stay flat.

| Class | What | p95 | p99 | Statement p95 | Statements per request | Growth |
|---|---|---|---|---|---|---|
| A. Lookup | one entity by public id: a crop, image, job, cluster header, class, config document, embedding space | 80 ms | 200 ms | 5 ms | at most 6, constant | at most 1.2x |
| B. Page | a cursor page of at most 200 rows: timeline photos, crops, images, review tab page, cluster members, label ops, jobs, events, person photos, near-dup groups | 200 ms (library rows: timeline photos 120, person photos 150, folder list 150) | 500 ms | 30 ms | at most 10, constant in page size | at most 1.5x |
| C. Summary | counts, facets, tab totals, cluster cards, map cells, stats, buckets, cohorts | 300 ms (library rows: buckets 150, facets 250, map cells 300, folder tree 500) | 800 ms | 150 ms; counts capped or from summaries | at most 12 | at most 2x |
| D. Search | text or vector search, saved queries, smart album preview, `/search`, `/query` | 300 ms (library search 300 at 500k) | 800 ms | vector statement 100 ms with recall@10 at least 0.95 | at most 10 | at most 2x |
| E. Write | one label, exclude, region or geometry edit, class edit, album or keyword edit, setting | 150 ms | 400 ms | 20 ms; lock wait p99 at most 50 ms | at most 15, constant | at most 1.2x |
| F. Batch write | batch label or exclude of up to 200, accept machine, move, bulk annotation | 500 ms (the library's bulk annotation row) | 1.2 s | 100 ms | constant in batch size | at most 1.5x |
| G. Job control | start, cancel, pause, resume, retry: a job row and a queue message | 150 ms | 400 ms | 20 ms | at most 10 | flat |
| H. Stream | the event catch-up per stream per wake-up or tick | 10 ms per catch-up statement | 30 ms | 10 ms | 1 per stream per wake-up | flat with the size of `events` |
| I. Job step | a Celery task's claim; one batch step's transaction; a beat or periodic tick | claim 20 ms; a step's transaction at most 2 s; a tick at most 10 s (library ticks keep their plan's budgets) | claim 50 ms | as the step | set-based per batch | per-item cost at most 1.2x |
| J. Ingest write | the database part of one photo's store (up to three commit groups) | 30 ms per photo | 80 ms | 10 ms | constant per photo | at most 1.2x (1k project to P1) |

Also registered: pool wait p99 at most 10 ms under the load; zero `idle in transaction` longer than 1 s on the
request path; zero statements with `temp_blks_written > 0` among class A, B, E and H statements; zero JIT.

These go into `scripts/bench/sqlaudit/budgets.py` (lane SQ1) as constants, in one commit before M1. No budget is
raised after a measurement; a miss is a finding with a fix lane, or an owner decision recorded in this file.

## 9. Regression guards that keep the budgets (lane SQ4), without timing in CI

Timing stays in the measurement runs. CI and hooks check what is deterministic:

1. **Statement-count guard.** A fixture `statement_budget` in `tests/fixtures/` (SQLAlchemy
   `before_cursor_execute`, the existing pattern) that counts statements inside a block, excluding the scope
   binding (`tests/db/_app_plan.binds_settings`). Route tests of the top routes of each class call the route at
   two sizes (page 10 and 200; batch 1 and 200) and assert the count is the same and within the class's maximum
   (db tier, pending wave). This is the N+1 guard.
2. **Rows-read and buffers bounds in plan tests.** New plan tests assert `scanned(plan) <= k x page` and
   `rows_read(plan, table)` bounds (existing helpers), and a shared-buffers bound read from `EXPLAIN (ANALYZE,
   BUFFERS)` on the seeded world, where meaningful; buffers are stable for a fixed world, times are not.
3. **No spill, no JIT in plan tests.** `app_explain` already refuses JIT; a helper `refuses_spill` fails on
   `external merge` or `Disk:` lines.
4. **Coverage ratchet.** `scripts/codegen/check_plan_coverage.py` compares the static sites of `src/db` with the
   names that `tests/db` references (offline, a pre-commit hook) and keeps a baseline
   `scripts/codegen/baselines/plan_coverage.txt` that only shrinks; the exact, identifier-level coverage is the
   wave report of section 3.3, which fails the wave when a statement appears with no plan test that is not in the
   baseline.
5. **Static ratchets.** `scripts/codegen/check_sql_layer.py` (SQL sites outside `src/db`, baseline only shrinks)
   and an `OFFSET` rule (any `OFFSET` but the `OFFSET 0` fence, baseline empty after SQF3) in the same script.
   Both follow the repository's ratchet pattern (`scripts/codegen/_baseline.py`) with a reason per baseline entry.

## 10. Gaps already visible from the code [E, read 12 Dec 2026 at `320a05a889`]

To confirm and extend with the generated inventory; none is fixed by this plan document.

1. **`OFFSET` paging on the cluster review page.** `src/db/repos/cluster_card_reads.py:138-141` (`_CLUSTER_PAGE`,
   `ORDER BY c.n_live DESC, c.cluster_uid OFFSET :off LIMIT :lim`, read by `cluster_page` at lines 355-368),
   served by `{P}/clusters/representatives` (`src/routers/curation/clusters.py:140-170`, `offset` up to 64,535).
   `{P}/clusters` (same file, lines 42-48 and 68) returns up to 1,000 cards by default (10,000 at most) and
   windows representatives by an offset into the served list: class C answer size to measure at 20,000 clusters.
   Cropwright reads `representatives_offset` (`frontend/src/lib/api_clusters.ts`), so the keyset change is a
   contract and frontend change (SQF3).
2. **No plan test found by name** for these repositories (static `rg` over `tests/db`; some may be covered
   through service tests, the inventory decides): `src/db/repos/stream_claims.py` (the detection and VLM stream
   workers' claims), `item_walks.py` and `combine_writes.py` (no test file names them at all),
   `assist_loop_record.py`, `backup_accounts.py`, `video_still_reads.py`, `model_uploads.py`,
   `library_event_reads.py`, `gpu_arbiter.py`, `worker_liveness.py`, `vlm_usage.py`, `faces_drawn.py`,
   `erasure_text.py`, `core_library.py`, `calendar_birthdays.py`, `library_smart_albums.py`, `import_rows.py`,
   `sum_cluster_sql.py`, `job_events.py`, `claim_rows.py`, `src/db/queries/cover_ready.py`.
3. **SQL outside the repository layer:** 125 `text(` sites in 30 files, most in `src/services/library/exclusions.py`
   (18), `src/services/clustering/partitions.py` (11), `src/services/vector_index/build.py` (9),
   `src/services/library/timeline.py` (8), `src/services/library/query.py` (7),
   `src/services/library/smart_albums.py` (6), `src/services/library/exclusion_filters.py` (6),
   `src/services/clustering/activation.py` (6), `src/services/periodic/serving_inventory.py` (5),
   `src/services/embedding_spaces/ddl.py` (5, DDL). No guard exists.
4. **One statement per row or per item, on interactive paths:**
   - `src/db/repos/classes.py:523-529` `set_hotkeys`: one `UPDATE` per class (up to 26), and `:581-587`
     `_insert_many`: one `UPDATE` per merged class. One `UPDATE ... FROM unnest(...)` each.
   - `src/services/embedding_spaces/views.py:57-58` `with_models`: one model-version read per space
     (`{P}/embedding/spaces`).
   - `src/services/curation/review_listing.py:222-236` `review_tab_totals`: a scope resolve and a capped count per
     tab, each its own round trip; candidate for one statement with `FILTER` aggregates (class C).
   - `src/services/curation/cohort_counts.py:93-98` `cohort_totals`: one count per cohort query.
   - `src/db/repos/config.py:616-622` `load_vlm_endpoint`: one insert per probe (small, writes).
   - `src/services/training/model_registry.py:114-115`: one project read per share consumer;
     `src/services/erasure/kept.py:116-119`: one project read per row.
   - `src/db/repos/gallery_state.py:270-277` `_chain_ends`: one read per merge-chain level (bounded by
     `MERGE_CHAIN_LIMIT`; a recursive CTE would make it one).
   The AST scan for this list found 189 awaited database calls inside loops in `src/` and 228 repository calls
   inside loops in services; nearly all are keyset page walks or 65,535-parameter chunks, which are correct. SQ1
   turns the scan into the `loop_site` flag so the inventory separates them.
5. **The library budget bench times copies of the statements**, not the route code
   (`scripts/bench/library_bench_budgets.py` docstring: "they are not the route code"); a changed repository read
   is not measured until someone edits the bench. SQ3 makes it import the repository's statement where one exists
   (it already imports `places_sql`).
6. **Rust:** the 28 registered statements (`op_db`, `op_jobs`) are not linked into the shipped `op-server`
   (`engine/crates/op_server/Cargo.toml` depends on `op_api`, whose `Cargo.toml` names neither crate). They have
   their db-tier proofs (`op_jobs/src/db_proofs.rs`, the claim plan on a big queue); the inventory lists them as
   "not on the product path", and SQF7 adds `app_explain`-equivalent plan checks when a slice mounts them.
7. **Stream load:** every API process runs one catch-up query per SSE stream per wake-up or 2 s tick
   (`SAFETY_TICK_S`, `src/services/events/listener.py:47`). With 30 workers and 20 open streams that is up to
   300 statements a second at idle; class H bounds the statement, M1 measures the rate.
8. **Prepared statements:** the direct-connection engines leave psycopg's default `prepare_threshold` (5), the
   PgBouncer path turns preparing off (`src/db/engine.py:104-107`). Whether generic plans hurt the big project is
   unmeasured [U]; row 8 of section 6.

## 11. Lanes

Every lane: its own worktree `.claude/worktrees/<lane>` on `lane/<lane>` from `int/v080`; the main checkout's
`.venv` and `node_modules`; one commit per concern, hooks on, never `--no-verify`; no push, no merge, no `git
stash`. **No database, compose, GPU, e2e or full suite in a lane.** Database tests a lane writes are listed
"pending wave". Red-then-green at unit level in the lane, the red output quoted in the commit body. For a plan
test the red proof is the wave's red check (section 12, step 6). Every brief starts with: read the docs of each
package touched at its pinned version and cite the pages in the commit body.

**Corner-cut checklist (every brief):**
1. Names come from the code, checked with `rg`. A mismatch with this plan is reported, not guessed.
2. No shim, alias or retired field stays readable. Superseded code is deleted in the same change.
3. `make contracts` and `contracts/` go in the same commit as a route or wire change.
4. Run `check_docs_vs_code.py` on every touched doc.
5. A new index names the statement it serves in the migration's comment; one Alembic head.
6. Fail closed: a refusal with a reason, nothing guessed.
7. No budget in section 8 and no bar in a test is widened, ever.
8. Every behaviour change has a test seen red. A test that pins today's behaviour (a **guard**) is not the red proof.
9. Report: commits, tests added (red seen), tests pending the wave, anything refused.

### 11.1 Order

```
now (beside PV/CQ/TK):   SQ1  SQ2  SQ3  SQ4          (tooling and guards; no database)
                         SQF3a (cluster keyset), SQF5a (per-row writes): known now, code now
after 0078-0084 merge:   wave: capture run (SQ1 plugin on the db suite), red/green of SQF3a/SQF5a
                         M1  (seed L and P scales, passes A and B, jobs, ingest, report)
after M1:                SQF1..SQF8 from M1's findings, in parallel worktrees
                         wave: plan tests at scale (red check, then green), guards
                         M2  (passes A and B again at the reference scales; budgets verdict)
then:                    the release benchmarks (#204) on the fixed queries
```

Migrations of fix lanes take the next free revisions after 0084 at the time they are written; the coordinator
assigns numbers when lanes start, one head (`tests/db/test_migrations.py`).

### 11.2 Cards

**SQ1. The inventory tooling** (Sonnet, effort medium).
- Files: `scripts/bench/sqlaudit/__init__.py`, `inventory_static.py`, `capture_plugin.py`, `resolve.py`,
  `report.py`, `budgets.py` (section 8 as constants with the class of each library row from
  `library_bench_budgets.BUDGETS`); tests `tests/bench/test_sqlaudit_static.py`, `test_sqlaudit_capture.py`,
  `test_sqlaudit_report.py`.
- Docs to read and cite: Python `ast`; SQLAlchemy 2.x Core Events (`before_cursor_execute`); PostgreSQL 18 EXPLAIN
  (`VERBOSE`, `GENERIC_PLAN`), `compute_query_id`, `pg_stat_statements`; `cargo metadata` output format.
- Steps: static scan with the kinds and flags of 3.1, each flag with a positive and a negative fixture; the plugin
  of 3.2 tested on a fake engine and a fake FastAPI app with two routes and one Celery-style task (no database:
  the plugin's mapping logic takes captured frames as input); the resolver's text normalisation (`%(name)s` and
  `:name` to `$n`, literal `%%` kept) unit-tested; the identifier join and the report rendering tested on
  recorded JSON. `--help` and a header on every script.
- Pending wave: the identifier-match test on three statements in a real database; the full capture run.
- Done when: `inventory_static.py --out x.json` runs offline on the tree and lists the sites of section 10.

**SQ2. The seed tools** (Sonnet, effort high: correctness of seeded state matters).
- Files: `scripts/bench/sqlaudit/seed_project.py`, `seed_neighbours.py`; changes to
  `scripts/bench/library_build_scale_replica.py` (faces, persons, and the rebuild of memories and events through
  the product's jobs); tests `tests/bench/test_sqlaudit_seed_plan.py` (the pure planning functions: box counts,
  claim mix, holdout share, cluster sizes, determinism for one seed).
- Docs: PostgreSQL 18 `COPY`, `ANALYZE`, `VACUUM`; psycopg 3 copy; the product services the seeder calls
  (`rebuild_states`, `rebuild_tallies`, holdout freeze, partition fill, near-dup writers): read their docstrings.
- Rules: import the helpers of `scripts/validation/ch2_seed_rows.py`, never copy them; derived state only through
  the product's own writers; refuse a slug without `bench-`; vectors from real public embeddings, never a small
  repeated pool.
- Pending wave and M1: the actual seed; a row-count report against the targets of 4.3.

**SQ3. The measurement stack, the load and the run report** (Sonnet, effort medium).
- Files: `docker/test/compose.sqlaudit.yml` (section 4.1), `scripts/bench/sqlaudit/load/locustfile.py` and
  scenario modules (section 5.2), `scripts/bench/sqlaudit/pg_sampler.py` (the 1 s `pg_stat_activity` sampler and
  the statistics deltas, bounded by `--seconds`), `scripts/bench/sqlaudit/run_report.py` (joins Locust CSV,
  Prometheus scrapes, `pg_stat_statements`, the auto_explain JSON log, the sampler and the budgets into
  `artifacts_local/sqlaudit/<run>/report.md`), `requirements-bench.txt` (Locust pin, py-spy pin);
  `scripts/bench/library_bench_budgets.py` imports the repository statements where they exist (gap 5); tests
  `tests/bench/test_sqlaudit_load_plan.py` (scenario route names exist in the contract; weights; cursor walking on
  recorded answers), `test_sqlaudit_run_report.py` (verdicts on recorded inputs, the noisy rule, the p99 range
  rule).
- Docs: Locust (writing a locustfile, `--csv`, headless), py-spy, PostgreSQL 18 `auto_explain`, the cumulative
  statistics views, compose `!reset` and overrides.
- The lane installs Locust and py-spy once into the shared `.venv` after the coordinator adds the pins.
- Pending wave: `docker compose ... config` of the overlay in the wave (a compose call is not a lane check).

**SQ4. The guards** (Sonnet, effort medium).
- Files: `tests/fixtures/statement_budget.py` (fixture of section 9.1), helpers `refuses_spill` and a buffers
  reader in `tests/db/_app_plan.py`, `scripts/codegen/check_plan_coverage.py`, `scripts/codegen/check_sql_layer.py`
  (SQL layer and `OFFSET` rules) with baselines and their pre-commit hook entries, tests
  `tests/codegen/test_check_plan_coverage.py`, `test_check_sql_layer.py` (red first on a planted site).
- First users of the fixture: route tests at two sizes for `{P}/crops`, `{P}/review/{tab}`, `{P}/clusters`,
  `{L}/timeline/photos`, `{P}/crops/batch_label` (pending wave).
- Baselines carry a reason per entry and only shrink (`scripts/codegen/_baseline.py`).

**M1. The first measurement** (coordinator, under the host lock, no GPU unless the source dump is missing).
Runbook in section 12.

**SQF1. Library reads** (Sonnet, effort high). Timeline, folders, search, understand, facets, smart albums, map,
people, person photos, memories, events, today, places. Inputs: M1's report rows for class A to D library routes.
For each finding: a plan test on the matching `tests/db/_library*` world, red in the wave's red check, then the
fix (index, rewrite, or the RLS patterns), and the statement-count guard where the finding is N+1.

**SQF2. Search and vectors** (Sonnet, effort high). vchordrq probes and epsilon per space size, the prefilter
path, the text search definer functions, `/search/text`, `/query`, saved queries, `{P}/search`, image search. Any
default change goes through `OP_VECTOR_PROBES_PERCENT` or the index build options, with recall@10 at least 0.95
measured in M2 (`rows_vchord.py`, `vchord_product.py`).

**SQF3. Projects: review, clusters, labelling** (Sonnet, effort high). **SQF3a, known now:** keyset paging for
`{P}/clusters/representatives` (cursor `(n_live, cluster_uid)` from `sum_cluster_card`, the index that order
needs, the `offset` parameter deleted, `make contracts`, Cropwright's `api_clusters.ts` and its tests moved to the
cursor in the same change). Then from M1: `{P}/clusters` card list size and summary reads, `review_tab_totals`
as one statement, `cohort_totals`, crops list and locate, label operations list, near-duplicate pages, class
crops, the fold and lock-rule reads (`src/domain/fold_locks.py`, `src/db/queries/rerun_locks.py`) and the
`interactive` queue's label writes.

**SQF4. Jobs, claims, events and streams** (Sonnet, effort medium). The fenced job claim, advisory locks, the
reaper, beat ticks, `/jobs` and `{P}/jobs` lists, the events cursor and retention, the SSE catch-up rate (class
H), `stream_claims` and `worker_liveness` plan tests (gap 2).

**SQF5. Write paths** (Sonnet, effort high). **SQF5a, known now:** `set_hotkeys` and `_insert_many` as one
statement each (`src/db/repos/classes.py`), `load_vlm_endpoint` probes in one insert. Then from M1: the ingest
commit groups (class J), the claim log append and the fold, dataset import rows, combine copies, export reads,
the auto-label, assist and VLM loops' writes, near-dup and partition writers; HOT ratio and dead tuples on the
write-heavy tables.

**SQF6. Server and connection settings** (Sonnet, effort high; touches every install). Only on M1 evidence:
`plan_cache_mode` per role or per statement (row 8), `work_mem` for a role whose sorts spill, the pool share,
PgBouncer `max_prepared_statements` with prepared statements kept, unused indexes dropped (row 17, each with the
inventory showing no statement names it). Each change: the measured before and after in the commit body; host
sizing in `scripts/lib/host_sizing.sh` and the compose files changed together; `check_docs_vs_code.py` on
`INSTALLATION.md` and `env.template` when a knob changes.

**SQF7. Rust statements** (Sonnet, effort medium). The inventory's `rust` sites: a plan check per statement in
the db tier of `op_db`/`op_jobs` (EXPLAIN as the application role with the scope applied, failing on a large seq
scan), so the statements are ready when a slice mounts them. No product path changes.

**SQF8. SQL into the repository layer** (Sonnet, effort medium). Moves the `outside_repo` sites that M1 shows on
a measured path into `src/db/repos/` or `src/db/queries/`, deleting the service copy in the same commit; the
ratchet baseline shrinks by each moved site. The rest stays in the baseline with its reason for a later burn-down.

**M2. The second measurement** (coordinator). Passes A and B at L500k and P1, three repetitions, the growth rows
at L100k/L1M and the 10k neighbour/P1; the budgets verdict per route and per statement written to
`docs/performance/sql_and_api_speed.md` (public: tables, settings, scale labels; no private data).

## 12. The runbook of M1 and M2 (coordinator)

1. Preconditions: PV*, CQ* and TK* merged (schema at its 0.8.0 head); SQ1 to SQ4 merged; the source library dump
   present or made in one GPU window; disk free for about 60 GB under `artifacts_local/sqlaudit/`.
2. Bring the stack up (section 4.1) under the host lock, shared mode; check health through the front; record
   `uptime`.
3. Seed: restore the source dump, run the replica to L100k, snapshot, L500k, snapshot, L1M; `seed_project.py` P1
   and the neighbours (P2 if time allows). `VACUUM ANALYZE`. Keep the row-count report.
4. Wave capture: the db-tier wave run with `-p scripts.bench.sqlaudit.capture_plugin` (the same run the wave does
   anyway).
5. Pass A three times at the reference scales, once at each other scale; the jobs and ingests of 4.4 inside the
   reference run; py-spy for 60 s on two workers. Then pass B once. Then `live_checks --rows db_top
   --since-reset` and `vchord_live`, and the resolver over the inventory.
6. Report; the coordinator files each finding as a row of the findings table in this plan's section 13 with its
   fix lane, and writes the briefs. After the fix lanes merge, the **red check**: the new plan tests run once
   against a `git archive` copy of the pre-fix tree under `.claude/tmp/` pointed at the scale database
   (`OP_CH2_SEED_DATABASE` with the test list, as `ch2_gate.sh` does) and must fail; then on the merged tree and
   must pass. The copy is deleted after the check.
7. M2 as M1 step 5 on the merged tree; verdict; `docs/performance/sql_and_api_speed.md`.
8. Cleanup: stack down with `-v`, `artifacts_local/sqlaudit/pgdata` removed after the report is written (the
   reports and dumps kept under `artifacts_local/`, never bulk-deleted), worktrees of merged lanes removed.

Every wait in the runbook is bounded (`timeout`), no poll loops; long steps run in the background with a
completion signal.

## 13. Findings table (filled by M1)

| Finding | Route or job | Statement (site) | Evidence (plan, numbers) | Budget class | Fix lane | Status |
|---|---|---|---|---|---|---|
| (empty until M1) | | | | | | |

## 14. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Seeded shapes differ from real use | a plan that is fine on the seed is slow on a real library | real public photos and real embeddings for the library and the vectors; claim and cluster shares from the product's own runs; neighbours; the owner's library is never used, but M2's verdicts are re-checked on the next real public ingest |
| Shared host noise | timings swing | the noisy rule, three repetitions, CPU caps, the host lock, deterministic CI guards instead of timings |
| `auto_explain.log_analyze` overhead | pass B times are wrong | pass B is for plans only; pass A uses product settings |
| Query identifiers differ between databases | the coverage join fails | identifiers resolved only inside the one scale database; texts compared after normalisation as a fallback, marked as such |
| The migrations of PV/CQ/TK still change the schema | the inventory is stale | the capture and M1 run only after they merge; the tooling lanes do not depend on the new tables |
| A settings change helps one workload and hurts another | regressions elsewhere | SQF6 changes nothing without before and after on both the L and P runs |
| Disk use of P2 and L1M | fills the fast disk | P2 optional; snapshots replaced, not kept; check free space before each step |
| The keyset change of SQF3a breaks Cropwright | review page paging fails | contract, frontend and its tests in one commit; the owner's browser walk of the cluster page in the wave |
| Generic-plan fix raises planning cost | more CPU per statement | measured with `track_planning` before any change |

## 15. Owner questions

None blocking. Decisions taken on the standards, recorded here so the owner can overturn them:

1. **Locust and py-spy as bench-only dependencies** (`requirements-bench.txt`, never in an image). Recommended:
   yes; both are the maintained standard for their job.
2. **Measure on the 64 GB host profile, with one 16 GB confirmation row.** Recommended: yes; the target
   workloads (500k+ library, millions of vehicle photos) live on such a box.
3. **SQF3a changes a route parameter** (`offset` to a cursor on `{P}/clusters/representatives`), a fix to current
   work under the scope freeze. Recommended: yes; the database standard forbids `OFFSET`.

## 16. Sources

PostgreSQL 18 documentation:
- pg_stat_statements: https://www.postgresql.org/docs/18/pgstatstatements.html
- auto_explain: https://www.postgresql.org/docs/18/auto-explain.html
- EXPLAIN: https://www.postgresql.org/docs/18/sql-explain.html
- Using EXPLAIN: https://www.postgresql.org/docs/18/using-explain.html
- Indexes: https://www.postgresql.org/docs/18/indexes.html, multicolumn
  https://www.postgresql.org/docs/18/indexes-multicolumn.html, partial
  https://www.postgresql.org/docs/18/indexes-partial.html, index-only scans and covering indexes
  https://www.postgresql.org/docs/18/indexes-index-only-scans.html
- Row security policies: https://www.postgresql.org/docs/18/ddl-rowsecurity.html; `LEAKPROOF` in
  https://www.postgresql.org/docs/18/sql-createfunction.html
- PREPARE (generic and custom plans): https://www.postgresql.org/docs/18/sql-prepare.html; `plan_cache_mode` in
  https://www.postgresql.org/docs/18/runtime-config-query.html
- JIT, when to JIT: https://www.postgresql.org/docs/18/jit-decision.html
- Cumulative statistics: https://www.postgresql.org/docs/18/monitoring-stats.html
- Run-time statistics (`compute_query_id`, `track_io_timing`): https://www.postgresql.org/docs/18/runtime-config-statistics.html
- Logging (`log_temp_files`, `log_lock_waits`): https://www.postgresql.org/docs/18/runtime-config-logging.html
- Resource consumption (`work_mem`, `shared_buffers`): https://www.postgresql.org/docs/18/runtime-config-resource.html
- Explicit locking: https://www.postgresql.org/docs/18/explicit-locking.html
- Routine vacuuming: https://www.postgresql.org/docs/18/routine-vacuuming.html

Libraries and tools:
- VectorChord indexing and search settings: https://vchord.pgsty.com/docs/vchord/usage/indexing/; filtering:
  https://vchord.pgsty.com/docs/vchord/usage/filtering/; the repository's survey
  [vector_index_vectorchord.md](../../research/vector_index_vectorchord.md)
- psycopg 3 prepared statements: https://www.psycopg.org/psycopg3/docs/advanced/prepare.html
- SQLAlchemy 2.x Core events: https://docs.sqlalchemy.org/en/20/core/events.html; pooling:
  https://docs.sqlalchemy.org/en/20/core/pooling.html
- PgBouncer configuration (`max_prepared_statements`): https://www.pgbouncer.org/config.html
- Locust: https://docs.locust.io/en/stable/
- py-spy: https://github.com/benfred/py-spy
- pgBadger (https://github.com/darold/pgbadger) was considered for the auto_explain logs and is not adopted:
  `run_report.py` reads the JSON plan log directly, and `pg_stat_statements` with the existing `db_top` verdict
  covers the per-statement totals. Adopt it only if pass B's log outgrows that reader.

Repository: [rls_and_query_plans.md](../../performance/rls_and_query_plans.md),
[00_photo_library_plan.md](../photo_library/00_photo_library_plan.md) section 10, `tests/db/_app_plan.py`,
`scripts/bench/live_checks/`, `scripts/validation/ch2_seed_rows.py`, `docker/test/compose.yml`,
[docker/test/README.md](../../../docker/test/README.md).
