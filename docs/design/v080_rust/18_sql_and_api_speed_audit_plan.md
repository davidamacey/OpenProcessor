# Plan 18: the SQL and API speed audit, and the centralised database layer, for 0.8.0

Status: **built, not yet measured. Built: the `v8-db-*` and `v8-plan-*` lanes, merged. Open: M1 and M2 at scale (Locust row), in plan 21 C8.** Written 12 Dec 2026 on `int/v080` (head `320a05a889`) from
the owner's request of 12 Dec 2026 and a read of the code at that head. **Fix pass, 12 Dec 2026** (base `c06f4d453a`):
every BLOCKING and SHOULD-FIX item of the independent review (`.claude/work/reviews/plan18_sql_api_review_2026-12-12.md`,
private) and the owner's added requirements of the same day are applied; section 18 maps each item to its change. A
fresh implementation agent runs it from this file plus the files it names. Paths are relative to the repository root;
find code by symbol, line numbers drift.

Marks: **[E]** read in the code or measured (source given), **[P]** this plan's design or arithmetic, **[U]** unknown
until a lane reads it or a run measures it. Codes are local to this file: tooling lanes SQ1 to SQ5, database-layer lanes
SQC1 to SQC3, the capture wave W0, measurement runs M1 and M2, fix lanes SQF1 to SQF9, budget classes A to J. Plan 14's
lanes are TK*, plan 15's PV*, plan 17's CQ*.

## 0. The job, and the owner's request

OpenProcessor and Cropwright are a self-hosted photo library and an image-labelling and model-training workspace on one
engine. An existing detector finds the objects; the user labels them in their own classes, cluster by cluster, and
trains a model. Two workloads set the scale: a photo library of 500,000 photos and more (timeline, search, map, people,
memories), and a project of millions of vehicle photos with several boxes each, where a person reviews clusters, labels
pages of crops, runs the auto-label and assist loops, exports and trains.

**Owner's request, 12 Dec 2026:** "A full SQL and database query speed check to ensure the API calls and database
queries are as fast as possible with our dataset and practices and task at hand." **Scope addition, same day:** the
audit covers the whole app; the project (curation) side gets the same depth as the library, with its own route classes,
seed scales and fix lanes; every statement of both sides is mapped in the inventory.

**Owner's added requirement, 12 Dec 2026 (binding): the database layer is centralised and organised for maintainability
and readability.**

- One connection layer: each place that opens a connection or an engine is decided, moved behind `src/db/engine.py` or
  kept with a written reason.
- All product SQL lives in `src/db/repos/` and `src/db/queries/`, on shared helpers instead of copies: keyset paging,
  the chunk sizes and the parameter-limit rule, the `ON CONFLICT` upsert, `project_tx` scoping, and vector search in one
  place.
- A ratchet covers `text()`, `.execute`/`.scalars`, Core builders and raw connections outside `src/db`, plus a Rust rule
  in `scripts/codegen/check_layering.py`.
- An order that moves each statement once: mechanical byte-identical moves first, then the fixes in their new home.

It is an improvement to existing features, inside the 0.8.0 scope freeze. The tooling and database-layer lanes code
now. The measurement runs after the current coding waves settle (lanes PV*, CQ* and TK* still add migrations 0080 to
0086) and before the release benchmarks (the Immich and three-stack comparison, step #204 of the coordinator's list), so
those benchmarks run on the fixed queries.

**Not in scope:** the speed of the test suite itself (a separate plan, `docs/design/db_test_speed_plan.md`, not yet
written). Both plans touch `tests/fixtures/postgres.py` and `tests/db/_app_plan.py`; this plan's edits there are
additive (a coverage sink, a spill check, a buffers reader). Whichever lands second merges hunk by hunk, never one side
whole.

## 1. What exists today [E]

| Instrument or helper | Where | What it gives |
|---|---|---|
| `pg_stat_statements` (schema `stats`), `auto_explain` (plain EXPLAIN over 500 ms), `track_io_timing`, `log_lock_waits`, `pg_stat_statements.max=10000` | `docker-compose.yml` service `postgres`; the live harness `docker/test/compose.yml` preloads the same | per-statement totals, the plan of slow statements, lock-wait log lines |
| `jit = off`, `statement_timeout 30s`, `lock_timeout 2s` for the application role | `APP_ROLE_SETTINGS` in `src/db/roles.py` | short statements never compile; a lock wait answers 503 `database_busy` |
| Engines and connections | `src/db/engine.py`: the request engine (`max_overflow=0`, short wait mapped to 503), worker and script engines, `database_url`, `one_off_connection` (unpooled, "for session advisory locks (the single-beat lock ...) and startup checks"); `src/config/api_pools.py` (`db_pool_size`) | one connection layer, not yet used by every caller (section 3.1) |
| Pool wait histogram `op_db_pool_wait_seconds` | `src/db/pool_metrics.py` | the wait for a pooled connection |
| Per-route latency `http_request_duration_seconds` (method, route template, status) | `src/core/metrics.py`, recorded in `http_duration_middleware` (`src/app/factory.py`); the Rust front's own in `engine/crates/op_api/src/metrics.rs` (`/metrics/front`, internal listener) | server time per route; front minus Python API is the forwarding cost |
| Request id ContextVar | `src/core/logging.py` (`request_id_ctx`, the `asgi-correlation-id` ContextVar), set by the outermost `CorrelationIdMiddleware` and per Celery task by `src.tasks.runtime.log_context` | a key every statement of one request or task shares |
| Route template of a request | `src/core/request_path.py` (`scope['route']` and `fastapi.routing.iter_route_contexts`) | the template, never the raw path |
| Scoped transactions | `src/db/session.py` (`project_tx`, `deployment_tx`, `sync_project_tx`, `rebound_project`, `project_sessions`); guards `tests/db/test_no_direct_scope_settings.py`, `src/db/scope_allowlist.py` | `project_tx` scoping is already one place |
| Query helpers | `src/db/queries/keyset.py` (`keyset_clause`, 16 importers), `src/db/queries/totals.py` (capped and exact totals), `src/db/repos/upserts.py` (`upsert_distinct`, `upsert_returning`, chunked under the 65,535-parameter limit, 48 importers), `src/db/rowcount.py`, `src/db/lock_retry.py`, `src/db/size_counters.py` | the helpers the centralisation builds on |
| Vector search | `src/db/repos/vector_search.py`, `vector_stream.py`, `vectors.py`, `src/db/vector_ddl.py`; `src/services/vector_index/search.py` and `paths.py` hold no SQL (they choose the probes and call the repository); `src/services/vector_index/statements.py` builds index DDL text and `build.py` runs 9 `text()` statements | half of the vector SQL is outside `src/db` |
| Plans as the application role under RLS, JIT refused | `tests/db/_app_plan.py` (`as_app`, `app_explain`, `scanned`, `rows_read`; `app_explain` runs on a raw psycopg connection); about 141 test files call `app_explain` about 170 times | the plan test every statement must have |
| Why plans run as `op_app` | `docs/performance/rls_and_query_plans.md`; ratchet `scripts/codegen/check_rls_leakproof.py` | the known RLS traps and their fixes |
| The query audit of 2026-12-05 | `0055_query_indexes.py`, `tests/db/_query_audit_world.py`, `tests/db/test_query_audit_plans.py`, `tests/db/_db_audit_plan.py`; earlier `0053_autovacuum_tuning.py`, `0054_vchord_indexes.py` | a single-project world hides plans that a project between neighbours gets |
| Top statements, plans and a verdict | `scripts/bench/live_checks/run.py` row `db_top`: `rows_db.py` (`top_statements`, `explain_statement`, `GENERIC_PLAN` as `op_app`), `verdict.py` | fails on a seq scan above `--seq-min-rows` or a nested loop above `--loops-max` |
| Vector timing and recall | `scripts/bench/live_checks/rows_vchord.py`, `scripts/bench/vectordb/vchord_product.py` | vchordrq p50/p95 and recall@10 against an exact read |
| Library read budgets at 500k and 5M | `docs/design/photo_library/00_photo_library_plan.md` section 10; `scripts/bench/library_bench_budgets.py` (`BUDGETS`) | p95 per budgeted read |
| Measure-first rows | `docs/research/postgres_extensions_survey.md`, `scripts/bench/pg_measure_first.py` (trigram place suggestions, a stored map tile key, lz4) | candidate fixes for places, map and compression, already scripted |
| Library scale replica | `scripts/bench/library_build_scale_replica.py` (target must be an empty `bench-` library; entities shared with the source) | a real ingested library grown by `COPY` |
| Project seed at gate scale | `scripts/validation/ch2_seed_rows.py`, `ch2_gate.sh` (`OP_CH2_SEED_DATABASE` runs listed plan tests against the seeded database, `tests/fixtures/postgres.py`) | plan tests at the size the product must hold |
| GPU-free stack under its own name | `docker/test/compose.yml` (stub frame engine, fake VLM, fake segmenter and trainer; service `api` is the Python API, `front` the Rust front), `compose.scale.yml` (`API_WORKERS` to `WEB_CONCURRENCY`, replicas, an nginx proxy), `compose.built.yml` (the built images, no source mounts, `OP_TEST_IMAGE_TAG`) | a full product stack with no GPU, on the images that ship |
| Rust statements | `engine/crates/op_db/src/statement.rs` (`Statement`, `ALL`): 28 `Statement::new` constants (op_db 2, op_jobs 26); `Tx::query`/`execute` take only a `Statement`; only `op_db` names `tokio-postgres` and `deadpool-postgres` | already one client; no guard keeps it so |

What is missing, and what this plan adds: no generated statement inventory (section 4); no centralisation of the
connection sites, the outside-repo SQL and the repeated helpers (section 3); no project-side seed at realistic shape
(5.3); no scripted load of the real UI paths and no per-request statement count (section 6); no project-side budgets and
no budget for the per-request preamble (section 9); no guard on statement counts, `OFFSET`, SQL outside the repository
layer, connection sites or the Rust client (section 10).

## 2. Standards this plan applies, and how each is checked

| Standard (global `database.md` and `api.md`) | How it is checked here |
|---|---|
| SQL only in the repository or query layer | SQ4's ratchet `check_sql_layer.py` (four Python rules, baseline only shrinks to empty); SQC2 moves every site; SQ1's inventory lists any left |
| One connection layer, bounded pools | SQ4's connection rule; SQC1 moves every site behind `src/db/engine.py`; M1 reads pool waits and `idle in transaction` |
| Read by set, never one query per row | SQ1's capture counts statements per request; SQ4's fixture asserts the count does not grow with rows; M1 reads `calls` per request |
| Keyset paging, never `OFFSET` | SQ4's `OFFSET` rule (any but the `OFFSET 0` fence); SQF3a removes the one found |
| An index and a plan test per query, measured at product size | `app_explain` records what it explains (4.3); SQ1's coverage report; M1's generic plans of every statement on the scale database; SQ4's coverage ratchet |
| One session per request, no session across a network call | M1's transactions per request and the preamble column (9.2); SQF9 |
| Handlers never block; large answers paged | M1's py-spy profile; class B and C budgets bound page size |
| Integer keys inside, public ids outside, resolved once | SQ1 flags a join on a public id column and a resolve inside a loop |
| No dead code, no shims | SQF5a deletes `load_vlm_endpoint`; a replaced helper or moved statement leaves no copy behind (SQC2, SQC3) |
| Fail closed | every ratchet fails on an unreadable baseline; the capture plugin fails the session when its sink cannot be written; pass A refuses to start while a pass B setting is still on |
| Format, lint, type checks and hooks are commit gates | every lane: hooks on, never `--no-verify`; new scripts carry `--help`, a header and offline tests |

Every lane brief starts with: find the documented pattern or library, read its docs at the pinned version, cite the
pages in the commit body, and justify any custom code against it.

## 3. The centralised database layer (owner requirement; lanes SQC1, SQC2, SQC3, and SQ4's rules)

### 3.1 One connection layer: each connection site and its decision (lane SQC1)

Found with `rg 'psycopg\.connect|create_engine\(|create_async_engine\('` over `src/` at the plan's head [E]:

| Site | What it is | Decision |
|---|---|---|
| `src/db/engine.py` | the engines and `one_off_connection` | the connection layer; gains the factories below |
| `src/db/schema_upgrade.py:69,109,115,131` | bootstrap, roles and grants as the superuser before the app roles exist | **kept** (reason: bootstrap and migration connections run before `engine.py`'s roles exist; the owner's rule allows migrations); allow-listed in the ratchet with this reason |
| `src/db/migrations/vector_owner.py:42` | `create_engine(NullPool)` as `op_vector` inside a revision | **moved**: `one_off_connection(role='vector', application_name=...)` with autocommit, or a variant of it in `engine.py` if that role or autocommit is not supported [U: the lane reads `DatabaseSettings.user`] |
| `src/tasks/beat_lock.py:55-75` | `psycopg.connect` to the maintenance database with keepalives, held for the process (a session advisory lock) | **moved**: the conninfo comes from `engine.py` (a `direct_conninfo(role, database, keepalives=True)` builder, or `one_off_connection` if it can hold keepalives); the connection stays one session for the life of the beat (reason, kept in the code: a session-level advisory lock needs one session that never meets a pooler) |
| `src/services/backup/dump_restore.py:179-180` (`_connect`), `:201` (`create_engine`) | superuser connections to other databases for dump, restore, create and drop | **moved**: `engine.py` gains `server_connection(database)` and `server_engine(database)` (superuser, direct, `NullPool`, timeouts, `application_name`); `dump_restore` calls them |
| `src/services/backup/verify.py:305` | `psycopg.connect` as `app` to read the live spec | **moved**: `one_off_connection(role='app')` |
| `src/services/backup/swap.py:507` | a second `create_engine(NullPool)` | **moved**: `server_engine(database)` |
| `engine/crates/op_db` | the only Rust client | **kept**; SQ4 adds the rule that keeps it the only one |

Every engine and connection gets an `application_name` naming its process kind (`op-api`, `op-worker-<queue>`,
`op-beat`, `op-backup`, `op-migrate`, `op-startup`), so `pg_stat_activity` shows who holds a connection during M1 and
in production. Scripts under `scripts/bench/`, `scripts/validation/` and `scripts/research/` are **tooling**, a
separate class the ratchet reports but does not count against the product baseline (they open superuser connections to
seed and measure on purpose).

### 3.2 Shared helpers: one of each (lane SQC3, after SQC2's moves)

| Concern | The one place | Today | Work |
|---|---|---|---|
| Keyset paging | `src/db/queries/keyset.py` (`keyset_clause`) | about 15 repositories write the keyset comparison by hand [E: review count; SQ1 flag `hand_keyset` gives the list] | add the simple form the RLS doc prescribes for an index's own columns (`a >= :a AND (a > :a OR b > :b)`) as a function beside `keyset_clause`; convert the hand-written sites whose SQL the helper reproduces |
| Chunk sizes and the parameter limit | new `src/db/params.py`: `PARAM_LIMIT = 65_535`, `rows_per_statement(columns, cap=None)`, `chunked(items, columns, cap=None)` | constants re-declared per site with the limit restated in comments: `claims.CHUNK` (`src/db/repos/claims.py:37`), `photos.CHUNK` and `IDENTIFIER_CHUNK` (`photos.py:51,442`), `items.CHUNK` (`items.py:27`), `near_dup_pending.CHUNK`, `PENDING_CHUNK`, `photo_provenance.CHUNK`, `near_dup_holdout.MOVE_CHUNK`, `near_dup_export.MEMBER_CHUNK`, `vector_stream.KEYS_CHUNK`, `video_still_reads.LOOKUP_CHUNK`, `video_captions._CUE_CHUNK`, `ingest_sources.INSERT_CHUNK`, `library_tracks.POINT_CHUNK`, `upserts.RETURNING_CHUNK`; `chunks` in `src/services/record/human.py:194` | the lane reads each constant's comment: a **parameter-limit** size becomes `rows_per_statement(<columns>)` at the site; a **work-unit** size (transaction length: `jobs_reaper.BATCH`, `sum_compact.BATCH`, `rebuild.CHUNK_ITEMS`, `human.CHUNK`, `KNN_KEY_CHUNK`) keeps its named constant with its reason; `human.chunks` is replaced by `params.chunked` |
| `ON CONFLICT` upsert | `src/db/repos/upserts.py` (`upsert_distinct`, `upsert_returning`) | about 109 files write `ON CONFLICT` by hand [E] | convert a hand-written `DO UPDATE` only when the helper has the same effect (its `IS DISTINCT FROM` guard skips unchanged rows: a site that must touch `updated_at` on every write keeps its statement, with the reason in a comment); `DO NOTHING` inserts and fenced claims keep their own statements |
| `project_tx` scoping | `src/db/session.py` | already one place, guarded | no new helper; the ratchet keeps services opening sessions only through `session.py` |
| Vector search | `src/db/repos/vector_search.py`, `vector_stream.py`, `vectors.py`, `src/db/vector_ddl.py`, new `src/db/queries/vector_index.py` (from `src/services/vector_index/statements.py`), new `src/db/repos/vector_index_build.py` (the 9 statements of `src/services/vector_index/build.py`), `src/services/embedding_spaces/ddl.py`'s 5 statements into `src/db/vector_ddl.py` | half outside `src/db` | moved in SQC2 (byte-identical); the services keep orchestration only |
| Statement counting in tests | `tests/fixtures/statement_budget.py` with `count_at_two_sizes` | none | lane SQ4 |

Each helper lands with its first callers converted in the same commit; the superseded copy (a constant, a local
`chunks`, a hand-written keyset) is deleted in that commit, with no alias left.

### 3.3 Ratchets (lane SQ4)

`scripts/codegen/check_sql_layer.py`, a pre-commit hook, `scripts/codegen/_baseline.py` pattern, a reason per baseline
entry, baseline only shrinks, an unreadable baseline fails:

1. **Statements outside `src/db`:** a call of `sqlalchemy.text` (resolved through the import, so `draw.text` in
   `src/services/library/render/overlays.py` and `tail.text()` in `src/clients/hardened_child.py` are not counted), and
   `exec_driver_sql`.
2. **Execution outside `src/db`:** `.execute(`, `.scalars(`, `.scalar(`, `.stream(` on a session or connection whose
   argument is not the result of a call into `src.db` (a service passes its session to a repository: legal).
3. **Core builders outside `src/db`:** `select`, `insert`, `update`, `delete` imported from `sqlalchemy` or
   `sqlalchemy.dialects.postgresql`, and `func`/`literal_column` used to build a statement.
4. **Connections and engines:** `psycopg.connect`, `psycopg.AsyncConnection.connect`, `create_engine`,
   `create_async_engine`, a psycopg pool, anywhere but `src/db/engine.py`, plus the allow-list of 3.1 (only
   `src/db/schema_upgrade.py` after SQC1).
5. **`OFFSET`** in a statement other than the `OFFSET 0` planner fence (baseline: the one site of section 11, removed by
   SQF3a).

Today [E, an AST count at the plan's head]: about 114 `sqlalchemy.text` calls and 44 Core builder calls in 45 files
outside `src/db`, 159 execute-like calls, and 11 more files that execute a statement built elsewhere; the counts drift,
the ratchet's first baseline is the truth. Scope: `src/` without `src/db/` and `src/static/`; `scripts/curation/`
(product worker entry points) counted; `scripts/bench|validation|research/` reported as tooling.

**Rust:** `scripts/codegen/check_layering.py --crate-externals` gains the rule that only `op_db` names
`tokio-postgres`, `tokio-postgres-rustls` and `deadpool-postgres`, in the style of its `_CUDAKIT_CRATES` rule, with an
offline test that a planted dependency fails.

### 3.4 Order: each statement moves once

1. **SQ4** lands the ratchet with its full first baseline (small lane, first).
2. **SQC1** (connections) and **SQC2a/b/c** (the mechanical moves) start from it, in parallel: a move is byte-identical
   SQL into a repository or query module, the service calls it, tests unchanged, the baseline line deleted in the same
   commit. Files that an open PV, CQ or TK lane also edits wait until that lane merges (the coordinator lists them with
   `git diff --name-only` of the open lanes when it writes the briefs).
3. **SQC3** (helpers) after SQC2 merges, converting moved and existing sites in place.
4. The capture wave W0 and M1 measure the code in its final layout, so every finding names a statement in its final
   home, and the fix lanes SQF1 to SQF9 edit it there. No fix lane moves a statement; no move lane fixes one.

The owner's target is an empty baseline before M1. A site that cannot move (a reason the lane cannot resolve) stays in
the baseline with a dated reason and is reported to the coordinator, never left silently.

## 4. Method A: the statement inventory, generated (lane SQ1)

### 4.1 Static scan: `scripts/bench/sqlaudit/inventory_static.py`

Python `ast` over `src/` and `scripts/curation/`, a reader over SQL files, and the Rust crates. One row per **site**.

- **Site name:** `module:function` for a statement built inside a function, `module:CONSTANT` for a module-level
  statement, `crate::CONST` for Rust; plus `file:line`.
- **Kinds:** `text`, `core`, `driver` (`exec_driver_sql`, psycopg `execute` with a string in `src/`), `sql_file`
  (`src/db/sql/*.sql` and the function bodies created by migrations: the `txt` schema, `schema_0024/definer_reads.py`
  and later), `connection` (the sites of 3.1), `rust` (each `Statement::new`, with its crate and whether a shipped
  binary links it, from `cargo metadata`).
- **Exclusions (tested):** `src/db/migrations/**` except the definer function bodies (kind `sql_file`), and `src/static/`.
  `scripts/` other than `scripts/curation/` is out of the scan (tooling).
- **Flags**, each a precise AST or text rule with a positive and a negative fixture: `outside_repo`, `offset`,
  `select_star`, `orm_entity_list` (`select(Model)` whose result is a list), `public_id_join`, `loop_site` (a call awaited
  inside a `for`/`while` whose iterable is not a `range` of chunks), `unbounded_list`, `count_uncapped`, `hand_keyset`,
  `param_chunk` (a chunk constant whose comment cites the parameter limit), `hand_upsert` (`ON CONFLICT ... DO UPDATE`
  outside `upserts.py`).

### 4.2 Dynamic capture: `scripts/bench/sqlaudit/capture_plugin.py`

A pytest plugin, `-p scripts.bench.sqlaudit.capture_plugin --sqlaudit-out PATH`. It listens on SQLAlchemy's
`before_cursor_execute` (statement text) and `before_execute` (one count per logical statement: an `insertmanyvalues`
batch of N rows is several cursor executions and one logical statement) at the `Engine` class, as
`tests/fixtures/postgres.py` already does.

**Entry attribution by ContextVar, never by stack frames.** Inside `greenlet_spawn`, the path every `AsyncSession.execute`
takes to the sync engine, the awaiting coroutines are not on the frame chain; a `contextvars.ContextVar` set before the
`await` is visible in the event handler, because SQLAlchemy's greenlet runs in the caller's context (SQLAlchemy 2.x
asyncio extension, https://docs.sqlalchemy.org/en/20/orm/extensions/asyncio.html; Python `contextvars`). So:

- **Request:** every statement records `request_id_ctx.get()` (`src/core/logging.py`, set by the outermost
  `CorrelationIdMiddleware`). One small product change gives the route: `src/core/request_path.py` gains a ContextVar
  `current_scope` that `http_duration_middleware` (`src/app/factory.py`) sets to the request's ASGI `scope` before
  `call_next` (a `BaseHTTPMiddleware` runs the inner app in a task that copies the context, so the value is seen
  downstream). Starlette fills `scope['route']` when the router matches, so the plugin reads the template at the end of
  the request through the existing `request_path` index and gives it to every statement of that request id, including the
  preamble statements that ran before routing (auth, membership). SQ1 checks that `http_duration_middleware` wraps the
  auth middleware [U]; if not, the ContextVar is set in the outermost middleware that sees the scope.
- **Task:** the plugin connects to Celery's `task_prerun` signal (global, no product change) and sets its own ContextVar
  to `task:<name>`; the worker entry points of `scripts/curation/worker/` are labelled by the request id prefix their
  `log_context` binds [U: SQ1 reads it], else `worker:<module>`.
- **Background:** a statement with neither (the SSE listener's catch-up, a periodic loop started at startup) is
  `background`, and its site says which.
- **Test:** `PYTEST_CURRENT_TEST` gives the node id.

**Site match by text, not by frame:** the captured text, normalised (4.4), is matched against the static inventory:
literal and constant sites exactly, template sites by the regular expression of their template.

### 4.3 Plan-test coverage recorded inside `app_explain`

`app_explain` (`tests/db/_app_plan.py`) runs on a raw psycopg connection, so no SQLAlchemy event sees it. SQ4 adds a
coverage sink to that module: a module-level `COVERAGE_SINK` the plugin sets at configure time; `app_explain` appends
(normalised text, `PYTEST_CURRENT_TEST`) when it is set. Red test: a statement explained through `app_explain` appears as
covered; one executed but never explained does not. A sink that cannot be written fails the session.

### 4.4 Join on normalised text; query identifier as a check

The primary join key is the **normalised text**, computed by one function on both sides (captured texts, static
templates, `stats.pg_stat_statements.query`): comments stripped, whitespace folded, every placeholder (`$n`, `%(name)s`,
`:name`), number and string literal replaced by `?`, a list of `?` folded to one. The query identifier is a secondary
check only: `EXPLAIN (VERBOSE, GENERIC_PLAN)` prints the identifier of the text with parser-inferred types, while
`pg_stat_statements` keeps the identifier of what ran with the types the driver sent (psycopg sends a Python `int` as
`int2`, `int4`, `int8` or `numeric` by value, https://www.psycopg.org/psycopg3/docs/basic/adapt.html), so one statement
can carry several identifiers. If the regex normaliser mismatches more than a few percent of statements in W0, the
fallback is libpg_query's normalise through `pglast` (licence checked against `ATTRIBUTION.md` first). W0 proves the
join on three known statements before `report.py`'s layout is fixed.

### 4.5 Resolve and report: `resolve.py`, `report.py`

- `resolve.py` imports `rows_db.explain_statement` and `top_statements` (no copy) and runs `EXPLAIN (VERBOSE,
  GENERIC_PLAN, FORMAT JSON)` as `op_app` in the scale database for every inventoried text (PostgreSQL 16 or later; no
  `ANALYZE` with `GENERIC_PLAN`, https://www.postgresql.org/docs/18/sql-explain.html). A text that does not plan (an
  untyped `= ANY($1)`) is `unresolved` with its error, never dropped.
- `report.py` imports `live_checks.verdict` and its thresholds (no fork) and writes
  `artifacts_local/sqlaudit/<run>/inventory.json` and `inventory.md`.

`inventory.json` schema (the fix lanes read it; version field first):

```json
{
  "schema": 1,
  "run": "m1-2026-12-xx",
  "statements": [
    {
      "key": "normalised text sha256, 16 hex",
      "site": "src.db.repos.cluster_card_reads:cluster_page",
      "file_line": "src/db/repos/cluster_card_reads.py:355",
      "kind": "text",
      "flags": ["offset"],
      "entries": [{"entry": "GET /curation/projects/{project}/clusters/representatives", "calls_per_request": 1}],
      "class": "B",
      "plan_tests": ["tests/db/test_cluster_cards_plans.py::test_page"],
      "generic_plan_at_scale": {"seq_scan_rows": 0, "index": "ix_name", "path": "explain/<key>.json"},
      "pgss": {"calls": 0, "mean_ms": 0.0, "p95_ms": null, "temp_blks_written": 0, "rows": 0},
      "unresolved": null
    }
  ],
  "entries_unexercised": ["..."],
  "sites_never_run": ["..."],
  "unmapped_pgss": ["..."]
}
```

**Gap lists**, each a report section: statements with no plan test; statements whose generic plan at scale reads a
large table sequentially; statements seen under load in no static site; routes and tasks never exercised by any test;
sites never run by tests or load.

## 5. Method B: the measurement stack, scales, seeds and passes (lanes SQ2, SQ3; runs W0, M1)

### 5.1 The stack

The live harness on the **built images** of the wave (no new build, no source mounts), under its own name:

```bash
export OP_TEST_IMAGE_TAG=<the wave's image tag>
export VERIFY_COMPOSE_PROJECT=op-sqlaudit VERIFY_CONTAINER_PREFIX=op-sqlaudit
export API_WORKERS=16 OP_API_REPLICAS=1
docker compose -p op-sqlaudit -f docker/test/compose.yml -f docker/test/compose.built.yml \
  -f docker/test/compose.scale.yml -f docker/test/compose.sqlaudit.yml up -d --no-build --wait
```

`docker/test/compose.sqlaudit.yml` (lane SQ3):

- **A reference box of 16 cores and 64 GB, pinned, not read from the host.** PostgreSQL gets the product command
  (`max_connections` 400, `random_page_cost` 1.1, the preload list, `pg_stat_statements.max` 10000, `track_io_timing`,
  `log_lock_waits`) with the values `postgres_memory_for_host` gives for `OP_HOST_MEM_MB=65536` (container 16 GB,
  `shared_buffers` 4 GB, `effective_cache_size` 12 GB, `work_mem` 32 MB, `maintenance_work_mem` 1 GB). `API_WORKERS` is
  set explicitly (16 [P]; SQ3 checks the footprint cap `api_workers_for_host` applies to 16 cores [U]). `cpuset` pins give
  PostgreSQL, the API and the workers 16 cores together, and Locust runs on other cores. One confirmation row runs the
  16 GB default at the small scales.
- **Data on the fast local disk:** `PGDATA` bind-mounted under the checkout's git-ignored `artifacts_local/sqlaudit/`,
  never the Docker root.
- `cap_add: [SYS_PTRACE]` on `api` only here, for py-spy.
- **No measurement-overhead setting in the overlay.** Pass B's settings are switched at run time (5.5).

Locust targets the front's published port with one replica (the budgets are "server time at the front"); in the
two-replica row it targets `compose.scale.yml`'s proxy, and the proxy hop is measured on `/live` and subtracted.

### 5.2 Scales [P]

Every scale lives in **one database with neighbours** (the 2026-12-05 audit's lesson).

| Code | What | Size |
|---|---|---|
| L100k, L500k, L1M | three separate bench libraries in the one database (the replica refuses a target that holds photos, so they are not grown in steps); L5M not run (the library plan's 5M column stays a replica claim of chapter 6) | photos with state, capture, places, search, membership, faces, people, events, memories, albums, keywords |
| P1 | one vehicle project: 1M photos, 2.5M items (boxes), 300 classes (20 merged, 10 deprecated) | claims about 6M; item and box vectors `halfvec(1024)` in vchordrq |
| P2 | 4M photos, 10M items, item-space vectors only | **only if** free disk is at least twice its estimate after P1 (5.4) |
| N | 20 small projects (1k to 10k items), one mid project (100k), one 50k library | generic plans and RLS filters that read other projects' rows |

### 5.3 The seed tools (lane SQ2)

**Library side.** The source is a real library ingested once from a public set (`scripts/bench/footprint_photos_50000.txt`
or op-bench-v1), dumped with `pg_dump -Fc` under `artifacts_local/sqlaudit/source/`; if no dump exists, one ingest in a GPU
window makes it (the only GPU step of this plan, a precondition of M1). The stack restores it, creates three empty
`bench-` libraries through the API and runs `library_build_scale_replica.py` into each (`--copies` = 2, 10, 20 for a 50k
source). SQ2 extends the replica to copy faces with their photos and to scale person entities by a fixed share (today it
copies photo rows, state, capture, places, search and membership, and shares entities [E: its docstring]); events,
memories and people grouping are then built by the product's own jobs on each library, so they are real outputs of real
code. Those jobs are budgeted from the library plan's section 10 (memories nightly build 10 min at 500k): about 3 hours
for all three libraries under the shared host lock, outside the timed turns [P]. Every report is labelled "replica".

**Project side.** `scripts/bench/sqlaudit/seed_project.py` imports the helpers of `ch2_seed_rows.py` (`copy_rows`,
`seed_core`, `seed_vectors`, `seed_region_boxes`, `plan_item`; no copy) and adds, with one fixed seed:

| Part | Shape [P] | Written by |
|---|---|---|
| Boxes | 1 to 6 per photo, mean 2.5, all four box states | `COPY`, then the product's `rebuild_states` |
| Classes | 300, power-law use, 20 merged, 10 deprecated, hotkeys on 26 | `COPY` into `project_classes` |
| Claims | detector result on every box; VLM opinion on half; human `class_set` on 10 %; human excluded on 1 %; region box edits on 2 %; import-validated on 5 %; machine results over human claims that the lock rule must keep | `COPY` claims, then the fold through `rebuild_states` |
| Frozen holdout | 5 % of photos | the product's holdout freeze service |
| Vectors | item and box spaces from real public embeddings (COCO crops through `scripts/bench/vectordb/export_embeddings.py`) replicated with small noise, never a small repeated pool | `COPY` into the `vec` tables, then the product's index build |
| Partitions | three per space (serving, pending, retired); about 20,000 clusters, power-law sizes; review state on 30 % | the product's partition fill and summary writers |
| Near-duplicate groups | 5 % of items in groups of 2 to 5 | the product's near-dup writers |
| Label operations | 20,000 with their job items; 500 undone | the label-op service |
| Jobs and events | 200,000 finished, failed and cancelled jobs, 50 open; 2M events | `COPY` |
| Config documents | 50 with revisions; an active VLM endpoint and region profile | the config store |
| Imports, exports, training, bake-off | 3 imports (one of 100,000 entries), 10 exports, 20 training runs, 10 bake-off runs | `COPY` of the record rows |
| Plan 14/15/17 tables | the rows their migrations add (privacy policies and plate identities, culling and exposure rows, video track vectors) in proportion | SQ2 extends the seed after those lanes merge [U] |

After seeding: `VACUUM ANALYZE`, `rebuild_tallies` and compaction, a row-count report kept with the run. The seeder
refuses a slug without `bench-` and a database holding a project it did not make.

### 5.4 Disk, re-derived [P]

Per-row bytes are estimates until SQ2's first step measures `pg_total_relation_size` per table over rows on L100k and on a
100k-item project, and re-computes this table; a step whose estimate exceeds the free space stops before it starts.

| Part | Rows | Bytes per row with indexes (estimate) | Total |
|---|---|---|---|
| L1M + L500k + L100k + 50k neighbour | 1.65M photos | about 8 KB (photo tables, search text, faces, one image vector of 2 KB) | about 13 GB |
| P1 photos and items | 1M photos, 2.5M items | photo 2 KB; item 3 KB (state, box state, results, three partitions' memberships) | about 9.5 GB |
| P1 claims | 6M | 0.4 KB | about 2.4 GB |
| P1 vectors | 3.5M | 2.06 KB `halfvec(1024)` plus tuple overhead, plus about 0.3 KB of vchordrq index | about 8.5 GB |
| P1 jobs, events, others | 2.2M | 0.5 KB | about 1.1 GB |
| Neighbour projects | about 0.35M items | as P1 | about 2 GB |
| WAL headroom during `COPY` and index builds, source dump, pass B logs (rotated, capped at 5 GB) | | | about 12 GB |
| **Primary total** | | | **about 49 GB; reserve 75 GB** |
| P2 (optional) | 10M items, 4M item vectors, 24M claims | as P1 | about 80 GB more |

A pristine copy of the seeded database (`CREATE DATABASE ... TEMPLATE`, as `pg_measure_first.py` does; it needs no other
connection to the source) is made only when free space allows; otherwise repetitions run on the drifting database and
the write counts of each turn are recorded.

**Cache regime:** the 16 GB container limit also charges page cache, and P1 alone is above 20 GB, so the reference runs
are partly warm, not warm. The report states the regime per route from `pg_statio_user_tables` hit ratios and
`pg_stat_io` reads.

### 5.5 The capture wave W0 and the passes of M1

**W0 (capture wave, coordinator).** After PV/CQ/TK and the SQ and SQC lanes merge: the db-tier wave run with the plugin
added (the run the wave does anyway), plus the three-statement join proof and a ContextVar proof (one route, one task,
one background statement attributed right). Then the **structural budgets** (statements and transactions per request,
9.3) are registered from W0's counts, before any pass A.

**Pass settings are switched at run time, not in the overlay.** `scripts/bench/sqlaudit/pass_settings.py --pass a|b`
uses `ALTER SYSTEM` and `pg_reload_conf()` (all of these are reloadable superuser settings) and prints the effective
values; `--pass a` resets everything pass B set and refuses to report ready while any of it is still on.

- **Pass A, timing.** Product settings only (`track_io_timing` and `log_lock_waits` are already product settings;
  `auto_explain` as the product, plain EXPLAIN over 500 ms). Each repetition is **one exclusive turn of the host lock
  wrapper `oplock.sh` of at most 10 minutes**: 2 minutes warm-up, `pg_stat_statements_reset()`, 7 minutes measured. Three
  repetitions at the reference scales, each its own turn, one at the other scales. Collected per turn: the Locust CSVs,
  Prometheus scrapes of the Python API `/metrics` (inside the network) and the front's `/metrics/front` at start and end, a
  `stats.pg_stat_statements` snapshot with `pg_stat_statements_info.dealloc` (an eviction in the window marks it
  incomplete, and a larger `pg_stat_statements.max` becomes an SQF6 finding), deltas of `pg_stat_user_tables`,
  `pg_stat_user_indexes`, `pg_statio_user_tables`, `pg_stat_database` and `pg_stat_io`, the sampler (1 s
  `pg_stat_activity`: `wait_event_type`, `state`, `application_name`, `idle in transaction`; the API's stream count per
  process), the pool wait histogram, host CPU, memory and load average (`scripts/bench/host_pressure.py`), and the
  commit setting in force (`synchronous_commit`, for class J).
- **Pass B, plans (overhead settings, one turn of at most 10 minutes).** `pg_stat_statements.track=all`,
  `pg_stat_statements.track_planning=on` (the docs warn of "a noticeable performance penalty" with many concurrent
  connections), `log_temp_files=0`, `deadlock_timeout=100ms` (waits over 100 ms logged; the deadlock check runs sooner, an
  overhead), `auto_explain.log_analyze=on`, `auto_explain.log_buffers=on`, `auto_explain.log_timing=off`,
  `auto_explain.log_nested_statements=on`, `auto_explain.log_format=json`, `auto_explain.log_min_duration=20ms`,
  `auto_explain.log_parameter_max_length=-1` (PostgreSQL 16 or later). Its timings are not used. One short pass A2 with
  only `track_planning` on, compared against pass A, measures that setting's own cost for the generic-plan question.
- **Per statement at scale:** `scripts.bench.live_checks.run --rows db_top --since-reset`, `vchord_live`, and SQ1's
  resolver over the whole inventory.
- **Jobs:** every task module in the generated job list (6.2) runs once on P1 or its library, under the shared host lock
  outside the timed turns; step times from the `jobs` rows and `pg_stat_statements`.
- **Ingest writes:** folder ingests through the stub frame engine into P1 and into a 1k neighbour, inside a pass A turn.

## 6. Method C: the load of the real UI paths (lane SQ5), and the CPU profile

### 6.1 Tool

Locust (https://docs.locust.io/en/stable/), headless with `--csv`, in `requirements-bench.txt` (never in an image).
**Open-loop pacing:** every user has `wait_time = constant_throughput(...)`, so the offered rate stays fixed when the
server slows (closed-loop users under-report latency;
https://docs.locust.io/en/stable/writing-a-locustfile.html#wait-time). Rates are set so each route of a persona's main
path gets at least 1,000 calls in a 7-minute turn; a route with fewer than 300 calls in a turn reports p95 only and its
p99 as "too few samples", and a route under 100 calls reports neither. **Streams:** a `StreamUser` opens `{P}/events`
and the global status stream with `client.get(..., stream=True)` and reads lines in its greenlet until the turn ends,
bounded by a timeout.

### 6.2 Generated route and job lists, with reasoned exclusions

`scripts/bench/sqlaudit/load/families.py` generates the lists; nobody hand-picks them:

- **Route families** from `contracts/openapi/core.json` and `curation.json`: a family is the method plus the path up to
  the first segment after `{project}` (the second for `library/...` and `sharing/...`), about 100 families.
- **Job families** from `src/config/task_routes/*.py`: every task name and its queue.
- `scripts/bench/sqlaudit/load/exclusions.toml`: each excluded family with a **reason** (for example: needs a GPU model
  and runs no SQL worth a row, `/analyze`, `/detect`, `/embed`, `/faces`, `/ocr`; a GPU queue measured by its own bench,
  `gpu_train`, `gpu_export`, `gpu_eval`; video engine work; render, measured by `library_bench_render.py`; a destructive
  admin action measured once by hand).
- `tests/bench/test_sqlaudit_load_plan.py` fails when a contract family or task has neither a scenario nor an exclusion
  reason, when an exclusion names a family that no longer exists, and when a scenario names a route the contract lacks.
  The routes of plans 14, 15 and 17 enter the lists by themselves when their lanes regenerate `contracts/`.

### 6.3 Personas (scenario modules in `scripts/bench/sqlaudit/load/`)

The personas cover the generated families; the weights [P] are fixed in SQ5 before any run. Paths are written as the
library plan writes them (`{P}` = `/curation/projects/{project}`, `{L}` = `{P}/library`).

- **Library person (weight 4):** today, timeline buckets and photos, cursor scroll, scrub; search (0 to 3 filters,
  page 2), understand; map cells at three zooms, places; people and person photos; memories, a memory and its timeline;
  facets, smart album preview, folders; photo detail, metadata, history; calendar views, stacks, culling and exposure
  (plan 17), vehicles and plate identities (plan 15), videos and tracks, storage and cleanup views, exclusions, imports and
  exports lists, send, prints, organise, metadata, running and queue status, automations, settings, locked view; writes:
  favourite, album, keyword, a 200-photo bulk annotation once per 50 sessions.
- **Project labeller (weight 4):** `{P}/clusters` (the card list, representatives windowed as Cropwright asks for them),
  a cluster and its facets, members through `{P}/crops`, batch label 50 to 200, single label, exclude, undo; review totals
  and `{P}/review/{tab}` pages, resolve; crops scroll, detail, history, region and geometry edits; near duplicates;
  classes and class crops; label operations; `{P}/search`, image search, `/search/text`, `/query/image/{image_id}`, query
  duplicates, `/persons`; images, image view, table view; stats, cohorts, scores, quality, selection and select, viz and
  UMAP reads; `{P}/export/yolo/preview`, training set view.
- **Project operator (weight 1):** projects list, create, clone, delete of a neighbour; ingest sources, profiles, policy,
  bulk ingest preview and start, direct upload; dataset import (preview, start, entries, issues), combine, export
  (YOLO and single class), training start and status, bake-off lists and results, promote, holdout freeze, reprocess,
  open vocabulary, region stage, region profiles, prompt packs, assist runs and loops, VLM activation and endpoints,
  processing, pipeline status and control, settings, backup lists, maintenance status, embedding spaces, cluster runs,
  `/jobs` and `{P}/jobs`, events pages, `/models`, core `/clusters`, audit.
- **Account and sharing (weight 1):** sign-in (cookie path), account, API keys, devices, passkeys list, admin users, a
  share link visitor (the separate auth path of `auth._resolve_link`), shared album views, phone sync reads.
- **Stream users:** one per persona, as 6.1.

**Concurrency [P]:** 10 library persons, 10 labellers, 2 operators, 2 account users, the stream users, the ingests; a
short second run with two replicas checks pool waits and the per-process pool share.

### 6.4 CPU profile of the API

py-spy (https://github.com/benfred/py-spy) `record` on two API workers for 60 s inside a pass A turn, speedscope format:
time in SQLAlchemy result processing, in Pydantic and orjson serialisation (`src/core/wire_json.py`,
`src/services/curation/wire.py`), waiting on the database, and in blocking calls inside `async def` handlers.
`scripts/bench/serialization_bench.py` measures one serialisation case in isolation when the profile names one.

## 7. What to look for, how each is detected, and the standard fix

| # | Problem | Detected by | Standard fix (docs) |
|---|---|---|---|
| 1 | Seq scan of a large table | `seq_tup_read` deltas; plans with `Seq Scan` over 10,000 rows (`verdict.py`); generic plans of the inventory | the index the statement names (https://www.postgresql.org/docs/18/indexes-multicolumn.html, `indexes-partial.html`) |
| 2 | RLS defeating an index | op_app plan with the user qual in `Filter`, not `Index Cond`; cost ratio op_app to superuser | `docs/performance/rls_and_query_plans.md` patterns (https://www.postgresql.org/docs/18/ddl-rowsecurity.html) |
| 3 | N+1 | statements per request (capture); `calls` per request (M1); SQ4 fixture at two sizes | one read by set (`= ANY(:keys)`), a `LATERAL` probe, a join |
| 4 | `OFFSET` paging | SQ4 rule | keyset through `src/db/queries/keyset.py` |
| 5 | Sort or hash spill | `temp_blks_written`; `log_temp_files` (pass B); `external merge` in plans | an index that yields the order, a smaller select list, `work_mem` for the role (https://www.postgresql.org/docs/18/runtime-config-resource.html) |
| 6 | Missing partial or covering index | `Rows Removed by Filter` far above rows kept; `Heap Fetches`; lossy rechecks | partial index, `INCLUDE` (https://www.postgresql.org/docs/18/indexes-index-only-scans.html); vacuum |
| 7 | JIT on a short query | `jit_functions > 0` | `jit = off` for every role a request or job uses |
| 8 | Generic plan instability | psycopg prepares after 5 executions (https://www.psycopg.org/psycopg3/docs/advanced/prepare.html), then `plan_cache_mode=auto` may pick a generic plan (https://www.postgresql.org/docs/18/sql-prepare.html); for the top 50 statements M1 compares `EXPLAIN (GENERIC_PLAN)` with custom plans for the big and a small project, and pass A2's `total_plan_time` | `plan_cache_mode=force_custom_plan` per role or per function where the generic plan is worse and planning is cheap; three definer functions already do (`src/db/phone_marks.py`, two in `src/db/sql/txt_search.sql`) |
| 9 | Lock waits | waits over 100 ms in pass B; `Lock` samples; 503 `database_busy` | shorter transactions, ordered row locks, `SKIP LOCKED` (https://www.postgresql.org/docs/18/explicit-locking.html) |
| 10 | Pool waits | `op_db_pool_wait_seconds`; 503s | fewer transactions per request (SQF9); the pool share; PgBouncer `max_prepared_statements` measured as one row (https://www.pgbouncer.org/config.html) |
| 11 | Chatty round trips | statements and transactions per request; the preamble column | one transaction per unit of work; merged reads |
| 12 | Serialisation cost | py-spy share; `serialization_bench.py` | bytes straight from the wire model, smaller pages |
| 13 | Over-fetching | `EXPLAIN VERBOSE` output lists; `select_star`/`orm_entity_list`; buffers per row | the page's own columns; large `jsonb` and vectors out of list reads |
| 14 | Vector search | `rows_vchord.py`, `vchord_product.py` at P1 and L1M | `vchordrq.probes`, `vchordrq.epsilon`, prefilter (https://vchord.pgsty.com/docs/vchord/usage/indexing/, https://vchord.pgsty.com/docs/vchord/usage/filtering/) |
| 15 | Text search through definer functions | nested statements and `track=all` (pass B) | the `txt` index paths (`src/db/sql/txt_search.sql`) |
| 16 | Write-heavy table health | `n_dead_tup`, HOT ratio, autovacuum runs on `claims`, `jobs`, `events`, `item_state`, `box_state` | 0053's per-table settings, `fillfactor` (https://www.postgresql.org/docs/18/routine-vacuuming.html) |
| 17 | Unused indexes | `idx_scan = 0` after W0, the load and the jobs, against the inventory | drop only when no statement of the inventory names it |
| 18 | Per-request preamble | statements and transactions before the handler (capture by request id; M1) | SQF9 |

## 8. Measurement reading rules

- p50, p95 and p99 per route from the Locust CSV (client side, exact), beside the server histograms (bucketed: a p99 from
  5 ms to 30 s buckets is a range). A verdict uses the client p95 minus the client overhead on `/live`.
- The verdict is the worst repetition. Sample-count rules of 6.1.
- Every timed turn holds the host lock exclusive (`oplock.sh`, at most 10 minutes per hold); a turn is marked noisy and
  repeated when the host's 1-minute load average exceeds its core count at any sample. Every report carries the hardware,
  the pinned profile, the settings, the scale, the cache regime and "replica" or "seeded".
- A number from an older run is re-measured before it gates a decision.

## 9. Budgets

### 9.1 Latency budgets, registered now (before any measurement) [P]

Server time at the front, at the **reference scales L500k and P1** with neighbours, under the concurrency of 6.3, cache
regime as measured (5.4). A statement inherits the strictest class of the routes that run it. "Growth" is p95 at the large
scale over p95 at the small one (L1M / L100k; P1 / 10k neighbour). The route's own numbers **exclude** the preamble, which
has its own column.

| Class | What | p95 | p99 | Statement p95 | Growth | Preamble (all classes, authenticated) |
|---|---|---|---|---|---|---|
| A. Lookup | one entity by public id | 80 ms | 200 ms | 5 ms | at most 1.2x | at most 5 ms p95 |
| B. Page | a cursor page of at most 200 rows | 200 ms (library rows: timeline photos 120, person photos 150, folder list 150) | 500 ms | 30 ms | at most 1.5x | as above |
| C. Summary | counts, facets, totals, cluster cards, map cells, stats, buckets | 300 ms (library rows: buckets 150, facets 250, map cells 300, folder tree 500) | 800 ms | 150 ms; counts capped or from summaries | at most 2x | as above |
| D. Search | text or vector search, saved queries, smart album preview, `/search`, `/query` | 300 ms (library search 300) | 800 ms | vector statement 100 ms at recall@10 of at least 0.95 | at most 2x | as above |
| E. Write | one label, exclude, region edit, class edit, album or keyword edit, setting | 150 ms | 400 ms | 20 ms; lock wait p99 at most 50 ms | at most 1.2x | as above |
| F. Batch write | up to 200 items | 500 ms (library bulk annotation) | 1.2 s | 100 ms | at most 1.5x | as above |
| G. Job control | start, cancel, pause, resume, retry | 150 ms | 400 ms | 20 ms | flat | as above |
| H. Stream | the catch-up per stream per wake-up or tick | 10 ms per statement | 30 ms | 10 ms | flat with the size of `events` | not per catch-up |
| I. Job step | claim; one batch step's transaction; a tick | claim 20 ms; step transaction at most 2 s; tick at most 10 s (library ticks keep their plan's budgets) | claim 50 ms | as the step | per-item cost at most 1.2x | n/a |
| J. Ingest write | the database part of one photo's store (up to three commit groups) | 30 ms per photo, with `synchronous_commit` on (three commits, each a WAL flush; the measured setting is reported) | 80 ms | 10 ms | at most 1.2x (1k project to P1) | n/a |

Also registered: pool wait p99 at most 10 ms; no `idle in transaction` over 1 s on the request path; no
`temp_blks_written` among class A, B, E and H statements; no JIT.

### 9.2 Reconciliation with plans 14, 15 and 17

- **Rule:** a budget another plan registered for a route stands if it is stricter than this plan's class; if it is looser,
  it stands as a **named exception** in the table below, with its reason, and M1 reports the route against both numbers.
  No plan's registered bar is tightened after the fact by this plan (that would fail a merged lane retroactively); a route
  that meets its own bar but misses its class is a finding for the owner, not a failure of the other plan.
- Plan 15, row Q1 (the plate identity list): "the first page in under 1 s as `op_app`" at 1M plate boxes and 50k folds
  (`15_plates_vehicles_privacy_plan.md` section 4.6, row W2a decides its shape). Class C would be 300 ms. **Exception:**
  1 s stands for 0.8.0 (an aggregate over every plate box with no summary table; a summary table would be a new migration
  under the scope freeze); owner question 4.
- Plan 17 (culling, exposure, camera clock, `photo_face_traits`, `photo_focus_grids`) registers no route latency: its reads
  fall into classes B and C, its writes into E and F.
- Plan 14 (TK11a's video track vectors and `src/db/repos/video_track_vectors.py`, nearest within a project, cursor-paged):
  class D for the nearest read, B for the pages.

| Route | Plan | Registered there | Class here | Stands |
|---|---|---|---|---|
| plate identity list, first page | 15 (Q1) | 1 s | C, 300 ms | 1 s (exception, owner question 4) |

### 9.3 Structural budgets, registered after W0 and before pass A

Statements per request, transactions per request and statements per batch are registered from W0's counts, under these
ceilings [P]: class A 6, B 10, C 12, D 10, E 15, F and J constant in batch size, G 10, H 1 per stream per wake-up; the
**preamble** at most 1 transaction and 2 statements per authenticated project request (today it is 3 or 4 transactions,
section 11 gap 9). A route whose W0 count is above its ceiling is registered at the ceiling and becomes a finding. After
pass A starts, no latency or structural budget is raised; a miss is a finding with a fix lane, or an owner decision
recorded here. All budgets go into `scripts/bench/sqlaudit/budgets.py` (latency in SQ1, structural at W0).

## 10. Regression guards that keep the budgets (lane SQ4), without timing in CI

1. **Statement-count guard:** `tests/fixtures/statement_budget.py` counts logical statements (`before_execute`) and cursor
   executions in a block, excluding `binds_settings` statements; `count_at_two_sizes` calls a route at page 10 and 200 (or
   batch 1 and 200, below the `insertmanyvalues` page size) and asserts equal counts within the registered budget, with
   the preamble counted in its own number. First users: `{P}/crops`, `{P}/review/{tab}`, `{P}/clusters`,
   `{L}/timeline/photos`, `{P}/crops/batch_label`, and one authenticated project route for the preamble (pending wave).
2. **Rows-read and buffers bounds in plan tests:** `scanned(plan) <= k x page`, `rows_read(plan, table)`, and a shared
   buffers bound from `EXPLAIN (ANALYZE, BUFFERS)` on the seeded world, where meaningful.
3. **No spill, no JIT:** `refuses_spill` in `_app_plan.py` fails on `external merge` or `Disk:`; JIT is refused already.
4. **Coverage:** `scripts/codegen/check_plan_coverage.py` (offline hook) counts a site of `src/db` as named by a test when
   a file under `tests/db` imports or calls its `module:function` or `module:CONSTANT`; a constant used only through a
   helper is a known false negative, so the hook reports and ratchets (baseline `plan_coverage.txt`, only shrinks) while the
   exact coverage is W0's report from the `app_explain` sink, which fails the wave on a new uncovered statement. Tests: a
   planted site with no test fails; a site referenced through a re-export passes.
5. **Static ratchets:** `check_sql_layer.py` (3.3) and the Rust rule in `check_layering.py`.

## 11. Gaps already visible from the code [E, read 12 Dec 2026 at `320a05a889`, rechecked at `c06f4d453a`]

To confirm with the generated inventory.

1. **`OFFSET` paging on `{P}/clusters/representatives`:** `src/db/repos/cluster_card_reads.py:138-141` (`_CLUSTER_PAGE`
   ... `OFFSET :off LIMIT :lim`, read by `cluster_page` at 355-368), route `src/routers/curation/clusters.py:140-170`
   (`offset` up to 64,535). It is the only `OFFSET :param` in `src/`. Cropwright does **not** call this route; its
   `representatives_offset` (`frontend/src/lib/api_clusters.ts`) belongs to `{P}/clusters`, which windows representatives in
   Python over the served card list (up to 1,000 cards by default, 10,000 at most: a class C answer size to measure at 20,000
   clusters). The sort the `OFFSET` costs is of at most about 20,000 `sum_cluster_card` rows: a standards fix, not yet a speed
   finding.
2. **No plan test found by name** (static `rg` over `tests/db`; the inventory decides): no test file at all names
   `src/db/repos/item_walks.py`, `combine_writes.py` or `erasure_text.py`; for these the test files that name them do not call
   `app_explain`: `stream_claims.py` (the detection and VLM stream workers' claims), `assist_loop_record.py`,
   `backup_accounts.py`, `video_still_reads.py`, `model_uploads.py`, `library_event_reads.py`, `gpu_arbiter.py`,
   `worker_liveness.py`, `vlm_usage.py`, `faces_drawn.py`, `core_library.py`, `calendar_birthdays.py`,
   `library_smart_albums.py`, `import_rows.py`, `sum_cluster_sql.py`, `job_events.py`, `claim_rows.py`,
   `src/db/queries/cover_ready.py`.
3. **SQL outside the repository layer:** about 114 `sqlalchemy.text` calls and 44 Core builder calls in 45 files (3.3), the
   most in `src/services/library/exclusions.py`, `src/services/clustering/partitions.py`,
   `src/services/curation/dataset_import/rows.py`, `src/services/vector_index/build.py`, `src/services/library/timeline.py`.
   Moved by SQC2.
4. **Connection sites outside `src/db/engine.py`:** the six of 3.1. Moved by SQC1.
5. **One statement per row or per item:** `src/db/repos/classes.py:523-529` `set_hotkeys` (at most 26 updates, once per keymap
   save, class E) and `:581-587` `_insert_many` (only project clone and the registry load); `src/services/embedding_spaces/views.py:57-58`
   `with_models`; `src/services/curation/review_listing.py:222-236` `review_tab_totals` (a scope resolve and a count per tab);
   `src/services/curation/cohort_counts.py:93-98`; `src/services/training/model_registry.py:114-115`;
   `src/services/erasure/kept.py:116-119`; `src/db/repos/gallery_state.py:270-277` `_chain_ends` (one read per merge-chain
   level). None is fixed before M1 shows it costs; `src/db/repos/config.py:610` `load_vlm_endpoint` has **no caller** and is
   deleted (SQF5a).
6. **The library budget bench times copies of the statements**, not the route code (`scripts/bench/library_bench_budgets.py`
   docstring); SQ3 makes it import the repository statements where they exist (it already imports `places_sql`).
7. **Rust:** the 28 registered statements are not linked into the shipped `op-server` (`op_api/Cargo.toml` names
   `op_config op_ingest op_local_file op_media op_storage` only); `op_jobs/src/db_proofs.rs` holds their db-tier proofs.
8. **Stream load:** the listener keeps one stream per project (and one global) per process, with subscribers fanned out from
   it, and runs one catch-up per stream per wake-up or 2 s tick (`src/services/events/listener.py`, `SAFETY_TICK_S`). Twenty
   open clients spread over 30 workers make at most 20 (process, stream) pairs, about 10 statements a second at idle; the rate
   grows toward workers x projects only when every process holds every stream. Class H bounds the statement; the sampler
   records streams per process.
9. **The per-request preamble:** before the handler, an authenticated project request runs a cookie session lookup in its
   own transaction (`credentials.lookup_session` from `_resolve_cookie`, `src/core/auth.py:267-272`; an API key is cached
   per process under the `accounts` revision, a cookie is not), the membership check in another
   (`src/services/projects/membership.py:34-40`, `member_role`), for a person who is not an admin the source-root grants in a
   third (`src/services/accounts/source_roots.py:34-35`, `limit_for`, called from `src/routers/curation/_project_deps.py:85`),
   the config freshness check (`get_config_store().ensure_fresh()`, `_project_deps.py:100`, a read at most once a second per
   worker, `src/services/config_store/store.py:156`), then the route's own `project_tx` with its `op_bind_scope`: three or four
   pool checkouts and transactions per request on top of the route's own. Lane SQF9.
10. **Prepared statements:** direct-connection engines keep psycopg's `prepare_threshold` (5); the PgBouncer path turns
    preparing off (`src/db/engine.py:104-107`). Generic-plan harm is unmeasured [U].
11. **Measured, not suspected:** `touch_session`/`touch_key` writes are throttled to one per 5 minutes; `refresh_trusted_fronts`
    runs a resolve in a thread every `RESOLVE_TTL` (`src/core/client_ip.py`). M1 records both; no lane unless M1 shows a cost.

## 12. Lanes

Every lane: its own worktree `.claude/worktrees/<lane>` on `lane/<lane>` from `int/v080`; the main checkout's `.venv` and
`node_modules`; one commit per concern, hooks on, never `--no-verify`; no push, no merge, no `git stash`. **No database,
compose, GPU, e2e or full suite in a lane.** Database tests a lane writes are listed "pending wave". Red-then-green at unit
level in the lane, the red output quoted in the commit body; for a plan test the red proof is the wave's red check (13, step
8). **No lane adds a migration before M1;** fix-lane migrations take numbers only after 0086 merged, assigned by the
coordinator when the lane starts (one Alembic head, `tests/db/test_migrations.py`). Every brief starts with: read the docs of
each package touched at its pinned version and cite the pages in the commit body. **A fix lane receives exactly its finding
rows of section 14 and the sections of this plan they cite, not the whole plan.**

**Corner-cut checklist (every brief):**
1. Names come from the code, checked with `rg`. A mismatch with this plan is reported, not guessed.
2. No shim, alias or retired field stays readable. Superseded code is deleted in the same change.
3. `make contracts` and `contracts/` go in the same commit as a route or wire change.
4. Run `check_docs_vs_code.py` on every touched doc.
5. A new index names the statement it serves in the migration's comment.
6. Fail closed: a refusal with a reason, nothing guessed; a guard that cannot run fails.
7. No budget in section 9 and no bar in a test is widened, ever.
8. Every behaviour change has a test seen red. A test that pins today's behaviour (a **guard**) is not the red proof.
9. A move lane moves; it does not fix. A fix lane fixes in place; it does not move.
10. Report: commits, tests added (red seen), tests pending the wave, anything refused.

### 12.1 Order

```
wave 0 (now, beside PV/CQ/TK; no database):
  SQ4 first (ratchet with its full baseline, guards, coverage sink)
  then in parallel: SQ1, SQ2, SQ3, SQ5, SQC1, SQC2a, SQC2b, SQC2c, SQF3a, SQF5a
wave 1: SQC3 (helpers), after SQC2a/b/c merge
after PV/CQ/TK and waves 0-1 merge:
  W0 capture wave (db suite with the plugin, join and ContextVar proofs); structural budgets registered
  M1 (seeds, pass A turns, pass A2, pass B, jobs, ingests, report, findings table)
fix wave: SQF1 SQF2 SQF3 SQF4 SQF5 SQF6 SQF7 SQF9, each with its finding rows
  test wave: red check, then green; guards; all-files hooks
  M2 at the reference scales; verdict
then the release benchmarks (#204)
```

### 12.2 Cards

**SQ4. Guards and the ratchet** (Sonnet, effort medium; first).
- Files: `scripts/codegen/check_sql_layer.py` (3.3, five rules) with `scripts/codegen/baselines/sql_layer.txt`;
  `scripts/codegen/check_plan_coverage.py` with `baselines/plan_coverage.txt`; the Rust rule in
  `scripts/codegen/check_layering.py` (`--crate-externals`); their hook entries in `.pre-commit-config.yaml`;
  `tests/fixtures/statement_budget.py` (`count_at_two_sizes`); in `tests/db/_app_plan.py` the `COVERAGE_SINK`, `refuses_spill`
  and a buffers reader; tests `tests/codegen/test_check_sql_layer.py` (a planted `text()`, `.execute`, `select`, `psycopg.connect`
  and `OFFSET :x` each fail; `draw.text` and `OFFSET 0` pass; an unreadable baseline fails),
  `tests/codegen/test_check_plan_coverage.py`, a test for the Rust rule.
- Pending wave: the statement-count route tests; the coverage sink's red test.

**SQ1. The inventory tooling** (Sonnet, effort medium).
- Files: `scripts/bench/sqlaudit/__init__.py`, `inventory_static.py`, `capture_plugin.py`, `normalise.py`, `resolve.py`
  (imports `rows_db`), `report.py` (imports `verdict`), `budgets.py` (9.1 now; 9.3 filled at W0); the product change of 4.2
  (`current_scope` in `src/core/request_path.py`, set in `http_duration_middleware`, with a unit test that a downstream
  ContextVar read sees the scope); tests `tests/bench/test_sqlaudit_static.py`, `test_sqlaudit_capture.py` (a fake engine, a
  fake FastAPI app with two routes and a Celery-style task through the ContextVars; a greenlet-spawned statement attributed
  right), `test_sqlaudit_normalise.py` (placeholders, literals, lists, comments; a `pg_stat_statements`-style text and a
  captured text give one key), `test_sqlaudit_report.py` (the JSON schema of 4.5 on recorded inputs).
- Docs: Python `ast`, `contextvars`; SQLAlchemy 2.x Core events and the asyncio extension; Celery signals; PostgreSQL 18
  EXPLAIN, `pg_stat_statements`; `cargo metadata`.
- Done when: `inventory_static.py --out x.json` runs offline and lists the sites of section 11.

**SQ2. The seed tools** (Sonnet, effort high).
- Files: `scripts/bench/sqlaudit/seed_project.py`, `seed_neighbours.py`; `scripts/bench/library_build_scale_replica.py`
  (faces with their photos, scaled person entities); `scripts/bench/sqlaudit/size_check.py` (bytes per row per table, the
  re-derived 5.4 table, the stop rule); tests `tests/bench/test_sqlaudit_seed_plan.py` (box counts, claim mix, holdout share,
  cluster sizes, determinism, the stop rule on recorded sizes).
- Docs: PostgreSQL 18 `COPY`, `ANALYZE`, `VACUUM`, `CREATE DATABASE ... TEMPLATE`; psycopg 3 copy; the docstrings of the product
  services it calls.
- Rules: import the `ch2_seed_rows.py` helpers, never copy; derived state only through the product's writers; refuse a slug
  without `bench-`; real public embeddings only.

**SQ3. The measurement stack and the run report** (Sonnet, effort medium).
- Files: `docker/test/compose.sqlaudit.yml` (5.1), `scripts/bench/sqlaudit/pass_settings.py` (5.5, with `--pass a|b|a2` and the
  refusal), `pg_sampler.py` (1 s sampler and deltas, bounded by `--seconds`), `run_report.py` (Locust CSV, scrapes,
  `stats.pg_stat_statements`, `dealloc`, the auto_explain JSON log, the sampler, budgets, cache regime, noisy rule, p99 range
  rule); `scripts/bench/library_bench_budgets.py` imports repository statements (gap 6); tests
  `tests/bench/test_sqlaudit_run_report.py`, `test_sqlaudit_pass_settings.py` (the reset list equals the pass B list; pass A
  refuses while one is set, on a fake connection).
- Docs: PostgreSQL 18 `auto_explain`, `pg_stat_statements`, cumulative statistics, `ALTER SYSTEM`; compose merge (`!reset`,
  `!override`).
- Pending wave: `docker compose ... config` of the four files together.

**SQ5. The load plan** (Sonnet, effort medium).
- Files: `scripts/bench/sqlaudit/load/families.py`, `exclusions.toml`, `locustfile.py`, one scenario module per persona of 6.3,
  `stream_user.py`; `requirements-bench.txt` (Locust and py-spy pins; the lane installs them once into the shared `.venv`
  after the coordinator adds the pins); tests `tests/bench/test_sqlaudit_load_plan.py` (every contract family and task route is
  in a scenario or excluded with a reason; stale exclusions fail; scenario routes exist; cursor walking on recorded answers;
  pacing gives the sample counts of 6.1 at the configured users).
- Docs: Locust (locustfile, `wait_time`, `constant_throughput`, headless and `--csv`, streaming responses), py-spy.

**SQC1. One connection layer** (Sonnet, effort high: backup and the beat lock must keep working).
- Files: `src/db/engine.py` (`direct_conninfo`, `server_connection`, `server_engine`, `application_name` per process kind),
  `src/tasks/beat_lock.py`, `src/services/backup/dump_restore.py`, `src/services/backup/verify.py`,
  `src/services/backup/swap.py`, `src/db/migrations/vector_owner.py`; the allow-list entry for `src/db/schema_upgrade.py` in
  `baselines/sql_layer.txt` with its reason; tests: unit tests of the conninfo and URL builders (keepalives, database
  override, `application_name`, timeouts), the existing backup and beat-lock tests unchanged (pending wave where they need a
  database).
- Docs: psycopg 3 connection and conninfo; SQLAlchemy 2.x engine and `NullPool`; PostgreSQL advisory locks.

**SQC2a, SQC2b, SQC2c. Mechanical moves into the repository layer** (Sonnet, effort medium; three parallel lanes by area).
- Rule: per statement, the SQL text moves byte-identical into a function of `src/db/repos/<area>.py` (or a builder into
  `src/db/queries/`), with the same parameters; the service calls it; tests unchanged; the `sql_layer.txt` line deleted in the
  same commit; one commit per source file. Template statements move with their builder. No rewording, no fix.
- SQC2a, library: `src/services/library/{exclusions,exclusion_filters,exclusion_review,query,smart_albums,timeline,tiles,facets,automations}.py`,
  `src/services/library/calendar/albums.py`, `src/services/sharing/views.py`, `src/services/phone/{view,marks_job}.py`,
  `src/services/core_library.py`.
- SQC2b, clustering and vectors: `src/services/clustering/{activation,assign,carry_over,partitions,run,serving_cluster}.py`,
  `src/services/vector_index/build.py` (into new `src/db/repos/vector_index_build.py`), `src/services/vector_index/statements.py`
  (whole module into new `src/db/queries/vector_index.py`), `src/services/embedding_spaces/{ddl,reindex_runs,resolve}.py`
  (`ddl.py`'s statements into `src/db/vector_ddl.py`), `src/services/serving_router.py`.
- SQC2c, curation, jobs and the rest: `src/services/curation/dataset_import/{rows,upload_job}.py`,
  `src/services/curation/{region_box_page,workflow_steps}.py`, `src/services/classes/registry.py`,
  `src/services/config_store/{bound_project,store_poll}.py`, `src/services/jobs/{blockers,gpu_pause}.py`,
  `src/services/periodic/{job_stats,runner,serving_inventory,upload_sweep}.py`,
  `src/services/projects/{busy,delete}.py`, `src/services/projects/combine/{job,runs}.py`,
  `src/services/training/{builtin_engines,trainer_reachability}.py`, `src/tasks/runtime/inventory.py`, and the files the
  ratchet's first baseline lists beyond these (the 11 that execute a statement built elsewhere).
- Files an open PV, CQ or TK lane edits wait for that lane's merge (3.4). Done when the lane's area has no `sql_layer.txt` line.

**SQC3. Shared helpers** (Sonnet, effort high; after SQC2).
- Files: new `src/db/params.py`; `src/db/queries/keyset.py` (the simple form of 3.2); `src/db/repos/upserts.py` (only if a
  converted site needs a variant); the converted sites of 3.2's table (the chunk constants listed there; the `hand_keyset` and
  `hand_upsert` sites from SQ1's inventory); `src/services/record/human.py` (`chunks` deleted); tests: offline `tests/test_db_params.py` (limits, columns, cap,
  empty input, red first: the module absent); the converted sites' existing tests unchanged and green in the wave.
- Rule: a conversion keeps the SQL's effect; where the helper would change it (an `updated_at` that must move on every write),
  the site keeps its statement with the reason in a comment.

**SQF3a. Keyset for `{P}/clusters/representatives`** (Sonnet, effort medium; a standards fix, now).
- Replace `OFFSET :off` by a keyset on `(n_live, cluster_uid)` in `cluster_card_reads.py` (`_CLUSTER_PAGE`, `cluster_page`), the
  route's `offset` parameter replaced by a cursor and deleted, the answer's `offset` field replaced by `next_cursor`
  (`src/schemas/curation/clusters.py`, `ClusterRepresentativesPage`), `make contracts`, the docs-site pages that name the
  parameter. **No index, no migration, no frontend change** (no Cropwright caller). The index question waits for M1.
- Tests: the route test pages through 3 pages by cursor and sees every cluster once (red on today's tree: no cursor);
  a plan test as `op_app` (pending wave). The `OFFSET` rule's baseline becomes empty.

**SQF5a. Delete `load_vlm_endpoint`** (Haiku, effort low; now). `src/db/repos/config.py` `load_vlm_endpoint` and
`VlmEndpointLoad` have no caller (`rg` over `src`, `scripts`, `tests`); delete both and their `__all__` entries. Proof:
`check_vulture.py` and the offline suite of `tests/db` imports. `set_hotkeys` and `_insert_many` are left as they are until M1
shows a cost; if a later lane batches `set_hotkeys`, it keeps the null-then-set shape because of the partial unique index
`uq_project_classes_hotkey` and proves a letter swap red then green.

**W0 and M1.** Coordinator; runbook in section 13.

**Fix lanes: the template.** Each card below is filled by the coordinator after M1 with: the finding ids of section 14, the
statement sites and their files (from `inventory.json`), the plan test world to use, the evidence paths, the class, and the
expected plan test. Per finding: a plan test on the matching `tests/db/_*` world that fails on today's statement (red check),
then the fix in the statement's home, then the statement-count guard where the finding is N+1. Effort high for SQF1, SQF2,
SQF3, SQF5, SQF6, SQF9; medium for SQF4, SQF7.

- **SQF1, library reads:** timeline, folders, search, understand, facets, smart albums, map, people, person photos, memories,
  events, today, places, and the plan 15/17 library reads. Start from `pg_measure_first.py`'s trigram and tile-key rows for
  places and map.
- **SQF2, search and vectors:** vchordrq probes and epsilon per space size, prefilter, the text-search definer functions,
  `/search/text`, `/query`, saved queries, `{P}/search`, image search, plan 14's track-vector nearest read; recall@10 at least
  0.95 measured in M2.
- **SQF3, projects:** `{P}/clusters` card list size and summary reads, the representatives index if M1 asks for it,
  `review_tab_totals` as one statement, `cohort_totals`, crops list and locate, label operations, near duplicates, class crops,
  the fold and lock-rule reads (`src/domain/fold_locks.py`, `src/db/queries/rerun_locks.py`), the `interactive` queue's label
  writes.
- **SQF4, jobs, claims, events, streams:** the fenced job claim, advisory locks, the reaper, beat ticks, job lists, the events
  cursor and retention, the stream catch-up, `stream_claims` and `worker_liveness` plan tests.
- **SQF5, write paths:** ingest commit groups (class J), the claim log and the fold, dataset import, combine, export, the auto-label,
  assist and VLM loops' writes, near-dup and partition writers, HOT ratio and dead tuples.
- **SQF6, server and connection settings** (touches every install; only on M1 evidence): `plan_cache_mode`, `work_mem` for a
  spilling role, `pg_stat_statements.max` if `dealloc` showed evictions, the pool share, PgBouncer `max_prepared_statements`,
  unused indexes dropped. Before and after on both L and P runs in the commit body; `scripts/lib/host_sizing.sh`, the compose
  files, `INSTALLATION.md` and `env.template` changed together.
- **SQF7, Rust statements:** a plan check per registered statement in the db tier of `op_db`/`op_jobs` (EXPLAIN as the
  application role with the scope applied, failing on a large seq scan). No product path change.
- **SQF9, the request preamble:** one transaction and at most two statements for session, membership and source roots (one
  repository read, or a `SECURITY DEFINER` function, returning the principal, the member role and the grants), cached per
  process under the `accounts` revision counter the key cache uses (`src/services/accounts/credentials.py`, `lookup_key`), so a
  revoked session, a removed member or a withdrawn grant stops within about a second; a counter that cannot be read serves
  nothing from the cache (fail closed, as `lookup_key` does). Every write that changes a membership or a grant bumps the counter
  [U: SQF9 lists those writers]. The config freshness read stays at most once a second. Guard: the preamble count of
  `count_at_two_sizes`; the isolation tests of membership and grants (pending wave).

**M2.** Coordinator: passes A (three turns) and B at L500k and P1, the growth rows, the verdict per route and statement, written
to `docs/performance/sql_and_api_speed.md` (public: tables, settings, scale labels; no private data).

## 13. The runbook of W0, M1 and M2 (coordinator)

1. Preconditions: PV*, CQ*, TK* merged (schema at its 0.8.0 head); SQ1 to SQ5, SQC1 to SQC3, SQF3a, SQF5a merged; the wave's
   images built once (`OP_TEST_IMAGE_TAG`); the source library dump present or made in one GPU window; free disk of at least the
   reserve of 5.4.
2. W0: the db-tier wave run with the plugin; the join and ContextVar proofs; structural budgets registered (9.3); commit
   `budgets.py`.
3. Stack up (5.1) under the shared host lock; health through the front; record `uptime`.
4. Seed (shared lock, outside timed turns): restore the source dump; create and fill L100k, L500k, L1M; build their events,
   memories and people; `seed_project.py` P1 and the neighbours; `size_check.py` after the first 100k of each and before each
   next step; P2 only if the space rule allows; `VACUUM ANALYZE`; the row-count report.
5. `pass_settings.py --pass a`. Pass A turns (5.5), each one exclusive `oplock.sh` hold of at most 10 minutes; py-spy inside one
   reference turn; the ingests inside one turn.
6. `pass_settings.py --pass a2`, one turn; then `--pass b`, one turn; then `--pass a` again (verified).
7. `live_checks --rows db_top --since-reset`, `vchord_live`, the resolver; the jobs of the generated job list (shared lock);
   `run_report.py`; the findings rows of section 14; the fix-lane briefs (each lane its rows).
8. After the fix wave merges, the **red check**: the new plan tests run once against a `git archive` copy of the pre-fix tree
   under `.claude/tmp/` pointed at the scale database (`OP_CH2_SEED_DATABASE` with the test list, as `ch2_gate.sh` does) and must
   fail, then on the merged tree and must pass; the copy is deleted after the check.
9. M2 as steps 5 to 7 on the merged tree; the verdict; `docs/performance/sql_and_api_speed.md`.
10. Cleanup: stack down with `-v`; `artifacts_local/sqlaudit/pgdata` removed after the reports are written (reports and dumps kept
    under `artifacts_local/`, never bulk-deleted); merged worktrees removed.

Every wait is bounded (`timeout`), no poll loops; long steps run in the background with a completion signal.

## 14. Findings table (schema now, rows from M1)

| Finding id | Statement (site) | Route or task | Evidence path | Numbers (p95, calls per request, rows read, buffers) | Class and budget | Expected plan test (world, assertion) | Fix lane | Status |
|---|---|---|---|---|---|---|---|---|
| (rows from M1, ids `F18-001` on) | | | `artifacts_local/sqlaudit/<run>/...` | | | | | |

## 15. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Seeded shapes differ from real use | a plan fine on the seed is slow on a real library | real public photos and embeddings; claim and cluster shares from the product's own runs; neighbours; M2's verdicts re-checked on the next real public ingest |
| Shared host noise | timings swing | exclusive turns of at most 10 minutes, cpusets, open-loop pacing, the noisy rule, deterministic CI guards |
| Overhead settings leak into pass A | timings wrong | pass settings switched at run time; pass A refuses while any is on |
| The text join mismatches | coverage holes | one normaliser on both sides, tested; W0's proof; `pglast` fallback; query identifier as a check |
| PV/CQ/TK lanes branched before SQ4 add SQL outside `src/db` | the ratchet fails at their merge | correct by design: such a lane moves its SQL into a repository before merging; the coordinator tells those lanes when SQ4 lands |
| Move lanes conflict with open lanes | merge conflicts | files of open lanes wait (3.4); byte-identical moves resolve mechanically |
| A helper conversion changes behaviour | silent data change | conversion only where the effect is the same; existing tests unchanged; the reason kept where not converted |
| The preamble cache serves a revoked session or member | an access hole | the revision counter and fail-closed read of `lookup_key`; isolation tests in the wave |
| A settings change helps one workload and hurts another | regressions | SQF6 measures both L and P runs before and after |
| Disk use | fills the fast disk | re-derived table, the stop rule before each step, P2 optional |
| The keyset change of SQF3a breaks a caller | a client fails | no Cropwright caller; contract regenerated; docs-site checked |

## 16. Owner questions

None blocking. Decisions taken on the standards, recorded so the owner can overturn them:

1. **Locust and py-spy as bench-only dependencies** (`requirements-bench.txt`). Recommended: yes; both are the maintained
   standard for their job.
2. **The reference box is 16 cores and 64 GB, pinned, with one 16 GB confirmation row.** Recommended: yes; the target workloads
   live on such a box.
3. **SQF3a changes a route parameter** (`offset` to a cursor on `{P}/clusters/representatives`, which no Cropwright screen
   calls). Recommended: yes; the database standard forbids `OFFSET`.
4. **The plate identity list keeps plan 15's 1 s first-page budget for 0.8.0** instead of class C's 300 ms. Recommended: yes for
   0.8.0 (a tighter bar would need a summary table, a new migration under the scope freeze); M1 reports both numbers, and a miss
   of 300 ms becomes an issue with a plan file for after 0.8.0.

## 17. Sources

PostgreSQL 18 documentation:
- pg_stat_statements: https://www.postgresql.org/docs/18/pgstatstatements.html
- auto_explain: https://www.postgresql.org/docs/18/auto-explain.html
- EXPLAIN: https://www.postgresql.org/docs/18/sql-explain.html; Using EXPLAIN: https://www.postgresql.org/docs/18/using-explain.html
- Indexes: https://www.postgresql.org/docs/18/indexes.html, https://www.postgresql.org/docs/18/indexes-multicolumn.html,
  https://www.postgresql.org/docs/18/indexes-partial.html, https://www.postgresql.org/docs/18/indexes-index-only-scans.html
- Row security policies: https://www.postgresql.org/docs/18/ddl-rowsecurity.html; `LEAKPROOF` in
  https://www.postgresql.org/docs/18/sql-createfunction.html
- PREPARE: https://www.postgresql.org/docs/18/sql-prepare.html; `plan_cache_mode`:
  https://www.postgresql.org/docs/18/runtime-config-query.html
- JIT: https://www.postgresql.org/docs/18/jit-decision.html
- Cumulative statistics: https://www.postgresql.org/docs/18/monitoring-stats.html
- Run-time statistics: https://www.postgresql.org/docs/18/runtime-config-statistics.html
- Logging: https://www.postgresql.org/docs/18/runtime-config-logging.html; lock management (`deadlock_timeout`):
  https://www.postgresql.org/docs/18/runtime-config-locks.html
- Resource consumption: https://www.postgresql.org/docs/18/runtime-config-resource.html
- `ALTER SYSTEM`: https://www.postgresql.org/docs/18/sql-altersystem.html; `CREATE DATABASE`:
  https://www.postgresql.org/docs/18/sql-createdatabase.html; `COPY`: https://www.postgresql.org/docs/18/sql-copy.html
- Explicit locking: https://www.postgresql.org/docs/18/explicit-locking.html; routine vacuuming:
  https://www.postgresql.org/docs/18/routine-vacuuming.html

Libraries and tools:
- SQLAlchemy 2.x: Core events https://docs.sqlalchemy.org/en/20/core/events.html, asyncio extension
  https://docs.sqlalchemy.org/en/20/orm/extensions/asyncio.html, pooling https://docs.sqlalchemy.org/en/20/core/pooling.html
- psycopg 3: prepared statements https://www.psycopg.org/psycopg3/docs/advanced/prepare.html, adaptation
  https://www.psycopg.org/psycopg3/docs/basic/adapt.html
- Python `contextvars`: https://docs.python.org/3/library/contextvars.html
- Celery signals: https://docs.celeryq.dev/en/stable/userguide/signals.html
- VectorChord: https://vchord.pgsty.com/docs/vchord/usage/indexing/, https://vchord.pgsty.com/docs/vchord/usage/filtering/;
  the repository's survey [vector_index_vectorchord.md](../../research/vector_index_vectorchord.md)
- PgBouncer: https://www.pgbouncer.org/config.html
- Locust: https://docs.locust.io/en/stable/; py-spy: https://github.com/benfred/py-spy
- pglast (fallback normaliser only): https://pypi.org/project/pglast/
- pgBadger (https://github.com/darold/pgbadger) is not adopted: `run_report.py` reads the JSON plan log, and
  `pg_stat_statements` with the `db_top` verdict covers the totals. Adopt it only if pass B's log outgrows that reader.

Repository: [rls_and_query_plans.md](../../performance/rls_and_query_plans.md),
[00_photo_library_plan.md](../photo_library/00_photo_library_plan.md) section 10,
[15_plates_vehicles_privacy_plan.md](15_plates_vehicles_privacy_plan.md), [14_tracker_reid_plan.md](14_tracker_reid_plan.md),
[17_culling_and_photo_quality_plan.md](17_culling_and_photo_quality_plan.md), `tests/db/_app_plan.py`,
`scripts/bench/live_checks/`, `scripts/validation/ch2_seed_rows.py`, [docker/test/README.md](../../../docker/test/README.md).

## 18. Review resolution (fix pass, 12 Dec 2026)

| Item | What the review found | Change |
|---|---|---|
| Owner: centralised layer | connections, SQL, helpers and Rust not centralised | section 3 (new); lanes SQC1, SQC2a/b/c, SQC3; SQ4's five rules and the Rust rule; order 3.4 |
| B1 | stack-frame capture cannot see async callers | 4.2: request id ContextVar plus `current_scope` set in `http_duration_middleware`, Celery `task_prerun`, background by site; site matched by text |
| B2 | `app_explain` runs on raw psycopg, invisible to the event | 4.3: `COVERAGE_SINK` inside `app_explain`, red test; SQ4 file list |
| B3 | per-request preamble missing | gap 9; preamble column in 9.1 and ceiling in 9.3; lane SQF9; guard in 10.1 |
| B4 | route and job coverage incomplete | 6.2: lists generated from the contracts and `src/config/task_routes/`, reasoned `exclusions.toml`, a failing test; personas widened in 6.3 |
| B5 | centralisation absent | section 3, lanes SQC1 to SQC3, SQ4 rules |
| B6 | SQF8 rewrites statements fixed elsewhere | SQF8 removed; mechanical moves (SQC2) and helpers (SQC3) before W0 and M1; checklist item 9 |
| B7 | plans 14, 15, 17 not reconciled | 9.2 rule, exception table, owner question 4; plan 14/15/17 tables in the seed; their routes enter the generated lists |
| S1 | SQF3a premise wrong (no Cropwright caller) | gap 1 and SQF3a corrected: keyset only, no index, no migration, no frontend; persona uses `{P}/clusters` |
| S2 | `load_vlm_endpoint` dead; hotkey batching not justified | SQF5a deletes it; hotkeys left until M1, swap-safety note kept |
| S3 | SSE rate overstated | gap 8 corrected (about 10 statements a second); sampler records streams per process |
| S4 | query identifier join unreliable | 4.4: normalised text is the key, identifier a check, W0 proof, `pglast` fallback; `stats` schema named |
| S5 | overhead settings in pass A | 5.5: pass settings at run time, pass A product-only with a refusal, pass A2 for `track_planning`, prefixed names, `dealloc` |
| S6 | host lock hold limit, noisy rule, host pinning | 5.5 and 8: exclusive `oplock.sh` turns of at most 10 minutes, sample counts, noisy above core count; 5.1 pins `OP_HOST_MEM_MB` and `API_WORKERS`, cpusets |
| S7 | disk and cache regime | 5.4: re-derived table, measured bytes per row and a stop rule, P2 conditional, template copy only if space, cache regime reported |
| S8 | replica cannot grow in steps | 5.2 and 5.3: three separate bench libraries; rebuild job time budgeted |
| S9 | duplication and rebuilds | `resolve.py` imports `rows_db`, `report.py` imports `verdict`; SQF1/SQF6 start from `pg_measure_first.py`; `compose.built.yml` reused; Locust target and proxy hop stated; overlap with the test-speed plan named in section 0 |
| S10 | budgets structurally premature; closed-loop load; class J | 9.1 latency now, 9.3 structural after W0; `constant_throughput` pacing; class J states the commit setting |
| S11 | lanes not executable after M1 | `inventory.json` schema (4.5); findings schema (14); fix-lane template; lanes get their rows only; coverage site naming and false-negative test (10.4) |
| S12 | static scan scope | 4.1 exclusions (migrations except definer bodies; tooling scripts out) |
| S13 | migrations before M1 | section 12 rule: no migration before M1; numbers after 0086 |
| S14 | gap list additions | gap 11 (throttled touches, trusted-front resolve) |
| Nit 1 | counts drift | counts re-taken and written "about" |
| Nit 2 | other `force_custom_plan` users | row 8 names `txt_search.sql` |
| Nit 3 | `API_WORKERS` mapping | 1 and 5.1 |
| Nit 4 | gap 2 sentence | split into "no test names them" and "no plan test" |
| Nit 5 | prefixed auto_explain names | 5.5 |
| Nit 6 | pgBadger | kept as is |

Where this pass departs from the review, and why:

- **B7, plan 15's Q1 budget:** the review proposes that plan 18's class win and plan 15's row be re-opened with the owner. This
  pass keeps the registered 1 s as a named exception and asks the owner (question 4): tightening another plan's registered bar
  after the fact would fail a merged lane for a bar it never had, and the tighter bar needs a migration under the scope freeze.
- **B7, plan 14's migration:** migration 0080 is plan 15's PV0, not plan 14's; plan 14's TK11a adds the track-vector table at the
  next free revision. The plan cites TK11a.
- **(d) and the order:** the review would move only the measured-path sites before M1 and the rest in a final lane; the owner's
  requirement is mechanical moves first, so every site moves before W0 (SQC2) and the baseline is empty before M1.
- **S7, snapshots by template:** with three separate libraries there are no growth snapshots; the template copy is kept only as
  an optional pristine copy when space allows.
