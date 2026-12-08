# Row-level security, JIT and query plans

Developer page. It explains why every database plan test runs as the application role, what that found,
the SQL patterns the code uses because of it, and how to write a new plan test.

## Why plans are tested as `op_app`

Every project-owned table has row-level security (RLS) forced, with one policy:
`(SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())`. The superuser and the
owner role both have `BYPASSRLS`, so a plan explained as either one carries no policy quals and looks fast
and indexed. The application role (`op_app`) is the one that runs requests, and its plans differ in two ways.

1. **Leakproof rules.** A policy qual is a security barrier. A user qual may run below it, or serve as an
   index condition, only if every function and operator in it is `LEAKPROOF`
   ([Row Security Policies](https://www.postgresql.org/docs/18/ddl-rowsecurity.html),
   [`CREATE FUNCTION`](https://www.postgresql.org/docs/18/sql-createfunction.html), `LEAKPROOF`). `bigint`
   equality is. `COALESCE`, `tsvector @@ tsquery`, `point <@ box`, `tstzrange @> timestamptz` and
   `jsonb ->> text` are not (the planner's `contain_leaked_vars_walker` has no case for `CoalesceExpr` and
   treats the rest as "might be leaky"). The qual then becomes a filter over a scan instead of an index
   condition.
2. **The policy's `OR` of two InitPlans is not selective**, so a table reached without its own
   `project_id` predicate is read whole, every other project's rows included.

The estimate also changes. The inflated cost can cross the JIT thresholds (next section).

## What this found (2026-11-27)

- The stack clause of the timeline probed the top photo with `photo_key = COALESCE(pick, auto top,
  representative)`. Under RLS that is a sequential scan of `photo_state` for each stacked photo: a
  statement the superuser plans at cost 48,590 (index scan, about 2 ms) the application role planned at
  517,297.
- At that cost PostgreSQL turned JIT inlining and optimisation on, and a 2 ms read spent 550-800 ms in LLVM
  ([JIT: When to JIT?](https://www.postgresql.org/docs/18/jit-decision.html): the defaults
  `jit_above_cost` 100,000, `jit_inline_above_cost` and `jit_optimize_above_cost` 500,000, see
  [Planner Cost Constants](https://www.postgresql.org/docs/18/runtime-config-query.html); "for short queries
  the added overhead of performing JIT compilation will often be higher than the time it can save").
- A 50 ms `statement_timeout` did not stop it: compilation does not check for interrupts, so the count
  was cancelled only after about 750 ms and the page answered `total_unknown`. Whether a library's
  timeline cost 120 ms or 650 ms depended on other projects' statistics.
- A scan of the 133 statements that join two project-owned tables found set-wise reads of a table with no
  project predicate of its own (aggregates, sweeps); ten were fixed and each has a plan test.

## The patterns

- **`jit = off` for the application role.** It is one of `APP_ROLE_SETTINGS` in `src/db/roles.py`, applied
  with `ALTER ROLE ... SET`
  ([ALTER ROLE](https://www.postgresql.org/docs/18/sql-alterrole.html)). Every request statement is short
  OLTP; no per-statement `SET` is needed.
- **Plain-column index probes.** Probe a table by `col = other.col` or `col = $param`, never by
  `col = COALESCE(...)`. A `CASE` chooses the branch and each branch probes by a plain column (see
  `src/db/queries/library_filter/stacks.py`).
- **Lateral primary-key probes.** For a per-row lookup use `LEFT JOIN LATERAL (... ORDER BY ... LIMIT 1)` that
  joins by key, so each row costs one index probe.
- **Explicit project predicates.** Where a table is read set-wise (aggregate, sweep, sort over all matches),
  name `project_id = :project` on every project-owned table of the statement, not only on one of them. A
  table probed by primary key from a key-bounded driver (`ANY(:keys)`, a page `LIMIT`, one entity) needs no
  predicate: the policy is a cheap per-row filter on at most that page.
- **Bounds beside the row, keysets as a range.** `timestamp +/- interval` and `make_interval(...)` are not
  leakproof (`tests/db/test_leakproof_operators.py` reads the catalog), so a qual that holds one over a column or
  an outer alias is a filter, never an index condition (a pulled-up lateral subquery or a semi-join turns its
  outer reference into a column): compute the bounds in a `MATERIALIZED` CTE (or the select list of a lateral
  subquery with a `LIMIT`, which is not flattened) or bind them as parameters, and compare plain columns
  (`now() - interval` holds no column and is fine). A row comparison keyset `(a, b) > (:a, :b)` is checked
  operator by operator: on PostgreSQL 18 the ordering of `bigint`, `integer`, `timestamp`, `timestamptz`, `date`,
  `uuid`, `real`, `double precision`, `boolean`, `text` and `xid8` is leakproof and that of `numeric` is not (an
  album's `position` is `double precision` for that reason: a page after a cursor is an index range). Its estimate is the other
  risk: a comparison over more columns than the index holds was estimated at one row, and the planner chose a
  sequential scan of the whole table under a `LIMIT` (the clean-up page after a cursor). Write the page after a
  cursor as `a >= :a AND (a > :a OR b > :b)` over the index's own columns. The ratchet
  `scripts/codegen/check_rls_leakproof.py` fails on a new interval expression over a column or a new row
  comparison in `src/db`; an allowed use sits in `scripts/codegen/baselines/rls_leakproof.txt` with its reason,
  and the baseline only shrinks.
- **`SECURITY DEFINER` key functions.** When a non-leakproof condition cannot be avoided (full-text,
  point-in-box or polygon, range containment, `jsonb ->>`), a function owned by the owner role reads the
  index without the policy and returns keys only. The caller joins by `bigint` key, which is leakproof.
  The function takes the project from the transaction's own binding (never an argument), raises if none is
  bound, sets `search_path` to `pg_catalog, pg_temp`, qualifies every name, and has `EXECUTE` revoked from
  `PUBLIC` ("Writing SECURITY DEFINER Functions Safely" in
  [`CREATE FUNCTION`](https://www.postgresql.org/docs/18/sql-createfunction.html)). Examples:
  `src/db/migrations/schema_0024/definer_reads.py` and the `txt` schema (`src/db/sql/txt_search.sql`).
  The docs require a leakproof function to reveal nothing through its errors, so built-in functions are not
  marked `LEAKPROOF`.

## Writing a plan test

Helpers are in `tests/db/_app_plan.py`.

1. Seed at the size a real library holds (`tests/db/_plan_seed.py`: a project of 100,000 photos beside
   another of the same size) and run `ANALYZE`, so a scan that reads another project's rows shows.
2. Explain through the helper, not through the superuser connection:
   - `app_explain(conn, 'EXPLAIN (FORMAT JSON) ...', params, project=project_id)` runs the statement as
     `op_app` in a rolled-back transaction with the scope bound the way `project_tx` binds it, applies the
     role's `ALTER ROLE` settings (a bare `SET ROLE` does not), and fails with `JitInPlanError` if the plan
     has a `JIT` section.
   - `as_app(conn, project)` is the same context for several statements.
   - `app_plan_with_bodies(...)` also returns the plans of statements run inside `SECURITY DEFINER`
     functions (via `auto_explain` with `log_nested_statements`), which a caller's `EXPLAIN` does not show.
3. Assert on the plan, not on timing: the expected index appears, no `Seq Scan` of a large table, and the
   project id shows in the scan node of every project-owned table (see
   `tests/db/test_project_predicate_plans.py`). Watch the test fail before the fix.
4. Plan tests need PostgreSQL 18 and run in the coordinator's wave, not in a lane.
