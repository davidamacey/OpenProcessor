# Plan 24: repo quality for 0.8.0 (database queries, dead code and baselines, whole-repo hooks, docs for users and developers, the little details)

Status: **Q1, Q2a, Q2b, Q2c, Q7, Q10 and Q11 merged; the cleanup lanes Q2d, Q3a to Q3d, Q4, Q5 and Q6 (with the
coordinator's `v8-guard-reds`) running now as wave 0, on the owner's direction that the repo is cleaned first; the rest
is plan only.** Written 14 Dec 2026 on `int/v080` at `7df2d2306e` from the
owner's additions of 14 Dec 2026 to the last round of 0.8.0; revised the same day after an independent review (Q1's
staged-diff hooks, Q2d's helper gaps, wave placement for disjoint files, LD2's export-image constraint, LD6 for #498),
and again from the owner's answers and directions of 14 Dec 2026 (the cleanup first as wave 0, Q8 split, OQ9's per-plan
verdict in Q11 and its lane Q11b, the breaking API changes in Q9), and by a second review against the code at
`978724f467` (LD2's facts about `nvidia-modelopt`, the docs lanes' file lists, tiers named for each pending test).
**State on 15 Dec 2026 (`int/v080` at `8ebd5cdbe5`, plan audit of plan 21 section 9):** the wave-0 cleanup lanes
Q2d, Q3a to Q3d, Q4 and Q6 are merged (the "running now" in their headings below is the record of that day); a
second cleanup round followed (lanes `v8-c2-config`, `v8-c2-frontend`, `v8-c2-tests-*` merged; `v8-c2-schema`
(revision 0099: the research schema nothing was built on, the membership states and counts) and `v8-c2-services`
merged at `24e2fca78e`, so the whole cleanup round is merged; what it missed is plan 26's). The
audit applied the owner's decisions of 15 Dec to LD1 (the export worker on every footprint), put the docs lanes
after the cards of plan 25 and the layout lane (plan 26) before wave 1.
Feature lanes start on the cleaned tree; the ratchets
keep it clean, and a new suppression needs a written reason. Master plan, order and traceability:
[21_release_finish_plan.md](21_release_finish_plan.md). Feature lanes: [23_feature_lane_cards.md](23_feature_lane_cards.md).
Paths are relative to the repository root; find code by symbol, line numbers drift. **[E]** read or counted at
`7df2d2306e`, **[P]** this plan's design, **[U]** unknown until the lane reads it.

## 1. Why, and the bar

The release must work for **users** (install, upgrade, every screen does what it says) and for **developers** (a fresh
clone sets up from the docs alone, the gates check the whole repo, the code is clean). The owner's bar (14 Dec 2026):
every query has an index and a plan test; every quality baseline shrinks toward zero and what stays has a written
reason per entry; no unused schema or code path, no shim; the pre-commit and pre-push hooks do their job on the whole
repo and in CI; the docs match the code; the small leftovers are done, not left loose.

How quality is proven in every card: (1) tests or checker runs seen red then green; (2) the gate on touched files in
the lane; (3) a review at merge (Sonnet) against the card, Opus where the card says so; (4) the whole-repo gate and the
test round on the merged tree.

Lane rules are those of [23_feature_lane_cards.md](23_feature_lane_cards.md) section 2 (worktree, shared environments,
one commit per concern, red first, light checks only, names from the code, docs first, no CHANGELOG edits, corner-cut
checklist in the hand-back). Mechanical lanes run on Haiku; lanes that judge run on Sonnet; the schema-drop audit on
Opus.

## 2. Where each area stands [E]

### 2.1 Database queries

- **Done by plan 18** ([18_sql_and_api_speed_audit_plan.md](18_sql_and_api_speed_audit_plan.md)): SQL moved into
  `src/db/repos` and `src/db/queries` (SQC1 to SQC3; `sql_layer.txt` holds two allow-listed sites), keyset paging
  (SQF3a, SQF3b; the `OFFSET` baseline is empty), connection factories (SQC1), seed and load tooling (SQ2 to SQ5), plan
  tests for every public SQL site: `scripts/codegen/check_plan_coverage.py` with an empty baseline
  (`scripts/codegen/baselines/plan_coverage.txt`). Plan tests plan as the app role through
  `tests/db/_app_plan.py` `app_explain`; the shared helper is `tests/db/_site_plan.py` (`record`, `captured`, `check`,
  `run`, `run_real`). Statement budgets per route: `tests/fixtures/statement_budget.py`.
- **Left:** (a) 121 `tests/db/test_*.py` files contained `EXPLAIN` without importing `_site_plan` at `7df2d2306e`
  (Q2b has since ported its 50); 38 helper modules `tests/db/_*_plan.py` and three other helpers run their own plans; 101 of them define
  their own `_plan` or `_explain` helper, 119 call `app_explain` directly, 2 use neither helper. (b) Plan 18's M1 and M2
  measurement at scale (L500k, P1, Locust) and its "fix after measurement" lanes: benchmark phase of plan 21. (c) Every
  new statement of this round's lanes gets its plan test (rule of plan 23 section 2).

### 2.2 Baselines and suppressions

`scripts/codegen/baselines/`: 19 files; 10 already empty (`cited_paths`, `complexity`, `duplication`,
`frontend_complexity`, `mypy_tests`, `plan_coverage`, `process_ids`, `rust_unused_pub`, `vulture`,
`attribution_unlisted`). Non-empty, each entry with a reason:

| Baseline | Entries (sum of counts) | Checker |
|---|---|---|
| `broad_except.txt` | 62 (92) | `check_ruff_ratchet.py` |
| `noqa.txt` | 61 (78) | `check_noqa_ratchet.py` |
| `process_state.txt` | 45 (55) | `check_process_state.py` |
| `rls_leakproof.txt` | 31 (41) | `check_rls_leakproof.py` |
| `test_assertions.txt` | 102 | `check_test_assertions.py` |
| `test_skips.txt` | 79 (121) | `check_test_skips.py` |
| `sql_layer.txt` | 2 (5) | `check_sql_layer.py` |
| `device_print_only.txt` | 2 | `check_device_tests.py` |
| `file_size.txt` | 1 (`libraw_sys` bindgen output, cohesive) | `check_file_size.py` |

Allowlists: `scripts/codegen/vulture_whitelist.py` 128 names; `unreferenced_allowlist.txt` 10; `naming_leak_allowlist.txt`
60; `frontend/knip.json` ignores (axe-core, jscpd, `static/runtime-config.js`, `registeredSlots.ts`, `sha256sum`) and
`frontend/knip.production.jsonc` (an `entry` for the three unmounted sharing screens, removed by plan 23 card F12);
cargo-shear `ignored` 3 in `engine/Cargo.toml` plus 1 in `gpu_nn`; `engine/deny.toml` 1 advisory ignore;
`scripts/release/pip-audit-allowlist.txt` 10 ids (onnx 6, orjson 4); `scripts/release/trivy-allowlist.txt` about 12.

Suppressions with **no ratchet today**: `# type: ignore` (src 123, scripts 67, tests 2,379 in 832 files);
`eslint-disable` 92, `svelte-ignore` 70, `@ts-expect-error` 1 in `frontend/src`; Rust `#[allow(` 58 in 17 files (42 in
`libraw_sys` bindgen output) beside 168 `#[expect(`. `# noqa` is ratcheted (`noqa.txt`) and needs a reason
(`noqa-needs-reason`).

### 2.3 Hooks

`.pre-commit-config.yaml`: 101 hook ids in 18 repos; `default_install_hook_types: [pre-commit, commit-msg, pre-push]`;
pre-push hooks `frontend-svelte-check`, `standards-guard-tests`, `release-ancestry`, `docs-vs-code`,
`cargo-deny-advisories`, `advisories-pip`, `advisories-npm`, `helm-chart`; manual `swiftlint`, `swift-format`,
`periphery`. 59 hooks set `pass_filenames: false`, 8 set `always_run: true`. **No `repo: meta` hooks**
(`check-hooks-apply`, `check-useless-excludes`). CI (`.github/workflows/ci.yml`, job running
`pre-commit run --all-files`) skips the cargo hooks because the `native` job runs them, and **does not run the
pre-push stage**. The round's `precommit` tier (`scripts/test/lib/round_host.sh` `tier_precommit`) runs both stages
with `--all-files`, skipping the hooks other tiers cover (`covered_hooks`, from each tier's `covers_hooks` in
`scripts/test/tiers.toml`). `docs/releases/RELEASE_CHECKLIST.md` says the CI job runs the pre-push stage; it does not.
Several hooks read the staged diff (`check-added-large-files` without `--enforce-all`, `check-parity-ledger`,
`release-ancestry` at pre-push, the commit-msg hooks) and pass with nothing checked under `--all-files`.

### 2.4 Docs

`CONTRIBUTING.md` documents the `.venv` (CPU torch, `requirements-test.txt`), the offline suite and the Rust toolchain
pin; the frontend setup is one sentence ("Frontend hooks also need `npm ci`"); there is no rustup install step.
`CHANGELOG.md` has `## [Unreleased]` with Added, Changed (twice), Removed, Fixed, Security and Upgrade notes;
`docs/releases/upgrade_0.7.0_to_0.8.0.md` exists; no `docs/releases/v0.8.0.md`; `VERSION` reads 0.7.0. Plan status
headers in `docs/design/v080_rust/` say "plan only" while their cards are merged (list in card Q10).
`docs/FACE_RECOGNITION_IMPLEMENTATION.md` is still linked from `README.md`, `docs/README.md` and one design note.

## 3. Lanes

Wave numbers are those of plan 21 section 5. "Owns" lists the only files the lane may change. Merged since the plan
was written: Q2b (`v8-db-plan-port-b`), Q7 (`v8-docs-dev`), Q10 (`v8-plan-headers`) and Q11 (`v8-plan-lifecycle`);
their cards stay below as the record of what they did. Standing decisions taken from the rules, not asked (plan 21
section 3): the retired-settings cut line (code_cleanup plan L8) and the `LEAKPROOF` marking are lane rules here. Every
lane follows plan 23 section 2: the brief points at `docs/development/code_standards.md` and the light checks end with
`scripts/dev/lane_check.sh` green (both added by lane `v8-standards`).

### Q1 Whole-repo hooks [`v8-hooks-whole-repo`] (Sonnet, effort high) — merged (`5155532537`)

Owner (14 Dec 2026, binding): the hooks do their job on the **whole** repo, not only changed files; `--all-files` and the
pre-push stage are green on the merged tree before the test round and again before the tag; no hook silently skips
or passes on zero files; frontend, Rust and Python hooks are all in that run; a slow hook is fixed (scoped or cached),
never dropped; CI runs the same whole-repo set.

- **Input from the coordinator (wave 0):** one run of both stages on today's `int/v080`
  (`pre-commit run --all-files --verbose` and `--hook-stage pre-push`), with each hook's duration and the red list. The
  lane cannot run `--all-files` itself (lane rule), so this run is its baseline.
- **Owns:** `.pre-commit-config.yaml`; `.github/workflows/ci.yml` (the `pre-commit` job: a pre-push-stage step);
  `docs/releases/RELEASE_CHECKLIST.md` (the `pre-commit` job's row, which already claims the pre-push stage);
  `scripts/test/lib/round_host.sh` (`tier_precommit`, and `tier_py_db` writing
  `--store-durations --durations-path "$OUT/.test_durations_db"`, which the coordinator commits after the round, since
  the round needs a clean tree); `scripts/codegen/check_noqa_ratchet.py` (extended to count `# type: ignore` against a
  new `scripts/codegen/baselines/type_ignore.txt`: one checker for both markers, not a copy); `tests/test_tooling_config.py`
  (extended; it already parses the hook config in `test_pre_commit_path_prefixes_exist`); `frontend/eslint.config.js`
  (suppression rules).
- **Design [P]:**
  1. Add the documented meta hooks `check-hooks-apply` and `check-useless-excludes` (`repo: meta`).
  2. Review all 101 hooks: `files`, `exclude`, `types`, `pass_filenames`, `always_run`, `stages`, and **what a
     whole-repo run proves**. The table goes in the lane's report. `check-hooks-apply` only catches hooks that match no
     file; it does not catch hooks that read the **staged diff** and pass with nothing checked under `--all-files`. Each
     of those gets a whole-repo answer in the table:
     - `check-added-large-files`: add `--enforce-all` so every tracked file is checked (matters now that LD3 moves 620
       PNGs out);
     - `check-parity-ledger` (reads the staged deletion): its whole-repo equivalent is LD4's ledger completeness check;
       the table names it;
     - `release-ancestry` at pre-push reads push refs that `--all-files` does not supply: the tier `release-checks`
       runs it whole (`check_release_ancestry.py`); the CI pre-push step SKIPs it, naming that job;
     - the `commit-msg` hooks: checked per commit only, said so;
     - the network hooks (`advisories-pip`, `advisories-npm`, `cargo-deny-advisories`): they need the network; CI and the
       round run them; the table says so.
  3. Guard tests in `tests/test_tooling_config.py`: a `pass_filenames: false` hook declares `files` or is `always_run`
     with a comment; a hook id in the CI `SKIP` list is run by another named CI job; a hook in the round's skip list is
     named by a tier's `covers_hooks` key in `scripts/test/tiers.toml`; a `manual` hook is run by a named CI job or
     round tier (the Swift hooks: the Mac tiers and `phone-ios.yml` [U]); `check-added-large-files` carries
     `--enforce-all`.
  4. CI: the `pre-commit` job also runs `pre-commit run --all-files --hook-stage pre-push` with the same `SKIP` plus
     `release-ancestry`.
  5. Suppression ratchets with written reasons: `# type: ignore` counted per file (baseline written once, only
     shrinks); frontend ESLint `linterOptions.reportUnusedDisableDirectives: "error"`, and the
     `@eslint-community/eslint-comments/require-description` rule only if the plugin is already a dependency [U]. Rust
     already denies `allow_attributes` and `allow_attributes_without_reason` (`engine/Cargo.toml` `[workspace.lints.clippy]`).
  6. Slow hooks: any hook over 120 s in the coordinator's runs is scoped (proper `files`), cached (like the mypy cache in
     CI) or moved to the tier that runs it once; never dropped.
- **Read first and cite:** pre-commit docs (https://pre-commit.com/#meta-hooks, "Confining hooks to run at certain
  stages", `--hook-stage`, `pass_filenames`, `always_run`), pre-commit-hooks README (`check-added-large-files`
  `--enforce-all`), ESLint `linterOptions` docs, GitHub Actions caching docs.
- **Red first:** each new guard fails on today's config (missing meta hooks, the CI pre-push gap, no `--enforce-all`).
- **Light checks:** `tests/test_tooling_config.py`, actionlint and yamllint on touched files, `pre-commit
  validate-config`, hooks on touched files.
- **Done when:** the guards are green; the review table is in the report; the coordinator's G0 run shows no hook over
  120 s and no hook that applies to no file.

### Q2a, Q2c Database plan tests onto the one helper [`v8-db-plan-port-a`, `v8-db-plan-port-c`] — all three merged (Q2a `9bbe808609`, Q2b `d03b2e38f0`, Q2c `80d8e45257`)

- **Owns:** the `tests/db/test_*.py` files that contain `EXPLAIN` and do not import `_site_plan`: Q2a `test_[a-f]*.py`
  (38 files at `7df2d2306e`), Q2c `test_[q-z]*.py` (33 files). Q2b (`test_[g-p]*.py`, 50 files) is merged. List:
  `comm -23 <(rg -l EXPLAIN tests/db/test_*.py | sort) <(rg -l _site_plan tests/db/test_*.py | sort)`. No helper module
  is changed in these lanes; a missing helper function is reported to Q2d.
- **Names:** `tests/db/_site_plan.py` `record`, `captured`, `check`, `run`, `run_real`; `tests/db/_app_plan.py`
  `app_explain`, `COVERAGE_SINK`.
- **Rule:** each assertion stays the same or gets stricter (named index used, no sequential scan of a large table, no
  JIT); the hand-back shows the before and after of each assertion; the collected ids stay the same
  (`pytest --collect-only -q` before and after).
- **Light checks:** ruff, mypy on touched files; collection before and after.
- **Pending wave run:** `py-db`, run in gate G0 (plan 21), so the ported files meet the database before the round.

### Q2d Plan helpers completed, helper modules ported, and the guard [`v8-db-plan-guard`] (Sonnet, effort medium; **wave 0, cleanup, running now** on `int/v080` at `5155532537`)

- **Owns:** `tests/db/_site_plan.py`, `tests/db/_app_plan.py`, `tests/db/_vector_world.py`, the `tests/db/_*_plan.py`
  modules (38 at `7df2d2306e`: `_accounts_plan.py`, `_backup_plan.py`, `_culling_plan.py`, `_library_plan.py`,
  `_library9_plan.py`, ...), `tests/db/_item_read_support.py`, `tests/db/_library9_frame.py`, the 13 test files that call
  `_vector_world._plan_run`, `scripts/codegen/check_plan_coverage.py`, its test `tests/codegen/test_check_plan_coverage.py`,
  its baseline (empty).
- **Helper gaps the Q2b lane found** (add to `_site_plan.py`, then use): a `role=` argument for plans that must run as
  the owner role (the `TEXT_OWNER` cases); cost settings and plans with bodies (the users of `app_plan_with_bodies`);
  row counts behind a conflict filter (the graph upsert plans); one runner, so `_vector_world._plan_run` becomes
  `_site_plan.run` (about 18 call sites in 13 files).
- **Guard:** a second rule in `check_plan_coverage.py`: a `tests/db/` module that runs `EXPLAIN` imports `_site_plan`
  (test files and helper modules alike, except `_site_plan.py` and `_app_plan.py`).
- **Red first:** a planted module with a local `_explain` fails the rule; each new helper argument has a unit test of the
  plan text it produces.
- **Light checks:** ruff, mypy, the checker and its test, collection of the touched files.
- **Pending wave run:** `py-db`.

### Q3a, Q3b, Q3c Python baselines toward zero, by directory [`v8-q-py-services`, `v8-q-py-core`, `v8-q-py-scripts`] (Sonnet, effort medium; **wave 0, cleanup, running now** on `int/v080` at `5155532537`, before any feature wave)

Run last, after every other lane that touches these directories has merged (LD5, Q2d, Q6, Q8), so no two lanes edit a
file. The baseline files are regenerated by each checker at merge by the coordinator (they only shrink).

- **Q3a owns:** `src/services/**`, `src/routers/**`, `src/core/**`, `src/app/**`.
- **Q3b owns:** `src/db/**` (except `src/db/models/**` and `src/db/table_use.py`, which Q6 changed), `src/tasks/**`,
  `src/clients/**`, `src/config/**`, `src/domain/**`, `src/utils/**`, `src/schemas/**`; and the five files of the
  retired-settings guard (`src/config/retired_env.py`, `engine/crates/op_config/src/retired.rs`,
  `scripts/lib/retired_env.sh`, `tests/config/test_retired_env.py`, `scripts/codegen/retired_env_contract.py`).
- **Q3c owns:** Python files under `scripts/**`, `export/**`, `docker/**`.
- **Work, per entry in its directories:** `broad_except` (catch the specific exceptions the call raises, per the
  library's documented exception types; a broad catch stays only at a process boundary with a reason); `noqa` (fix the
  rule or keep with a reason); `type: ignore` (fix the type; keep only with an error code and a reason);
  `process_state` (a lazy singleton whose value never changes becomes `functools.cache`, code_cleanup L9; per-process
  state keeps its reason); vulture whitelist names and unreferenced allowlist entries (each proven used, with the
  dynamic reader named, or deleted); `sql_layer` (Q3b: the two sites keep their reasons or move).
- **Q3b rules decided from the standards (no owner question):**
  - **Retired settings** (code_cleanup L8): delete every name retired before 0.7.0 from the five files in one commit;
    upgrades start from 0.7.0, which already refused those names, and the repo keeps no shims. Names retired in the
    0.7.0 and 0.8.0 cycles stay.
  - **`rls_leakproof`** (31 entries): migrations already declare `LEAKPROOF` functions (`schema_0038/functions.py`,
    `schema_0051/definer.py`, `schema_0095/definer_reads.py`), and `LEAKPROOF` needs a superuser. The lane reads each
    entry: a function that only compares its arguments and raises no data-dependent error is marked in a migration if
    the `db-migrate` role may do so; operator comparisons and the rest keep their written reasons.
- **Read first and cite:** the exception types of each library touched (SQLAlchemy, httpx, Celery, boto3 or the
  storage client); PostgreSQL `CREATE FUNCTION` (`LEAKPROOF`); Python `functools.cache`.
- **Red first:** for each narrowed except, a test that the specific error still maps to the same answer and an unrelated
  error is no longer swallowed; the retired-env tests for the deleted names.
- **Light checks:** touched pytest files, ruff, mypy, the ratchet checkers, hooks on touched files.
- **Done when:** each baseline line for its directories is gone or carries a re-read reason; counts before and after
  in the report.

### Q3d Test-suite ratchets toward zero [`v8-q-tests`] (Sonnet, effort medium; **wave 0, cleanup, running now** on `int/v080` at `5155532537`)

- **Owns:** `tests/**` except `tests/db/**` (Q2), `tests/installer/**` (Q8), `tests/curation/cross_project_leak/_pg_rows.py`
  (Q6), `tests/codegen/test_check_plan_coverage.py` (Q2d), and the files the feature lanes created this round.
- **Work:** `test_assertions.txt` (102 tests without a real assertion: add the assertion that would fail if the code were
  wrong, or delete the test with a reason); `test_skips.txt` (79 entries, 121 skips: each skip runs in a named tier or
  is deleted; an `importorskip` of a test requirement becomes an import, as `93410d4e35` did, including
  `tests/test_validate_pytorch_model_restricted.py`); `device_print_only.txt` (2); `# type: ignore` in tests, the 20
  files with the most first.
- **Rule:** a test is never bent around a bug; an assertion that fails on the current code is a red for a fix lane.
- **Read first and cite:** pytest docs on `importorskip` and skip markers.
- **Light checks:** touched offline pytest files, ruff, mypy, the two ratchet checkers.

### Q4 Frontend suppressions and duplicates [`v8-q-frontend`] (Sonnet, effort medium; **wave 0, cleanup, running now** on `int/v080` at `5155532537`, excluding the three sharing screens F12 links)

- **Owns:** `frontend/src/**` files that carry an `eslint-disable` or `svelte-ignore` and were not created this round,
  `frontend/knip.json`, `DetectionsSummaryPanel.svelte` and `TrainingCohortsPanel.svelte` (their local count
  formatters, code_cleanup L6) [U: the lane re-checks L6's list; `datasetStats.ts` holds `fmtRelative`, a time, not a
  count formatter].
- **Work:** each `eslint-disable` (92) and `svelte-ignore` (70) fixed or given a description; the `knip.json` ignores
  re-checked (each needed or removed); local count formatters use `formatCount` (`frontend/src/lib/format/count.ts`; a
  missing count is not zero).
- **Read first and cite:** Svelte compiler warnings docs (https://svelte.dev/docs/svelte/compiler-warnings);
  typescript-eslint rule pages for each disabled rule.
- **Light checks:** `npm run check`, lint, vitest on touched files, the knip hooks.

### Q5 Rust leftovers [`v8-q-rust`] (Haiku, effort low; **wave 0, cleanup, running now** on `int/v080` at `5155532537`)

The lints are already in place (`engine/Cargo.toml` denies `allow_attributes` and `allow_attributes_without_reason`);
the 16 non-bindgen `#![allow(dead_code, reason = ...)]` sites are integration-test helper modules where `#[expect]`
would fail; `op_db` has no `serde_json` dependency and `frame_engine` no `prost-types`.

- **Owns:** `engine/crates/op_api/src/middleware/maintenance.rs` (the `#[expect(dead_code)]` field: read it or delete
  it), `engine/deny.toml` (the one advisory ignore keeps its reason or goes), `engine/Cargo.toml`
  `[workspace.metadata.cargo-shear]` and `engine/crates/gpu_nn/Cargo.toml` (each `ignored` name proven needed or
  removed).
- **Read first and cite:** cargo-deny advisories docs; cargo-shear README.
- **Light checks:** clippy and tests of `op_api` through `scripts/dev/native_cargo.sh`, `cargo deny check`, `cargo shear`.

### Q6 Unused schema and code paths [`v8-q-unused-schema`] (Opus, effort high; **wave 0, cleanup, running now** on `int/v080` at `5155532537`; per the coordinator's brief it keeps vehicle following's held schema and everything F7 and plan 22 need)

- **Owns:** a new migration (next free revision) for drops; `src/db/models/**` entries it drops; `src/db/table_use.py`;
  `engine/crates/op_db/schema/head.sql` (regenerated); the registries a drop touches (`tests/db/_schema_head.py`,
  `tests/db/_storage_plan.py`, `tests/curation/cross_project_leak/_pg_rows.py`, `src/services/erasure/catalogue.py`);
  and **the writers its drops delete**, wherever they are (Q3a and Q3b run after it).
- **Reader rule:** a table or column is used when its name appears in any tracked file outside `src/db/migrations/`
  and `head.sql`: SQL strings built at run time, `src/`, `engine/` (the phone core `op_phone_core` included), `scripts/`,
  `frontend/`, `phone/`. A name with a writer and no reader is a drop candidate; one with neither is too.
- **Step one, before any code:** the lane lists each drop candidate with its evidence (the search, the writer it
  deletes, the later feature that would keep it) and the coordinator confirms the list; only then the migration.
  Vehicle following's tables are used after F10. No shim, no "kept for compatibility" column.
- **Read first and cite:** PostgreSQL `ALTER TABLE ... DROP COLUMN` and `DROP TABLE` docs; Alembic operations
  reference (`op.drop_column`, `op.drop_table`, downgrade).
- **Red first:** a table-use guard test that fails on a table with no reader [U: the lane names the existing
  `table_use` test it extends].
- **Pending wave run:** migration up and down on the DB tier; `acceptance-upgrade` from v0.7.0.

### Q7 Developer docs [`v8-docs-dev`] — merged

Wrote the "set up a development checkout" path in `CONTRIBUTING.md`, `CLAUDE.md` and the developer setup page. Its proof
is the fresh-clone check of gate G0 (plan 21).

### Q8a, Q8b User docs, CLI help and error messages [`v8-docs-site`, `v8-docs-cli`] (Sonnet, effort medium; wave 3, the last lanes: after F6, F16b, F17b, F18b, LD1 and the cards of plan 25 that retire a setting (E6, E7, E8, E9a, E10, E11; Q8b also after E4a), and after DS1 and E9b when they run in wave 3; 4 h each)

Why last: each card of plan 25 rewrites the sentences that name the variables it retires, in whatever page holds
them (the `docs-vs-code` hook is red otherwise), and E4a is the last lane on the installer and the `cli_*.sh`
files. The two docs lanes read every page once, after those sentences are in.

- **Q8a owns:** `docs-site/docs/**` pages **except** those another lane owns this round: F6 (`developer-guide/image-engine.mdx`,
  `developer-guide/library-memories-dev.mdx`, `guides/library-gallery.mdx`), F7 (`guides/projects.mdx`), F15
  (`guides/auto-label-loop.mdx`), F16b (`guides/wheel-example.mdx`), F17b (`operations/storage.mdx`), F18
  (`guides/library-settings.mdx`, `guides/library-ask-and-understand.mdx`), A1-1, F19a and F19b
  (`api-reference/core.mdx`, `getting-started/introduction.mdx`), PD4 (`guides/your-own-detector.mdx`,
  `getting-started/model-export.mdx`, `developer-guide/inference-path.mdx`), F9 (`guides/library-videos.mdx`), F19b
  (the flag lines of `architecture/frame-engine-and-ingest.mdx`), plan 25's E1a and E1b (`configuration/*`: the
  generated reference page and the rewritten `basic.mdx`), E11 (`operations/accounts-and-sign-in.mdx`) and
  `docs-site/sidebars.ts`. When DS1 ran, Q8a also
  removes the DeepStream sentences DS1 listed from the pages it owns (`getting-started/installer.mdx`,
  `developer-guide/deployment.mdx`, `developer-guide/system-overview.mdx`, `operations/monitoring.mdx` and the
  others of DS1's list) and adds `cli_storage.sh` to the CLI library list of `developer-guide/deployment.mdx`. Also, as its
  one line each after F6 merged: in `guides/library-memories.mdx`, that MobileCLIP keeps fewer utility photos
  (screenshots, receipts, documents) out of memories than PE (0.909 against the 0.95 bar), accepted as the model's limit
  (owner, 14 Dec 2026, OQ10), and the same sentence dated in `docs/research/event_meanings_thresholds.md`.
- **Q8b owns:** `README.md` (including its model section; PD4 hands its sentence over), `INSTALLATION.md`,
  `docs/ARCHITECTURE.md`, `docs/CURATION.md` (after F6 merged), the services table of `CLAUDE.md`, the `--help` texts and
  error messages of `openprocessor` and `scripts/lib/cli_*.sh` (except `cli_storage.sh`, F17b's), `tests/installer/**`
  tests of help texts.
- **Work:** every page read against the code (routes in `contracts/`, `OP_*` variables read by code, screens that
  exist); a setting plan 25 moved into the app is named by its screen (Settings > Server settings, the project's
  Features page, Region profiles, Prompt packs), never by its old variable, and a page that lists environment
  variables links the generated reference page instead of repeating it;
  every CLI subcommand's help and each error message plain and correct (names the setting or command to use);
  the services table of `CLAUDE.md` against `docker-compose.yml` (Q7 merged its other parts).
- **Red first:** a test per CLI help change in `tests/installer/` (the existing CLI tests are
  `tests/installer/test_cli_dispatch.py` and one `test_cli_<command>.py` per command [E]; the lane adds to the one of
  the command it changes).
- **Read first and cite:** the Docusaurus docs on MDX and links (https://docusaurus.io/docs/markdown-features); the
  repo rule "Docs site concise" (short user pages, detailed developer pages).
- **Checks:** `scripts/docs/check_docs_vs_code.py` on its pages, the installer tests of touched commands, the naming-leak
  scan.
- **Done when:** every page it owns names only routes, settings and screens that exist on the merged tree; the docs
  check is clean on each; the `docs-site` build runs in tier `release-checks` (gate G0), not in the lane.

### Q9 Release notes, CHANGELOGs, version, vision page, final status headers [`v8-release-notes`] (Sonnet, effort medium; close-out, before the final build)

- **Breaking API changes (owner, 14 Dec 2026, OQ1):** the upgrade notes and the release notes list, for users, every
  removed request flag (F19a, F19b: one old and one new request per route), every deleted route and the `/v1` twins
  (A1-1, A1-2: what to call instead), and the storage move (F17b: the new command). The CHANGELOG puts them under
  "Removed" and "Changed" with a "Breaking" mark.
- **Also in the upgrade notes** (the upgrade must just work; what truly changes is written down): the short `.env`
  and where each moved or removed setting went (plan 25 section 8, with the sentences its cards handed back); the
  secrets that became files; the embedding-space evaluations route and the promote request body removed, and the
  schema dropped by revisions 0098 and 0099 (lanes `v8-q-unused-schema`, `v8-c2-schema`); the export worker now
  started on every install, a larger download for a library-only install (LD1 item 4); the detector list of a
  project no longer showing models outside its allowed set (plan 22 section 4.8).
- **Owns:** `CHANGELOG.md`, `frontend/CHANGELOG.md`, `docs/releases/upgrade_0.7.0_to_0.8.0.md`, new
  `docs/releases/v0.8.0.md`, `docs/releases/RELEASE_CHECKLIST.md` (only if a step changed), `VERSION` (0.8.0),
  `docs/VISION_AND_GOALS.md` (the 0.8.0 section says what shipped, including the TensorRT executor), the `Status:` lines
  of `docs/design/v080_rust/*.md` (one final pass, replacing Q10's wave-0 lines, which the round made stale), the
  status lines of `docs/design/deployment_profiles_plan.md` (its lane 12 is moot: no model weights are published
  since `2e34934ae5`) and `docs/design/db_test_speed_plan.md`, and new `docs-site/docs/deployment/windows-wsl.mdx`
  with its sidebar line (deployment plan lane 11: written from the laptop run of step C2, plan 21).
- **Work:** the sentences every lane handed back, written once under the Keep a Changelog headings; `[Unreleased]`
  becomes `[0.8.0] - <date>` in both changelogs; one `Changed` heading, not two; every breaking change and every
  retired setting in the upgrade notes; the release notes in plain words. Then `scripts/release/preflight.sh --version
  0.8.0` (it checks `VERSION`, both changelog sections and runs both hook stages and the contracts check).
- **Read first and cite:** https://keepachangelog.com/en/1.1.0/.
- **Checks:** `scripts/release/preflight.sh --version 0.8.0`; `check_docs_vs_code.py` on the touched pages.

### Q10 Plan status headers [`v8-plan-headers`] — merged

Set the wave-0 `Status:` lines of the v080 plans. The final pass is Q9's.

### Q11 Older design plans: status, lifecycle and stale references [`v8-plan-lifecycle`] — merged

Checked the older `docs/design/*.md` plans and the stale references. The five duplicate and dead-code items it
reported were done by lane `v8-q11-dups` (`ebf4323ea0`). The open plan lanes it found (the database commit tier,
the laptop page, the ONNX assets) are traced in plan 21 section 2.8.

**OQ9, answered 14 Dec 2026** ("delete only if outdated; keep any whose techniques are still in the code or worth
reviewing"). Checked against the code at `430cd60681`: Triton is gone from the product (`CHANGELOG.md` 0.8.0
"Removed": Triton, the TensorRT engine builds, the Triton model-server path; no Triton service in
`docker-compose.yml`). `cluster_search_makemodel_plan.md` stays (cited by the research tracker #346).

| Plan | Techniques and where they are now | Verdict |
|---|---|---|
| `docs/design/gpu_decode_plan.md` (#217) | Decode once on the GPU and every branch reads the resident frame (`engine/crates/gpu_frame/src/nvjpeg.rs`, `engine/crates/frame_engine/src/photo/`; rule "Decode once" in `docs-site/docs/architecture/frame-engine-and-ingest.mdx`); the size gate survives as `OP_FRAME_ENGINE_MIN_MEGAPIXELS` (`engine/crates/frame_engine/src/settings.rs`, default 0); EXIF orientation applied on the card (`engine/crates/frame_engine/src/kernels.rs`); resizing from the original, never cascading (measured destructive in its section 6.5). Its sections 5 and 6 (decoder cost, decoder coverage and correctness hazards: EXIF, ICC, chroma upsampling; the resize-chain measurement) exist nowhere else, and the chroma upsampling of nvJPEG against libjpeg is a check still worth running on the engine | **keep** as the research record of the decode-once technique. Status line: "research record: the measurements behind the native engine's decode-once design; sections 9 and 10 describe the retired Triton implementation" |
| `docs/design/triton_pipeline_optimization_plan.md` (#40) | Its live ideas (crops cut once from the original at model size, uint8 inputs, decode once, resident crops) are in the Rust engine and described in their current form in the frame-engine page and kept as research in `gpu_decode_plan.md`; its section 7 gates live in `scripts/bench/parity_gates.json` and `docs/PERFORMANCE.md` "Wave 0 parity and FP16 gates"; its section 11 log is in `docs/PERFORMANCE.md`; waves 8 and 10 moved to `docs/design/v070_rebuild/10_v080_platform_breadth.md`; the rest is Triton-only (BLS models, ensembles, server flags, warm-up, TensorRT rebuilds) | **delete** after the repoints below |
| `docs/design/sp_gpu_prep_concurrency.md` (#392) | C1, the byte-budget admission, is in the Rust engine (`engine/crates/gpu_frame/src/budget.rs` device cap and fair admission, `engine/crates/frame_engine/src/lane_budget.rs`; "failures are values, not CPU fallbacks" in the frame-engine page); C4's GPU JPEG encode exists (`engine/crates/gpu_frame/src/nvjpeg/encoder.rs`); MPS is issue #507 (plan 21 C8); C2, C3, C5 were Python-worker and Triton specifics. The diagnosis (silent CPU fallbacks under GPU memory pressure) and its numbers are in `docs/research/v070_measurement_log.md` (SP0.7.1) and `docs/benchmarks/v070/sp0/gpu_prep_concurrency_matrix.md` | **delete** after the repoints below |

### Q11b Old plans of OQ9: repoints, two deletes, one status line [`v8-plan-oq9`] (Sonnet, effort low; wave 1, 2 h)

- **Owns:** the citations below, `docs/design/README.md` (the index rows), the two deleted files, the status line of
  `docs/design/gpu_decode_plan.md`.
- **Repoints** (re-find each by text; line numbers from `430cd60681`):
  - `scripts/bench/parity_gates.json` `"source"`: cite only `docs/PERFORMANCE.md "Wave 0 parity and FP16 gates"` (the
    reader `scripts/native_parity/_common.py` checks only that it is a string; the lane confirms no code compares it).
  - `docs/PERFORMANCE.md`: the status-header link (about line 9) removed; the "Wave 0 of the Triton pipeline plan"
    mentions (about 386, 487, 719) reworded without the path; the P-box and P-item definitions the "Wave 0 parity and
    FP16 gates" section takes from the plan's section 7 (about 978, 1010) written inline there.
  - `docs/WHITEPAPER.md` (about 82, 127, 135): the concurrency review's findings cited from
    `docs/research/v070_measurement_log.md` (SP0.7.1; the "fell back 0 to 2.8 percent on fresh stacks" number moved
    there first if absent) and `docs/benchmarks/v070/sp0/gpu_prep_concurrency_matrix.md`.
  - `docs/reviews/sp_fixes_review.md` (about 5), `docs/benchmarks/v070/sp0/gpu_prep_concurrency_matrix.md` (about 50),
    `docs/research/triton_deep_research_2026-09.md` (line 1), `docs/design/gpu_decode_plan.md` (its link to the Triton
    plan), `docs/design/v070_rebuild/06_b5_overview.md` (the "source of the thresholds" line points to
    `docs/PERFORMANCE.md`): the path removed or repointed.
  - Historical records (`CHANGELOG.md` 0.7.0 entries, `docs/design/code_cleanup_plan.md`, `docs/design/v070_rebuild/**`
    other than the line above): left as written; a link that would break becomes the plan's name in plain text.
- **Checks:** `scripts/docs/check_docs_vs_code.py` (every link resolves), `rg -n "triton_pipeline_optimization_plan|sp_gpu_prep_concurrency"`
  returns only plain-text names in historical records; hooks on touched files.
- **Done when:** both files are deleted, no link breaks, `gpu_decode_plan.md` carries the status line above.

### LD1 Install, deploy and jobs details [`v8-ld-install`] (Sonnet, effort medium; wave 1, 3 h)

First lane of the installer chain (plan 23 section 4: LD1, F17b, then plan 25's E4b and E4a, then DS1 and Q8b); it
starts after the layout lane (plan 26) has merged.

- **Owns:** `openprocessor` (`cmd_start`), `scripts/lib/cli_core.sh`, `setup-openprocessor.sh` (one shared clear
  helper beside `state_clear_upgrade`), `deploy/helm/openprocessor/templates/frame-engine.yaml` (only if a change is
  needed), `deploy/helm/README.md`, `docs-site/docs/operations/frame-engine.mdx`,
  `docs-site/docs/deployment/kubernetes.mdx`, the installer and helm tests they need, a jobs test under
  `tests/config/`.
- **Items:**
  1. `./openprocessor start` after an upgrade run with `--no-start` clears the upgrade record
     (`upgrade_from_version`, `upgrade_from_image_tag`, `upgrade_backup` in `.install/state.json`) once db-migrate and
     the health check pass, the same rule as `setup-openprocessor.sh`'s call of `state_clear_upgrade`. Red first in
     `tests/installer/` (the record stays today).
  2. Engine restart back-off under Kubernetes: the record lives at `RECORD_PATH = /tmp/op-frame-engine-restart.json`
     (`engine/crates/frame_engine/src/restart.rs`), so a restarted container starts with no record and the kubelet's
     CrashLoopBackOff is the only back-off (decided 12 Dec: no stacked back-off). A helm test asserts no `emptyDir` or
     volume is mounted at `/tmp` of the frame engine; the docs say which back-off applies where.
  3. Library scan bound: the three `library-scan-worker` slots (`-c 3`) and the exclusive groups
     (`library_metadata_scan`, `library_source_scan`, `bulk_ingest`) hold one library to one job per group. A test pins
     that bound (`src/config/job_kinds/`) and the operations docs say it. **No new cap**: a planner decision (the old
     list asked for a per-library cap; the groups already bound it), reported to the owner in plan 21.
  4. **Decided (owner, 15 Dec 2026: plan 22 PD-Q2 answered (b)):** every install with the `core` tier, on **every
     footprint and layout** (`tiny` and `small` included), also gets the compose profile `export`, so
     `model-export-worker` runs and a person can add their own detector on a library-only install and on the
     smallest home install. One line in the profiles loop of `setup-openprocessor.sh` (it maps `trainer` to
     `training` today and no tier to `export`), the same on upgrade, red first in `tests/installer/` (a
     `core,cropwright,render` plan has no `export` profile today; cases for `standard`, `small` and `tiny`). The
     lane reads the footprint table (`scripts/lib/footprint.sh`) and gives the worker the home footprints' memory
     limit if the table has one for workers, and says in its report what it found. The code side of the footprint
     refusal is PD1's (plan 22). Handed on: the tier table of `INSTALLATION.md` to Q8b, the upgrade-note sentence
     (a larger download) to Q9.
- **Read first and cite:** Kubernetes pod lifecycle docs ("Container restart policy", CrashLoopBackOff,
  https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/); Docker Compose profiles
  (https://docs.docker.com/compose/how-tos/profiles/).
- **Light checks:** `bash -n`, shellcheck, shfmt on touched scripts; touched installer tests; `helm lint` through
  `scripts/deploy/validate_helm_chart.sh`.
- **Done when:** each item's red test is green and the docs check is clean on the two pages.
- **Pending wave run:** `py-offline` (installer, helm and jobs tests), `acceptance-upgrade` and `install-trt` (round
  R); the `--no-start` upgrade row in C6.

### LD2 Dependencies: onnx, orjson, rawpy [`v8-ld-deps`] (Sonnet, effort medium; wave 1, merged first, 2 h)

Starts after the layout lane (plan 26), which moves the requirements files into `requirements/`: the files below
are named by their old paths and plan 26's table gives the new ones.

- **Owns:** `requirements.txt`, `requirements-test.txt`, `requirements-export.txt`, `requirements-ml.txt`,
  `.github/dependabot.yml`, `scripts/release/pip-audit-allowlist.txt`, the code that imports `orjson` if it is
  replaced [U].
- **Owner rule (14 Dec 2026):** upgrade or replace first; allowlist only when no fixed version can be used, with the
  reason.
- **Items:**
  1. **onnx** (1.21.0, six advisories, fixed in 1.22.0). The export image is built **on top of** the runtime and ML
     sets and fails when any of their packages changes (`Dockerfile`: `FROM builder-ml AS builder-export`,
     `pip install -c /tmp/ml.freeze -r requirements-export.txt`), and `nvidia-modelopt[onnx]==0.48.0` requires
     `onnx~=1.21.0`. So onnx cannot move alone. Read nvidia-modelopt's release notes: if a release allows onnx 1.22 or
     later, upgrade both together (the export image and the engine builds run in the round: tiers `py-export`,
     `install-trt`, `native-parity-real`). If none does, keep the six allowlist lines with this reason.
     **modelopt does not leave with the DeepStream tier** (corrected by the second review): the comment in
     `requirements-export.txt` says it serves only that tier, but the TensorRT engine builds import it
     (`export/trt/backend.py` `modelopt.onnx.autocast.convert_to_mixed_precision`, `export/trt/streaming_reference.py`)
     and so does the PE INT8 path (`export/pe_quantize.py`) [E]. The lane corrects that comment and the same reason
     in `requirements.txt`; nothing removes modelopt in this round, and card DS1 (plan 23) deletes only
     `export/video_quantize.py`.
  2. **orjson** (3.13.0, four advisories). Check PyPI for a fixed release; if one exists, upgrade. If none: read each
     advisory; if it touches a code path we use, replace `orjson` (FastAPI's default JSON response or the stdlib); if
     not, keep the four lines with the advisory read and the reason.
  3. The `rawpy` pin for plan 23 card F2 (plan 08 section 4.11). (`pyarrow` and `polars` are already pinned.)
- **Read first and cite:** each package's release notes and advisory pages; pip-audit docs (`--ignore-vuln`).
- **Light checks:** `scripts/dev/audit_advisories.sh pip` (network, light), the touched tests that import the changed
  packages (`tests/test_requirements_contract.py`, `tests/test_dependency_manifest.py`); hooks on touched files. The
  coordinator installs the new pins into the shared `.venv` at merge.
- **Done when:** each allowlist line left carries the advisory read and the reason; the two requirements tests are
  green.
- **Pending wave run:** `py-offline`, `py-image` and, if a pin of the export image moved, `py-export` and
  `install-trt` (round R).

### LD3 Phone screenshot references out of git, and phone hint kinds [`v8-ld-phone-refs`] (Sonnet, effort medium; wave 1, 3 h)

- **Owner rule (14 Dec 2026):** the 620 reference PNGs (200 iOS in `phone/ios/screens/reference/iPhone-17/`, 420
  Android under `phone/android/app/src/screenshotTestDefaultDebug/reference/`, about 62 MB) leave git; they are kept as
  a test input on this host and on the Mac; only a checksum list is committed.
- **Owns:** the reference folders (`git rm --cached` plus `.gitignore` lines), new `phone/ios/screens/reference.sha256`
  and `phone/android/screens_reference.sha256`, `scripts/dev/compare_screens.py` (reads the references from an input
  path, checks the checksum list first, fails closed on a missing or changed file), `phone/ios/scripts/screens.sh`,
  `phone/ios/scripts/test.sh`, `phone/android/scripts/screens.sh`, `phone/android/scripts/test.sh`,
  `scripts/test/test_inputs.env.example` (new names `OP_PHONE_REFS_IOS`, `OP_PHONE_REFS_ANDROID`),
  `scripts/test/lib/round_mac.sh` and the preflight's input check in `scripts/test/lib/round_preflight.sh`,
  `tests/scripts/test_compare_screens.py`.
- **Android path:** if the screenshot plugin can read references from another directory (its docs), use that. If not,
  the script copies the references from the input path into the git-ignored
  `phone/android/app/src/screenshotTestDefaultDebug/reference/` before the gradle task, after checking the checksums,
  and removes them after. The lane does not stop on this point.
- **Second item:** phone hint kinds. The server already drops hints the library's privacy switches forbid
  (`src/services/phone/hints.py`, `src/domain/phone_hint_kinds.py`). The lane checks whether the phone apps still read
  and send a kind the server would drop; if so, the served config names the allowed kinds and the phone core skips the
  others (Kotlin tests on Linux; Swift tests in the Mac run).
- **Read first and cite:** the Android Compose screenshot testing docs; git docs for `rm --cached`.
- **Red first:** `compare_screens.py` with one reference byte changed fails on the checksum; with the input path unset it
  fails with the variable's name.
- **Note:** the PNGs stay in history (no rewrite); the coordinator copies them to the test inputs folder before the
  `git rm` merges.
- **Light checks:** `tests/scripts/test_compare_screens.py`, `bash -n` and shellcheck on the touched scripts, the
  Kotlin unit tests of a touched phone core file through the Linux `phone/android/scripts/test.sh` (no device).
- **Done when:** `git ls-files` lists no reference PNG, the two checksum lists cover all 620 files, and the compare
  script fails closed on each planted case.
- **Pending wave run:** `py-offline`; the Mac tiers `ios-screens` and `android-screens` with the two inputs set
  (round R, track `mac`).

### LD4 Test-integrity details and issue #513 [`v8-ld-ledger`] (Sonnet, effort medium; wave 1, 3 to 4 h)

- **Owns:** `tests/parity/ledger/**`, `scripts/codegen/check_parity_ledger.py` and its test, the e2e ledger scope, the
  files #513's two items need.
- **Items:** the 64 unread (commit, file) groups of removed tests (G-H5): each read and given a ledger row (kept, moved
  to, or deleted because); a **whole-repo completeness mode** of the checker (every removed test in history since the
  ledger's start has a row), which Q1's review table names as the whole-repo equivalent of the staged-diff hook; the
  checker covers `frontend/e2e/` too (red first: a removed e2e test without a row fails); #513: OS-8 is obsolete (comment
  and close), FE-6 (the pager's memory over a long scroll: a stubbed e2e measurement with a bar, pending wave), T-6
  (the first-come-first-served test's timing made deterministic on a fake clock, red first).
- **Read first and cite:** `git log --diff-filter=D` docs; Playwright's CDP performance metrics docs for FE-6.
- **Light checks:** the checker, its test (`tests/codegen/test_check_parity_ledger.py`), the touched offline tests.
- **Done when:** the whole-repo mode passes on the tree with no unread group left, and the T-6 test is deterministic
  (run 20 times in the lane, same result).
- **Pending wave run:** `py-offline`; the FE-6 measurement in `fe-e2e` (round R).

### LD5 Benchmark tooling owed [`v8-bench-prep`] (Sonnet, effort low; wave 2, 1 to 2 h)

The nsys script (`scripts/bench/nsys_photo.py`) and the set-P entry of the Immich kit are already merged (lane
`v8-bench-ready`). What remains:

- **Owns:** `scripts/bench/stage_cost.py` and its test `tests/bench/test_stage_cost.py`; any public-set entry the comparison kit still lacks [U: the lane
  re-reads the benchmark runbook's owed list against `git log` of `scripts/bench/` and names what is left].
- **Item:** `stage_cost.py` tags suffixed per round (they collided with retired slugs, 409 `slug_retired`), red first.
- **Light checks:** touched pytest files.

### LD6 A real catalog VLM in the acceptance run (issue #498) [`v8-ld-vlm-live`] (Sonnet, effort medium; wave 1, 3 h)

Today `OP_R3_VLM_ID` only switches the VLM and checks health (`acceptance_phases.sh` `vlm_switch`, after the other
phases); the labeling phase uses the `env` endpoint and the loop phase is a dry run. #498 asks for labeling and an assist
loop with a real catalog VLM, with states, budgets and the lock rule recorded.

- **Owns:** `scripts/release/acceptance_run.sh` (a `--vlm-live <catalog id>` option), a new phase file
  `scripts/release/acceptance_phases_vlm.sh` (phase `vlm_live`), `scripts/test/lib/round_install.sh`
  (`_acceptance_flags` passes `--vlm-live` from `OP_R3_VLM_ID`), `tests/release/test_acceptance_run.py` and
  `tests/release/test_acceptance_library_phases.py` (registration, optional unless the flag is set).
- **The phase:** `openprocessor vlm use <id>`; activate it for the project; the labeling calls of `ph_vlm_label` on that
  endpoint over a few public COCO items; a real loop (`POST /curation/projects/{project}/assist/loops`) with a small
  budget (a short proof: tens of crops, minutes), followed to its end state; asserts the budget stop, the recorded
  states, and that an item a person labelled first is unchanged (lock rule). Evidence lines in the report. The
  existing `--vlm-switch-id` flag and its `vlm_switch` phase stay; `_acceptance_flags` passes both from
  `OP_R3_VLM_ID`.
- **Read first and cite:** the catalog (`examples/vlm/catalog.tsv`) and `scripts/lib/vlm_switch.sh`.
- **Red first:** the phase is registered and refused without its flag; the dry-run parse of its commands.
- **Light checks:** `bash -n`, shellcheck, the two release tests.
- **Pending wave run:** the `acceptance` tier with `OP_R3_VLM_ID` set (step R); #498 closes from that evidence only.

## 4. What this plan does not do

- No history rewrite (the phone PNGs stay in history).
- No new kernel, no new service.
- The plan-18 fix lanes after measurement start only from M1 and M2 evidence, in the benchmark phase.
- Docker image and volume deletes, and host cleanup outside the repo, stay with the owner.
