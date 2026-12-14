# Plan 24: repo quality for 0.8.0 (database queries, dead code and baselines, whole-repo hooks, docs for users and developers, the little details)

Status: **plan only; nothing here is built.** Written 14 Dec 2026 on `int/v080` at `7df2d2306e` from the owner's
additions of 14 Dec 2026 to the last round of 0.8.0. Master plan, order and traceability:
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
- **Left:** (a) 121 `tests/db/test_*.py` files contain `EXPLAIN` and do not import `_site_plan`; 101 of them define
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
with `--all-files`, skipping the hooks other tiers cover (`covered_hooks`).

### 2.4 Docs

`CONTRIBUTING.md` documents the `.venv` (CPU torch, `requirements-test.txt`), the offline suite and the Rust toolchain
pin; the frontend setup is one sentence ("Frontend hooks also need `npm ci`"); there is no rustup install step.
`CHANGELOG.md` has `## [Unreleased]` with Added, Changed (twice), Removed, Fixed, Security and Upgrade notes;
`docs/releases/upgrade_0.7.0_to_0.8.0.md` exists; no `docs/releases/v0.8.0.md`; `VERSION` reads 0.7.0. Plan status
headers in `docs/design/v080_rust/` say "plan only" while their cards are merged (list in card Q10).
`docs/FACE_RECOGNITION_IMPLEMENTATION.md` is still linked from `README.md`, `docs/README.md` and one design note.

## 3. Lanes

Wave numbers are those of plan 21 section 5. "Owns" lists the only files the lane may change.

### Q1 Whole-repo hooks [`v8-hooks-whole-repo`] (Sonnet, effort high; wave 1)

Owner (14 Dec 2026, binding): the hooks do their job on the **whole** repo, not only changed files; `--all-files` and the
pre-push stage are green on the merged tree before the test round and again before the tag; no hook silently skips
or passes on zero files; frontend, Rust and Python hooks are all in that run; a slow hook is fixed (scoped or cached),
never dropped; CI runs the same whole-repo set.

- **Owns:** `.pre-commit-config.yaml`; `.github/workflows/ci.yml` (the hooks job and a new pre-push-stage step);
  `scripts/test/lib/round_host.sh` (`tier_precommit` only); `scripts/codegen/check_noqa_ratchet.py` (extended to count
  `# type: ignore` against a new `scripts/codegen/baselines/type_ignore.txt`, one checker for both markers, not a
  copy); new `tests/codegen/test_hook_config.py`; the frontend lint config for suppressions
  (`frontend/eslint.config.js`).
- **Design [P]:**
  1. Add the documented meta hooks `check-hooks-apply` (every hook matches at least one file in the repo) and
     `check-useless-excludes` (every `exclude` matches something) from `repo: meta`.
  2. Review all 101 hooks: for each, `files`, `exclude`, `types`, `pass_filenames`, `always_run`, `stages`, and what a
     whole-repo run checks. The review table goes in the lane's report. A `pass_filenames: false` hook must either
     declare `files` (so a commit that touches none of them skips it, and `--all-files` runs it) or be `always_run`
     with a comment saying why. A path-scoped hook still runs on every matching file under `--all-files`.
  3. Guard test `tests/codegen/test_hook_config.py`: parses the config and fails when a `pass_filenames: false` hook has
     neither `files` nor `always_run`; when a hook id in the CI `SKIP` list is not run by another CI job; when a hook in
     `covered_hooks` of the round is not named by a tier's `hooks` key in `scripts/test/tiers.toml`; when a `manual`
     hook is not run by a named CI job or round tier (the Swift hooks: the Mac tiers and `phone-ios.yml` [U]).
  4. CI: the hooks job also runs `pre-commit run --all-files --hook-stage pre-push` (with the same `SKIP` of hooks run
     elsewhere), so CI checks what a push checks.
  5. Suppression ratchets with written reasons: `# type: ignore` counted per file (baseline written once, only
     shrinks); in the frontend, ESLint's `linterOptions.reportUnusedDisableDirectives: "error"` and the
     `@eslint-community/eslint-comments/require-description` rule if the plugin is already a dependency [U: else the
     ratchet is a count in `check_frontend_complexity.py`'s style, not a new dependency]. Rust suppressions are card Q5's.
  6. Slow hooks: the lane cannot run `--all-files` (lane rule). The coordinator's gate G0 (plan 21) runs both stages
     with `--verbose` and records each hook's duration; any hook over 120 s goes back to this lane as code work
     (scope it, cache it like the mypy cache, or move it to a tier that runs once), never dropped.
- **Read first and cite:** pre-commit docs (https://pre-commit.com/#meta-hooks, "Confining hooks to run at certain
  stages", `--hook-stage`, `pass_filenames`, `always_run`); ESLint `linterOptions` docs; GitHub Actions caching docs.
- **Red first:** the guard test fails on today's config for at least the missing meta hooks and the CI pre-push gap;
  `check-hooks-apply` names any hook that applies to no file (each is fixed or removed with a reason in the report).
- **Light checks:** the guard test, actionlint, yamllint on touched files, `pre-commit validate-config`, hooks on
  touched files.
- **Done when:** the guard is green; the review table is in the report; the gate G0 timings are green or each slow
  hook has a follow-up commit.

### Q2a, Q2b, Q2c Database plan tests onto the one helper [`v8-db-plan-port-a`, `-b`, `-c`] (Sonnet, effort medium; wave 1, three lanes in parallel)

- **Owns:** the `tests/db/test_*.py` files that contain `EXPLAIN` and do not import `_site_plan`, split by file name:
  Q2a `test_[a-f]*.py`, Q2b `test_[g-p]*.py`, Q2c `test_[q-z]*.py`. Full list:
  `comm -23 <(rg -l EXPLAIN tests/db/test_*.py | sort) <(rg -l _site_plan tests/db/test_*.py | sort)`.
  No helper module (`_site_plan.py`, `_app_plan.py`) is changed; a missing helper function is reported, not written.
- **Names:** `tests/db/_site_plan.py` `record`, `captured`, `check`, `run`, `run_real`; `tests/db/_app_plan.py`
  `app_explain`, `COVERAGE_SINK`.
- **Rule:** the assertion of each test stays the same or gets stricter (the named index used, no sequential scan of a
  large table, no JIT); the collected test ids stay the same (`pytest --collect-only -q` before and after, compared in
  the report).
- **Read first:** `tests/db/_site_plan.py` docstring and three files already ported (named in the lane report).
- **Light checks:** ruff, mypy on touched files; collection before and after.
- **Pending wave run:** the DB tier.

### Q2d The plan-helper guard [`v8-db-plan-guard`] (Haiku, effort low; wave 2, after Q2a to Q2c merge)

- **Owns:** `scripts/codegen/check_plan_coverage.py` (a second rule: a `tests/db/test_*.py` file that runs `EXPLAIN`
  imports `_site_plan`), its test, its baseline (empty).
- **Red first:** a planted file with a local `_explain` helper fails the rule.

### Q3a, Q3b, Q3c Python baselines toward zero, by directory [`v8-q-py-services`, `v8-q-py-core`, `v8-q-py-scripts`] (Sonnet, effort medium; wave 2, after the feature lanes merge)

Split by **source directory**, so no two lanes edit one source file. The baseline files are regenerated by each
checker at merge by the coordinator (they only shrink).

- **Q3a owns:** `src/services/**`, `src/routers/**`, `src/core/**`, `src/app/**`.
- **Q3b owns:** `src/db/**`, `src/tasks/**`, `src/clients/**`, `src/config/**`, `src/domain/**`, `src/utils/**`,
  `src/schemas/**`.
- **Q3c owns:** `scripts/**` (Python), `export/**`, `docker/**` Python files.
- **Work, per entry in its directories:** `broad_except` (catch the specific exceptions the call raises, per the
  library's docs; a broad catch stays only at a process boundary with a reason); `noqa` (fix the rule or keep with a
  reason); `type: ignore` (fix the type; keep only with an error code and a reason); `process_state` (a lazy singleton
  whose value never changes becomes `functools.cache`, per code_cleanup plan L9; per-process state keeps its reason);
  `rls_leakproof` (Q3b: read each function; marking a function `LEAKPROOF` needs a migration and the database owner,
  so the lane lists which can be and leaves the rest with reasons; a migration only if the owner's yes is in plan 21);
  `sql_layer` (Q3b: the two allow-listed sites keep their reasons or move); vulture whitelist names and the
  unreferenced allowlist entries in its directories: each proven used (a dynamic reader named) or deleted.
- **Red first:** for each behaviour change (a narrowed except), a test that the specific error still maps to the same
  answer and an unrelated error is no longer swallowed.
- **Light checks:** touched pytest files, ruff, mypy, the ratchet checkers, hooks on touched files.
- **Done when:** each baseline line for its directories is gone or carries a re-read reason; the report gives the
  counts before and after.

### Q3d Test-suite ratchets toward zero [`v8-q-tests`] (Sonnet, effort medium; wave 2)

- **Owns:** `tests/**` except `tests/db/**` (Q2) and the files the feature lanes created this round.
- **Work:** `test_assertions.txt` (102 tests without a real assertion: add the assertion that would fail if the code
  were wrong, or delete the test with a reason); `test_skips.txt` (79 entries, 121 skips: each skip either runs in a
  named tier or is deleted; `importorskip` of a test requirement becomes an import, as `93410d4e35` did for torch and
  rapidfuzz); `# type: ignore` in tests: the 20 files with the most first [U: listed by count in the report], the rest
  stay ratcheted.
- **Rule:** a test is never bent around a bug; an assertion that fails on the current code is a red for a fix lane.
- **Light checks:** touched pytest files (offline ones only), ruff, mypy, the two ratchet checkers.

### Q4 Frontend suppressions and duplicates [`v8-q-frontend`] (Sonnet, effort medium; wave 2, after F11, F12 and PD3 merge)

- **Owns:** `frontend/src/**` files that carry an `eslint-disable` or `svelte-ignore`, `frontend/knip.json`,
  `frontend/src/lib/datasetStats.ts` and `frontend/src/lib/format/count.ts` (one count formatter, code_cleanup L6:
  a missing count is not zero).
- **Work:** each `eslint-disable` (92) and `svelte-ignore` (70) fixed or given a description; the `knip.json` ignores
  re-checked (each needed or removed); the two local `fmt` copies use `formatCount`.
- **Read first and cite:** Svelte accessibility warnings docs (https://svelte.dev/docs/svelte/compiler-warnings);
  typescript-eslint rule pages for each disabled rule.
- **Light checks:** `npm run check`, lint, vitest on touched files, knip hooks.

### Q5 Rust suppressions and dependency trims [`v8-q-rust`] (Sonnet, effort medium; wave 2, after F1, F2 and PD1 merge)

- **Owns:** `engine/Cargo.toml` (`[workspace.lints]`, `[workspace.metadata.cargo-shear]`), the 16 non-bindgen
  `#[allow(` sites, `engine/crates/op_db/Cargo.toml` (`serde_json` if unused), `engine/crates/frame_engine/Cargo.toml`
  `[build-dependencies]` `prost-types` (only if unused), `engine/crates/op_api/src/middleware/maintenance.rs` (the
  `#[expect(dead_code)]` field: read it or delete it), `engine/deny.toml` (the one ignore keeps its reason or goes).
- **Design:** the documented Clippy lints `allow_attributes` and `allow_attributes_without_reason` in
  `[workspace.lints.clippy]`, so every suppression is an `#[expect(..., reason = "...")]`; the bindgen file keeps a
  module-level allow with its reason.
- **Read first and cite:** Clippy lint list (https://rust-lang.github.io/rust-clippy/master/), the Cargo `[lints]`
  table docs, cargo-shear README.
- **Light checks:** clippy and tests of the touched crates through `scripts/dev/native_cargo.sh`, `cargo deny check`,
  `cargo shear`.

### Q6 Unused schema and code paths [`v8-q-unused-schema`] (Opus, effort high; wave 2, after F7, F10 and PD2 merge)

- **Owns:** a new migration (next free revision) for drops, `src/db/models/**` entries it drops,
  `src/db/table_use.py`, `engine/crates/op_db/schema/head.sql` (regenerated), the test registries a drop touches
  (`tests/db/_schema_head.py`, `tests/db/_storage_plan.py`, `tests/curation/cross_project_leak/_pg_rows.py`,
  `src/services/erasure/catalogue.py`).
- **Work:** for every table and column in `head.sql`, find a writer and a reader in `src/` and `engine/` (start from
  `src/db/table_use.py`); list those with none; drop each in one migration with a downgrade, unless it is kept for a
  named later feature (then a reason in `table_use.py`). Vehicle following's tables are used after F10. No shim, no
  "kept for compatibility" column: upgrades from 0.7.0 go through the migration.
- **Red first:** a table-use guard test that fails on a table with no reader (extend the existing `table_use`
  test [U: named by the lane]).
- **Pending wave run:** migration up and down on the DB tier; `acceptance --upgrade-from v0.7.0`.

### Q7 Developer docs: a fresh clone sets up from the docs alone [`v8-docs-dev`] (Sonnet, effort medium; wave 1)

- **Owns:** `CONTRIBUTING.md`, `CLAUDE.md`, the docs-site developer setup page [U: found under
  `docs-site/docs/developer-guide/`].
- **Work:** one "Set up a development checkout" section in order: system packages, Python `.venv` (CPU torch and
  `requirements-test.txt`, as today), `npm ci` in `frontend/` and `docs-site/`, the Rust toolchain from
  `engine/rust-toolchain.toml` through rustup (install command from rustup's docs), the cargo tools
  (`cargo-deny`, `cargo-shear` pins), `pre-commit install`, the offline suite command, the native tier, and the round
  (`scripts/test/round.sh --help`). Every command copied from the code (`Makefile`, `scripts/test/tiers.toml`, the
  hooks), not from memory.
- **Read first and cite:** rustup installation docs, npm `ci` docs, the pytest-xdist docs for the offline command.
- **Checks:** `scripts/docs/check_docs_vs_code.py --only` each page; naming-leak scan.
- **Proof owed to the gate:** the coordinator's fresh-clone check (plan 21 gate G0) follows these pages literally.

### Q8 User docs, CLI help and error messages [`v8-docs-users`] (Sonnet, effort medium; wave 2, after the feature lanes and LD1 merge)

- **Owns:** `README.md`, `INSTALLATION.md`, `docs/ARCHITECTURE.md`, `docs/CURATION.md`, `docs-site/docs/**` pages not
  owned this round by a feature lane (F6 RAW pages, F7 `guides/projects.mdx`, F10 `guides/following.mdx`, PD4
  `guides/your-own-detector.mdx`), the `--help` texts and error messages of `openprocessor` and `scripts/lib/cli_*.sh`.
- **Work:** every page read against the code (routes in `contracts/`, `OP_*` variables read by code, screens that
  exist); `check_docs_vs_code.py` on the whole tree; every CLI subcommand's help and each `die`/error message plain and
  correct (names the setting or command to use); the services table of `CLAUDE.md` against `docker-compose.yml`.
- **Red first:** a test per CLI help change (`tests/installer/` [U: the lane names the existing CLI help test]).
- **Checks:** `scripts/docs/check_docs_vs_code.py` (whole tree; it is light), the installer tests of touched commands,
  naming-leak scan.

### Q9 Release notes, CHANGELOG and upgrade notes [`v8-release-notes`] (Sonnet, effort medium; close-out, after the last fix lane)

- **Owns:** `CHANGELOG.md`, `docs/releases/upgrade_0.7.0_to_0.8.0.md`, new `docs/releases/v0.8.0.md`,
  `docs/releases/RELEASE_CHECKLIST.md` (only if a step changed), `VERSION` (0.8.0, in the tag commit).
- **Work:** the sentences every lane handed back, written once under the Keep a Changelog headings; the
  `[Unreleased]` section becomes `[0.8.0] - <date>` in the tag commit; one `Changed` heading, not two; every breaking
  change and every retired setting in the upgrade notes; the release notes in plain words for users.
- **Read first and cite:** https://keepachangelog.com/en/1.1.0/.
- **Checks:** the CI changelog rules run locally [U: the lane names the script the `changelog` job runs];
  `check_docs_vs_code.py` on the touched pages.

### Q10 Plan status headers [`v8-plan-headers`] (Haiku, effort low; wave 0)

- **Owns:** the `Status:` line (and nothing else) of `docs/design/v080_rust/{00,05,06,06b,07,08,09,10,12,13,14,15,15b,16,17,18,19}*.md`
  and `plate_names_rename_plan.md`; a new `Status:` line in `11_build_test_once_plan.md` and `20_test_integrity_plan.md`.
- **Text per file (facts from `git log --merges int/v080`):** "Built: <lanes merged>. Open: <cards still open, with
  where they are planned (plan 21, 22, 23 or 24)>." Open items at `7df2d2306e`: 00 (the release: plans 21 to 24);
  07 (L6 after the video gate; live rows E1 to E6); 08 (R2, R3, R4, S1, S2, M1); 13 (VC10 is plan 22); 14 (TK8b, TK9);
  15 (PV6, PV9's Following, PV7's following half: plan 23 F10 and F11); 17 (CQ15: plan 23 F7); 20 (the full round,
  plan 21); the others are built, with their measurement rows in plan 21's close-out.
- **Checks:** `check_docs_vs_code.py --only` each file.

### Q11 Older design plans: status, lifecycle and stale references [`v8-plan-lifecycle`] (Sonnet, effort medium; wave 0)

- **Owns:** the `docs/design/*.md` plans whose header says open or partly done: `code_cleanup_plan`,
  `db_test_speed_plan`, `deployment_profiles_plan`, `storage_layout_plan`, `release_acceptance_plan`,
  `sp_gpu_prep_concurrency`, `triton_pipeline_optimization_plan`, `phone_approve_connect_plan`,
  `cluster_search_makemodel_plan`, `colour_naming_v2_plan`, `plate_reading_plan`, `phone_async_ingest_plan`,
  `large_photo_decode_plan`, `gpu_decode_plan`, `changed_file_same_photo_plan`, `memory_from_selection_plan`; `docs/design/README.md`;
  `docs/FACE_RECOGNITION_IMPLEMENTATION.md` and its three links; `docs/design/v080_rust/02_sources.md` (the deleted
  `scrfd_pipeline_check.py` line).
- **Work:** for each plan, check every open step against the code (`git log`, `rg`) and set the header to the truth.
  A finished plan is deleted per the lifecycle rule in `docs/design/README.md` after its lasting knowledge moves to a
  reference doc, **except** the four plans code_cleanup L7 says to ask about (owner question in plan 21). A step that is
  still valid code work is **not coded here**: it is listed in the report with file and size, and the coordinator adds
  it to the wave 2 little-details lanes (plan 21 keeps the list). code_cleanup L5 to L10 are checked the same way.
- **Checks:** `check_docs_vs_code.py` on touched pages; `scripts/codegen/check_cited_paths.py`.

### LD1 Install, deploy and jobs details [`v8-ld-install`] (Sonnet, effort medium; wave 1)

- **Owns:** `openprocessor` (`cmd_start`), `scripts/lib/cli_core.sh`, `setup-openprocessor.sh` (one shared clear
  helper beside `state_clear_upgrade`), `deploy/helm/openprocessor/templates/frame-engine.yaml` (only if a change is
  needed), `deploy/helm/README.md`, `docs-site/docs/operations/frame-engine.mdx`, the Kubernetes deployment page, the
  installer and helm tests they need, a jobs test under `tests/config/`.
- **Items:**
  1. `./openprocessor start` after an upgrade run with `--no-start` clears the upgrade record
     (`upgrade_from_version`, `upgrade_from_image_tag`, `upgrade_backup` in `.install/state.json`) once db-migrate
     and the health check pass, the same rule as `setup-openprocessor.sh` line ~5097 (`state_clear_upgrade`). Red
     first in `tests/installer/` (the record stays today).
  2. Engine restart back-off under Kubernetes: the record lives at `RECORD_PATH = /tmp/op-frame-engine-restart.json`
     (`engine/crates/frame_engine/src/restart.rs`), so a restarted container starts with no record and the kubelet's
     CrashLoopBackOff is the only back-off (decided 12 Dec: no stacked back-off). A helm test asserts no `emptyDir` or
     volume is mounted at `/tmp` of the frame engine; the docs say which back-off applies where.
  3. Library scan fairness: the three `library-scan-worker` slots (`-c 3`) and the exclusive groups
     (`library_metadata_scan`, `library_source_scan`, `bulk_ingest`) bound one library to one job per group. A test
     pins that bound (`src/config/job_kinds/`), and the operations docs say it. No new cap [P].
- **Read first and cite:** Kubernetes pod lifecycle docs ("Container restart policy", CrashLoopBackOff); the existing
  installer test helpers.
- **Light checks:** `bash -n`, shellcheck, shfmt on touched scripts; touched installer tests; `helm lint` through
  `scripts/deploy/validate_helm_chart.sh`.

### LD2 Dependencies: onnx, orjson, test requirements [`v8-ld-deps`] (Sonnet, effort medium; wave 1, merged first)

- **Owns:** `requirements.txt`, `requirements-test.txt`, `requirements-export.txt`, `requirements-ml.txt`,
  `.github/dependabot.yml`, `scripts/release/pip-audit-allowlist.txt`, the code that imports `orjson` if it is
  replaced [U].
- **Owner rule (14 Dec 2026):** upgrade or replace first; allowlist only when no fixed version exists, with the reason.
- **Items:**
  1. **onnx** (1.21.0 has six advisories, fixed in 1.22.0). The cap comes from `nvidia-modelopt[onnx]==0.48.0`
     (`requirements-export.txt`), which only the export image needs. Read nvidia-modelopt's release notes for a
     version that allows onnx 1.22 or later; if one exists, upgrade it (the export image rebuild and the engine builds
     run in the round); if not, pin onnx 1.22.0 in `requirements.txt` and `requirements-test.txt` (the API and test
     environments do not install modelopt [U: confirm with `rg -n modelopt requirements*.txt` and the Dockerfile
     stages]) and keep the allowlist lines only for the export environment, with the reason.
  2. **orjson** (3.13.0, four advisories). Check PyPI for a fixed release; if one exists, upgrade. If none: read each
     advisory; if it touches a code path we use, replace `orjson` (FastAPI's default JSON response or the stdlib) and
     measure nothing in the lane (the benchmark phase does); if not, keep the allowlist lines with the advisory read
     and the reason.
  3. `pyarrow` and `polars` in `requirements-test.txt` if a test imports them [U: `rg -n "import (pyarrow|polars)" tests scripts`].
  4. The `rawpy` pin for plan 23 card F2 (plan 08 section 4.11).
- **Read first and cite:** each package's release notes and the advisory pages; the pip-audit docs (`--ignore-vuln`).
- **Light checks:** `scripts/dev/audit_advisories.sh pip` (network, light), the touched tests that import the changed
  packages; hooks on touched files. The coordinator installs the new pins into the shared `.venv` at merge.

### LD3 Phone screenshot references out of git, and phone hint kinds [`v8-ld-phone-refs`] (Sonnet, effort medium; wave 1)

- **Owner rule (14 Dec 2026):** the 620 reference PNGs (200 iOS in `phone/ios/screens/reference/iPhone-17/`, 420
  Android under `phone/android/app/src/screenshotTestDefaultDebug/reference/`, about 62 MB) leave git; they are kept as
  a test input on this host and on the Mac; only a checksum list is committed.
- **Owns:** the reference folders (`git rm --cached` plus `.gitignore` lines), new `phone/ios/screens/reference.sha256`
  and `phone/android/screens_reference.sha256`, `scripts/dev/compare_screens.py` (reads the references from an input
  path, checks the checksum list first, fails closed on a missing or changed file), `phone/ios/scripts/screens.sh`,
  `phone/ios/scripts/test.sh`, `phone/android/scripts/screens.sh`, `phone/android/scripts/test.sh` (the gradle
  screenshot task reads the input path [U: the Android screenshot plugin's reference directory option, from its
  docs]), `scripts/test/test_inputs.env.example` (new names `OP_PHONE_REFS_IOS`, `OP_PHONE_REFS_ANDROID`),
  `scripts/test/lib/round_mac.sh` and the preflight's input check [U: in `scripts/test/round.sh` or its lib],
  `tests/scripts/test_compare_screens.py`.
- **Second item:** phone hint kinds. The server already drops hints the library's privacy switches forbid
  (`src/services/phone/hints.py`, `src/domain/phone_hint_kinds.py`). The lane checks whether the phone apps still read
  and send a hint kind the server would drop (the 12 Dec follow-up); if so, the served config names the allowed kinds and
  the phone core skips the others (Kotlin tests run on Linux; Swift tests are pending the Mac run).
- **Read first and cite:** the Android screenshot testing plugin docs; git docs for `rm --cached`.
- **Red first:** `compare_screens.py` with one reference byte changed fails on the checksum; with the input path unset
  it fails with the variable's name.
- **Note:** the PNGs stay in history (no history rewrite); the copies on this host go under the test inputs folder,
  copied by the coordinator before the `git rm` merges.

### LD4 Test-integrity details and issue #513 [`v8-ld-ledger`] (Sonnet, effort medium; wave 1)

- **Owns:** `tests/parity/ledger/**`, the ledger checker [U: `scripts/codegen/check_parity_ledger.py`] and its test, the
  e2e ledger scope (24 removed `frontend/e2e` tests without a ledger row), the files #513's two items need.
- **Items:** the 64 unread (commit, file) groups of removed tests (G-H5): each read and given a ledger row (kept,
  moved to, or deleted because); the checker covers `frontend/e2e/` too (red first: a removed e2e test without a row
  fails); #513: OS-8 is obsolete (it names the removed search service: comment and close), FE-6 (the pager's memory over
  a long scroll: a stubbed e2e measurement with a bar, pending wave), T-6 (the first-come-first-served test's timing:
  made deterministic on a fake clock, red first).
- **Light checks:** the checker, its test, the touched offline tests.

### LD5 Benchmark tooling owed before the first timed pass [`v8-bench-prep`] (Sonnet, effort medium; wave 2)

- **Owns:** `scripts/bench/**` except `scripts/bench/library_metadata_parity.py` and `library_picture_check.py` (F2),
  `docker/bench/**` except `three_stacks/up.sh` and `config.env` (F4), their tests.
- **Items** (the benchmark runbook's "owed" list): a tracked nsys script for row 1c (200 COCO photos, plan `full`);
  `stage_cost.py` tags suffixed per round (they collided with retired slugs, 409 `slug_retired`); the public set entry
  the Immich comparison kit needs; the seed path for the Locust run (plan 18 M1/M2). Each with a unit test or a
  `--dry-run` that prints its commands.
- **Light checks:** touched pytest files, shellcheck.

## 4. What this plan does not do

- No history rewrite (the phone PNGs stay in history).
- No new kernel, no new service.
- The plan-18 fix lanes after measurement (SQF4 to SQF9) start only from M1 and M2 evidence, in the benchmark phase.
- Docker image and volume deletes, and host cleanup outside the repo, stay with the owner.
