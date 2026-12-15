# How code is written in this repository

Read this before you write code here. It is the short rulebook for people and coding agents; each rule links to the
page that holds the detail. The product's purpose and the bar for "done" are in
[VISION_AND_GOALS.md](../VISION_AND_GOALS.md); the commands are in [CONTRIBUTING.md](../../CONTRIBUTING.md); where
things live is in [CLAUDE.md](../../CLAUDE.md). A rule here is checked by a hook, a test or a review question, and a
new rule is added only with its check.

## 1. Before you write

- **Names come from the code.** Every route, field, setting, class, table and file path you write down was read with
  `rg` in this checkout first. A name from memory, from a plan or from another project is a guess. When the code and
  the brief disagree, stop and say so; do not pick one.
- **Official documentation and existing libraries first.** Find the documented pattern or the maintained library for
  the job before you design, cite the page you read in the hand-back, and justify any custom code against it. Use the
  built-in features of the packages in use (retries, pooling, validation, serializers) instead of writing them. Read
  the docs of the pinned version. Example: `asyncio.TaskGroup` over `gather`; heavy work belongs in a Celery job.
- **The user's job decides.** The detector finds the objects, the person labels them in their own classes cluster by
  cluster, then trains a model. If a choice does not serve that, ask.
- **A card or brief is a spec.** Keep every item on its list; a dropped feature, a swapped choice or a hardcoded
  option list is reported, not decided. Plans and the corner-cut checklist:
  [design/v080_rust/23_feature_lane_cards.md](../design/v080_rust/23_feature_lane_cards.md) section 1.

## 2. Rules for the code

| Rule | How it is checked |
|---|---|
| **No dead code, no duplicate of something that exists.** A superseded route, field, setting or file is deleted in the same change. No shim, alias, re-export or compatibility path ("older callers") in this monorepo; retire a setting by a startup refusal in `src/config/retired_env.py`. | the unused-code, duplication and layering ratchets in `scripts/codegen/` |
| **No new suppression without a written reason.** `noqa`, `type: ignore`, `#[allow]`, `#[expect]`, a baseline line, an excluded path: each carries its reason in words. Baselines only shrink; fix the finding or tighten, never raise a threshold or add a blanket ignore. | the `noqa` reason check and the baseline ratchets ([CONTRIBUTING.md](../../CONTRIBUTING.md) "Guards and baselines") |
| **Fail closed.** An unbound project, a stale registry or an ambiguous state refuses the operation. A broad `except` that returns `None`, `False`, `[]` or `0` makes an outage look like an empty answer; a count that cannot be read is unknown, not zero. | the broad-except ratchet, review |
| **Class identity is the name**, never a raw index, at import, combine, export, train, promote and model sharing. | `CLAUDE.md` rule, review |
| **Locks and isolation.** Automated writers never overwrite a human- or import-validated class or box, or an item of the frozen holdout. Every project query runs inside `project_tx`. Shared state uses the jobs row's fenced claim or a Postgres advisory lock, never an in-process or file lock. | `tests/` guards, `check_file_locks.py` |
| **SQL only in `src/db/repos` and `src/db/queries`**, a query-plan test as the application role for every new statement, an index for it, keyset paging (never `OFFSET`), no query per row, integer keys inside and public UUIDs outside. | `tests/db/_site_plan.py` tests, layering ratchet |
| **Thin handlers over services.** A route validates, calls a service and serializes; it blocks nothing and starts no tasks of its own. Long work is a job on its routed queue. Timeouts and bounds everywhere. | `tests/test_no_request_fan_out.py`, layering ratchet |
| **Contracts follow routes.** A route or wire-model change runs `make contracts` and commits `contracts/` in the same commit; the frontend uses types generated from `contracts/` and served words and option lists, never its own copies. | the contract-drift hooks |
| **Split by concern.** A file that does several unrelated things is split along its responsibilities (moved verbatim first, importers repointed after). A long cohesive file is fine; trimming lines or comments to get under a cap is not. | the file-size ratchet |
| **Comments say the non-obvious why**, never what, never history or a work-package id. | review |
| **Docs move with the code.** A change to behaviour, a route, a setting or a command updates the page that names it in the same change; docs name only routes, `OP_*` variables and links that exist. | `scripts/docs/check_docs_vs_code.py`, `tests/test_doc_links.py` |
| **Naming and data.** Public data only in tests, docs and fixtures; no private product or company names in the tracked tree. | `scripts/codegen/check_naming_leaks.py`, the history secret scan |

Language detail: Python and its gates in [CONTRIBUTING.md](../../CONTRIBUTING.md) "Formatters, linters and
dead-code tools"; Rust in "The native engine (Rust)"; principles with their history in
[design/engineering_standards.md](../design/engineering_standards.md) section 1.

## 3. Tests

- **Red, then green.** A fix or feature gets a test you watched fail on the old code, then pass. A test that never
  failed is not evidence; a new guard gets a planted violation that it catches.
- **Never weaken a test to pass.** Do not skip, loosen an assertion, widen a tolerance or bend the test around a bug.
  Find the root cause; a bug you cannot fix now is a tracked issue, not a silent skip (`scripts/dev/gate_skips.txt`
  lists the only accepted skips).
- **Public and real data.** No synthetic vectors for quality claims; COCO or Open Images for anything that is
  published.
- **Review depth follows risk.** A behaviour-identical move needs the guards and the existing tests; isolation,
  locking, deletion and security code gets characterization tests first and an independent review.
- **Light in a lane, full on the merged tree.** A lane runs unit and contract tests of what it touched and the hooks;
  database, compose, live, GPU and full suites run once per wave on the integration branch
  ([CONTRIBUTING.md](../../CONTRIBUTING.md) "The local gate").

## 4. Hooks: whole-repo checks are the standard

A hook that passes on the files of a commit says nothing about the files it did not see, and merges used to run no
hook at all. Weeks of green commits then ended in red whole-repo checks (guard tests, seed-recipe rules, svelte-check,
ratchets). So the rule is that every stage runs on everything, at every handover:

| Who | Runs | When |
|---|---|---|
| Every commit | the commit-stage hooks on the staged files (`pre-commit`) and the message check (`commit-msg`) | automatically; never `--no-verify`, never bypass signing |
| Every merge commit | the same commit-stage hooks on what the merge brings in (`pre-merge-commit`) | automatically, once `.venv/bin/pre-commit install` has set up all four hook types |
| A lane, before hand-back | `scripts/dev/lane_check.sh [--base <ref>]`: both stages over every file the lane changed since its base, summary line, non-zero on any red | green, or the lane is not handed back |
| The coordinator, on the integration branch | `.venv/bin/pre-commit run --all-files` and `.venv/bin/pre-commit run --all-files --hook-stage pre-push` | after every merge batch and before any test round |
| CI | both of the above on all files | every push and pull request |

A red whole-repo hook blocks the next wave: the lane that broke it, or the coordinator, fixes it first; a baseline
line, a skip list entry or a hook `exclude` added to get green is a rejected fix. A hook that is slow is scoped or
made faster, not dropped. Configuration and its guard tests: `.pre-commit-config.yaml`,
`tests/codegen/test_hook_config.py`; the pre-commit documentation is at <https://pre-commit.com/> ("Confining hooks to
run at certain stages", "Supported git hooks", `--from-ref` / `--to-ref`).

## 5. Lanes and hand-back

- One lane is one agent in its own worktree on its own branch, one commit per concern, conventional commit messages,
  hooks on. Never `git stash`, force-push or push without the owner's yes. A worktree installs nothing of its own
  ([CONTRIBUTING.md](../../CONTRIBUTING.md) "Parallel lanes and worktrees").
- Lanes do not edit `CHANGELOG.md`; the hand-back carries the changelog and upgrade-note sentences.
- The hand-back lists: the commits, the red-then-green proof, `scripts/dev/lane_check.sh` green, the docs cited, the
  tests pending a wave run, and one answer per line of the corner-cut checklist (tests that never went red, features
  dropped, names guessed, spec choices swapped, hardcoded option lists, tests bent around a bug, the same fix in two
  lanes, `pkill` used, docs claimed but not read).
- Clean up before you report: remove the lane's scratch and worktree-local build caches, and say what you removed.
