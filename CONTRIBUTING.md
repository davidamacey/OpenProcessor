# Contributing to OpenProcessor

Thanks for contributing. This document covers dev setup, how to run the
test suites, the pre-commit guards and baselines, and the commit/merge
conventions this repo uses.

## Set up a development checkout

A fresh clone sets up with the steps below, in this order. The same steps are on the developer page
[Set up a development checkout](docs-site/docs/developer-guide/setup.mdx). The offline suite needs no Docker and no
GPU; the other tiers (see "Test tiers") add what their row names.

1. **System packages** (Ubuntu or Debian; the CI jobs `pytest` and `native` in `.github/workflows/ci.yml` install the same):

   ```bash
   sudo apt-get update && sudo apt-get install -y --no-install-recommends \
       git curl perl tar ffmpeg nasm libheif-dev libheif-plugin-libde265 libheif-plugin-dav1d
   ```

   Then, from the clone (step 2), `sudo docker/buildlib/install_exiftool.sh` installs the one pinned ExifTool
   (`docker/buildlib/exiftool.pin`; a distro package prints other values). `ffmpeg` is for the media tests, `nasm`
   assembles the JPEG code the native engine builds, and `libheif-dev` with the two plugins decodes HEIC and AVIF.
   Python 3.12 or newer (`requires-python` in `pyproject.toml`; CI runs 3.12), Node 26 (`frontend/.nvmrc`,
   `docs-site/.nvmrc`) and a C toolchain with `pkg-config` (the CI runner image has them; `libheif-sys` finds
   libheif through `pkg-config`) are assumed. Docker is needed only by the database, live and image tiers.

2. **Python environment** (never `pip install` outside this venv, never `source` it;
   [venv](https://docs.python.org/3/library/venv.html)):

   ```bash
   git clone https://github.com/davidamacey/OpenProcessor.git
   cd OpenProcessor
   python3 -m venv .venv
   .venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.1
   .venv/bin/pip install -r requirements/requirements-test.txt pre-commit prek==0.6.1
   .venv/bin/python -c "import src.main"
   ```

   The last line is the import sanity check; it prints nothing when the environment is right.

3. **Node packages**, one install per lockfile. `npm ci` deletes `node_modules` and installs exactly what
   `package-lock.json` says, and fails when the lockfile and `package.json` disagree
   ([npm ci](https://docs.npmjs.com/cli/v11/commands/npm-ci)):

   ```bash
   (cd frontend && npm ci)
   (cd docs-site && npm ci)
   ```

4. **Rust toolchain.** rustup reads `engine/rust-toolchain.toml` and fetches the pinned compiler, with `rustfmt`
   and `clippy`, the first time cargo runs in `engine/`
   ([rustup: installation](https://rust-lang.github.io/rustup/installation/index.html),
   [overrides](https://rust-lang.github.io/rustup/overrides.html)). The install line is the one the repo's builder
   image uses (`docker/kernel-builder/Dockerfile`); the toolchain line is the one CI uses (job `native`):

   ```bash
   curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal
   . "$HOME/.cargo/env"          # puts cargo on this shell's PATH (a new shell does it by itself)
   (cd engine && rustup show active-toolchain || rustup toolchain install)
   cargo install --locked cargo-deny@0.20.2 cargo-shear@1.14.1
   ```

   The two cargo tools are the versions CI installs. Run cargo from `engine/`; "The native engine (Rust)" below
   says why, and where the build goes.

5. **Hooks.** `.venv/bin/prek install` sets up all four hook types (pre-commit, pre-merge-commit, commit-msg,
   pre-push) from `default_install_hook_types`, so a `git merge --no-ff` runs the commit-stage hooks too. Run it once in
   each clone (worktrees share the hooks of their repository); a clone that already has pre-commit's hooks replaces them
   with `.venv/bin/prek install --force`. [prek](https://prek.j178.dev) reads `.pre-commit-config.yaml` and runs the
   hooks of one `priority` side by side; upstream `pre-commit` (CI) reads the same file, runs them one by
   one and warns about the `priority` key. A new worktree's first mypy run starts from a copy of another worktree's
   cache (`scripts/dev/run_mypy.py`), so it takes seconds, not minutes. The frontend hooks need step 3; the Rust hooks need step 4.
   How code is written here, and which checks run when: [docs/development/code_standards.md](docs/development/code_standards.md).

6. **Check the checkout.** Run the offline suite ("Running the offline test suite" below), then the native tier:

   ```bash
   (cd engine && cargo test --workspace --locked)             # Rust unit tests, no GPU, no network
   (cd engine && cargo build --release --locked)              # the binary tests/native/ runs
   .venv/bin/python -m pytest tests/ -q --no-cov -m native    # needs the release binary above
   ```

   The round runs every tier once on a merged tree: `scripts/test/round.sh --help` names every option and tier,
   `--dry-run` prints each command and runs nothing, and `--preflight` checks tools, ports, disk and inputs (it also
   needs `docker`, `jq` and `cargo-nextest` at the version in `engine/.config/nextest.toml`, installed as
   [nexte.st](https://nexte.st/docs/installation/pre-built-binaries/) describes), and refuses a host whose load is above
   five sixths of its cores (`--loaded-host` goes on), with less than 200 GB of memory available
   (`ROUND_MIN_FREE_MEMORY_GB`), or whose shared lock `~/host-coord/heavy.lock` another run holds; the round holds that
   lock until it ends, on a machine that has the folder. The round gives one test a longer limit than the commit gate's 120 s. The
   round is the coordinator's once-per-wave sweep, not a per-commit step.

Commit-time
gates include the duplication and frontend complexity ratchets; `svelte-check` (about 30 s)
runs at pre-push. Both ratchets have baselines in `scripts/codegen/baselines/` that only shrink.

`requirements-test.txt` is the CPU-installable set CI uses. Do not also install
`requirements.txt` into this venv: it is the container image's list and carries
`faiss-gpu-cu12`, which overwrites `faiss-cpu` and breaks the faiss tests.

**Always call venv binaries directly — never `source .venv/bin/activate`:**

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/prek run --all-files
.venv/bin/prek run ruff-check --all-files
.venv/bin/prek run mypy --all-files
```

`source .venv/bin/activate && ...` works, but it's not this project's
convention and some CI/agent environments flag it — prefer the direct
binary path.

## Running the offline test suite

```bash
# The Docker-free tier: everything except the `live`, `families`, `db` and `native` markers (no Docker, no GPU).
# In parallel, as `make test` runs it: one worker per core, `--dist worksteal` (see "Parallel runs" below)
.venv/bin/python -m pytest tests/ -q --no-cov -n 16 --dist worksteal -m 'not live and not families and not db and not native and not differential'

# With coverage (also run in CI)
.venv/bin/python -m pytest tests/ -q -m 'not live and not families and not db and not native and not differential' --cov=src --cov=scripts \
    --cov-report=term-missing:skip-covered

# Import sanity — the loudest, cheapest check; run this first when debugging
.venv/bin/python -c "import src.main"
```

`pyproject.toml`'s `addopts` deselects the `live`, `families`, `db` and `native` markers by default, so
a plain `pytest tests/` never touches Docker or the network.

**Parallel runs.** Use `-n` equal to the cores you can give the run (`make test` takes `TEST_WORKERS`, default 16)
and `--dist worksteal` (pytest-xdist 3.8,
[Running tests across multiple CPUs](https://pytest-xdist.readthedocs.io/en/stable/distribution.html):
tests start out spread evenly over the workers, and a worker that is nearly done steals queued tests from the
others; the docs name it for tests of widely varying duration). The offline tier is that case: 45,000 tests, most under a millisecond, and 1,800 installer
tests that each run the real installer script for seconds. The default `load` mode hands each worker a
contiguous block of the collection and cannot take a block back, so the installer folder ended up on two
workers while the other fourteen were idle; one run took 86 minutes at `-n 16` and was still going, replaying
the schedulers on its per-test times gives 4,562 s for `load` against 2,260 s for `worksteal` (2,117 s is the
floor, total test seconds over workers). So a run that gives `-n` and names no `--dist` gets `worksteal`
(`tests/fixtures/db_xdist_grouping.py`); name `--dist load` to get xdist's own default. Measured on a 16-core slice of the tier, `-n 16` was as fast as `-n 24` and
`-n 8` took about 1.7 times longer, so give a worker to every core and no more: each extra worker collects the
whole tree again (about two minutes of CPU) before it runs a test. Do not use `worksteal` with `-m db`: it splits
a module over workers, and each rebuilds the module's seed (the db tier keeps `loadfile` on its own, see below).

**Time limits.** A unit test has `timeout = 120` seconds (`pyproject.toml`, pytest-timeout's `signal` method: the
test fails where it stands, the report names it and the worker goes on). The db, live, families, native, differential
and gpu tiers, `tests/installer/` and `tests/export/` have 400 s, set once in `tests/fixtures/timeout_budgets.py`;
one test that needs more carries its own `@pytest.mark.timeout(n)`, which that module never overrides.

### Test tiers

| Tier | Marker | Needs | Run |
|---|---|---|---|
| Docker-free (the default) | none | nothing | the commands above |
| `db` | `db` | a PostgreSQL: Docker (testcontainers) or `OP_TEST_DATABASE_URL`; no GPU | `make test-db`, or the two commands below against a server you already have |
| `live` | `live` | the `docker/test/` harness | `-m live`, see below |
| `native` | `native` | the release binary of the native frame engine (`cargo build --release --locked`, run in `engine/`); no GPU, no network | `-m native tests/` (CI job `native`; path-wide, so a native-marked test outside `tests/native/` still runs) |

A test under `tests/db/`, or one that uses the `pg` fixture, must carry `pytest.mark.db`
(`pytestmark = pytest.mark.db`); collection stops with an error naming any that does not
(`tests/fixtures/db_marker_policy.py`). `make test-db` runs `-m 'db and not events_server'` with pytest-xdist
(`-n $(DB_WORKERS)`, default 12; the distribution mode is the plugin's, below), and at the same time the `events_server` tests in one process of their own (`-p no:xdist`), so each db test runs once. **Every pytest process, so every xdist worker, starts its own
PostgreSQL 18 container** (the image and digest of `docker-compose.yml`) on its first db test and
removes it at the end. The container is a throwaway server: the data directory is on tmpfs, `fsync`
and `full_page_writes` are off, `/dev/shm` is 256 MB, `max_connections` 400 and `max_wal_size` 1 GB (the WAL
is in RAM too). `OP_TEST_PG_ON_DISK=1` puts the data directory on Docker's disk instead, for a host with too little
memory: the CI `db` job (8 shards of two workers on 16 GB runners) sets it, with `OP_TEST_SEED_CACHE_GB=10`
(`tests/fixtures/postgres.py`). `synchronous_commit` stays on, because with it off a VACUUM right
after a bulk load cannot mark pages all-visible and the plan tests that expect an index-only scan
flake. Each worker migrates its own template database and each test module gets a copy of it.
A run whose `-m` expression selects `db` tests uses `--dist loadfile` on its own
(`tests/fixtures/db_xdist_grouping.py`; an explicit `--dist` is kept, as CI's is): a module seeds a library of 100,000 photos once, and the default `load`
mode spreads a module over several workers so each one seeds it again (measured on the 40 plan
files at `-n 8`: 490 s with `load`, 319 s with `loadfile`; one container shared by all workers was
slower still, 348 s with `loadfile`, because one server's checkpoints and WAL stall every worker).
The per-test timeout of `pyproject.toml` (400 s) covers a module's seeding; keep it. The whole
tier (about 2,800 tests) takes about 15 minutes at `-n 12 --dist loadfile` on a 48-core host
that other sessions share, and the 38 `events_server` tests another 1.5 minutes in one process
(`-m events_server -p no:xdist`). To use a
server you already have, set `OP_TEST_DATABASE_URL` to a URL whose user is the superuser
`op_super` (`postgresql://op_super:<password>@host:5432/postgres`); CI does this with a service
container, and every worker then shares it.
The fixture raises when no database is reachable and never skips, so a green `-m db` run proves
tests ran.

**The seed server (opt-in, local runs).** `make test-seed-server` starts one PostgreSQL
(`docker/test/compose.seed.yml`, compose project `op-test-seed`, `127.0.0.1:4620`, shared by every worktree) that
keeps the cached seed databases of the plan tests in memory, at most 80 GB, until `make test-seed-stop` takes it away
(a round does so at its end; it stays while a test run uses it). `make test-db` passes its URL as `OP_TEST_SEED_SERVER_URL` when the service
is healthy, or uses the value you set; `make test-seed-warm` builds every seed and runs no test, so a
morning run starts warm. `PYTHONPATH=tests python -m fixtures.seed_server url|status|reset|prune` prints the URL, the cache
size and what both images run, drops every cached database (SQL only), or prunes (below).
Unset, a run builds its seeds in its own server, the path CI takes. Port `OP_TEST_SEED_SERVER_PORT`
changes 4620. Plan: `docs/design/db_test_speed_plan.md`; the changes of plan 27 are these:

- **Cold and warm.** A *cold* run finds no usable seed and builds every one; a *warm* run is a second run on the
  same schema inside the age limit and copies them. A seed is used for 6 hours after it was built
  (`SEED_MAX_AGE`: seeds write times relative to `now()`); a layered seed is as old as its parent. The size log
  (`OP_TEST_DB_SIZE_LOG=<file>`) has one line per database with `hit` or `miss` and the seconds spent building
  and copying, which is how a cold run is told from a warm one.
- **Layered recipes.** `Seed(recipe, on=<Seed>)` builds from the parent seed's cached database, and the recipe
  takes `(conn, parent_handle)`: a world shared by many modules is built once and each module adds its own rows.
  The parent's database name is part of the child's key, so a parent that changed makes its children stale.
- **Borrowed worlds.** A module that takes the fixture of a seeded module declares its seed too
  (`PG_SEED = world.PG_SEED`); one that does not is refused, because it would build the world again for itself.
- **One image.** The runners set `OP_TEST_POSTGRES_IMAGE_BUILT=1` once `openprocessor-postgres:test` exists: a test
  process that builds it again can move the tag to other content, and the seed server, which runs the first one, is
  then refused by every worker (a `SeedServerRefusedWarning` in the summary). Images are compared, and seeds keyed,
  by layers and start settings and not by the image id: the commit label of a build does not empty the cache.
- **File order.** The first file of each seed recipe starts first (`tests/fixtures/db_xdist_grouping.py`), then
  the longest files of the last run (`make test-db` keeps the timings in the main checkout's
  `.claude/cache/test_durations_db.json`, read and refreshed by every run).
- **What is collected.** A db run imports only the test files that write `mark.db` (`tests/fixtures/db_files.py`);
  a file that marks its tests another way stops the collection. A run that selects no db test leaves out the files
  that open with `pytestmark = pytest.mark.db`, or a list that starts with it.
- **Prune and cap.** Before each build the seeds past the age limit go, and while the rest is over the cap the least
  recently used, never one a build or a copy holds. The cap is 50 GB on the seed server and 8 GB on a server a worker
  starts for itself (`OP_TEST_SEED_CACHE_GB` sets both). `make test-seed-prune` does the same between runs, sweeps
  orphans and checkpoints.
- **Not durable.** The seed server runs with `fsync` and `full_page_writes` off, as every worker server does
  ([Non-Durable Settings](https://www.postgresql.org/docs/18/non-durability.html)), and `restart: "no"`; its data goes
  with the container. `synchronous_commit` stays on: with it off a `VACUUM` after a bulk load cannot mark pages
  all-visible.
- **The offline tier** runs with `--dist worksteal` and one thread per numeric library (`OMP_NUM_THREADS`,
  `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`) in the round.

The chapter 2 gate (`scripts/validation/ch2_gate.sh`) runs the plan tests over a project it seeded
into a database of its own. It sets `OP_CH2_SEED_DATABASE` to that database's name (the seed's
`OP_DB_NAME`, default `openprocessor`) and `OP_TEST_DATABASE_URL` to the same server; the `pg`
fixture then yields that database as it is, with no copy and no drop, instead of a fresh copy of the
migrated template. The role passwords are those of the stack (the `OP_DB_*_PASSWORD_FILE` files the gate
runs with); the superuser's is the one in `OP_TEST_DATABASE_URL`.

The event-cursor tests (`tests/events/`, `tests/db/test_events_*.py`) use a PostgreSQL server of
their own, because the cursor waits for the oldest open transaction of the whole server. Every test
that uses the `pg_events` fixture carries the `events_server` marker. Each worker starts a second
container of its own for them; with a server you already have, set
`OP_TEST_EVENTS_DATABASE_URL` as above and run them in one process, apart from the rest of the
tier. Against a server you already have the db tier is therefore **two commands**:

```bash
.venv/bin/python -m pytest tests/ -q --no-cov -m "db and not events_server" -n 12 --dist loadfile
OP_TEST_EVENTS_DATABASE_URL=postgresql://op_super:<password>@host:5432/postgres \
  .venv/bin/python -m pytest tests/ -q --no-cov -m events_server -p no:xdist
```

A parallel run that includes the `events_server` tests against that one server stops with an
error saying so. `make test-db` (testcontainers) needs no split.

Migrations keep **one Alembic head**. When two branches each add a revision, the second to merge
rebases its migration onto the new head (it changes its `down_revision`) instead of adding a
merge revision; `alembic heads` must print one line. The `db` tier fails on more than one.

**After the first install, schema changes are new revisions.** An install never runs a revision
twice, so an edit to a revision it already applied (or to a `schema_00NN` helper such a revision
imports) reaches fresh databases only and leaves the install behind with no error; wiping and
re-ingesting is no longer an option. Add a revision after the head instead, and never insert one
before a revision an install has applied. `src/db/migrations/released_revisions.txt` holds a checksum
of every released revision, and `tests/storage/test_released_revisions.py` refuses an in-place edit;
its docstring says how to mark a new revision released. A released revision is also self-contained: it imports no
application code from outside `src.db.migrations` (a list, bound, statement generator or SQL file it needs is written out
in its own package as the release had it), and `tests/storage/test_released_revisions_self_contained.py` fails on one. `0040_installed_catchup` repaired the edits
made before this rule (it changes nothing on a fresh database).

The `families` tests run against the official Ultralytics weights and the original-YOLOv5 ONNX
exports. Their files live in `~/.cache/op-test-weights` (`$XDG_CACHE_HOME` when set), are never
committed, and a missing file skips the test locally and fails it under `CI`. The CI job
`families` fills the cache (`python tests/_ultralytics_weights.py fetch`, sha256-checked) and
builds the YOLOv5 ONNX files with the official `ultralytics/yolov5` `export.py` in a separate venv
at the commit pinned in `.github/workflows/ci.yml`. To run them locally, fetch the weights with
that command, export the ONNX once
(`python export.py --weights yolov5n.pt --include onnx --imgsz 640 --device cpu --simplify`, and
with `--dynamic`) as `yolov5n_640.onnx` and `yolov5n_dynamic.onnx` in the cache, then
`.venv/bin/python -m pytest tests/ -q --no-cov -m families`. The weights and the YOLOv5 repository
are AGPL-3.0 and used for tests only.

`tests/gpu/test_gpu_core_routes.py` hits the running stack over HTTP and needs `OP_API`, `OP_API_KEY` and
`OP_TEST_FACE_IMAGES` (it fails, never skips, when one is missing); `scripts/validation/render_visual_results.py`
draws the annotated images, reads `API_PORT` (default 4603) and sends `OP_API_KEY`:

```bash
mkdir -p test_results
OP_API=http://127.0.0.1:4603 OP_API_KEY=<key> OP_TEST_FACE_IMAGES=<dir of JPEGs with faces> .venv/bin/python -m pytest tests/gpu/test_gpu_core_routes.py -q --no-cov -m gpu 2>&1 | tee test_results/test_results.txt
OP_API_KEY=<key> .venv/bin/python scripts/validation/render_visual_results.py 2>&1 | tee test_results/visual_validation.txt
```

**Docker-only path.** The production `api` image installs only `requirements.txt` (no `pytest`), so a bare
`docker compose exec api-py pytest ...` fails. To run the suite in the container, install the test deps first
(not persisted across a recreate):

```bash
docker compose -p openprocessor cp requirements/requirements-test.txt api:/tmp/requirements-test.txt
docker compose -p openprocessor exec api-py pip install -r /tmp/requirements-test.txt
docker compose -p openprocessor exec api-py python -m pytest tests/ -q --ignore=tests/live
```

## The local gate

**A lane, before it reports done:** `scripts/dev/lane_check.sh` (the hooks over its files) and
`make test-db-affected` (`DB_BASE=<ref>`, default `int/v080`), which runs the db test files its change can affect.
`scripts/test/affected_db_tests.py` chooses them: a changed function selects the test files that ran it in the last
recorded db run (every `make test-db` records that, `tests/fixtures/db_code_map.py`), a changed constant or class
field the ones that ran any importer of the file, a test helper or a script the ones that name it. A migration, a
shared fixture, a dependency pin or a file it cannot place selects the whole tier. `--json` says which changed file
chose each test. It narrows the lane's run only; the merged tree always runs the whole tier.

**The fast loop:** `make test-changed` (`DB_BASE=<ref>`) first prints which tiers of the release round the committed
change can affect, then runs the gate's tracks narrowed to it: the offline test files that import or name a changed file
plus the guards that walk the tree (`scripts/test/affected_offline_tests.py`), the affected db test files, Rust or the
frontend only when touched, and the hooks of the changed files. It is never recorded as a green gate.

**The merged tree:** `make gate` (`scripts/test/gate.sh`, `GATE_ARGS="--cores 24"` on a shared host) runs the offline
suite, the db tier, the Rust checks (engine changes only), the frontend checks (frontend or contract changes only), the
contracts and docs checks and every other hook at the same time, then prints one table and exits non-zero on any red.
Each track has its log under `.claude/tmp/gate/<utc>/`. The hooks run in a throwaway worktree of `HEAD`, so one that
rewrites a file cannot disturb the tests; commit first, the gate refuses a dirty tree. A green gate is the next one's
base. `--only offline,db` runs some tracks, `--print` shows the commands.

**The release:** `scripts/test/round.sh` is the one orchestrator of the tiers: it runs every tier of
`scripts/test/tiers.toml` exactly once (each tier names its pytest `-m` expression, its junit file, the CI job that also
runs it and what it needs), then `scripts/dev/gate_verdict.py` exits non-zero when a tier is missing, ran no test,
failed, or skipped a test that the skip list (`scripts/dev/gate_skips.txt`) does not cover.
`scripts/test/round.sh --dry-run` prints every command and refuses a repeated one. Every runner takes the `-m`
expression of a pytest tier from `scripts/test/tiers.py` (`python3 scripts/test/tiers.py marker py-offline`), so
`make test`, `make test-db` and the CI jobs cannot drift from the tier list. `OP_GATE_STRICT=1` (set by the round
and by the CI test jobs) turns a skip that no list line covers into a failure.

A round runs only what changed: a tier whose last green result is of the same content (the files it reads, its command,
its inputs outside the repository) is reused, and `status.tsv` says `reused` and the head it was proven on.
`scripts/test/tier_inputs.toml` says which files each tier does **not** read; everything else is an input. A new folder
must be put in an area there: until then every tier runs and `tests/scripts/test_tier_inputs.py` fails.
`make tiers-affected DB_BASE=<ref>` prints the tiers a change reaches and why, without running them. `--no-reuse` runs
everything, and the final round (`--scan always`) does so by itself.

CI also runs on pushes to the `int/**` integration branches, not only on pull requests and `main`.

## Running the live write-path verification harness

Roughly half the curation subsystem's write endpoints are only
meaningfully exercised against a real PostgreSQL database and a real
file-based job protocol — mocked-client tests can't catch a mis-wired
env var or a query that silently matches nothing. See
[`docker/test/README.md`](docker/test/README.md) for the full harness;
short version:

```bash
mkdir -p docker/test/verify-data/jobs

docker compose -p op-live-verify -f docker/test/compose.yml up -d --wait
.venv/bin/python -m pytest tests/live -q --no-cov -m live
docker compose -p op-live-verify -f docker/test/compose.yml down -v --remove-orphans
```

Use a **distinct Compose project name** (`-p op-live-verify` above) and
never run this against the repo-root `docker-compose.yml` from a
worktree that might collide with a real deployment's container names or
ports (4600–4619).

## Parallel lanes and worktrees

When several agents or people work in git worktrees of one repository, each uses its own
worktree on its own branch, and no two writers share a worktree. Never use `git stash` there:
the stash is shared by every worktree of a repository, so one lane can pop another's work.
Commit work in progress to your own branch instead and amend or rework it before the merge.
Before it hands back, a lane runs `scripts/dev/lane_check.sh [--base <ref>]` (default base `int/v080`): both hook
stages over every file the lane changed since its base ([`prek run --from-ref/--to-ref`](https://prek.j178.dev/reference/cli/)),
non-zero on any red, one summary line. After each merge batch, and before any test round, the integration branch runs
`.venv/bin/prek run --all-files` and `.venv/bin/prek run --all-files --hook-stage pre-push`; a red one
blocks the next wave. If a merge is refused by the `pre-merge-commit` hook, fix the files, `git add` them and
`git commit` to finish the merge (or `git merge --abort`).
A worktree installs nothing of its own: it links `.venv`, `frontend/node_modules` and
`frontend/e2e/.venv` to the main checkout's (`vite.config.ts` allows the linked real path).

## Contracts

`contracts/` holds generated files: the curation OpenAPI schema, the item wire
types and the keymap action table. After any change to a route, request or
response model, or an item field, regenerate and commit the output in the same
commit:

```bash
make contracts          # regenerate
make contracts-check    # fail if anything is stale
```

Pre-commit rejects a commit that leaves a contract stale. In a parallel lane, regenerate in the
commit that changes the route or model and never hand-edit a file under `contracts/`; when two
lanes both changed a contract, the coordinator regenerates once on the merged branch rather than
resolving the generated files by hand. See
[`contracts/README.md`](contracts/README.md).

## After pulling or merging code

The api and the workers bind-mount the source. Python modules already imported by a
running container go stale, which shows up as transient 500 `ImportError`s. After a pull
or merge run `make dev-restart` (restarts `api` and the detection, VLM, auto-label,
assist-loop workers without recreating them). Restart does not re-read `.env`:
after editing it run `make dev-up` instead (plain `docker restart` or `make dev-restart`
keep the old values).

## Building and scanning images

The production Python Dockerfile at the repo root is `Dockerfile` (the FastAPI `api`
image, with `export` and `evaluator` targets; base `python:3.13-slim-trixie`). The `api` image
stays on Python 3.13 because `faiss-gpu-cu12` requires Python below 3.14; the trainer is a target of the same `Dockerfile` and runs on 3.13 too.
A release is cut with `scripts/release/build_and_publish.sh`, the one release builder: it builds
every published image (the `api`, the Rust front `openprocessor-server`, `export`, `evaluator`, the
segmenter, the frame engine, the trainer, Cropwright), scans them and, with `--push`, pushes them
(`--dry-run` builds only; read the header of the script for the flags).

The Cropwright entrypoint rewrites nginx's config at container start, so a config nginx refuses
shows only as a restart loop. After the image audit, `build_and_publish.sh` runs
`scripts/release/smoke_cropwright_nginx.sh <image>`: for seven variants (defaults, basic auth,
gateway sub-paths, small and large size caps, a custom prefix and upstreams, everything on) it runs
the image's own `/docker-entrypoint.d/40-runtime-config.sh` and then `nginx -t`
([nginx switches](https://nginx.org/en/docs/switches.html)); a rejected variant fails the release
before anything is pushed. It needs no network: every `proxy_pass` is the variable form behind a
`resolver` ([proxy_pass](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_pass)), so
`nginx -t` resolves no host. Run it by hand on a built image with
`bash scripts/release/smoke_cropwright_nginx.sh <image>`. A `proxy_buffer_size` change needs matching
[`proxy_buffers`](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_buffers) and
[`proxy_busy_buffers_size`](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_busy_buffers_size);
`tests/release/test_cropwright_nginx_smoke.py` checks that rule offline on `frontend/nginx.conf`.

Scanning (`scripts/security-scan.sh`) uses free tools: Hadolint (Dockerfile lint),
Dockle (CIS Docker Benchmark), Trivy and Grype (vulnerabilities) and Syft (SBOM).
`./scripts/security-scan.sh install` installs them, `all` or `api` scans, and the
reports land in `security-reports/` as `*-hadolint.txt`, `*-dockle.json`,
`*-sbom.json`, `*-trivy.json/txt` and `*-grype.json/txt`.

## Documentation checks

Docs are checked against the code. A route written in a doc must exist, an
`OP_*` variable must be read by code, and relative links and anchors must
resolve:

```bash
.venv/bin/python scripts/docs/check_docs_vs_code.py                  # everything
.venv/bin/python scripts/docs/check_docs_vs_code.py --only README.md # some files
.venv/bin/python -m pytest tests/test_doc_links.py -q --no-cov
```

The docs site builds with `make docs-build` (npm only; `onBrokenLinks` and
`onBrokenAnchors` are set to `throw`, and CI runs the same build on every PR touching
`docs-site/`).

Write each route in full on its own mention (`GET /curation/projects/{project}/stats`,
not a brace-expanded shorthand). Public data only in docs and fixtures (COCO,
Open Images); no real hostnames, secrets or private product names
(`scripts/codegen/check_naming_leaks.py` enforces the last one).

## Formatters, linters and dead-code tools

Every language in the tree has a formatter, a linter and, where a tool exists, an unused-code check. Each
runs as a pre-commit hook scoped to the files of that language, with its version pinned in
`.pre-commit-config.yaml`, and `.venv/bin/prek run --all-files` runs them all. A finding is fixed, not
recorded: a suppression carries a written reason at the site (`#[expect(.., reason = "..")]`,
`# noqa: CODE  # why`, `// periphery:ignore - why`), and a rule switched off for the whole tree says why next
to its setting. The developer page [Code quality gates](docs-site/docs/developer-guide/code-quality.md) explains
the choices.

| Language | Formatter | Linter | Unused code | Config |
|---|---|---|---|---|
| Python | ruff format | ruff, mypy, bandit | vulture (`check_vulture.py`) | `pyproject.toml` |
| TypeScript, Svelte | prettier | eslint, svelte-check (`noUnusedLocals`, `noUnusedParameters`, `allowUnreachableCode: false` in `tsconfig.json`) | knip, and `knip --production` for exports and files only tests use | `frontend/.prettierrc`, `frontend/eslint.config.js`, `frontend/knip.json`, `frontend/knip.production.jsonc` |
| Rust | rustfmt | clippy (pedantic), cargo doc, cargo deny | rustc `dead_code` under `-D warnings`; `check_rust_unused_pub.py` for `pub` items nothing names; cargo-shear for dependencies and unlinked files | `engine/rustfmt.toml`, `engine/Cargo.toml` (`[workspace.lints]`), `engine/clippy.toml`, `engine/deny.toml` |
| Swift | swift-format | SwiftLint | Periphery (Mac build host) | `phone/ios/.swift-format`, `.swiftlint.yml`, `.periphery.yml` |
| Kotlin | ktlint | Android Lint, compiler warnings as errors (detekt waits for a stable Kotlin 2.4 release) | the compiler, Android Lint | `phone/android/gradle/libs.versions.toml` |
| C++ | clang-format | clang-tidy (image build) | none | `engine/video_engine/.clang-format`, `.clang-tidy` |
| Go | gofmt (through golangci-lint) | golangci-lint | its `unused` linter | `scripts/bench/ingest_go/.golangci.yml` |
| Shell | shfmt | shellcheck | none | arguments of the `shfmt` hook |
| Dockerfile | none | hadolint | none | `.hadolint.yaml` |
| YAML | none | yamllint | none | `.yamllint.yaml` |
| GitHub workflows | none | actionlint | none | none |
| TOML | taplo | taplo format check, TOML parser | none | `.taplo.toml` |
| Markdown | markdownlint (`--fix`) | markdownlint-cli2 | link and route check (`check_docs_vs_code.py`) | `.markdownlint-cli2.yaml` |
| JSON | prettier (`frontend/` only) | JSON parser with duplicate keys refused | none | none |
| SQL | none | plan tests as the application role, the RLS guard | none | none |

SQL has no formatter or linter of its own because the hand-written SQL is three files, one a `pg_dump` and
one of PL/pgSQL function bodies that sqlfluff's PostgreSQL grammar cannot parse; queries are checked where
they run, by plan tests. JSON outside `frontend/` is generated (drift hooks) or data other code reads
byte for byte, so only the parser runs on it. Docusaurus pages, the generated contracts and the Gradle
wrapper script are not reformatted.

## Guards and baselines

`.venv/bin/prek run --all-files` runs the guards below, and `--hook-stage pre-push` the push-stage ones (the
guard tests, svelte-check, the history secret scan); both are the standard on the whole repo, see
[docs/development/code_standards.md](docs/development/code_standards.md) section 4. Each guard is a script in
`scripts/codegen/` with unit tests in `tests/codegen/`. The ratchets keep a baseline of
today's findings in `scripts/codegen/baselines/` (`key<TAB>value<TAB>reason`, one reason
per line). A baseline only shrinks: a new finding, a finding that grew, a recorded value
higher than reality and an entry with no finding left all fail. After you fix something,
run the guard with `--tighten` to lower or drop the lines it names, and commit the result.
Never add a line to hide a new finding; fix it.

| Guard | Rule |
|---|---|
| `check_file_size.py` | File size is a guide to separation of concerns, not a hard cap. Application code (`src`, `models`, `docker`, `export`, `clients` Python, `frontend/src` `.ts .svelte .js` and `native` `.rs`): 700 to 1000 lines warns and asks for a split by concern, over 1000 fails. Test code (`tests`, `frontend/e2e`, `*.test.ts`): same warning from 700, fails over 1500. `scripts/`, shell, the root CLI and vendored files are out of scope; `CLAUDE.md` is capped at 400. Split by concern when you touch a warned file, never by collapsing lines. A file over the hard cap that is one cohesive concern needs a reviewed `cohesive: <one-line reason>` entry in `scripts/codegen/baselines/file_size.txt`; the baseline only shrinks |
| `check_duplication.py` | jscpd clones (12 lines, 100 tokens) over `src`, `scripts`, `frontend/src`; per file pair, baseline only shrinks. Extract a shared function or component instead |
| `check_frontend_complexity.py` | ESLint `complexity` (15) per function in `frontend/src`, staged files only; baseline only shrinks |
| `check_layering.py` | routers import services and clients, never the reverse; clients never import services; `src/domain`, `config`, `utils` and `schemas` import neither; only routers import `fastapi`. No baseline: a permanent exception would be listed with its reason in the script (there is none today) |
| `check_ruff_ratchet.py` | no function above complexity 15, no new `except Exception` |
| `check_file_locks.py` | no `fcntl.flock`, `exclusive_*_lock`, `filelock` or `portalocker` anywhere under `src`, `scripts`, `export` or `docker`, and no baseline: claim cross-process state with the fenced claim of a `jobs` row (`src/db/repos/jobs.py`) or a Postgres advisory lock (`src/config/advisory_locks.py`) |
| `check_noqa_ratchet.py` | the number of suppression comments per file may not grow: `# noqa` and `# type: ignore` in Python files, `eslint-disable`, `svelte-ignore` and `@ts-expect-error` in `frontend/src`; `baselines/noqa.txt`, `type_ignore.txt` and `frontend_suppressions.txt` hold today's count per file and only shrink |
| `check_process_state.py` | no new `asyncio.create_task` / `loop.create_task` in `src/routers`, `src/services` or `src/app`, no new module-level `asyncio`/`threading` lock, semaphore or event, and no new module-level mutable `dict`/`set`/`list` in `src`: the API is stateless across workers. An entry in `baselines/process_state.txt` needs a reason that says why the use is correct per process (revision-checked cache, TTL, local throttle, process handle); see [Per-process state](docs/ARCHITECTURE.md#per-process-state) |
| `check_process_ids.py` | no wave, round or work-package ids, and no history names, in comments, docstrings or file names |
| `check_sql_layer.py` | SQL (`sqlalchemy.text`, `exec_driver_sql`), statement execution, Core builders, connections and engines, and `OFFSET` paging stay in `src/db` (connections in `src/db/engine.py`); `baselines/sql_layer.txt` holds today's sites per file and rule and only shrinks |
| `check_plan_coverage.py` | every public SQL function or constant of `src/db/repos` and `src/db/queries` is imported or read by a test under `tests/db`; `baselines/plan_coverage.txt` holds the uncovered count per module and only shrinks |
| `check_cited_paths.py` | a comment or docstring that cites a `docs/`, `scripts/` or similar file cites one that exists |
| `check_vulture.py` | no unused code; a reviewed false positive goes in `vulture_whitelist.py` with a reason |
| `check_mypy_tests.py` | `tests/` is type-checked by the mypy hook (`disallow_untyped_defs` on the `tests.*` override); test modules that still have errors sit in the `ignore_errors` block of `pyproject.toml` and in `baselines/mypy_tests.txt`, which only shrink. Fix a module, then delete it from both |
| `check_naming_leaks.py` | no private product or domain names in the tracked tree |
| `check_actions_pinned.py`, `zizmor` | every action of a workflow and every hook repository is used at a commit, with its version as a comment (Dependabot reads it; for a hook repository: `pre-commit autoupdate --freeze`); zizmor audits token permissions and untrusted input. Resolve a tag with `gh api repos/OWNER/REPO/commits/TAG --jq .sha` |
| `check_migration_safety.py` | an unreleased migration that locks a live table (an index without `CONCURRENTLY`, a check without `NOT VALID`, no `lock_timeout`) or drops or renames something needs a baseline line with why it is safe |
| `check_dependency_licenses.py` | every npm package and every Python pin has a license AGPL-3.0 software may use. After a new pin: `--update` (reads PyPI). A refused license goes to the maintainer; an accepted one is a line in `licenses/exceptions.tsv` with the reason |
| `check_storage.py` | no fixed `/tmp` path, fallback data path or `docker rm` without `-v` in new code; `storage-ok: <reason>` on the line where one is right |
| `frontend-prettier`, `frontend-eslint` | staged files under `frontend/` pass the app's own prettier and eslint (through `frontend/node_modules`; run `npm ci` in `frontend/` first, a missing install fails the hook instead of passing). svelte-check and vitest stay in CI and the gate |
| ruff on `frontend/**/*.py` | the Playwright e2e suite and the docs-screenshot scripts are linted and formatted by the same ruff hooks as `src/`, with a short `per-file-ignores` block for test idioms (`pyproject.toml`) |
| `frontend-knip` | no unused file, export or dependency in `frontend/` (whole-project, so it takes no file names; the `frontend-svelte-sync` hook runs `svelte-kit sync` before it, because the config extends the generated tsconfig; on a fresh checkout run that hook too when you run this one by name) |
| `frontend-knip-production` | `knip --production -c knip.production.jsonc`: with only the code that ships counted, no export or file that only tests use. A test seam production also calls is tagged `/** @internal */`; test support files are listed with `!` negations in `knip.production.jsonc`, and each exception there carries its reason |
| `check_rust_unused_pub.py` | no `pub` Rust item that nothing under `engine/` (or, for the phone core's UniFFI surface, `phone/` Kotlin and Swift) names: rustc's `dead_code` cannot see a `pub` item of a library crate. Delete it, or make it private if only its own file uses it; `baselines/rust_unused_pub.txt` only shrinks. Not scanned: `engine/kernels/` (offline device crates), the bindgen output `libraw_sys/src/bindings.rs`, `engine/video_engine/` |
| `check_unreferenced_files.py` | every tracked file of the resource areas (`scripts docs docker examples deploy monitoring config_templates tools data benchmarks export`) is named by a file that is itself reached, starting from source, tests, the Makefile, CI and the root configs. A tool or loader that reaches a file without its name (a Helm chart, a `.gitkeep`) is listed in `unreferenced_allowlist.txt` with the reason; the list only shrinks. `docs/benchmarks/` and `scripts/research/` are never scanned (research and benchmark data stay) |
| `advisories-pip`, `advisories-npm` | at push (network): `pip-audit` over the pinned requirements files and `npm audit --audit-level=high` over the frontend and docs-site lock files, through `scripts/dev/audit_advisories.sh`, the same command as the `advisories` job of the Security Scan workflow (weekly too). An accepted vulnerability goes in `scripts/release/pip-audit-allowlist.txt` with its reason |
| ruff `TID251` | `src/` reads the environment only through `src/config/env.py` (`env_str`, `env_int`, `env_float`, `env_bool`, `env_path`); a malformed value raises naming the variable |
| `noqa-needs-reason` | every `# noqa: CODE` ends with `# <why>` |

The config that makes these work, each guard's baseline and proof recipe, and the pitfalls hit while
landing them are in [docs/design/engineering_standards.md](docs/design/engineering_standards.md).

## The native engine (Rust)

`engine/` is a Cargo workspace (members under `engine/crates/`: `gpu_frame`, the general GPU parts, and `frame_engine`, the product
part) pinned to the toolchain in `engine/rust-toolchain.toml`
(plan: [docs/design/v070_rebuild/17_native_engine_plan.md](docs/design/v070_rebuild/17_native_engine_plan.md)).
Run cargo from `engine/` (rustup resolves `rust-toolchain.toml` from the working directory, so a
cargo started at the repository root would use another toolchain); the hooks do that through
`scripts/dev/native_cargo.sh`, which also builds into `$NATIVE_CARGO_SCRATCH/<checkout name>` or, when
that is unset, `<op.cargoScratch>/<checkout name>`. Set the folder once with
`git config op.cargoScratch <folder>` (local config in the common dir, so every worktree sees it);
without either, cargo builds into `engine/target/` in the checkout, which `git worktree remove` deletes.
Nothing is built inside `.git`. `scripts/dev/check_cargo_targets.py` reports a leftover `.git/native-target`
or a build folder whose worktree is gone. Plain cargo in `engine/` builds into `engine/target/` or wherever
`CARGO_TARGET_DIR` points. Install `cargo-deny` and `cargo-shear`
once at the versions CI uses: `cargo install --locked cargo-deny@0.20.2 cargo-shear@1.14.1`. A commit that touches
`engine/` runs `cargo fmt --check` (style in `engine/rustfmt.toml`), `cargo clippy -D warnings`, `cargo doc` with rustdoc warnings
denied, `cargo test`, `cargo deny check licenses bans sources` and `cargo shear --deny-warnings` (an unused
dependency or a source file no module reaches; the three crates it cannot see are listed with reasons under
`[workspace.metadata.cargo-shear]`) (hooks `cargo-fmt`, `cargo-clippy`,
`cargo-doc`, `cargo-test`, `cargo-deny`, `cargo-shear`, each scoped to `^engine/`). The workspace lints deny
the whole `clippy::pedantic` group, minus the lints `[workspace.lints.clippy]` allows with a reason each, and
the nursery lints it names; they also deny
undocumented public items (say what it is for; add `# Errors` and `# Panics` where they apply),
functions above cognitive complexity 15 or 100 lines (split them by concern; there is no baseline),
and any `#[allow]` or an `#[expect]` without a `reason`; duplicated Rust is caught by the same jscpd
ratchet as the Python (`check-duplication`, baseline only shrinks); the RustSec advisories check (`cargo-deny-advisories`, needs the network) runs at push.
CI runs the same gates once in the job `native`, and the `pre-commit` job skips those hooks.
The hooks `cargo-clippy`, `cargo-doc` and `cargo-test` run on the crates a commit changes plus the crates that depend on
them (`scripts/dev/native_cargo_scoped.sh`, which asks `scripts/codegen/cargo_affected.py`; reverse dependencies come from
`cargo metadata`, a dev-dependency edge selects the crate that declares it and is not followed further, and the files one
crate reads from another without a dependency are listed in that script). The `cargo-test` hook runs the tests with
`cargo nextest run` and then the doc tests with `cargo test --doc`, so a commit that touches `engine/` needs
`cargo-nextest` at the version in `engine/.config/nextest.toml`; `NEXTEST_TEST_THREADS` sets its thread count (default
16). nextest runs each test in its own process, and the job `native` still runs `cargo test`. A change to `Cargo.lock`, the workspace `Cargo.toml`, a toolchain file, `.cargo/` or an engine file no crate
owns, and a merge commit whose diff against its first parent cannot be read, run the whole workspace (a merge is scoped by that diff, not by the files pre-commit passes, which include the mainline's earlier changes). Nothing is skipped: the job `native` and the
wave run the whole workspace, and `OP_CARGO_SCOPE=workspace` makes a local run do the same (plan
[11](docs/design/v080_rust/11_build_test_once_plan.md) section 2.2).
`Cargo.lock` is committed and every command passes `--locked`. A new dependency's licence must be on
the allow-list in `engine/deny.toml` (each entry is compatible with this repository's
AGPL-3.0-or-later); a vendored or derived source is listed in `ATTRIBUTION.md`.

## Commit conventions

**Conventional commits**, imperative mood: `<type>(<scope>): <summary>`.
Types: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `build`,
`chore`, `security`, `perf`, `ci`. The `commit-msg` hook checks the format.

Examples from this repo's history:

- `feat(curation): add generic YOLO label import`
- `fix(config): unify feature-flag and crop-cache env vars across router and service layers`
- `docs(curation): add the curation user guide`

**Merge commits, never squash.** This repo preserves history with
`git merge --no-ff` (or rebase-then-merge) rather than squash-merging —
each commit is treated as a documentation artifact of what changed and
why. Please don't ask for a squash merge on your PR.

**Never bypass hooks or signing** — no `--no-verify`, no
`--no-gpg-sign`. If a pre-commit hook fails, fix the underlying issue
rather than skipping it.

## Pull requests

- Keep PRs scoped to one logical change; large mechanical renames
  (e.g. a service rename) should be their own PR, separate from
  functional changes.
- CI (`.github/workflows/ci.yml`) runs the offline pytest suite and
  `pre-commit run --all-files` on every PR — both must be green. Changes under
  `docs-site/` also build the documentation site (`docs.yml`).
- A change that moves the API or wire format includes the regenerated
  `contracts/`.
- No compatibility shims: when a route, field or setting is replaced, delete
  the old one in the same change and update the docs that named it.
- If your change touches `docs/`, run
  `.venv/bin/python -m pytest tests/test_doc_links.py -q --no-cov`
  locally first — it catches dangling relative markdown links.

## Leak discipline (if you're porting from a private reference)

If you're contributing code that started life in a private/internal
codebase, genericize it before it lands: no internal product names,
internal namespace prefixes, internal host paths, or licensed-corpus
names in anything committed. See
`docs/design/curation_design_rationale.md` for the pattern this repo
already follows (the frozen wire contract) when porting domain-specific code into a generic subsystem.
