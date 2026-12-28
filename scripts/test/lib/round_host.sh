# shellcheck shell=bash
# shellcheck disable=SC2034  # the globals are read by round.sh and the other libraries
# Phase 1 of scripts/test/round.sh, the CPU tracks (plan 20 section 5.2): A offline Python, B database,
# C Rust host and the other host Python tiers, D frontend and hooks. Each tier_<name> function runs the tier's
# steps; what a tier selects (marker expression, paths) is read from scripts/test/tiers.toml, never written
# twice. pytest: `-m` after the ini addopts wins (https://docs.pytest.org/en/stable/reference/reference.html,
# addopts); OP_GATE_STRICT=1 is exported by round.sh.

# One thread per numeric library in every worker: with the default each of the 16 workers starts a thread per core
# (OpenMP: https://www.openmp.org/spec-html/5.2/openmpse59.html OMP_NUM_THREADS; PyTorch honours it, as do MKL and OpenBLAS).
ROUND_THREAD_CAP="OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"

# _pytest TIMEOUT_S [pytest args...]: this tier's selection (its ids recorded first), JUnit and skip reasons (-rs).
_pytest() {
    local timeout_s=$1 expr junit
    shift
    expr=$(tier_get "$CUR_TIER" select)
    junit="$OUT/$(tier_get "$CUR_TIER" junit)"
    local -a paths=()
    mapfile -t paths < <(tier_get "$CUR_TIER" paths)
    step collect-ids 3600 env "GATE_PYTHON=$PY" scripts/dev/gate_collect_ids.sh "$CUR_TIER" "$OUT" "${paths[@]}" -m "$expr"
    step pytest "$timeout_s" ${_pytest_env[@]+"${_pytest_env[@]}"} "$PY" -m pytest "${paths[@]}" -q --no-cov -rs -p no:cacheprovider \
        -m "$expr" --junitxml="$junit" "$@"
}

# The seed server (docker/test/compose.seed.yml, `make test-seed-server`) holds the database seeds the db tier copies;
# `-o postgres-image` (make --old-file) leaves the image alone: it is the round's own, tagged in phase 0. So does
# OP_TEST_POSTGRES_IMAGE_BUILT for the test processes: a worker that builds it again moves the tag to another image id,
# and the seed server is then refused (tests/fixtures/postgres.py, IMAGE_BUILT_ENV).
_seed_server_env() {
    printf '%s' "make -o postgres-image test-seed-server && export OP_TEST_POSTGRES_IMAGE_BUILT=1 OP_TEST_SEED_SERVER_URL=\"\$(PYTHONPATH=tests $PY -m fixtures.seed_server url)\""
}

# The hooks the selected tiers (a green one of an earlier run too) do the work of; pre-commit skips them (SKIP, https://pre-commit.com/#temporarily-disabling-hooks).
covered_hooks() {
    local tier
    {
        while IFS= read -r tier; do
            { tier_selected "$tier" || [[ -n ${GREEN[$tier]:-} ]]; } && [[ -n $(tier_track "$tier") ]] && tier_get "$tier" covers_hooks
        done < <(tier_names)
    } | sort -u | paste -sd, -
}

# `--dist worksteal`: with the default `load` the installer folder sat on two workers (CONTRIBUTING.md, "Parallel runs";
# https://pytest-xdist.readthedocs.io/en/stable/distribution.html). `_pytest_env` is read by _pytest.
# The hang limit of one test in the round, where every track runs at once. The commit gate keeps pyproject's 120 s: that
# is where a slow test is to be caught, and a round hours in is not. `--timeout` beats the ini value and never a marker
# (https://pypi.org/project/pytest-timeout/); tests/fixtures/timeout_budgets.py raises its tier budget to it.
ROUND_OFFLINE_TEST_LIMIT_S=600
ROUND_DB_TEST_LIMIT_S=1200

tier_py_offline() {
    local -a _pytest_env
    read -r -a _pytest_env <<< "env $ROUND_THREAD_CAP"
    _pytest 10800 -n "${ROUND_OFFLINE_WORKERS:-16}" --dist worksteal --timeout "$ROUND_OFFLINE_TEST_LIMIT_S"
}

# No `--dist` here: worksteal would split a module over workers and each would rebuild its seed; the plugin in
# tests/fixtures picks loadfile. The worker count is `make test-db`'s default.
# The order of the files comes from what earlier runs recorded in the main checkout (scripts/test/db_tier.sh writes the
# seconds per test; the seed builds are recorded by both). A round does not store its own seconds: its seed cache is cold,
# so they hold the waits for seed builds.
tier_py_db() {
    local junit expr cache=$MAIN_ROOT/.claude/cache
    junit="$OUT/$(tier_get "$CUR_TIER" junit)"
    expr=$(tier_get "$CUR_TIER" select)
    step_sh_pinned pytest 14400 "mkdir -p '$cache' && $(_seed_server_env) && $(ids_collect_text "$CUR_TIER" tests/ "$expr") && exec env $ROUND_THREAD_CAP OP_TEST_DB_SIZE_LOG='$cache/test_seed_builds.jsonl' \"$PY\" -m pytest tests/ -q --no-cov -rs -p no:cacheprovider -m '$expr' -n ${ROUND_DB_WORKERS:-12} --timeout=$ROUND_DB_TEST_LIMIT_S --durations-path='$cache/test_durations_db.json' --junitxml='$junit'"
}

# The event-cursor tests own a server's LISTEN channel: one process, no xdist (pyproject marker events_server).
tier_py_db_events() {
    local junit expr
    junit="$OUT/$(tier_get "$CUR_TIER" junit)"
    expr=$(tier_get "$CUR_TIER" select)
    step_sh_pinned pytest 7200 "$(_seed_server_env) && $(ids_collect_text "$CUR_TIER" tests/ "$expr") && exec \"$PY\" -m pytest tests/ -q --no-cov -rs -p no:cacheprovider -m '$expr' -p no:xdist --timeout=$ROUND_DB_TEST_LIMIT_S --junitxml='$junit'"
}

# Rust tiers: cargo runs in engine/ (rust-toolchain.toml), from the archives of phase 0. The archive is unpacked into the
# round's own folder (--extract-to, removed with the tier), `--no-fail-fast` lets every test report, and the JUnit report
# is read from the one place junit_nextest names. The profile's `default-filter` and `report-skipped = "all"` are in
# engine/.config/nextest.toml; ids_nextest lists with the same profile, so the verdict compares like with like.
# _nextest ARCHIVE PROFILE [TIMEOUT_S [ENV=value ...]]: the tier's ids, then its tests under the profile.
_nextest() {
    local archive=$1 profile=$2 timeout_s=${3:-7200} extract
    shift $(($# < 3 ? $# : 3))
    extract=$(nextest_extract_dir "$CUR_TIER")
    nextest_prepare "$profile"
    ids_nextest "$archive" "$profile"
    CUR_DIR="$ROOT/engine"
    step nextest "$timeout_s" env "$@" cargo nextest run --archive-file "$OUT/archives/$archive.tar.zst" \
        --extract-to "$extract" --extract-overwrite --profile "$profile" --no-fail-fast
}

tier_rust_host() {
    CUR_DIR="$ROOT/engine"
    step fmt 1800 cargo fmt --all -- --check
    step clippy 7200 env CARGO_BUILD_JOBS=12 cargo clippy --workspace --all-targets --locked -- -D warnings
    step doc 3600 env CARGO_BUILD_JOBS=12 RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --locked
    _nextest cpu host
    # nextest does not run doctests (https://nexte.st/docs/running/#doctests)
    CUR_DIR="$ROOT/engine"
    step doctests 3600 env CARGO_BUILD_JOBS=12 cargo test --doc --workspace --locked
    step deny 1800 cargo deny check licenses bans sources
    step shear 1800 cargo shear --deny-warnings --locked
    step deny-advisories 1800 cargo deny check advisories
    step kernels 1800 cargo xtask kernels check
    junit_nextest host
}

# OP_MEDIA_OUT is where the list test writes its capture lines, an output: the round owns it (the file named in the inputs
# lived in a folder nobody made, and the write failed with NotFound).
tier_rust_host_data() {
    _nextest cpu host-data 7200 "OP_MEDIA_OUT=$OUT/rust-host-data.media_out.jsonl"
    junit_nextest host-data
}

# prek (CONTRIBUTING.md, "Hooks") runs the hooks of one priority side by side on the track's cores; upstream pre-commit
# ran the same hooks one after another. -v writes each hook's duration into the log.
tier_precommit() {
    local skip
    skip=$(covered_hooks)
    step all-files 7200 env "SKIP=$skip" "$(dirname "$PY")/prek" run --all-files -v --no-progress
    step pre-push 7200 env "SKIP=$skip" "$(dirname "$PY")/prek" run --all-files --hook-stage pre-push -v --no-progress
    junit_steps
}

# The engine is built before the tests: built by their session fixture it had the first test's time limit, and a
# cold build of a loaded host took longer. The fixture's own build is then a no-op.
tier_py_native() {
    CUR_DIR="$ROOT/engine"
    step build-engine 3600 env CARGO_BUILD_JOBS=12 cargo build --release --locked -p frame_engine -p op_print
    CUR_DIR="$ROOT"
    _pytest 3600
}
tier_py_families() { _pytest 3600; }
# Video set V is the folder the Rust device tests call OP_VIDEO_SET_V and the set's own script VIDEO_SET_V_ROOT; the caption
# test reads the second name, the inputs file holds the first.
tier_py_host_data() {
    local -a _pytest_env=(env "VIDEO_SET_V_ROOT=$(input_value OP_VIDEO_SET_V)")
    _pytest 3600
}

# The checks that are not hooks (the hooks run in precommit): the release ancestry, the released Alembic
# revisions, and the documentation site's types and build.
tier_release_checks() {
    step ancestry 600 python3 scripts/release/check_release_ancestry.py
    step released-revisions 600 "$PY" scripts/db/released_revisions.py --check
    CUR_DIR="$ROOT/docs-site"
    step docs-site-typecheck 1800 npm run typecheck
    step docs-site-build 3600 npm run build
    junit_steps
}

tier_fe_unit() {
    CUR_DIR="$ROOT/frontend"
    step vitest 3600 npx vitest run --maxWorkers=75% --reporter=junit --outputFile="$OUT/$(tier_get fe-unit junit)"
}

# The stubbed browser suite (plus whatever targets scripts/run-e2e.mjs names by default); it builds the app once
# per session itself (frontend/e2e/harness/server.py), so there is no separate build step. PYTEST_ADDOPTS is read
# by the pytest it starts (https://docs.pytest.org/en/stable/reference/reference.html#envvar-PYTEST_ADDOPTS).
tier_fe_e2e() {
    CUR_DIR="$ROOT/frontend"
    fe_collect_ids fe-e2e 'not live and not writes and not ui_acceptance' e2e/stubbed e2e/audit
    # A snapshot mismatch writes expected, actual and diff pictures to the plugin's failures path; it goes into the round
    # folder so a red is read from there (the plugin documents the ini option `playwright_visual_snapshot_failures_path`).
    step e2e 7200 env "PYTEST_ADDOPTS=--junitxml=$OUT/$(tier_get fe-e2e junit) -o playwright_visual_snapshot_failures_path=$OUT/fe-e2e.visual-failures" xvfb-run -a npm run test:e2e
}

# fe_collect_ids TIER EXPR PATH...: the ids a Playwright tier selects. The tiers are pytest runs of frontend/e2e (its own
# venv and e2e/pytest.ini, whose addopts carry the default -m that EXPR repeats), so they are collected the same way as
# the Python tiers: the verdict then proves none was selected and never ran, and no id is in two tiers.
fe_collect_ids() {
    local tier=$1 expr=$2
    shift 2
    CUR_DIR="$ROOT/frontend"
    step collect-ids 1800 env "GATE_PYTHON=$ROOT/frontend/e2e/.venv/bin/python" "$ROOT/scripts/dev/gate_collect_ids.sh" "$tier" "$OUT" -c e2e/pytest.ini "$@" -m "$expr"
}

track_cpu_a() { tier_run py-offline; }
track_cpu_b() {
    tier_run py-db
    tier_run py-db-events
}
track_cpu_c() {
    tier_run rust-host
    tier_run rust-host-data
    tier_run py-native
    tier_run py-families
    tier_run py-host-data
    tier_run release-checks
}
track_cpu_d() {
    tier_run fe-unit
    tier_run fe-e2e
    tier_run precommit
}
