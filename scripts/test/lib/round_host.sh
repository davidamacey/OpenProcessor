# shellcheck shell=bash
# shellcheck disable=SC2034  # the globals are read by round.sh and the other libraries
# Phase 1 of scripts/test/round.sh, the CPU tracks (plan 20 section 5.2): A offline Python, B database,
# C hooks, Rust host and the other host Python tiers, D frontend. Each tier_<name> function runs the tier's
# steps; what a tier selects (marker expression, paths) is read from scripts/test/tiers.toml, never written
# twice. pytest: `-m` after the ini addopts wins (https://docs.pytest.org/en/stable/reference/reference.html,
# addopts); OP_GATE_STRICT=1 is exported by round.sh.

# _pytest TIMEOUT_S [pytest args...]: this tier's selection (its ids recorded first), JUnit and skip reasons (-rs).
_pytest() {
    local timeout_s=$1 expr junit
    shift
    expr=$(tier_get "$CUR_TIER" select)
    junit="$OUT/$(tier_get "$CUR_TIER" junit)"
    local -a paths=()
    mapfile -t paths < <(tier_get "$CUR_TIER" paths)
    step collect-ids 3600 env "GATE_PYTHON=$PY" scripts/dev/gate_collect_ids.sh "$CUR_TIER" "$OUT" "${paths[@]}" -m "$expr"
    step pytest "$timeout_s" "$PY" -m pytest "${paths[@]}" -q --no-cov -rs -p no:cacheprovider \
        -m "$expr" --junitxml="$junit" "$@"
}

# The seed server (docker/test/compose.seed.yml, `make test-seed-server`) holds the database seeds the db tier copies.
_seed_server_env() {
    printf '%s' "make test-seed-server && export OP_TEST_SEED_SERVER_URL=\"\$(PYTHONPATH=tests $PY -m fixtures.seed_server url)\""
}

# The hooks the selected tiers do the work of; pre-commit skips them (SKIP, https://pre-commit.com/#temporarily-disabling-hooks).
covered_hooks() {
    local tier
    {
        while IFS= read -r tier; do
            tier_selected "$tier" && [[ -n $(tier_track "$tier") ]] && tier_get "$tier" covers_hooks
        done < <(tier_names)
    } | sort -u | paste -sd, -
}

tier_py_offline() {
    _pytest 10800 -n "${ROUND_OFFLINE_WORKERS:-16}"
}

tier_py_db() {
    local junit expr
    junit="$OUT/$(tier_get "$CUR_TIER" junit)"
    expr=$(tier_get "$CUR_TIER" select)
    step_sh_pinned pytest 14400 "$(_seed_server_env) && $(ids_collect_text "$CUR_TIER" tests/ "$expr") && exec \"$PY\" -m pytest tests/ -q --no-cov -rs -p no:cacheprovider -m '$expr' -n 8 --junitxml='$junit'"
}

# The event-cursor tests own a server's LISTEN channel: one process, no xdist (pyproject marker events_server).
tier_py_db_events() {
    local junit expr
    junit="$OUT/$(tier_get "$CUR_TIER" junit)"
    expr=$(tier_get "$CUR_TIER" select)
    step_sh_pinned pytest 7200 "$(_seed_server_env) && $(ids_collect_text "$CUR_TIER" tests/ "$expr") && exec \"$PY\" -m pytest tests/ -q --no-cov -rs -p no:cacheprovider -m '$expr' -p no:xdist --junitxml='$junit'"
}

# Rust tiers: cargo runs in engine/ (rust-toolchain.toml), into the round's own target dir (exported by round.sh).
# _nextest ARCHIVE PROFILE [TIMEOUT_S [ENV=value ...]]: the tier's ids, then the archive's tests under the profile.
_nextest() {
    local archive=$1 profile=$2 timeout_s=${3:-7200}
    shift $(($# < 3 ? $# : 3))
    ids_nextest "$archive"
    CUR_DIR="$ROOT/engine"
    step nextest "$timeout_s" env "$@" cargo nextest run --archive-file "$OUT/archives/$archive.tar.zst" --profile "$profile"
}

# The test-threads = 1 and report-skipped = "all" of each profile are in engine/.config/nextest.toml.
tier_rust_db() {
    _nextest db db
    junit_nextest db
}

tier_rust_host() {
    CUR_DIR="$ROOT/engine"
    step fmt 1800 cargo fmt --all -- --check
    step clippy 7200 env CARGO_BUILD_JOBS=12 cargo clippy --workspace --all-targets --locked -- -D warnings
    step doc 3600 env CARGO_BUILD_JOBS=12 RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --locked
    _nextest default host
    # nextest does not run doctests (https://nexte.st/docs/running/#doctests)
    CUR_DIR="$ROOT/engine"
    step doctests 3600 env CARGO_BUILD_JOBS=12 cargo test --doc --workspace --locked
    step deny 1800 cargo deny check licenses bans sources
    step shear 1800 cargo shear --deny-warnings --locked
    step deny-advisories 1800 cargo deny check advisories
    junit_nextest host
}

tier_rust_host_data() {
    _nextest host-data host-data
    junit_nextest host-data
}

tier_precommit() {
    local skip
    skip=$(covered_hooks)
    step all-files 7200 env "SKIP=$skip" "$(dirname "$PY")/pre-commit" run --all-files
    step pre-push 7200 env "SKIP=$skip" "$(dirname "$PY")/pre-commit" run --all-files --hook-stage pre-push
    junit_steps
}

tier_py_native() { _pytest 3600; }
tier_py_families() { _pytest 3600; }
tier_py_host_data() { _pytest 3600; }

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
    step vitest 3600 npx vitest run --maxWorkers=6 --reporter=junit --outputFile="$OUT/$(tier_get fe-unit junit)"
}

# The stubbed browser suite (plus whatever targets scripts/run-e2e.mjs names by default); it builds the app once
# per session itself (frontend/e2e/harness/server.py), so there is no separate build step. PYTEST_ADDOPTS is read
# by the pytest it starts (https://docs.pytest.org/en/stable/reference/reference.html#envvar-PYTEST_ADDOPTS).
tier_fe_e2e() {
    CUR_DIR="$ROOT/frontend"
    step e2e 7200 env "PYTEST_ADDOPTS=--junitxml=$OUT/$(tier_get fe-e2e junit)" xvfb-run -a npm run test:e2e
}

track_cpu_a() { tier_run py-offline; }
track_cpu_b() {
    tier_run py-db
    tier_run py-db-events
    tier_run rust-db
    tier_run db-scale
}
track_cpu_c() {
    tier_run precommit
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
}
