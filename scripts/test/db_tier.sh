#!/bin/bash
# The db tier: its xdist part (tier py-db) and its event-cursor part (tier py-db-events), at the same time.
#
#   scripts/test/db_tier.sh [--workers N] [--files LIST]
#
#   --workers N   pytest-xdist workers (default 12); each starts a PostgreSQL of its own
#   --files LIST  only the test files LIST names, one per line (make test-db-affected)
#
# The event-cursor tests wait for the oldest open transaction of their whole server, so they run in one process
# against a server no other test uses (tests/fixtures/postgres_events.py). That server is their own container, so the
# two parts can run side by side; the second one's output is printed after the first's (.claude/tmp/db-events.log).
#
# With the seed server healthy (make test-seed-server) seeded modules copy cached seeds; a caller's
# OP_TEST_SEED_SERVER_URL wins; with neither, each worker builds its seeds in its own server.
#
# Each run leaves three files in the main checkout's .claude/cache, shared by every worktree: the seconds of each test
# and of each seed build, which put the longest files first next time (tests/fixtures/db_xdist_grouping.py; the db tier
# of scripts/test/round.sh reads them too), and the functions each test file ran, which
# scripts/test/affected_db_tests.py reads (tests/fixtures/db_code_map.py).
set -euo pipefail

misuse() {
    echo "db_tier: $1" >&2
    exit 2
}

workers=12
files=''
while [[ $# -gt 0 ]]; do
    [[ $# -ge 2 ]] || misuse "$1 needs a value"
    case $1 in
        --workers) workers=$2 ;;
        --files) files=$(realpath -- "$2") ;;
        *) misuse "unknown argument $1" ;;
    esac
    shift 2
done

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
py=$PWD/.venv/bin/python
main=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
cache=$main/.claude/cache
events_log=$PWD/.claude/tmp/db-events.log
mkdir -p "$cache" .claude/tmp

seed_health=$(docker inspect --format '{{.State.Health.Status}}' op-test-seed-seed-pg-1 2> /dev/null || true)
if [[ -z ${OP_TEST_SEED_SERVER_URL:-} && $seed_health == healthy ]]; then
    OP_TEST_SEED_SERVER_URL=$(PYTHONPATH=tests "$py" -m fixtures.seed_server url)
    export OP_TEST_SEED_SERVER_URL
fi
export OP_TEST_DB_CODE_MAP=$cache/db_code_map.json
export OP_TEST_DB_SIZE_LOG=${OP_TEST_DB_SIZE_LOG:-$cache/test_seed_builds.jsonl}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# An option that takes a path is written with "=": pytest looks for its root folder before it knows every option, and a
# separate path outside this checkout would move the root (docs.pytest.org, "Finding the rootdir").
run=("$py" -m pytest tests/ -q --no-cov "--rootdir=$PWD")
[[ -z $files ]] || run+=("--db-files=$files")
db_marker=$("$py" scripts/test/tiers.py marker py-db)
events_marker=$("$py" scripts/test/tiers.py marker py-db-events)

"${run[@]}" -p no:xdist -m "$events_marker" > "$events_log" 2>&1 &
events_pid=$!
trap 'kill "$events_pid" 2>/dev/null || true' EXIT

db_rc=0
"${run[@]}" -n "$workers" --store-durations "--durations-path=$cache/test_durations_db.json" -m "$db_marker" || db_rc=$?
events_rc=0
wait "$events_pid" || events_rc=$?
cat "$events_log"

# With --files, "no test selected" (exit 5) is a fair answer of one part, never of both.
if [[ -n $files && $db_rc != "$events_rc" ]]; then
    [[ $db_rc != 5 ]] || db_rc=0
    [[ $events_rc != 5 ]] || events_rc=0
fi
[[ $db_rc != 0 ]] || db_rc=$events_rc
exit "$db_rc"
