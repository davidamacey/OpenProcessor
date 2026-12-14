#!/bin/bash
# Chapter 2 gate: the rows no wave sweep ran (seed at scale, rebuild checks, two-process load, plan tests
# at the chapter's size, schema dump). It takes no lock: the coordinator wraps the call in oplock.sh, and it
# measures plans, correctness and counts, never time.
#
# Usage: scripts/validation/ch2_gate.sh --project SLUG [--rows N] [--compose-project NAME]
#                                       [--only seed|rebuild|load|plans|schema] [--help]
#   --project           slug of the seeded project (the seed part creates it)
#   --rows              photos for the seed part (1000000 or 10000000 are the gate sizes)
#   --compose-project   compose project of the stack, for the schema part
#   --only PART         run one part; without it all five run in the order above. A part that fails
#                       stops the run (exit 1); a usage error exits 2.
#   Every part has a time bound (timeout(1)); a part that exceeds it stops the run with exit 1.
# Bounds in seconds, sized for 1,000,000 photos on a shared host (the rebuild part folds the project three
# times); raise them for 10,000,000: CH2_TIMEOUT_SEED (default 7200), CH2_TIMEOUT_REBUILD (14400),
# CH2_TIMEOUT_LOAD (3600), CH2_TIMEOUT_PLANS (7200), CH2_TIMEOUT_SCHEMA (300).
#   A rebuild part killed by its bound leaves the schema ch2_gate and half-built derived rows; the next
#   rebuild part notices the schema, empties the derived rows and rebuilds them before it checks anything.
# Environment: PYTHON (default .venv/bin/python of the checkout). The plans part needs
#   OP_TEST_DATABASE_URL (superuser URL of the server that holds the seeded database); it sets
#   OP_CH2_SEED_DATABASE to OP_DB_NAME (default openprocessor), so the db fixture reads that database.
set -e

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
PROJECT=""
ROWS=""
COMPOSE_PROJECT=""
ONLY=""

usage() { sed -n '2,/^set -e/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() {
    echo "error: $*" >&2; exit 2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --project)
            PROJECT="${2:?--project needs a slug}"; shift 2
            ;;
        --rows)
            ROWS="${2:?--rows needs a number}"; shift 2
            ;;
        --compose-project)
            COMPOSE_PROJECT="${2:?--compose-project needs a name}"; shift 2
            ;;
        --only)
            ONLY="${2:?--only needs a part}"; shift 2
            ;;
        -h | --help)
            usage; exit 0
            ;;
        *) die "unknown argument: $1" ;;
    esac
done

[[ -n "$PROJECT" ]] || die "--project is required"
case "$ONLY" in "" | seed | rebuild | load | plans | schema) ;; *) die "--only: one of seed rebuild load plans schema" ;; esac

wanted() { [[ -z "$ONLY" || "$ONLY" == "$1" ]]; }

# run_part NAME COMMAND...: the command under the part's time bound, CH2_TIMEOUT_<NAME in capitals>.
run_part() {
    local name="$1" limit_var limit status=0
    shift
    limit_var="CH2_TIMEOUT_$(echo "$name" | tr '[:lower:]' '[:upper:]')"
    limit="${!limit_var:-${DEFAULT_TIMEOUT[$name]}}"
    [[ "$limit" =~ ^[0-9]+$ && "$limit" -gt 0 ]] || die "$limit_var must be a positive number of seconds, not '$limit'"
    timeout "$limit" "$@" || status=$?
    if [[ "$status" -eq 124 ]]; then
        echo "error: part '$name' exceeded its bound of $limit s ($limit_var)" >&2
        exit 1
    fi
    [[ "$status" -eq 0 ]] || exit "$status"
}
declare -A DEFAULT_TIMEOUT=([seed]=7200 [rebuild]=14400 [load]=3600 [plans]=7200 [schema]=300)

if wanted seed; then
    [[ -n "$ROWS" ]] || die "the seed part needs --rows"
    echo "== seed $ROWS photos into $PROJECT"
    run_part seed "$PYTHON" "$HERE/ch2_seed_rows.py" "$ROWS" --project "$PROJECT"
fi

if wanted rebuild; then
    echo "== derived rebuild (acceptance steps 2 and 3)"
    run_part rebuild "$PYTHON" "$HERE/ch2_derived_rebuild.py" --project "$PROJECT"
fi

if wanted load; then
    echo "== two-process load (acceptance step 5)"
    run_part load "$PYTHON" "$HERE/ch2_two_process_load.py" --project "$PROJECT"
fi

if wanted plans; then
    echo "== plan tests at the seeded size (the files of ch2_plan_tests.txt that read the seeded project)"
    [[ -n "${OP_TEST_DATABASE_URL:-}" ]] || die "the plans part needs OP_TEST_DATABASE_URL (the seeded server)"
    mapfile -t FILES < <("$PYTHON" "$HERE/ch2_seed_rows.py" --list-seed-tests)
    [[ "${#FILES[@]}" -gt 0 ]] || die "no listed plan-test file reads the seeded project"
    for f in "${FILES[@]}"; do
        [[ -f "$ROOT/$f" ]] || {
            echo "error: $f is listed in ch2_plan_tests.txt but missing" >&2; exit 1
        }
    done
    cd "$ROOT"
    OP_CH2_SEED_PROJECT="$PROJECT" OP_CH2_SEED_DATABASE="${OP_DB_NAME:-openprocessor}" \
        run_part plans "$PYTHON" -m pytest -q --no-cov -m 'db and not not_at_scale' "${FILES[@]}"
fi

if wanted schema; then
    [[ -n "$COMPOSE_PROJECT" ]] || die "the schema part needs --compose-project"
    echo "== schema dump check"
    run_part schema "$PYTHON" "$ROOT/scripts/codegen/dump_schema.py" --compose-project "$COMPOSE_PROJECT" --check
fi
echo "ch2 gate: green"
