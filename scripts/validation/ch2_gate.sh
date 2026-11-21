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
die() { echo "error: $*" >&2; exit 2; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --project) PROJECT="${2:?--project needs a slug}"; shift 2 ;;
        --rows) ROWS="${2:?--rows needs a number}"; shift 2 ;;
        --compose-project) COMPOSE_PROJECT="${2:?--compose-project needs a name}"; shift 2 ;;
        --only) ONLY="${2:?--only needs a part}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done

[[ -n "$PROJECT" ]] || die "--project is required"
case "$ONLY" in ""|seed|rebuild|load|plans|schema) ;; *) die "--only: one of seed rebuild load plans schema" ;; esac

wanted() { [[ -z "$ONLY" || "$ONLY" == "$1" ]]; }

if wanted seed; then
    [[ -n "$ROWS" ]] || die "the seed part needs --rows"
    echo "== seed $ROWS photos into $PROJECT"
    "$PYTHON" "$HERE/ch2_seed_rows.py" "$ROWS" --project "$PROJECT"
fi

if wanted rebuild; then
    echo "== derived rebuild (acceptance steps 2 and 3)"
    "$PYTHON" "$HERE/ch2_derived_rebuild.py" --project "$PROJECT"
fi

if wanted load; then
    echo "== two-process load (acceptance step 5)"
    "$PYTHON" "$HERE/ch2_two_process_load.py" --project "$PROJECT"
fi

if wanted plans; then
    echo "== plan tests at the seeded size (the files of ch2_plan_tests.txt that read the seeded project)"
    [[ -n "${OP_TEST_DATABASE_URL:-}" ]] || die "the plans part needs OP_TEST_DATABASE_URL (the seeded server)"
    mapfile -t FILES < <("$PYTHON" "$HERE/ch2_seed_rows.py" --list-seed-tests)
    [[ "${#FILES[@]}" -gt 0 ]] || die "no listed plan-test file reads the seeded project"
    for f in "${FILES[@]}"; do
        [[ -f "$ROOT/$f" ]] || { echo "error: $f is listed in ch2_plan_tests.txt but missing" >&2; exit 1; }
    done
    (cd "$ROOT" && OP_CH2_SEED_PROJECT="$PROJECT" OP_CH2_SEED_DATABASE="${OP_DB_NAME:-openprocessor}" "$PYTHON" -m pytest -q --no-cov -m db "${FILES[@]}")
fi

if wanted schema; then
    [[ -n "$COMPOSE_PROJECT" ]] || die "the schema part needs --compose-project"
    echo "== schema dump check"
    "$PYTHON" "$ROOT/scripts/codegen/dump_schema.py" --compose-project "$COMPOSE_PROJECT" --check
fi
echo "ch2 gate: green"
