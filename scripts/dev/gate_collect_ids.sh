#!/bin/bash
# Record which tests a tier selects, so the verdict can prove none were selected and never ran.
#
#   scripts/dev/gate_collect_ids.sh TIER OUT_DIR [pytest args...]
#
# Runs `pytest --collect-only -q -p no:cacheprovider` with the tier's own arguments (the same marker
# expression and paths as the real run), writes the node ids to OUT_DIR/ids_TIER.txt and the count to
# OUT_DIR/ids_TIER.count, and exits 4 (NOT MEASURED) when the tier selects zero tests.
# `-o addopts=` drops the ini addopts: their `-v` plus `-q` is verbosity 0, which prints a tree of
# <Function ...> lines instead of node ids. Every tier passes its own -m, so the ini -m is not needed.
# GATE_PYTHON is the interpreter (default .venv/bin/python under the repo root).
set -u

if [[ $# -lt 2 ]]; then
    sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
TIER=$1
OUT=$2
shift 2
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PY=${GATE_PYTHON:-$ROOT/.venv/bin/python}
mkdir -p "$OUT"
"$PY" -m pytest --collect-only -q -p no:cacheprovider -o addopts= "$@" > "$OUT/collect_${TIER}.log" 2>&1
RC=$?
# A node id is the only kind of line with "::"; the summary and warnings are not.
grep '::' "$OUT/collect_${TIER}.log" > "$OUT/ids_${TIER}.txt" || true
COUNT=$(wc -l < "$OUT/ids_${TIER}.txt")
echo "$COUNT" > "$OUT/ids_${TIER}.count"
echo "gate_collect_ids: $TIER selects $COUNT tests (pytest exit $RC)"
if [[ "$COUNT" -eq 0 ]]; then
    echo "NOT MEASURED: tier $TIER selects zero tests" >&2
    exit 4
fi
exit 0
