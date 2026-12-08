#!/bin/bash
# One round of the UX audit's step A: build the app, serve it once, then collect the controls
# (pictures and inventory), press every control and collect the words, all on stub data.
#
#   frontend/e2e/audit/run_round.sh OUT_DIR [ROUTE...]
#
# ROUTE is text a view's id or path must contain (several allowed); none means every view, which
# is the round to run: `projects` and the other non-library screens are in it. Each of the three
# scripts runs on its own browsers, JOBS of them (default 4), so a whole round needs no shards and
# writes `controls.json`, `presses.json` and `words.json` into OUT_DIR.
#
# Environment: WIDTHS (comma-separated screen widths; default the seven of collect_controls.py),
# JOBS (browsers per script), PORT (preview port, default 4174), PY (the e2e
# environment's python; default frontend/e2e/.venv/bin/python), SKIP_BUILD=1 to serve a build that
# is already there, RESUME=1 to keep the states a stopped round of the same build already finished. Do not run it on a host that is busy: three scripts times JOBS browsers.
set -eu -o pipefail

if [[ $# -lt 1 ]]; then
    sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
OUT=$(realpath -m "$1")
shift
FRONTEND=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-$FRONTEND/e2e/.venv/bin/python}
JOBS=${JOBS:-4}
PORT=${PORT:-4174}
URL=http://localhost:$PORT
ROUTES=()
for route in "$@"; do ROUTES+=(--route "$route"); done

mkdir -p "$OUT"
cd "$FRONTEND" || exit 1
if [[ -z "${SKIP_BUILD:-}" ]]; then
    nice -n 5 timeout 900 npm run build > "$OUT/build.log" 2>&1 || {
        echo "build failed: $OUT/build.log"; exit 1
    }
fi
# The preview server and each script run in their own process group (`setsid`), so one group kill
# at exit takes a script's browsers and workers with it. The trap runs on an outer timeout's TERM
# as well as on a normal exit; without it the scripts kept running against a dead server.
GROUPS_TO_KILL=()
stop_groups() {
    trap - EXIT
    local g
    for g in "${GROUPS_TO_KILL[@]}"; do kill -TERM -- "-$g" 2> /dev/null || true; done
    sleep 1
    for g in "${GROUPS_TO_KILL[@]}"; do kill -KILL -- "-$g" 2> /dev/null || true; done
}
trap stop_groups EXIT
trap 'exit 143' TERM INT
setsid timeout 21600 node node_modules/.bin/vite preview --port "$PORT" --strictPort > "$OUT/preview.log" 2>&1 &
GROUPS_TO_KILL+=($!)
for _ in $(seq 60); do
    curl -sf -o /dev/null "$URL" && break
    sleep 1
done
curl -sf -o /dev/null "$URL" || {
    echo "preview did not start: $OUT/preview.log"; exit 1
}

PIDS=()
for script in collect_controls press_controls collect_words; do
    # `timeout` makes its own process group, out of reach of a kill on this one: this shell passes
    # TERM to it, and `timeout` then signals its whole group (the script, its browsers, its workers).
    LOG="$OUT/$script.log" setsid bash -c '
    nice -n 5 timeout 14400 "$@" > "$LOG" 2>&1 &
    job=$!
    trap "kill -TERM $job 2>/dev/null" TERM
    wait "$job"
    rc=$?
    while kill -0 "$job" 2>/dev/null; do wait "$job"; rc=$?; done
    echo "exit $rc" >> "$LOG"
  ' _ "$PY" "e2e/audit/$script.py" "$OUT" --app-url "$URL" --jobs "$JOBS" ${WIDTHS:+--widths "$WIDTHS"} ${RESUME:+--resume} "${ROUTES[@]}" &
    PIDS+=($!)
    GROUPS_TO_KILL+=($!)
done
wait "${PIDS[@]}" || true
for script in collect_controls press_controls collect_words; do
    echo "$script: $(tail -2 "$OUT/$script.log" | tr '\n' ' ')"
done
