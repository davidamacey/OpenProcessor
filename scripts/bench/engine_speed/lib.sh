# shellcheck shell=bash
# shellcheck disable=SC2034  # the variables are read by the scripts that source this file
# Shared by the scripts of this folder (sourced, not run). README.md says what the kit does.

KIT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$KIT_DIR/../../.." && pwd)
KIT_LABEL=op.bench.kit=engine_speed

# The engine under test. The port base is the gRPC port; base+1 is /metrics and base+2 the video service.
ENGINE_NAME=${BENCH_NAME:-op-perfbase-frame-engine}
PORT_BASE=${BENCH_PORT_BASE:-6901}

die() {
    echo "$*" >&2
    exit 1
}

# The usage text of a script is the comment block under its first line.
usage() { sed -n '2,/^[^#]/{/^#/s/^# \{0,1\}//p}' "$0"; }

# Where the engine container's cgroup folder is, by container id (another cgroup driver puts it elsewhere).
CGROUP_ROOT=${BENCH_CGROUP_ROOT:-/sys/fs/cgroup/docker}

# Whether the last line of LABEL in a row file is a result: photos answered and none failed. The load client's
# own exit code cannot say it, because the rows are run with --allow-failures.
row_is_clean() { # ROWS_FILE LABEL
    local line
    line=$(grep -F "\"label\":\"$2\"" "$1" 2> /dev/null | tail -n 1) || true
    [[ $line == *'"failed":0,'* && $line != *'"photos":0,"failed":'* ]]
}

default_results() { echo "$REPO_ROOT/artifacts_local/reports/engine_baseline_$(date +%F)"; }

# A /metrics snapshot. A snapshot that cannot be taken does not stop the pass.
snapshot() { # FILE
    curl -fsS --max-time 10 "http://127.0.0.1:$((PORT_BASE + 1))/metrics" > "$1" \
        || echo "  no /metrics snapshot: $1" >&2
}
