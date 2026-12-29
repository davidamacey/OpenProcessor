#!/bin/bash
# The video rows: the bench3 video client against the standalone engine's video service.
#
#   video_rows.sh --tag TAG [--results DIR] [--clips DIR]
#
#   --tag TAG      names the pass; rows go to RESULTS/video/video_TAG.jsonl, one JSON line a row
#   --results DIR  the results folder (artifacts_local/reports/engine_baseline_DATE)
#   --clips DIR    the clip lists of make_clips.py (RESULTS/video/clips)
#
# The engine is the one of engine_up.sh (BENCH_NAME, BENCH_PORT_BASE). Run from any folder. PYTHON names
# the interpreter (the checkout's .venv). A row already in the row file is skipped.
#
# A row whose client fails writes no row. The other rows still run; the script then says "rows failed: ..."
# and exits 1.
set -euo pipefail
# shellcheck source-path=SCRIPTDIR source=lib.sh
source "$(dirname "$0")/lib.sh"

tag='' results='' clips=''
while [[ $# -gt 0 ]]; do
    case $1 in
        --tag)
            tag=${2:?--tag needs a name}
            shift 2
            ;;
        --results)
            results=${2:?--results needs a folder}
            shift 2
            ;;
        --clips)
            clips=${2:?--clips needs a folder}
            shift 2
            ;;
        --help | -h)
            usage
            exit 0
            ;;
        *)
            die "unknown argument: $1 (see --help)"
            ;;
    esac
done
[[ -n $tag ]] || die "--tag is required (see --help)"
results=$(realpath -m "${results:-$(default_results)}")
clips=$(realpath -m "${clips:-$results/video/clips}")
python=${PYTHON:-$REPO_ROOT/.venv/bin/python}

out=$results/video/video_$tag.jsonl
metrics=$results/video/video_$tag.metrics
mkdir -p "$metrics" "$results/logs"
cd "$REPO_ROOT"
export_python_sign_in

failed=()
row() { # SET SLOTS, then extra client options
    local set=$1 slots=$2
    shift 2
    local label="$set|$slots|${*:-default}" key log load0
    key="${set}_${slots}_$(echo "${*:-default}" | tr -c 'a-z0-9' '_')"
    log=$results/logs/video_${tag}_$key
    if [[ -f $out ]] && grep -qF "\"label\": \"$label\"" "$out"; then
        echo "skip $label"
        return 0
    fi
    snapshot "$metrics/$key.before"
    load0=$(cut -d' ' -f1 /proc/loadavg)
    echo "$(date -u +%T) row $label load=$load0"
    # --foreground: without it a finished child can leave the wrapper stopped on the terminal (timeout(1)).
    if timeout --foreground 1500 "$python" -m scripts.research.bench3.clients.video --url "127.0.0.1:$((PORT_BASE + 2))" \
        --clips "$clips/$set.json" --slots "$slots" "$@" > "$log.out" 2> "$log.err"; then
        "$python" -c 'import json, sys
row = json.loads(open(sys.argv[1]).read().strip().splitlines()[-1])
row.update(label=sys.argv[2], load1_start=float(sys.argv[3]), load1_end=float(open("/proc/loadavg").read().split()[0]))
print(json.dumps(row))' "$log.out" "$label" "$load0" >> "$out" || failed+=("$label")
    else
        echo "  FAILED $label: $(tail -c 400 "$log.err")"
        failed+=("$label")
    fi
    snapshot "$metrics/$key.after"
}

for set in h264_1080p30_phone16 hevc_1080p30_phone16; do
    for slots in 1 4 16; do row "$set" "$slots"; done
done
row hevc10_1080p_2 2
row h264_1080p60_10 4
row h264_1080p30_phone16 4 --want-faces
for set in h264_720p24_film h264_1080p24_film h264_4k24_film h264_4k60_film; do row "$set" 1; done
row h264_720p24_film_x4 4
if ((${#failed[@]})); then
    printf -v names '%s, ' "${failed[@]}"
    die "rows failed: ${names%, }"
fi
echo "$(date -u +%T) video rows done"
