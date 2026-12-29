#!/bin/bash
# The photo rows: op-fe-loadgen against the standalone engine, the photo's bytes in the request.
#
#   photo_rows.sh --tag TAG --loadgen BIN [options]
#
#   --tag TAG              names the pass; rows go to RESULTS/rows/photos_TAG.jsonl
#   --loadgen BIN          the op-fe-loadgen binary
#   --results DIR          the results folder (artifacts_local/reports/engine_baseline_DATE)
#   --lists DIR            coco_0.3mp.txt, commons_3mp.txt, commons_12mp.txt (RESULTS/lists)
#   --plans DIR            the plan files of make_plans.py (RESULTS/plans)
#   --extra-list NAME=PATH one more photo list, run with the rows of a large-photo set, repeatable
#   --short                only the short row set of a settings A/B
#   --row LIST:PLAN:N      run only this row: photo list LIST, plan PLAN, N photos in flight. Repeatable; the
#                          rows run in the order given. LIST is a list name (coco_0.3mp, commons_3mp,
#                          commons_12mp or an --extra-list name). Not with --short
#   --dry-run              check the lists (and the plan files of --row), print the rows and run nothing: no
#                          card, no container, no load client
#   --gpu-bus-id ID        the card to sample (read from the engine's card when not given)
#   --cpu-stat PATH        the engine's cgroup cpu.stat (/sys/fs/cgroup/docker/ID/cpu.stat)
#   --thread-time          also record the engine's per-thread times (thread_time.py)
#
# The engine is the one of engine_up.sh (BENCH_NAME, BENCH_PORT_BASE). A row already in the row file is
# skipped, so a stopped pass can be run again. Beside each row's /metrics snapshots go NAME.card.csv (the card's
# power, temperature, clock and utilisation, once a second, each line with the time it arrived),
# NAME.answers.jsonl (what each photo was answered with, for report.py compare) and, with --thread-time,
# NAME.threads.json (the threads over the measured window). PYTHON names the interpreter.
#
# A row fails when the load client fails, writes no row, answers no photo or counts a failed one. The other rows
# still run; the script then says "rows failed: ..." and exits 1. BENCH_CGROUP_ROOT is the folder of the
# containers' cgroups (/sys/fs/cgroup/docker).
set -euo pipefail
# shellcheck source-path=SCRIPTDIR source=lib.sh
source "$(dirname "$0")/lib.sh"

tag='' loadgen='' results='' lists='' plans='' short=0 bus='' cpu='' thread_time=0 dry_run=0
declare -A list_of=()
extra=()
chosen=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --tag)
            tag=${2:?--tag needs a name}
            shift 2
            ;;
        --loadgen)
            loadgen=${2:?--loadgen needs a path}
            shift 2
            ;;
        --results)
            results=${2:?--results needs a folder}
            shift 2
            ;;
        --lists)
            lists=${2:?--lists needs a folder}
            shift 2
            ;;
        --plans)
            plans=${2:?--plans needs a folder}
            shift 2
            ;;
        --extra-list)
            [[ ${2:-} == ?*=?* && ${2%%=*} != *[\|/]* ]] || die "--extra-list needs NAME=PATH, NAME without | or /"
            extra+=("${2%%=*}")
            list_of[${2%%=*}]=${2#*=}
            shift 2
            ;;
        --thread-time)
            thread_time=1
            shift
            ;;
        --short)
            short=1
            shift
            ;;
        --row)
            [[ ${2:-} =~ ^.+:[^:|/]+:[1-9][0-9]*$ ]] || die "--row needs LIST:PLAN:N, N a positive number: ${2:-}"
            chosen+=("$2")
            shift 2
            ;;
        --dry-run)
            dry_run=1
            shift
            ;;
        --gpu-bus-id)
            bus=${2:?--gpu-bus-id needs an id}
            shift 2
            ;;
        --cpu-stat)
            cpu=${2:?--cpu-stat needs a path}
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
[[ -n $tag && -n $loadgen ]] || die "--tag and --loadgen are required (see --help)"
((dry_run)) || [[ -x $loadgen ]] || die "not an executable: $loadgen"
((! short || ${#chosen[@]} == 0)) || die "--short or --row, not both"
results=${results:-$(default_results)}
lists=${lists:-$results/lists}
plans=${plans:-$results/plans}

public=(coco_0.3mp commons_3mp commons_12mp)
for set in "${public[@]}"; do list_of[$set]=$lists/$set.txt; done
if ((${#chosen[@]})); then
    needed=(coco_0.3mp) # the warm row
    for spec in "${chosen[@]}"; do
        set=${spec%:*:*} plan=${spec%:*}
        plan=${plan##*:}
        [[ -n ${list_of[$set]:-} ]] || die "no list named $set (--row $spec)"
        [[ -r $plans/$plan.json ]] || die "no plan file: $plans/$plan.json (--row $spec)"
        needed+=("$set")
    done
elif ((short)); then
    needed=(coco_0.3mp "${extra[@]}")
else
    needed=("${public[@]}" "${extra[@]}")
fi
for set in "${needed[@]}"; do
    [[ -r ${list_of[$set]} ]] || die "no photo list: ${list_of[$set]}"
done

if ((! dry_run)); then
    if [[ -z $cpu ]]; then
        cpu=$CGROUP_ROOT/$(docker inspect --format '{{.Id}}' "$ENGINE_NAME")/cpu.stat
    fi
    [[ -r $cpu ]] || die "no cgroup cpu.stat at $cpu"
    if [[ -z $bus ]]; then
        gpu=$(docker inspect --format '{{index .Config.Labels "op.bench.gpu"}}' "$ENGINE_NAME")
        bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$gpu")
    fi
fi

python=${PYTHON:-$REPO_ROOT/.venv/bin/python}
((! thread_time)) || command -v "$python" > /dev/null || die "--thread-time needs an interpreter: $python"

out=$results/rows/photos_$tag.jsonl
metrics=$results/rows/photos_$tag.metrics
((dry_run)) || mkdir -p "$metrics" "$results/logs"

load() { # SET PLAN IN_FLIGHT, then the rest of the load client's options
    local set=$1 plan=$2 n=$3
    shift 3
    # --foreground: without it a finished child can leave the wrapper stopped on the terminal (timeout(1)).
    sign_flags "$loadgen" engine
    timeout --foreground 600 "$loadgen" engine "${sign[@]}" --url "127.0.0.1:$PORT_BASE" --list "${list_of[$set]}" \
        --plan-file "$plans/$plan.json" --in-flight "$n" --no-stats --allow-failures "$@"
}

# The background samplers of the running row, by process id. Each has its own time limit as well, for the case
# that this script is killed outright.
samplers=()
stop_samplers() {
    local pid
    for pid in "${samplers[@]}"; do
        kill "$pid" 2> /dev/null || true
        wait "$pid" 2> /dev/null || true
    done
    samplers=()
}
trap stop_samplers EXIT

start_samplers() { # NAME
    local name=$1 log=$results/logs/photos_${tag}_$1.samplers.log
    # Each line is stamped as it arrives, so report.py can keep the lines of the measured window.
    timeout --foreground 660 stdbuf -oL nvidia-smi \
        --query-gpu=power.draw,temperature.gpu,clocks.current.graphics,utilization.gpu \
        --format=csv,noheader,nounits -i "$bus" -l 1 \
        > >(while IFS= read -r line; do
            printf '%s, %s\n' "${EPOCHREALTIME/,/.}" "$line"
        done > "$metrics/$name.card.csv") 2> "$log" &
    samplers+=($!)
    if ((thread_time)); then
        "$python" "$KIT_DIR/thread_time.py" --container "$ENGINE_NAME" --interval 0.5 --seconds 660 \
            --record "$metrics/$name.threads.samples" 2>> "$log" &
        samplers+=($!)
    fi
}

thread_figures() { # NAME LABEL
    local samples=$metrics/$1.threads.samples figures=$metrics/$1.threads.json
    if "$python" "$KIT_DIR/thread_time.py" --from "$samples" --row "$out" "$2" > "$figures"; then
        rm "$samples"
    else
        rm "$figures"
        echo "  no thread times: $2" >&2
    fi
}

failed=()
fail() { # LABEL WHY
    echo "  FAILED $1 ($2)"
    failed+=("$1")
}

row() { # SET PLAN IN_FLIGHT
    local set=$1 plan=$2 n=$3 label="$1|$2|$3" name="${1}_${2}_${3}" status=0
    if ((dry_run)); then
        echo "row $label"
        return 0
    fi
    if [[ -f $out ]] && grep -qF "\"label\":\"$label\"" "$out"; then
        echo "skip $label"
        row_is_clean "$out" "$label" || fail "$label" "the row already in $out is no result: remove its line"
        return 0
    fi
    snapshot "$metrics/$name.before"
    echo "$(date -u +%T) row $label load=$(cut -d' ' -f1 /proc/loadavg)"
    start_samplers "$name"
    load "$set" "$plan" "$n" --warmup-s 8 --window-s 20 --label "$label" --out "$out" \
        --cpu-stat "$cpu" --gpu-bus-id "$bus" --answers-out "$metrics/$name.answers.jsonl" \
        > "$results/logs/photos_${tag}_$name.log" 2>&1 || status=$?
    stop_samplers
    if ((status)); then
        fail "$label" "exit $status"
    elif ! row_is_clean "$out" "$label"; then
        fail "$label" "no row, no photo answered or failed photos"
    fi
    ((! thread_time)) || thread_figures "$name" "$label"
    snapshot "$metrics/$name.after"
}

# Warm every model once (the box encoder loads on first use). This row is not kept.
((dry_run)) || load coco_0.3mp library_full 8 --warmup-s 30 --window-s 5 --label warm --no-gpu \
    > "$results/logs/photos_${tag}_warm.log" 2>&1 || fail warm "exit $?"

short_rows() {
    local plan set
    for plan in frame library_full only_embed_frame only_detect_crops only_ocr; do row coco_0.3mp "$plan" 32; done
    for set in "${extra[@]}"; do
        for plan in frame library_full only_ocr; do row "$set" "$plan" 32; done
    done
}

full_rows() {
    local singles=(only_detect only_embed_frame only_faces only_faces_expressions only_ocr only_signals
        only_detect_crops only_pose detect_pose only_detect_yolo11 two_detectors only_plate_reader)
    local set plan n
    for n in 1 8 32; do
        for plan in frame workspace_full library_full; do row coco_0.3mp "$plan" "$n"; done
    done
    for set in commons_3mp commons_12mp; do
        for plan in frame library_full; do row "$set" "$plan" 8; done
    done
    for set in "${extra[@]}"; do
        for n in 1 8 32; do
            for plan in frame library_full; do row "$set" "$plan" "$n"; done
        done
        row "$set" workspace_full 8
        row "$set" library_photo_library 8
    done
    row coco_0.3mp library_photo_library 8
    # One branch at a time: what each costs alone.
    for plan in "${singles[@]}"; do row coco_0.3mp "$plan" 32; done
    for set in "${extra[@]}"; do
        for plan in "${singles[@]}"; do row "$set" "$plan" 8; done
        for plan in only_signals only_detect only_ocr only_faces; do row "$set" "$plan" 32; done
    done
}

chosen_rows() {
    local spec set rest
    for spec in "${chosen[@]}"; do
        set=${spec%:*:*}
        rest=${spec#"$set":}
        row "$set" "${rest%:*}" "${rest#*:}"
    done
}

if ((${#chosen[@]})); then
    chosen_rows
elif ((short)); then
    short_rows
else
    full_rows
fi
if ((${#failed[@]})); then
    printf -v names '%s, ' "${failed[@]}"
    die "rows failed: ${names%, }"
fi
((dry_run)) || echo "$(date -u +%T) photo rows done"
