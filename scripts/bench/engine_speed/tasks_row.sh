#!/bin/bash
# The several-tasks row (M8 of plan 34): one engine holds the plan's detector and pose model and the two
# converted task models; photos run the plan while each task model is called as a tensor model beside them.
#
#   tasks_row.sh --gpu N --loadgen BIN --tasks DIR [options]
#
#   --gpu N             the card, by PCI bus order (BENCH_GPU); there is no default
#   --loadgen BIN       the op-fe-loadgen binary
#   --tasks DIR         the converted task models, DIR/NAME/{config.pbtxt,1/}
#   --models DIR        the model repository, the plan's models in it (BENCH_MODELS)
#   --task-model NAME   a model of --tasks, repeatable (yolo26_small_cls and yolo26_small_obb)
#   --tag NAME          names the run (tasks)
#   --results DIR       the results folder (artifacts_local/reports/engine_baseline_DATE)
#   --lists DIR         coco_0.3mp.txt is used (RESULTS/lists)
#   --plan-file FILE    the photo plan (RESULTS/plans/detect_pose.json)
#   --in-flight N       photos in flight (32)
#   --warmup-s S        (8)
#   --window-s S        the measured window (20)
#   --env KEY=VALUE     one more engine setting, repeatable
#   --overlay MODEL=DIR one more model folder, repeatable
#   --dry-run           check the files and print the steps; no card, no container, no load client
#
# The engine is started by engine_up.sh with those models as its start list and the task folders mounted over
# the model repository, and removed when the script ends. Docker cannot make a mount point inside a read-only
# mount, so a folder the repository lacks for a task model is made empty in --models and removed again.
#
# Results: RESULTS/rows/tasks_TAG.jsonl (the photo row) and RESULTS/tasks/TAG/ (tasks_row.md and .json with
# card memory per model and the rates, calls.jsonl, the /metrics snapshot). The script exits 1 and names the
# row when a tensor model cannot be served, a photo or a call failed, a model holds no card memory or a task
# model had no call inside the window. BENCH_TICK_S (3) is the wait for the engine's memory gauges, which it
# sets on its health tick. PYTHON names the interpreter.
set -euo pipefail
# shellcheck source-path=SCRIPTDIR source=lib.sh
source "$(dirname "$0")/lib.sh"

gpu=${BENCH_GPU:-} models=${BENCH_MODELS:-} loadgen='' tasks='' tag=tasks results='' lists='' plan=''
in_flight=32 warmup_s=8 window_s=20 dry_run=0
task_models=() engine_options=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpu)
            gpu=${2:?--gpu needs a number}
            shift 2
            ;;
        --loadgen)
            loadgen=${2:?--loadgen needs a path}
            shift 2
            ;;
        --tasks)
            tasks=${2:?--tasks needs a folder}
            shift 2
            ;;
        --models)
            models=${2:?--models needs a folder}
            shift 2
            ;;
        --task-model)
            task_models+=("${2:?--task-model needs a name}")
            shift 2
            ;;
        --tag)
            tag=${2:?--tag needs a name}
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
        --plan-file)
            plan=${2:?--plan-file needs a file}
            shift 2
            ;;
        --in-flight)
            [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || die "--in-flight needs a positive number"
            in_flight=$2
            shift 2
            ;;
        --warmup-s)
            warmup_s=${2:?--warmup-s needs seconds}
            shift 2
            ;;
        --window-s)
            window_s=${2:?--window-s needs seconds}
            shift 2
            ;;
        --env | --overlay)
            engine_options+=("$1" "${2:?$1 needs a value}")
            shift 2
            ;;
        --dry-run)
            dry_run=1
            shift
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
((${#task_models[@]})) || task_models=(yolo26_small_cls yolo26_small_obb)
[[ -n $loadgen && -n $tasks ]] || die "--loadgen and --tasks are required (see --help)"
[[ $gpu =~ ^[0-9]+$ ]] || die "--gpu (or BENCH_GPU) must name the card"
[[ -d $models ]] || die "--models (or BENCH_MODELS) must name the model repository"
((dry_run)) || [[ -x $loadgen ]] || die "not an executable: $loadgen"
results=${results:-$(default_results)}
lists=${lists:-$results/lists}
plan=${plan:-$results/plans/detect_pose.json}
list=$lists/coco_0.3mp.txt
[[ -r $list ]] || die "no photo list: $list"
[[ -r $plan ]] || die "no plan file: $plan"
for model in "${task_models[@]}"; do
    [[ -r $tasks/$model/config.pbtxt ]] || die "no config.pbtxt: $tasks/$model/config.pbtxt"
    [[ -d $tasks/$model/1 ]] || die "no model folder: $tasks/$model/1"
done

python=${PYTHON:-$REPO_ROOT/.venv/bin/python}
command -v "$python" > /dev/null || die "no interpreter: $python"
helper=("$python" "$KIT_DIR/tasks_row.py")
named=()
for model in "${task_models[@]}"; do
    named+=(--model "$model")
    engine_options+=(--overlay "$model=$tasks/$model")
done
start_list=$("${helper[@]}" preload --plan-file "$plan" "${named[@]}") || die "cannot read the plan: $plan"
up=("$KIT_DIR/engine_up.sh" up --gpu "$gpu" --models "$models"
    --env "OP_FRAME_ENGINE_PRELOAD=$start_list" "${engine_options[@]}")

export BENCH_NAME=$ENGINE_NAME BENCH_PORT_BASE=$PORT_BASE
url=127.0.0.1:$PORT_BASE
label="coco_0.3mp|$(basename "$plan" .json)|$in_flight"
rows=$results/rows/tasks_$tag.jsonl
out=$results/tasks/$tag
load=(engine --url "$url" --list "$list" --plan-file "$plan" --in-flight "$in_flight" --warmup-s "$warmup_s"
    --window-s "$window_s" --label "$label" --out "$rows" --no-stats --no-gpu --allow-failures)

if ((dry_run)); then
    echo "${up[*]#"$KIT_DIR/"}"
    echo "tasks_row.py calls --url $url ${named[*]} --once, then until the row ends"
    echo "$loadgen ${load[*]}"
    echo "engine_up.sh down"
    exit 0
fi

mkdir -p "$results/rows" "$out"
rm -f "$out/stop" "$out/calls.jsonl"

made=() calls_pid=''
cleanup() {
    : > "$out/stop"
    [[ -z $calls_pid ]] || wait "$calls_pid" 2> /dev/null || true
    "$KIT_DIR/engine_up.sh" down || echo "could not remove $ENGINE_NAME" >&2
    local folder
    for folder in "${made[@]}"; do rmdir "$folder" || true; done
}
trap cleanup EXIT
fail() { die "row failed: $label: $1"; }

"$KIT_DIR/engine_up.sh" down
for model in "${task_models[@]}"; do
    [[ -d $models/$model ]] || {
        mkdir "$models/$model"
        made+=("$models/$model")
    }
done
"${up[@]}" || fail "the engine did not start"
export_python_sign_in

"${helper[@]}" calls --url "$url" "${named[@]}" --out "$out/warm.jsonl" --once \
    || fail "a tensor model cannot be served: ${task_models[*]} (see the lines above)"

timeout --foreground 900 "${helper[@]}" calls --url "$url" "${named[@]}" --out "$out/calls.jsonl" \
    --stop-file "$out/stop" &
calls_pid=$!
all_called() {
    local model
    for model in "${task_models[@]}"; do
        grep -qF "\"model\": \"$model\"" "$out/calls.jsonl" 2> /dev/null || return 1
    done
}
# the photo load starts only once every task model is being called (at most 60 s)
for _ in $(seq 1 600); do
    ! all_called || break
    kill -0 "$calls_pid" 2> /dev/null || break
    sleep 0.1
done
all_called || fail "the tensor calls did not start: ${task_models[*]}"

sign_flags "$loadgen" engine
timeout --foreground 600 "$loadgen" "${load[@]}" "${sign[@]}" > "$out/load.log" 2>&1 || fail "the load client exited $?: $out/load.log"
sleep "${BENCH_TICK_S:-3}"
snapshot "$out/metrics.txt"
: > "$out/stop"
status=0
wait "$calls_pid" || status=$?
calls_pid=''

"${helper[@]}" table --rows "$rows" --label "$label" --calls "$out/calls.jsonl" --metrics "$out/metrics.txt" \
    --models "$start_list" "${named[@]/#--model/--task-model}" --container "$ENGINE_NAME" --gpu "$gpu" --out "$out" \
    || exit 1
((status == 0)) || fail "the tensor calls exited $status"
