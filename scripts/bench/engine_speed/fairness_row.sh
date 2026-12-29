#!/bin/bash
# The fairness row of the shared service (plan 38, section E3): ingest speed with and without another app in
# bulk, a person's wait in both, what a call of the service costs beside ModelInfer, and the reverse row.
#
#   fairness_row.sh --gpu N --loadgen BIN [options]
#
#   --gpu N             the card, by PCI bus order (BENCH_GPU); there is no default
#   --loadgen BIN       the op-fe-loadgen binary (the ingest: ModelInfer, client bench-bulk, class bulk)
#   --tag NAME          names the run (fairness)
#   --results DIR       the results folder (artifacts_local/reports/engine_baseline_DATE)
#   --lists DIR         coco_0.3mp.txt is used (RESULTS/lists)
#   --plan-file FILE    the ingest's plan (RESULTS/plans/library_full.json)
#   --in-flight N       the ingest's photos in flight (32)
#   --count N           a person's photos, one at a time, that a row is judged on, and calls of each idle
#                       measurement (200)
#   --warmup-s S        (8)
#   --window-s S        the measured window of an ingest row; --count photos of the person must fit in it (120)
#   --env KEY=VALUE     one more engine setting, repeatable
#   --overlay MODEL=DIR one more model folder, repeatable
#   --dry-run           check the files and print the steps; no card, no container, no load client
#
# The engine is the one of engine_up.sh (BENCH_IMAGE, BENCH_MODELS, BENCH_PHOTO_DATA, BENCH_VIDEO_DATA),
# started here and removed when the script ends. The steps: the idle engine (a person's photo, one bulk photo,
# Detect beside ModelInfer), then the ingest alone and beside another app in bulk (bench-app, 32 in flight) in
# A B B A order, a person sending one photo at a time in each, then the reverse row: the person sends without
# a pause at its limit of 4 and every ingest photo ends inside its 60 s deadline.
#
# Results: RESULTS/rows/fairness_TAG.jsonl (the ingest's rows) and RESULTS/fairness/TAG/ (every call,
# fairness_row.md and .json). The script exits 1 and names each bar that is not met. PYTHON names the
# interpreter.
set -euo pipefail
# shellcheck source-path=SCRIPTDIR source=lib.sh
source "$(dirname "$0")/lib.sh"

gpu=${BENCH_GPU:-} loadgen='' tag=fairness results='' lists='' plan=''
in_flight=32 count=200 warmup_s=8 window_s=120 dry_run=0
engine_options=()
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
        --in-flight | --count | --window-s | --warmup-s)
            [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || die "$1 needs a positive number"
            name=${1#--}
            printf -v "${name//-/_}" '%s' "$2"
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
[[ -n $loadgen ]] || die "--loadgen is required (see --help)"
[[ $gpu =~ ^[0-9]+$ ]] || die "--gpu (or BENCH_GPU) must name the card"
((dry_run)) || [[ -x $loadgen ]] || die "not an executable: $loadgen"
results=${results:-$(default_results)}
lists=${lists:-$results/lists}
plan=${plan:-$results/plans/library_full.json}
list=$lists/coco_0.3mp.txt
[[ -r $list ]] || die "no photo list: $list"
[[ -r $plan ]] || die "no plan file: $plan"

python=${PYTHON:-$REPO_ROOT/.venv/bin/python}
command -v "$python" > /dev/null || die "no interpreter: $python"
helper=("$python" "$KIT_DIR/fairness_row.py")
url=127.0.0.1:$PORT_BASE
rows=$results/rows/fairness_$tag.jsonl
out=$results/fairness/$tag
up=("$KIT_DIR/engine_up.sh" up --gpu "$gpu" "${engine_options[@]}")
load=(engine --url "$url" --list "$list" --plan-file "$plan" --in-flight "$in_flight" --warmup-s "$warmup_s"
    --window-s "$window_s" --out "$rows" --no-stats --no-gpu --allow-failures)
# the runs beside a person, the ingest alone and beside another app, in A B B A order
runs=(ingest#1 ingest+app#1 ingest+app#2 ingest#2)

if ((dry_run)); then
    echo "${up[*]#"$KIT_DIR/"}"
    echo "fairness_row.py alone --url $url --list $list --plan-file $plan --count $count"
    for run in "${runs[@]}"; do
        app=''
        [[ $run != ingest+app* ]] || app=" beside fairness_row.py app (bench-app, bulk, 32 in flight)"
        echo "$loadgen ${load[*]} --label $run$app, fairness_row.py person"
    done
    echo "$loadgen ${load[*]} --label reverse --timeout-s 60, fairness_row.py person --in-flight 4"
    echo "fairness_row.py verdict --out $out"
    echo "engine_up.sh down"
    exit 0
fi

export BENCH_NAME=$ENGINE_NAME BENCH_PORT_BASE=$PORT_BASE BENCH_CLIENT_DIR
mkdir -p "$results/rows" "$out"
[[ ! -e $rows ]] || die "$rows exists: another --tag, or remove it"

stop=$out/stop
children=()
cleanup() {
    : > "$stop"
    local pid
    for pid in "${children[@]}"; do
        kill "$pid" 2> /dev/null || true
        wait "$pid" 2> /dev/null || true
    done
    "$KIT_DIR/engine_up.sh" down || echo "could not remove $ENGINE_NAME" >&2
}
trap cleanup EXIT

"$KIT_DIR/engine_up.sh" down
"${up[@]}" || die "row failed: fairness: the engine did not start"
sign_flags "$loadgen" engine
((${#sign[@]})) || die "row failed: fairness: the load client has no sign-in flags (build it from this checkout)"

rm -f "$stop"
timeout --foreground 900 "${helper[@]}" alone --url "$url" --list "$list" --plan-file "$plan" \
    --count "$count" --out "$out/alone.json" || die "row failed: fairness: the idle engine (see above)"

limit=$((warmup_s + window_s + 300))
start_ingest() { # LABEL [MORE OPTIONS]
    timeout "$limit" "$loadgen" "${load[@]}" "${sign[@]}" --label "$@" > "$out/$1.load.log" 2>&1 &
    ingest=$!
    children+=("$ingest")
}

# a sender of its own that runs until the stop file: NAME OUT [MORE OPTIONS]
start_sender() {
    timeout "$limit" "${helper[@]}" "$1" --url "$url" --list "$list" --out "$2" --stop-file "$stop" \
        --max-seconds "$limit" "${@:3}" &
    sender=$!
    children+=("$sender")
}

# One ingest row with a person sending through its whole window: the window opens when the load client has
# warmed up, which this script cannot see, so the verdict takes the person's photos from the row's own times.
judged=()
for run in "${runs[@]}"; do
    rm -f "$stop"
    app=''
    if [[ $run == ingest+app* ]]; then
        start_sender app "$out/$run.app.jsonl"
        app=$sender
        judged+=(--app "$run=$out/$run.app.jsonl")
    fi
    start_ingest "$run"
    sleep "$warmup_s"
    start_sender person "$out/$run.person.jsonl"
    person=$sender
    wait "$ingest" || die "row failed: fairness: $run: the load client exited $?: $out/$run.load.log"
    : > "$stop"
    # a sender's exit code is 1 when a call failed; the verdict names it
    wait "$person" || true
    [[ -z $app ]] || wait "$app" || true
    children=()
    judged+=(--person "$run=$out/$run.person.jsonl")
done

rm -f "$stop"
start_ingest reverse --timeout-s 60
sleep "$warmup_s"
start_sender person "$out/reverse.person.jsonl" --in-flight 4
wait "$ingest" || die "row failed: fairness: reverse: the load client exited $?: $out/reverse.load.log"
: > "$stop"
wait "$sender" || true
children=()

"${helper[@]}" verdict --alone "$out/alone.json" --rows "$rows" "${judged[@]}" \
    --reverse "reverse=$out/reverse.person.jsonl" --count "$count" --out "$out"
