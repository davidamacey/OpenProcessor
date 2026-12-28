#!/bin/bash
# From a forced exit to the first answer and to full residency (row 7a of plan 37).
#
#   restart_time.sh --tag NAME --gpu N --loadgen BIN [options]
#
#   --tag NAME               names the executor setting; one line a repeat goes to RESULTS/rows/restart_NAME.jsonl
#   --gpu N                  the card, by PCI bus order (BENCH_GPU); there is no default
#   --loadgen BIN            the op-fe-loadgen binary
#   --results DIR            the results folder (artifacts_local/reports/engine_baseline_DATE)
#   --list FILE              the photo list of the bulk load; the probe sends its first photo
#                            (RESULTS/lists/coco_0.3mp.txt)
#   --plan-file FILE         the plan of the bulk load and the probe (RESULTS/plans/library_full.json)
#   --env KEY=VALUE          an engine setting, repeatable, given to engine_up.sh
#   --overlay MODEL=DIR      a model folder, repeatable, given to engine_up.sh
#   --on-demand MODEL=PLAN   a model that is not on the start list, and a plan file that needs it; repeatable
#   --repeats N              kills to time (5)
#   --in-flight N            photos in flight of the bulk load (32)
#   --bulk-s S               the bulk load's measured window; it must outlast the restart (90)
#   --lead-s S               seconds of bulk load before the kill (15)
#   --first-answer-limit-s S give up on an answer after this long (400)
#   --dry-run                check the files and print the steps; no card, no container, no load client
#
# The engine is started by engine_up.sh (the other BENCH_* variables), and removed when the script ends. Each
# repeat: bulk load in the background, `docker kill -s KILL`, `docker start`, then one photo after another until
# one is answered. A line holds last_miss_s (when the last probe that got no answer began) and first_answer_s
# (when the first answered probe ended), both from the kill: the first answer lies between them, about the
# probe's one second apart. The start list is loaded before the engine answers, so without --on-demand
# full_residency_s is first_answer_s; with it, it is the answer of the last on-demand model, which
# `op-fe-loadgen ready` must then report ready. A figure that pairs TensorRT with our own kernels is private:
# give a private --results folder.
#
# A repeat fails with no answer in time, an on-demand model not ready, no bulk row, a bulk load that ended
# before the first answer (the restart was then not timed under load), or a bulk call that hung (client:timeout
# or DEADLINE_EXCEEDED). The other repeats still run; the script then says "rows failed: ..."
# and exits 1. PYTHON names the interpreter.
set -euo pipefail
# shellcheck source-path=SCRIPTDIR source=lib.sh
source "$(dirname "$0")/lib.sh"

tag='' gpu=${BENCH_GPU:-} loadgen='' results='' list='' plan='' dry_run=0
repeats=5 in_flight=32 bulk_s=90 lead_s=15 limit_s=400
engine_options=() on_demand=()
positive() { # OPTION VALUE
    [[ $2 =~ ^[1-9][0-9]*$ ]] || die "$1 needs a positive number: $2"
}
while [[ $# -gt 0 ]]; do
    case $1 in
        --tag)
            tag=${2:?--tag needs a name}
            shift 2
            ;;
        --gpu)
            gpu=${2:?--gpu needs a number}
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
        --list)
            list=${2:?--list needs a file}
            shift 2
            ;;
        --plan-file)
            plan=${2:?--plan-file needs a file}
            shift 2
            ;;
        --env | --overlay)
            engine_options+=("$1" "${2:?$1 needs a value}")
            shift 2
            ;;
        --on-demand)
            [[ ${2:-} == ?*=?* ]] || die "--on-demand needs MODEL=PLAN, got: ${2:-}"
            on_demand+=("$2")
            shift 2
            ;;
        --repeats)
            positive "$1" "${2:-}"
            repeats=$2
            shift 2
            ;;
        --in-flight)
            positive "$1" "${2:-}"
            in_flight=$2
            shift 2
            ;;
        --bulk-s)
            positive "$1" "${2:-}"
            bulk_s=$2
            shift 2
            ;;
        --lead-s)
            [[ ${2:-} =~ ^[0-9]+$ ]] || die "--lead-s needs a number of seconds"
            lead_s=$2
            shift 2
            ;;
        --first-answer-limit-s)
            positive "$1" "${2:-}"
            limit_s=$2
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
[[ -n $tag && -n $loadgen ]] || die "--tag and --loadgen are required (see --help)"
[[ $gpu =~ ^[0-9]+$ ]] || die "--gpu (or BENCH_GPU) must name the card"
((dry_run)) || [[ -x $loadgen ]] || die "not an executable: $loadgen"
results=${results:-$(default_results)}
list=${list:-$results/lists/coco_0.3mp.txt}
plan=${plan:-$results/plans/library_full.json}
[[ -r $list ]] || die "no photo list: $list"
[[ -r $plan ]] || die "no plan file: $plan"
for spec in "${on_demand[@]}"; do
    [[ -r ${spec#*=} ]] || die "no plan file: ${spec#*=} (--on-demand $spec)"
done
export BENCH_NAME=$ENGINE_NAME BENCH_PORT_BASE=$PORT_BASE

url=127.0.0.1:$PORT_BASE
out=$results/rows/restart_$tag.jsonl
bulk_rows=$results/rows/restart_$tag.bulk.jsonl
logs=$results/logs
one=$results/logs/restart_${tag}_one.txt
up=("$KIT_DIR/engine_up.sh" up --gpu "$gpu" "${engine_options[@]}")

bulk_args=(engine --url "$url" --list "$list" --plan-file "$plan" --in-flight "$in_flight" --warmup-s 8
    --window-s "$bulk_s" --out "$bulk_rows" --no-stats --no-gpu --allow-failures)
# The load client refuses a warm-up of 0. Without --allow-failures it exits 0 only when every photo of the
# window was answered ok and there was at least one.
probe_args=(engine --url "$url" --list "$one" --in-flight 1 --warmup-s 0.001 --window-s 1 --label probe
    --out /dev/null --no-stats --no-gpu)

if ((dry_run)); then
    echo "engine_up.sh up --gpu $gpu${engine_options[*]:+ ${engine_options[*]}}"
    echo "$repeats times:"
    echo "  $loadgen ${bulk_args[*]} --label bulk_N   (in the background, $lead_s s before the kill)"
    echo "  docker kill -s KILL $ENGINE_NAME"
    echo "  docker start $ENGINE_NAME"
    echo "  $loadgen ${probe_args[*]} --plan-file $plan   (until answered, at most $limit_s s)"
    for spec in "${on_demand[@]}"; do
        echo "  $loadgen ${probe_args[*]} --plan-file ${spec#*=}   (until answered)"
        echo "  $loadgen ready --url $url --model ${spec%%=*}"
    done
    echo "engine_up.sh down"
    exit 0
fi

python=${PYTHON:-$REPO_ROOT/.venv/bin/python}
command -v "$python" > /dev/null || die "no interpreter: $python"
mkdir -p "$results/rows" "$logs"
grep -m 1 . "$list" > "$one" || die "the photo list is empty: $list"

bulk_pid=''
stop_bulk() {
    [[ -z $bulk_pid ]] || {
        kill "$bulk_pid" 2> /dev/null || true
        wait "$bulk_pid" 2> /dev/null || true
    }
    bulk_pid=''
}
cleanup() {
    stop_bulk
    "$KIT_DIR/engine_up.sh" down || echo "could not remove $ENGINE_NAME" >&2
}

now_ms() {
    local t=${EPOCHREALTIME/,/.}
    echo $((${t%.*} * 1000 + 10#${t#*.} / 1000))
}
seconds() { # MILLISECONDS
    printf '%d.%03d' $(($1 / 1000)) $(($1 % 1000))
}

# Send one photo with PLAN until it is answered. Sets miss_ms (the start of the last probe with no answer, the
# kill when there was none) and answered_ms (the end of the answered one).
await_answer() { # PLAN SINCE_MS LOG
    local start deadline=$(($2 + limit_s * 1000))
    miss_ms=$2
    while :; do
        start=$(now_ms)
        # --foreground: without it a finished child can leave the wrapper stopped on the terminal (timeout(1)).
        sign_flags "$loadgen" engine
        if timeout --foreground 150 "$loadgen" "${probe_args[@]}" "${sign[@]}" --plan-file "$1" > "$3" 2>&1; then
            answered_ms=$(now_ms)
            return 0
        fi
        miss_ms=$start
        (($(now_ms) < deadline)) || return 1
        sleep 0.2
    done
}

one_repeat() { # N; returns 1 and says why
    local n=$1 log=$logs/restart_${tag}_$1 spec model kill_ms miss_ms answered_ms first_miss first full
    local demands=()
    sign_flags "$loadgen" engine
    timeout --foreground $((bulk_s + lead_s + limit_s)) "$loadgen" "${bulk_args[@]}" "${sign[@]}" --label "bulk_$n" \
        > "$log.bulk.log" 2>&1 &
    bulk_pid=$!
    sleep "$lead_s"

    [[ $(docker container inspect --format '{{index .Config.Labels "op.bench.kit"}}' "$ENGINE_NAME") == "${KIT_LABEL#*=}" ]] \
        || die "$ENGINE_NAME was not started by this kit: not killed"
    kill_ms=$(now_ms)
    docker kill -s KILL "$ENGINE_NAME" > /dev/null || {
        echo "  docker kill failed"
        return 1
    }
    docker start "$ENGINE_NAME" > /dev/null || {
        echo "  docker start failed"
        return 1
    }

    await_answer "$plan" "$kill_ms" "$log.probe.log" || {
        echo "  no answer within $limit_s s"
        return 1
    }
    first_miss=$((miss_ms - kill_ms))
    first=$((answered_ms - kill_ms))
    full=$first
    for spec in "${on_demand[@]}"; do
        model=${spec%%=*}
        await_answer "${spec#*=}" "$kill_ms" "$log.$model.log" || {
            echo "  $model: no answer within $limit_s s"
            return 1
        }
        full=$((answered_ms - kill_ms))
        demands+=("$model=$(seconds "$full")")
        sign_flags "$loadgen" ready
        timeout --foreground 30 "$loadgen" ready "${sign[@]}" --url "$url" --model "$model" > "$log.$model.ready.log" 2>&1 || {
            echo "  $model is not ready"
            return 1
        }
    done

    wait "$bulk_pid" || {
        bulk_pid=''
        echo "  the bulk load failed: $log.bulk.log"
        return 1
    }
    bulk_pid=''
    "$python" - "$bulk_rows" "bulk_$n" "$tag" "$n" "$kill_ms" "$(seconds "$first_miss")" "$(seconds "$first")" \
        "$(seconds "$full")" "${demands[@]}" >> "$out" << 'PY'
import json
import sys

bulk_path, label, tag, repeat, kill_ms, miss, first, full, *demands = sys.argv[1:]
rows = [json.loads(line) for line in open(bulk_path) if line.strip()]
bulk = next((row for row in reversed(rows) if row['label'] == label), None)
if bulk is None:
    sys.exit('  the bulk load wrote no row')
failures = bulk['failures_by_status']
print(json.dumps({
    'tag': tag,
    'repeat': int(repeat),
    'kill_unix_ms': int(kill_ms),
    'last_miss_s': float(miss),
    'first_answer_s': float(first),
    'full_residency_s': float(full),
    'on_demand_s': {name: float(value) for name, value in (d.split('=') for d in demands)},
    'bulk': {'photos': bulk['photos'], 'failed': bulk['failed'], 'failures_by_status': failures},
}))
why = []
if bulk['window_end_unix_ms'] < int(kill_ms) + 1000 * float(first):
    why.append('the bulk load ended before the first answer: raise --bulk-s')
hung = sum(n for key, n in failures.items() if key in ('client:timeout', 'grpc:DEADLINE_EXCEEDED'))
if hung:
    why.append(f'{hung} calls hung')
if why:
    sys.exit(f'  {"; ".join(why)}')
PY
}

trap cleanup EXIT
"$KIT_DIR/engine_up.sh" down
"${up[@]}" || die "the engine did not start"

failed=()
for ((n = 1; n <= repeats; n++)); do
    echo "$(date -u +%T) restart $tag repeat $n load=$(cut -d' ' -f1 /proc/loadavg)"
    if one_repeat "$n" 2>&1; then
        tail -n 1 "$out"
        continue
    fi
    failed+=("restart_$tag repeat $n")
    stop_bulk
    # a repeat that failed may leave no engine to kill
    "$KIT_DIR/engine_up.sh" down && "${up[@]}" || die "rows failed: ${failed[*]}; the engine did not start again"
done
if ((${#failed[@]})); then
    printf -v names '%s, ' "${failed[@]}"
    die "rows failed: ${names%, }"
fi
echo "$(date -u +%T) restart rows done: $out"
