#!/bin/bash
# Settings tests on a built image.
#
#   settings_ab.sh [options] NAME[=ENGINE_OPTIONS] ...
#   settings_ab.sh [options] two-engines SET PLAN IN_FLIGHT_EACH
#
# The first form restarts the engine once per variant, runs the short photo rows with the tag ab_NAME, and
# leaves the base engine running. ENGINE_OPTIONS are engine_up.sh options split on spaces, for example
# "--env CUDA_DEVICE_MAX_CONNECTIONS=32". A NAME alone is the base settings.
#
# The second form starts a second engine NAME-b on port base+10 beside the running one, sends the same plan
# to both at once, then to the first alone, and removes the second. Rows: RESULTS/rows/photos_two_engines.jsonl.
#
# With --abba N each variant with options is compared with the base in N rounds of four legs: base, variant,
# variant, base. The engine is restarted for every leg. The rows of a leg are tagged ab_NAME_rROUND_1a, _2b,
# _3b and _4a (a is the base, b the variant), for report.py compare -a ... -b ... A NAME alone is the base and
# gets no legs of its own.
#
#   --abba N       repeat in A B B A order (off: one run a variant)
#   --common OPTS  engine_up.sh options split on spaces, given to every leg, the base included, before the
#                  variant's own (so the variant wins). The engine left running at the end has none (first form)
#   --thread-time  record the engine's per-thread times in each row, as in photo_rows.sh (first form)
#   --row LIST:PLAN:N  every leg runs only these rows, not the short set; repeatable (first form)
#   --dry-run      print each leg with its engine options and rows; start no engine and run no load
#   --loadgen BIN  --results DIR  --lists DIR  --plans DIR  --extra-list NAME=PATH   as in photo_rows.sh
#
# A leg whose engine does not start, or with a failed row, does not stop the pass. The script restores the base
# engine, says "rows failed in: ..." and exits 1. The second form exits 1 on a failed row of either engine.
#
# The engine's image, card and folders come from the BENCH_* variables of engine_up.sh.
set -euo pipefail
# shellcheck source-path=SCRIPTDIR source=lib.sh
source "$(dirname "$0")/lib.sh"

loadgen='' results='' lists='' plans='' abba=0 dry_run=0 thread_time=() common=()
extra=()
chosen=()
while [[ ${1:-} == -* ]]; do
    case $1 in
        --abba)
            [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || die "--abba needs a number of rounds"
            abba=$2
            shift 2
            ;;
        --common)
            read -r -a common <<< "${2:?--common needs engine_up.sh options}"
            shift 2
            ;;
        --thread-time)
            thread_time=(--thread-time)
            shift
            ;;
        --row)
            chosen+=(--row "${2:?--row needs LIST:PLAN:N}")
            shift 2
            ;;
        --dry-run)
            dry_run=1
            shift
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
            extra+=("${2:?--extra-list needs NAME=PATH}")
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
((dry_run)) || [[ -x $loadgen ]] || die "--loadgen must name the op-fe-loadgen binary (see --help)"
[[ $# -gt 0 ]] || die "name a variant, or two-engines (see --help)"
results=${results:-$(default_results)}
lists=${lists:-$results/lists}
plans=${plans:-$results/plans}
export BENCH_NAME=$ENGINE_NAME BENCH_PORT_BASE=$PORT_BASE

start() { # engine_up.sh options
    "$KIT_DIR/engine_up.sh" down && "$KIT_DIR/engine_up.sh" up "$@"
}

failed_legs=()
leg() { # TAG, then engine_up.sh options; rows holds the options of photo_rows.sh
    local tag=$1
    shift
    local options=("${common[@]}" "$@")
    if ((dry_run)); then
        echo "leg $tag [${options[*]}]"
        "$KIT_DIR/photo_rows.sh" --dry-run --tag "$tag" "${rows[@]}"
        return
    fi
    echo "$(date -u +%T) leg $tag [${options[*]}]"
    if ! start "${options[@]}"; then
        echo "$tag: the engine did not start"
        failed_legs+=("$tag")
    elif ! "$KIT_DIR/photo_rows.sh" --tag "$tag" "${rows[@]}"; then
        echo "$tag: rows failed"
        failed_legs+=("$tag")
    fi
}

variants() {
    local variant name options rows extra_list round
    rows=(--loadgen "${loadgen:-none}" --results "$results" --lists "$lists" --plans "$plans" "${thread_time[@]}")
    if ((${#chosen[@]})); then rows+=("${chosen[@]}"); else rows+=(--short); fi
    for extra_list in "${extra[@]}"; do rows+=(--extra-list "$extra_list"); done
    # a wrong list, plan or row is found before the first engine restart
    "$KIT_DIR/photo_rows.sh" --dry-run --tag check "${rows[@]}" > /dev/null || die "the rows cannot run"
    for variant in "$@"; do
        name=${variant%%=*}
        options=()
        [[ $variant != *=* ]] || read -r -a options <<< "${variant#*=}"
        if ((! abba)); then
            leg "ab_$name" "${options[@]}"
        elif [[ $variant != *=* ]]; then
            echo "$name is the base: no legs of its own"
        else
            for ((round = 1; round <= abba; round++)); do
                leg "ab_${name}_r${round}_1a"
                leg "ab_${name}_r${round}_2b" "${options[@]}"
                leg "ab_${name}_r${round}_3b" "${options[@]}"
                leg "ab_${name}_r${round}_4a"
            done
        fi
    done
    if ((! dry_run)); then
        if start; then
            echo "$(date -u +%T) base engine restored"
        else
            failed_legs+=(base-restore)
        fi
    fi
    ((${#failed_legs[@]} == 0)) || die "rows failed in: ${failed_legs[*]}"
}

two_engines() { # SET PLAN IN_FLIGHT_EACH
    [[ $# -eq 3 ]] || die "two-engines needs SET PLAN IN_FLIGHT_EACH"
    local set=$1 plan=$2 n=$3 list=$lists/$1.txt extra_list
    for extra_list in "${extra[@]}"; do
        [[ ${extra_list%%=*} != "$set" ]] || list=${extra_list#*=}
    done
    [[ -r $list ]] || die "no photo list: $list"
    ((${#chosen[@]} == 0)) || die "two-engines takes no --row"
    local second=$ENGINE_NAME-b first_url=127.0.0.1:$PORT_BASE second_url=127.0.0.1:$((PORT_BASE + 10))
    local out=$results/rows/photos_two_engines.jsonl label="$set|$plan|$n" bad=() a b
    if ((dry_run)); then
        echo "second engine $second on port $((PORT_BASE + 10))"
        printf 'row %s\n' "$label|a_of_two" "$label|b_of_two" "$label|a_alone"
        return 0
    fi
    mkdir -p "$results/rows" "$results/logs"

    run() { # URL LABEL WARMUP_S WINDOW_S
        # --foreground: without it a finished child can leave the wrapper stopped on the terminal (timeout(1)).
        sign_flags "$loadgen" engine
        timeout --foreground 600 "$loadgen" engine "${sign[@]}" --url "$1" --list "$list" --plan-file "$plans/$plan.json" \
            --in-flight "$n" --warmup-s "$3" --window-s "$4" --label "$2" \
            --out "$out" --no-stats --no-gpu --allow-failures \
            > "$results/logs/two_$2.log" 2>&1 || {
                echo "  FAILED $2 (exit $?)"
                return 1
            }
    }

    trap 'BENCH_NAME=$ENGINE_NAME-b "$KIT_DIR/engine_up.sh" down' EXIT
    "$KIT_DIR/engine_up.sh" up --name "$second" --port-base $((PORT_BASE + 10))
    run "$second_url" warm_b 30 5 || bad+=(warm_b)
    echo "$(date -u +%T) both at once: $set $plan $n each, load=$(cut -d' ' -f1 /proc/loadavg)"
    run "$first_url" "$label|a_of_two" 8 20 &
    a=$!
    run "$second_url" "$label|b_of_two" 8 20 &
    b=$!
    local -A status=([a_of_two]=0 [b_of_two]=0 [a_alone]=0)
    wait "$a" || status[a_of_two]=$?
    wait "$b" || status[b_of_two]=$?
    echo "$(date -u +%T) one alone: $set $plan $n"
    run "$first_url" "$label|a_alone" 8 20 || status[a_alone]=$?
    local arm
    for arm in a_of_two b_of_two a_alone; do
        ((status[$arm] == 0)) && row_is_clean "$out" "$label|$arm" || bad+=("$label|$arm")
    done
    ((${#bad[@]} == 0)) || die "rows failed: ${bad[*]}"
    echo "$(date -u +%T) done"
}

if [[ $1 == two-engines ]]; then
    shift
    ((${#common[@]} == 0)) || die "two-engines takes no --common"
    two_engines "$@"
else
    variants "$@"
fi
