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
#   --loadgen BIN  --results DIR  --lists DIR  --plans DIR  --extra-list NAME=PATH   as in photo_rows.sh
#
# The engine's image, card and folders come from the BENCH_* variables of engine_up.sh.
set -euo pipefail
# shellcheck source-path=SCRIPTDIR source=lib.sh
source "$(dirname "$0")/lib.sh"

loadgen='' results='' lists='' plans='' abba=0 thread_time=() common=()
extra=()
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
[[ -x $loadgen ]] || die "--loadgen must name the op-fe-loadgen binary (see --help)"
[[ $# -gt 0 ]] || die "name a variant, or two-engines (see --help)"
results=${results:-$(default_results)}
lists=${lists:-$results/lists}
plans=${plans:-$results/plans}
export BENCH_NAME=$ENGINE_NAME BENCH_PORT_BASE=$PORT_BASE

start() { # engine_up.sh options
    "$KIT_DIR/engine_up.sh" down && "$KIT_DIR/engine_up.sh" up "$@"
}

leg() { # TAG, then engine_up.sh options; rows holds the options of photo_rows.sh
    local tag=$1
    shift
    local options=("${common[@]}" "$@")
    echo "$(date -u +%T) leg $tag [${options[*]}]"
    if start "${options[@]}"; then
        "$KIT_DIR/photo_rows.sh" --tag "$tag" "${rows[@]}" || echo "$tag: rows failed"
    else
        echo "$tag: the engine did not start"
    fi
}

variants() {
    local variant name options rows extra_list round
    rows=(--short --loadgen "$loadgen" --results "$results" --lists "$lists" --plans "$plans" "${thread_time[@]}")
    for extra_list in "${extra[@]}"; do rows+=(--extra-list "$extra_list"); done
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
    start && echo "$(date -u +%T) base engine restored"
}

two_engines() { # SET PLAN IN_FLIGHT_EACH
    [[ $# -eq 3 ]] || die "two-engines needs SET PLAN IN_FLIGHT_EACH"
    local set=$1 plan=$2 n=$3 list=$lists/$1.txt extra_list
    for extra_list in "${extra[@]}"; do
        [[ ${extra_list%%=*} != "$set" ]] || list=${extra_list#*=}
    done
    [[ -r $list ]] || die "no photo list: $list"
    local second=$ENGINE_NAME-b first_url=127.0.0.1:$PORT_BASE second_url=127.0.0.1:$((PORT_BASE + 10))
    mkdir -p "$results/rows" "$results/logs"

    run() { # URL LABEL WARMUP_S WINDOW_S
        # --foreground: without it a finished child can leave the wrapper stopped on the terminal (timeout(1)).
        timeout --foreground 600 "$loadgen" engine --url "$1" --list "$list" --plan-file "$plans/$plan.json" \
            --in-flight "$n" --warmup-s "$3" --window-s "$4" --label "$2" \
            --out "$results/rows/photos_two_engines.jsonl" --no-stats --no-gpu --allow-failures \
            > "$results/logs/two_$2.log" 2>&1 || echo "  FAILED $2 (exit $?)"
    }

    trap 'BENCH_NAME=$ENGINE_NAME-b "$KIT_DIR/engine_up.sh" down' EXIT
    "$KIT_DIR/engine_up.sh" up --name "$second" --port-base $((PORT_BASE + 10))
    run "$second_url" warm_b 30 5
    echo "$(date -u +%T) both at once: $set $plan $n each, load=$(cut -d' ' -f1 /proc/loadavg)"
    run "$first_url" "$set|$plan|$n|a_of_two" 8 20 &
    run "$second_url" "$set|$plan|$n|b_of_two" 8 20 &
    wait
    echo "$(date -u +%T) one alone: $set $plan $n"
    run "$first_url" "$set|$plan|$n|a_alone" 8 20
    echo "$(date -u +%T) done"
}

if [[ $1 == two-engines ]]; then
    shift
    ((${#common[@]} == 0)) || die "two-engines takes no --common"
    two_engines "$@"
else
    variants "$@"
fi
