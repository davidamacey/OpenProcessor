# shellcheck shell=bash
# shellcheck disable=SC2034  # the globals are read by round.sh and the other libraries
# The machinery of scripts/test/round.sh: the tier list, one `step` primitive that either prints a command
# (--dry-run) or runs it under a timeout and a core pin, the log and JUnit bookkeeping of a tier, the
# preflight of what a tier needs, and the load sampler. Sourced by round.sh; defines functions only.
#
# Globals set by round.sh before use: ROOT, OUT, DRY, ONLY (array), PY, MAC_HOST, INPUTS_FILE.
# Globals kept here: CUR_TIER, CUR_CORES, CUR_DIR, STEP_RESULTS, TIER_RC, SEEN, RAN, PLAN_ERRORS.

declare -A TRACK_PHASE=(
    [build]=0
    ['cpu-a']=1 ['cpu-b']=1 ['cpu-c']=1 ['cpu-d']=1 [gpu0]=1 [mac]=1
    ['stack-gpu']=2 ['stack-live']=2 [image]=2
    [inst]=3
)
# Host cores a track's host processes are pinned to (taskset(1)); a track with no entry is not pinned.
declare -A TRACK_CORES=(
    ['cpu-a']=0-15 ['cpu-b']=16-25 ['cpu-c']=26-37 ['cpu-d']=38-47
    ['stack-gpu']=0-23 ['stack-live']=24-47
)
# Stack projects of the round (docker compose -p). Host ports are in the 147xx band the live harness demands.
R3_PROJECTS=(op-r3-live op-r3-s3 op-r3-gpu op-r3-v070 op-r3-inst op-r3-scale)

declare -A SEEN=() RAN=()
PLAN_ERRORS=0
INPUT_NAMES=()
CUR_TIER=""
CUR_CORES=""
CUR_DIR=""
STEP_RESULTS=()
TIER_RC=0

die() {
    echo "round.sh: $1" >&2
    exit "${2:-2}"
}

say() { printf '%s\n' "$*"; }

# -- the tier list (scripts/test/tiers.toml, read only through scripts/test/tiers.py) --------------------

# One JSON array of every tier, from the library use of tiers.py (`load`, `marker_expression`): a pytest tier's
# `select` is already the -m expression, `select = "pyproject"` resolved. One python start, not one per field.
# Called once in the main shell (a call inside $( ) or a pipe would lose the cache).
load_tiers() {
    TIERS_JSON=$(python3 -c '
import dataclasses, json, sys
sys.path.insert(0, sys.argv[1])
import tiers
rows = []
for t in tiers.load():
    row = {k: v for k, v in dataclasses.asdict(t).items() if k != "extra"}
    if t.kind == "pytest":
        row["select"] = tiers.marker_expression(t)
    rows.append(row)
print(json.dumps(rows))' "$ROOT/scripts/test") || die "reading scripts/test/tiers.toml through tiers.py failed" 3
}

tiers_json() { printf '%s' "$TIERS_JSON"; }

tier_names() { tiers_json | jq -r '.[].name'; }

# tier_get TIER FIELD: a scalar as it is, a list one item per line.
tier_get() {
    tiers_json | jq -r --arg n "$1" --arg k "$2" '.[] | select(.name == $n) | .[$k] // empty | if type == "array" then .[] else . end'
}

tier_track() {
    local round
    round=$(tier_get "$1" round)
    [[ $round == none:* ]] && return 0
    printf '%s\n' "$round"
}

tier_selected() {
    ((${#ONLY[@]} == 0)) && return 0
    local t
    for t in "${ONLY[@]}"; do [[ $t == "$1" ]] && return 0; done
    return 1
}

# -- steps ----------------------------------------------------------------------------------------------

# step LABEL TIMEOUT_S CMD...: one command of the current tier, pinned to the track's cores.
# stepn is the same without the pin (docker, ssh and cargo clients whose work happens elsewhere).
# step_sh LABEL TIMEOUT_S 'SCRIPT': a script text for bash -c, where a command needs a substitution made when it runs.
_step() {
    local pin=$1 label=$2 timeout_s=$3
    shift 3
    local -a full=(timeout --kill-after=60 "$timeout_s")
    [[ $pin == 1 && -n $CUR_CORES ]] && full+=(taskset -c "$CUR_CORES")
    full+=("$@")
    local dir=${CUR_DIR:-$ROOT} line
    line="cd $(printf '%q' "$dir") && $(printf '%q ' "${full[@]}")"
    if [[ $DRY == 1 ]]; then
        if [[ -n ${SEEN[$line]:-} ]]; then
            echo "round.sh: the command line is repeated (a command runs once per round): $line" >&2
            PLAN_ERRORS=$((PLAN_ERRORS + 1))
            return 0
        fi
        SEEN[$line]=1
        printf '[%s] %s: %s\n' "$CUR_TIER" "$label" "$line"
        return 0
    fi
    local log="$OUT/$CUR_TIER.log" rc
    {
        printf '== %s %s\n' "$label" "$(date -u +%FT%TZ)"
        printf '%s\n' "$line"
    } >> "$log"
    (cd "$dir" && "${full[@]}") >> "$log" 2>&1
    rc=$?
    printf '== %s rc=%s\n' "$label" "$rc" >> "$log"
    STEP_RESULTS+=("$label=$rc")
    ((rc != 0 && TIER_RC == 0)) && TIER_RC=$rc
    return 0
}
step() { _step 1 "$@"; }
stepn() { _step 0 "$@"; }
step_sh() {
    local label=$1 timeout_s=$2 script=$3
    _step 0 "$label" "$timeout_s" bash -c "$script"
}
step_sh_pinned() {
    local label=$1 timeout_s=$2 script=$3
    _step 1 "$label" "$timeout_s" bash -c "$script"
}

# round_image KEY: the round's local image of a release image key, named by the one table every script reads
# (scripts/lib/image_keys.sh: namespace op-local, the key's image name, the round's tag).
# shellcheck source=../../lib/image_keys.sh
source "$ROOT/scripts/lib/image_keys.sh"
round_image() { printf 'op-local/%s:%s' "$(image_key_field "$1" image)" "$ROUND_IMAGE_TAG"; }

# -- the ids a tier selected (the verdict proves each of them ran: scripts/dev/gate_verdict.py --round) -------------

# ids_collect_text TIER "PATHS" EXPR: shell text that records the ids a pytest tier selects into <out>/ids_<tier>.txt
# (scripts/dev/gate_collect_ids.sh: the same paths and -m expression as the run; exit 4 when it selects nothing).
ids_collect_text() {
    printf 'GATE_PYTHON=%q scripts/dev/gate_collect_ids.sh %q %q %s -m %q' "$PY" "$1" "$OUT" "$2" "$3"
}

# ids_nextest ARCHIVE: the tests of an archive as the JUnit file names them, <binary id>::<test>
# (cargo nextest list: https://nexte.st/docs/machine-readable/list/).
ids_nextest() {
    local archive=$1
    CUR_DIR="$ROOT/engine"
    step_sh ids 1800 "cargo nextest list --archive-file '$OUT/archives/$archive.tar.zst' --message-format json 2> /dev/null | jq -r '.\"rust-suites\" | to_entries[] | .key as \$b | .value.testcases | keys[] | \"\(\$b)::\(.)\"' > '$OUT/ids_$CUR_TIER.txt' && test -s '$OUT/ids_$CUR_TIER.txt'"
}

# -- JUnit of a tier -------------------------------------------------------------------------------------

# junit_steps: the tier's runner wrote no JUnit; one testcase per step.
junit_steps() {
    [[ $DRY == 1 ]] && return 0
    "$PY" "$ROOT/scripts/test/lib/round_junit.py" --out "$OUT/$(tier_get "$CUR_TIER" junit)" --suite "$CUR_TIER" \
        --log "$CUR_TIER.log" "${STEP_RESULTS[@]}"
}

# junit_nextest PROFILE: cargo-nextest wrote <target dir>/nextest/PROFILE/junit.xml
# (https://nexte.st/docs/machine-readable/junit/); keep it as the tier's file and append the steps that
# ran around the runner (fmt, clippy, doc tests) as one more suite.
junit_nextest() {
    [[ $DRY == 1 ]] && return 0
    local profile=$1 src dest
    src="${CARGO_TARGET_DIR:?}/nextest/$profile/junit.xml"
    dest="$OUT/$(tier_get "$CUR_TIER" junit)"
    if [[ ! -f $src ]]; then
        # no runner file: the steps alone say what happened
        junit_steps
        return 0
    fi
    if ((${#STEP_RESULTS[@]} > 0)); then
        "$PY" "$ROOT/scripts/test/lib/round_junit.py" --out "$dest" --suite "$CUR_TIER" --base "$src" \
            --log "$CUR_TIER.log" "${STEP_RESULTS[@]}"
    else
        cp "$src" "$dest"
    fi
}

# -- tiers ----------------------------------------------------------------------------------------------

check_needs() {
    local tier=$1 need name
    while IFS= read -r need; do
        [[ -z $need ]] && continue
        case "$need" in
            input:*)
                name=${need#input:}
                [[ -n ${!name:-} ]] || {
                    echo "input $name is not set in $INPUTS_FILE"
                    return 0
                }
                ;;
            images) [[ -e $OUT/.built/images ]] || {
                echo "the images are not built (phase 0)"; return 0
            } ;;
            archive:*)
                name=${need//:/-}
                [[ -e $OUT/.built/$name ]] || {
                    echo "$need is not built (phase 0)"; return 0
                }
                ;;
            harness:* | install:*)
                name=${need#*:}
                [[ -e $OUT/.up/$name ]] || {
                    echo "$need is not up"; return 0
                }
                ;;
            gpu:*)
                name=${need#gpu:}
                nvidia-smi -i "$name" -L > /dev/null 2>&1 || {
                    echo "GPU $name is not there"; return 0
                }
                ;;
            mac)
                ssh -o BatchMode=yes -o ConnectTimeout=15 "$MAC_HOST" true > /dev/null 2>&1 || {
                    echo "the Mac $MAC_HOST is not reachable"
                    return 0
                }
                ;;
            *)
                echo "unknown need $need"; return 0
                ;;
        esac
    done < <(tier_get "$tier" needs)
}

# tier_run TIER: run the tier's function (tier_<name with _>) when it is selected, once.
tier_run() {
    local tier=$1 fn reason
    tier_selected "$tier" || return 0
    fn=tier_${tier//-/_}
    declare -F "$fn" > /dev/null || die "tier $tier has no runner function $fn" 3
    RAN[$tier]=1
    CUR_TIER=$tier
    CUR_DIR=$ROOT
    STEP_RESULTS=()
    TIER_RC=0
    if [[ $DRY == 1 ]]; then
        local needs
        needs=$(tier_get "$tier" needs | paste -sd, -)
        printf '== tier %s (track %s, needs: %s)\n' "$tier" "$(tier_get "$tier" round)" "${needs:-nothing}"
        "$fn"
        return 0
    fi
    : > "$OUT/$tier.log"
    reason=$(check_needs "$tier")
    if [[ -n $reason ]]; then
        printf 'NOT RUN: %s\n' "$reason" >> "$OUT/$tier.log"
        printf 'rc=4\n' >> "$OUT/$tier.log"
        printf '%s\t4\tNOT RUN: %s\n' "$tier" "$reason" >> "$OUT/status.tsv"
        return 0
    fi
    local start
    start=$(date -u +%FT%TZ)
    "$fn"
    printf 'rc=%s\n' "$TIER_RC" >> "$OUT/$tier.log"
    printf '%s\t%s\t%s\t%s\n' "$tier" "$TIER_RC" "$start" "$(date -u +%FT%TZ)" >> "$OUT/status.tsv"
}

# Phase 0 builds are not tiers (they have no JUnit); they keep a log, `build-<item>.log`, and a marker
# `.built/<item>` that a tier's `needs` reads. A marker from an earlier run into the same --out is kept.
item_run() {
    local item=$1 fn=build_${1//-/_}
    declare -F "$fn" > /dev/null || die "build item $item has no function $fn" 3
    CUR_TIER="build-$item"
    CUR_DIR=$ROOT
    STEP_RESULTS=()
    TIER_RC=0
    if [[ $DRY == 1 ]]; then
        printf '== build item %s\n' "$item"
        "$fn"
        return 0
    fi
    if [[ -e $OUT/.built/$item ]]; then
        printf 'build item %s: already built in this --out, kept\n' "$item"
        return 0
    fi
    : > "$OUT/$CUR_TIER.log"
    "$fn"
    printf 'rc=%s\n' "$TIER_RC" >> "$OUT/$CUR_TIER.log"
    printf '%s\t%s\n' "$CUR_TIER" "$TIER_RC" >> "$OUT/status.tsv"
    ((TIER_RC == 0)) && : > "$OUT/.built/$item"
    return 0
}

# stage_run STAGE FUNCTION [UP_MARKER]: a setup or teardown stage (a stack up or down, an install) that is not a
# tier: its own log `<stage>.log` and status line; a stage that succeeds drops the marker its tiers `need`.
stage_run() {
    local stage=$1 fn=$2 marker=${3:-}
    CUR_TIER=$stage
    CUR_DIR=$ROOT
    STEP_RESULTS=()
    TIER_RC=0
    if [[ $DRY == 1 ]]; then
        printf '== stage %s\n' "$stage"
        "$fn"
        return 0
    fi
    : > "$OUT/$stage.log"
    "$fn"
    printf 'rc=%s\n' "$TIER_RC" >> "$OUT/$stage.log"
    printf '%s\t%s\n' "$stage" "$TIER_RC" >> "$OUT/status.tsv"
    if [[ -n $marker ]]; then
        ((TIER_RC == 0)) && mark_up "$marker"
    fi
    return 0
}

mark_up() { [[ $DRY == 1 ]] || : > "$OUT/.up/$1"; }
mark_down() { [[ $DRY == 1 ]] || rm -f "$OUT/.up/$1"; }

# -- inputs ---------------------------------------------------------------------------------------------

# The inputs file is text (NAME=value lines, `#` comments, `[package]` headers); nothing in it is executed.
# The lines before the first header apply to every tier and are exported. The GPU runner reads the
# per-package sections itself (gpu_device_tests.sh --env-file).
load_inputs() {
    [[ -f $INPUTS_FILE ]] || return 0
    local line name value
    while IFS= read -r line; do
        [[ $line == \[* ]] && break
        [[ -z $line || $line == \#* || $line != *=* ]] && continue
        name=${line%%=*}
        value=${line#*=}
        [[ $name =~ ^[A-Za-z_][A-Za-z0-9_]*$ && -n $value ]] || continue
        export "$name=$value"
        INPUT_NAMES+=("$name")
    done < "$INPUTS_FILE"
}

# -- load sampler ---------------------------------------------------------------------------------------

# One line a minute: epoch, 1-minute load, used RAM (MB), used GPU memory per card (MB, comma separated).
# Bounded by the round's own timeout; stopped by round.sh's exit trap.
sample_load() {
    local file=$1 bound=$2 end
    end=$((SECONDS + bound))
    printf 'epoch\tload1\tram_used_mb\tgpu_used_mb\n' > "$file"
    while ((SECONDS < end)); do
        printf '%s\t%s\t%s\t%s\n' "$(date +%s)" "$(cut -d' ' -f1 /proc/loadavg)" \
            "$(free -m | awk '/^Mem:/ {print $3}')" \
            "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | paste -sd, -)" >> "$file"
        sleep 60
    done
}
