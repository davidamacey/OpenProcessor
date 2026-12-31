# shellcheck shell=bash
# shellcheck disable=SC2034  # the globals are read by round.sh and the other libraries
# The machinery of scripts/test/round.sh: the tier list, one `step` primitive that either prints a command
# (--dry-run) or runs it under a timeout and a core pin, the log and JUnit bookkeeping of a tier, the
# preflight of what a tier needs, and the load sampler. Sourced by round.sh; defines functions only.
#
# Globals set by round.sh before use: ROOT, MAIN_ROOT, OUT, DRY, ONLY (array), PY, MAC_HOST, INPUTS_FILE, UI_STAGE.
# Globals kept here: CUR_TIER, CUR_CORES, CUR_DIR, STEP_RESULTS, TIER_RC, LAST_RC, SEEN, RAN, PLAN_ERRORS.

# The phases --phase takes besides 0 to 4: a name and the function that runs it, on the folder of a round.
declare -A EXTRA_PHASES=([cleanup]=phase_cleanup [speed]=release_speed [shots]=release_shots ['owner-stack']=release_owner_stack)

declare -A TRACK_PHASE=(
    [build]=0 [speed]=speed
    ['cpu-a']=1 ['cpu-b']=1 ['cpu-c']=1 ['cpu-d']=1 [gpu0]=1 [scale]=1 [mac]=1
    ['stack-gpu']=2 ['stack-live']=2 [image]=2
    [bundle]=3 ['fresh-setup']=3 ['inst-fresh']=3 ['v070-setup']=3 ['inst-v070']=3 ['inst-small']=3 ['inst-v070-card12']=3
)
# Host cores a track's host processes are pinned to (taskset(1)); a track with no entry is not pinned. Two nodes whose
# sets overlap never run together: one waits for the other (NODE_AFTER). cpu-d needs nothing the round builds and cpu-c
# waits for the archives, so the two take turns on one set instead of each leaving half of it idle. stack-gpu has no
# entry: its work is in containers and on the card, and none of its steps is pinned, so it waits for no core set.
declare -A TRACK_CORES=(
    ['cpu-a']=0-15 ['cpu-b']=16-25 ['cpu-c']=26-47 ['cpu-d']=26-47 [scale]=16-25
    ['stack-live']=26-47 [image]=26-47
)
# What a node (a build item of BUILD_ITEMS or a track) waits for before it starts: something it reads, a core set or a
# card it takes over. Cards: GPU 1 engines-1, stack-gpu, inst-small, inst-v070-card12; GPU 2 engines-0 and gpu0
# (round.sh, OP_ROUND_DEVICE_CARD), then fresh-setup, inst-fresh, then v070-setup, inst-v070 (OP_ROUND_UPGRADE_CARD) and
# inst-v070-card12 again, whose VLM and trainer stay on that card. A
# node with no entry waits for nothing; one that is not part of a run passes its waits on to the nodes behind it
# (round.sh, the scheduler). `bundle` is the release bundle the installers read; `fresh-setup` is the fresh install and
# its key, which the 0.7.0 track's key-set check reads; `v070-setup` is the 0.7.0 install and its key, before anything of
# this version touches it.
# Every node that runs a tier on the images waits for `scan`, the vulnerability scan of the images: a scan that fails
# leaves them NOT RUN. The two setups run no tier, so they start beside the scan; the tiers behind them wait for it.
declare -A NODE_AFTER=(
    [scan]="images" [sizes]="images"
    ['test-images']="images" ['engines-0']="images" ['engines-1']="images" ['archive-postgres-image']="images"
    [partition]="archive-cpu" [build]="images"
    ['cpu-b']="archive-postgres-image" ['cpu-c']="archive-cpu archive-native-bin cpu-d"
    [gpu0]="archive-gpu engines-0" [scale]="images scan test-images cpu-b"
    ['stack-gpu']="images scan test-images engines-1 archive-cpu"
    ['stack-live']="images scan test-images archive-cpu cpu-c cpu-d"
    [image]="images scan test-images cpu-c cpu-d stack-live"
    ['fresh-setup']="images bundle"
    ['inst-fresh']="images scan bundle fresh-setup"
    ['v070-setup']="images bundle fresh-setup inst-fresh"
    ['inst-v070']="images scan bundle fresh-setup v070-setup"
    ['inst-small']="images scan bundle stack-gpu"
    ['inst-v070-card12']="images scan bundle inst-v070 inst-small"
)
# The waits whose failure makes the node NOT RUN (the other waits only order it: a red tier frees its cores and card).
# What one tier alone needs (an archive, an engine set) is its own check (check_needs).
declare -A NODE_NEEDS=(
    [scan]="images" [sizes]="images"
    ['test-images']="images" ['engines-0']="images" ['engines-1']="images" ['archive-postgres-image']="images"
    [partition]="archive-cpu" [scale]="images scan"
    ['stack-gpu']="images scan test-images" ['stack-live']="images scan test-images" [image]="images scan"
    ['fresh-setup']="images bundle" ['v070-setup']="images bundle"
    ['inst-fresh']="images scan bundle" ['inst-v070']="images scan bundle"
    ['inst-small']="images scan bundle" ['inst-v070-card12']="images scan bundle"
)
# A node that takes a card over from a stack or an install does not run while that one is still up: its recipe stays in
# <out>/.down until a teardown succeeded. GPU 1 goes stack-gpu, inst-small, inst-v070-card12.
declare -A NODE_TAKES_OVER=(
    ['inst-small']="op-r3-gpu" ['inst-v070-card12']="op-r3-gpu inst-op-r3-small"
)
# Set by the scheduler in the shell of a node whose hard need failed: its tiers and stages are NOT RUN with this reason.
NODE_BLOCKED=""
# Tracks that phase 1 starts and phase 4 waits for: db-scale runs for hours and the Mac is another machine, and
# neither may hold phase 2 and 3 back (plan 20 section 5.2: "runs on through phases 2-3 within its own bounds").
DETACHED_TRACKS=(scale mac)
# Where cargo-nextest writes the store and the JUnit report of a run from an archive: <workspace root>/target/nextest
# of the workspace the archive was built in, whatever CARGO_TARGET_DIR says (measured with cargo-nextest 0.9.152:
# https://nexte.st/docs/machine-readable/junit/, `target/nextest/<profile>/junit.xml`). One folder per profile, and
# every Rust tier has its own profile, so tiers running side by side never share a file.
NEXTEST_STORE="$ROOT/engine/target/nextest"

declare -A ON_REQUEST=()
declare -A SEEN=() RAN=() INPUT_VALUES=() INPUT_RAW=() GREEN=()
PLAN_ERRORS=0
INPUT_NAMES=()
TRACK_PIDS=()
DETACHED_PIDS=()
# the start time of each process the round may signal (start_of)
declare -A PID_START=()
# how long a stopped step gets before its process group is killed: timeout(1)'s own --kill-after=60 and a margin
STOP_WAIT_S=90
LAST_RC=0
LAST_TIER=""
# The teardown recipes this track registered, the latest last (each track is its own subshell).
TRACK_RECIPES=()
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

# Every tier's fields, from the library use of tiers.py (`load`, `marker_expression`): a pytest tier's `select` is
# already the -m expression, `select = "pyproject"` resolved; `excluded` is why the tier is an accepted exclusion of this
# release. One python start for the round: the plan asks for a field hundreds of times, and a process for each of them was
# most of a dry run. Called once in the main shell (a call inside $( ) or a pipe would lose the arrays).
declare -A TIER_FIELDS=()
TIER_NAMES=()
load_tiers() {
    local tier field value count=0
    TIER_FIELDS=()
    TIER_NAMES=()
    # NUL-terminated tier, field and value; a list has its items one per line, a false or missing value has no entry
    while IFS= read -r -d '' tier && IFS= read -r -d '' field && IFS= read -r -d '' value; do
        case "$field" in
            name) TIER_NAMES+=("$tier") ;;
            on_request) ON_REQUEST[$tier]=1 ;;
            end) count=$value ;;
        esac
        TIER_FIELDS["$tier.$field"]=$value
    done < <(python3 -c '
import dataclasses, pathlib, sys
sys.path.insert(0, sys.argv[1])
import tiers
root = pathlib.Path(sys.argv[2])
rows = tiers.load()
for t in rows:
    fields = {k: v for k, v in dataclasses.asdict(t).items() if k != "extra"}
    if t.kind == "pytest":
        fields["select"] = tiers.marker_expression(t)
    try:
        fields["excluded"] = tiers.excluded_reason(t, root)
    except tiers.TiersError as exc:
        fields["excluded_error"] = str(exc)
    for key, value in fields.items():
        if value:
            text = "\n".join(value) if isinstance(value, (list, tuple)) else str(value)
            sys.stdout.write(f"{t.name}\0{key}\0{text}\0")
sys.stdout.write(f"-\0end\0{len(rows)}\0")' "$ROOT/scripts/test" "$ROOT")
    # the last record holds the number of tiers: without it python failed on the way
    ((count > 0 && count == ${#TIER_NAMES[@]})) || die "reading scripts/test/tiers.toml through tiers.py failed" 3
}

tier_names() { printf '%s\n' "${TIER_NAMES[@]}"; }

# tier_get TIER FIELD: a scalar as it is, a list one item per line, nothing for a missing one.
tier_get() {
    local value=${TIER_FIELDS["$1.$2"]:-}
    [[ -z $value ]] || printf '%s\n' "$value"
}

# tiers_where FIELD VALUE: the tiers whose field is VALUE, or whose list holds it.
tiers_where() {
    local tier
    for tier in "${TIER_NAMES[@]}"; do
        [[ $'\n'${TIER_FIELDS["$tier.$1"]:-}$'\n' != *$'\n'"$2"$'\n'* ]] || printf '%s\n' "$tier"
    done
}

tier_track() {
    local round
    round=$(tier_get "$1" round)
    [[ $round == none:* ]] && return 0
    printf '%s\n' "$round"
}

tier_selected() {
    [[ -z ${GREEN[$1]:-} ]] || return 1
    # with no list every tier of a full round: one on request runs only where it is named (release_speed)
    if ((${#ONLY[@]} == 0)); then
        [[ -z ${ON_REQUEST[$1]:-} ]]
        return
    fi
    local t
    for t in "${ONLY[@]}"; do [[ $t == "$1" ]] && return 0; done
    return 1
}

# -- tiers this --out already passed (--resume-green) -----------------------------------------------------------

# A selected tier whose last status.tsv row is 0 and whose JUnit file exists is done: it is not run again and nothing is
# brought up for it. The verdict still judges it, on that file.
mark_green() {
    [[ -f $OUT/status.tsv ]] || return 0
    local tier rc
    while IFS= read -r tier; do
        tier_selected "$tier" || continue
        rc=$(awk -F'\t' -v tier="$tier" '$1 == tier {rc = $2} END {print rc}' "$OUT/status.tsv")
        [[ $rc == 0 && -f $OUT/$(tier_get "$tier" junit) ]] && GREEN[$tier]=1
    done < <(tier_names)
    ((${#GREEN[@]} == 0)) \
        || say "resume-green: already green in this --out, not run again: $(printf '%s\n' "${!GREEN[@]}" | sort | paste -sd' ' -)"
}

# -- known reds (scripts/test/known_red.tsv: tier, reason, lane) -------------------------------------------------

KNOWN_RED="$ROOT/scripts/test/known_red.tsv"

known_red_rows() { grep -v -e '^#' -e '^$' "$KNOWN_RED"; }

# known_red_reason TIER: why the tier is not run, or nothing.
known_red_reason() {
    local tier reason
    while IFS=$'\t' read -r tier reason _; do
        [[ $tier != "$1" ]] || {
            printf '%s\n' "$reason"; return 0
        }
    done < "$KNOWN_RED"
}

# Every row has its three fields and names a tier the round runs; a list that cannot be read is not taken as empty.
check_known_red() {
    [[ -r $KNOWN_RED ]] || die "$KNOWN_RED cannot be read" 3
    local bad known name
    bad=$(awk -F'\t' '!/^(#|$)/ && (NF != 3 || $1 == "" || $2 == "" || $3 == "")' "$KNOWN_RED")
    [[ -z $bad ]] || die "$KNOWN_RED: a row is not tier<TAB>reason<TAB>lane: $bad" 3
    known=$(python3 "$ROOT/scripts/test/tiers.py" list --round) || die "reading the tier list failed" 3
    while IFS=$'\t' read -r name _; do
        [[ -z $name ]] || grep -qx -- "$name" <<< "$known" || die "$KNOWN_RED names an unknown tier: $name" 3
    done < <(known_red_rows)
}

# A known red tier is recorded and not run (status 5). A pytest tier still records the ids it selects, so the partition
# proof of the verdict holds.
known_red_skip() {
    local tier=$1 reason=$2 kind
    kind=$(tier_get "$tier" kind)
    if [[ $DRY == 1 ]]; then
        printf '== tier %s NOT RUN: known red: %s\n' "$tier" "$reason"
        [[ $kind != pytest ]] || excluded_collect_ids "$tier"
        return 0
    fi
    tier_clean "$tier"
    : > "$OUT/$tier.log"
    [[ $kind != pytest ]] || excluded_collect_ids "$tier"
    printf 'NOT RUN: known red: %s\nrc=5\n' "$reason" >> "$OUT/$tier.log"
    printf '%s\t5\tNOT RUN: known red: %s\n' "$tier" "$reason" >> "$OUT/status.tsv"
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
    local log="$OUT/$CUR_TIER.log" rc pid
    {
        printf '== %s %s\n' "$label" "$(date -u +%FT%TZ)"
        printf '%s\n' "$line"
    } >> "$log"
    # The step runs in the background and is waited for: a signal reaches the round's trap at once, and the pid file
    # lets the trap stop the step (timeout forwards SIGTERM to its command) instead of leaving it behind.
    mkdir -p "$OUT/.pids"
    (cd "$dir" && exec "${full[@]}") >> "$log" 2>&1 &
    pid=$!
    printf '%s %s\n' "$pid" "$(start_of "$pid")" > "$OUT/.pids/$BASHPID"
    wait "$pid"
    rc=$?
    rm -f "$OUT/.pids/$BASHPID"
    printf '== %s rc=%s\n' "$label" "$rc" >> "$log"
    STEP_RESULTS+=("$label=$rc")
    LAST_RC=$rc
    ((rc != 0 && TIER_RC == 0)) && TIER_RC=$rc
    return 0
}
step() { _step 1 "$@"; }
stepn() { _step 0 "$@"; }
step_sh() {
    local label=$1 timeout_s=$2 script=$3
    _step 0 "$label" "$timeout_s" bash -c "$script"
}
# engine_sign_in DIR: the variable that signs in a program which calls the engine of the stack or install in DIR itself
# (every engine a round starts has a clients file): the secret of the product's own client.
engine_sign_in() { printf 'OP_FRAME_ENGINE_CLIENT_SECRET_FILE=%q' "$1/secrets/engine/clients/openprocessor"; }
step_sh_pinned() {
    local label=$1 timeout_s=$2 script=$3
    _step 1 "$label" "$timeout_s" bash -c "$script"
}

# shellcheck source=expand_value.sh
source "$ROOT/scripts/test/lib/expand_value.sh"
# shellcheck source=round_evidence.sh
source "$ROOT/scripts/test/lib/round_evidence.sh"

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

# The jq program that turns `cargo nextest list --message-format json` into `<binary id>::<test>` lines, keeping only the
# tests the profile's default-filter, the run-ignored choice and the filterset select (`filter-match.status`), which is
# the set the run runs (https://nexte.st/docs/machine-readable/list/).
NEXTEST_IDS_JQ='.["rust-suites"] | to_entries[] | .key as $b | .value.testcases | to_entries[] | select(.value["filter-match"].status == "matches") | "\($b)::\(.key)"'

# nextest_extract_dir TIER: where the tier's archive is unpacked (nextest unpacks into a temporary folder on the
# root disk by default; --extract-to https://nexte.st/docs/features/archiving/ names a folder on the round's disk).
nextest_extract_dir() { printf '%s/extract/%s' "$OUT" "$1"; }

# ids_nextest ARCHIVE PROFILE [RUN_IGNORED [FILTERSET]]: the ids the tier's run selects, listed with the same profile,
# --run-ignored and filterset as the run, into <out>/ids_<tier>.txt; the list's own errors go to <out>/collect_<tier>.log.
ids_nextest() {
    local archive=$1 profile=$2 run_ignored=${3:-default} filter=${4:-} extract ids filter_args=''
    extract=$(nextest_extract_dir "$CUR_TIER")
    ids="$OUT/ids_$CUR_TIER.txt"
    [[ -n $filter ]] && filter_args="-E $(printf '%q' "$filter")"
    CUR_DIR="$ROOT/engine"
    step_sh ids 1800 "set -o pipefail; mkdir -p '$extract' && cargo nextest list --archive-file '$OUT/archives/$archive.tar.zst' --extract-to '$extract' --extract-overwrite --profile '$profile' --run-ignored $run_ignored $filter_args --message-format json 2> '$OUT/collect_$CUR_TIER.log' | jq -r $(printf '%q' "$NEXTEST_IDS_JQ") > '$ids' && test -s '$ids'"
}

# nextest_prepare PROFILE: before a tier's run, no report of an earlier run of the profile is left to be read.
nextest_prepare() {
    [[ $DRY == 1 ]] || rm -rf -- "${NEXTEST_STORE:?}/$1"
}

# junit_steps: the tier's runner wrote no JUnit; one testcase per step.
junit_steps() {
    [[ $DRY == 1 ]] && return 0
    "$PY" "$ROOT/scripts/test/lib/round_junit.py" --out "$OUT/$(tier_get "$CUR_TIER" junit)" --suite "$CUR_TIER" \
        --log "$CUR_TIER.log" "${STEP_RESULTS[@]}"
}

# junit_nextest PROFILE: cargo-nextest wrote <workspace>/target/nextest/PROFILE/junit.xml
# (https://nexte.st/docs/machine-readable/junit/; NEXTEST_STORE above); keep it as the tier's file and append the steps that
# ran around the runner (fmt, clippy, doc tests) as one more suite. The store folder of the profile and the unpacked
# archive are removed afterwards: the report is read from this one place and nothing of it outlives the tier.
junit_nextest() {
    [[ $DRY == 1 ]] && return 0
    local profile=$1 src dest
    src="$NEXTEST_STORE/$profile/junit.xml"
    dest="$OUT/$(tier_get "$CUR_TIER" junit)"
    if [[ ! -f $src ]]; then
        # no runner file: the steps alone say what happened
        junit_steps
    elif ((${#STEP_RESULTS[@]} > 0)); then
        "$PY" "$ROOT/scripts/test/lib/round_junit.py" --out "$dest" --suite "$CUR_TIER" --base "$src" \
            --log "$CUR_TIER.log" "${STEP_RESULTS[@]}"
    else
        cp "$src" "$dest"
    fi
    rm -rf -- "${NEXTEST_STORE:?}/$profile" "$(nextest_extract_dir "$CUR_TIER")"
}

# -- tiers ----------------------------------------------------------------------------------------------

# tier_excluded_reason TIER: why the tier is an accepted exclusion of this release (a `feature:` need whose product flag
# is off, read from the code by scripts/test/tiers.py in load_tiers), or nothing.
tier_excluded_reason() {
    [[ -z ${TIER_FIELDS["$1.excluded_error"]:-} ]] || die "reading the feature flag of tier $1 failed: $(tier_get "$1" excluded_error)" 3
    tier_get "$1" excluded
}

# excluded_collect_ids TIER: an excluded tier still records the ids it would select, so the verdict's partition proof holds.
excluded_collect_ids() {
    step_sh collect-ids 3600 "$(ids_collect_text "$1" "$(tier_get "$1" paths | paste -sd' ' -)" "$(tier_get "$1" select)")"
}

# tier_active TIER: selected and not excluded (what a stack is brought up for).
tier_active() { tier_selected "$1" && [[ -z $(tier_excluded_reason "$1") ]]; }

# need_card TIER N: the card a `gpu:N` need of the tier stands for. tiers.toml names card 0 for the device tests (the
# gpu0 track) and card 2 for the 0.7.0 install (inst-v070); the round runs them on DEVICE_CARD and UPGRADE_CARD. Every
# other tier's need is the card it names.
need_card() {
    case "$2:$(tier_get "$1" round)" in
        0:gpu0) printf '%s\n' "$DEVICE_CARD" ;;
        2:inst-v070) printf '%s\n' "$UPGRADE_CARD" ;;
        2:stack-gpu) printf '%s\n' "$SEGMENTER_CARD" ;;
        *) printf '%s\n' "$2" ;;
    esac
}

check_needs() {
    local tier=$1 need name
    [[ -z $NODE_BLOCKED ]] || {
        printf '%s\n' "$NODE_BLOCKED"
        return 0
    }
    while IFS= read -r need; do
        [[ -z $need ]] && continue
        case "$need" in
            feature:*) tier_excluded_reason "$tier" | grep . && return 0 ;;
            input:*)
                name=${need#input:}
                [[ -n $(input_value "$name") ]] || {
                    echo "input $name is not set in $INPUTS_FILE"
                    return 0
                }
                ;;
            images) [[ -e $OUT/.built/images && -e $OUT/.built/test-images ]] || {
                echo "the images are not built (phase 0)"; return 0
            } ;;
            archive:*)
                name=${need//:/-}
                [[ -e $OUT/.built/$name ]] || {
                    echo "$need is not built (phase 0)"; return 0
                }
                ;;
            engines:*)
                name=${need#engines:}
                [[ -e $OUT/.built/engines-$name ]] || {
                    echo "the TensorRT test engines of card $name were not built (build-engines-$name.log)"; return 0
                }
                ;;
            owner-key:*)
                name=${need#owner-key:}
                [[ -s $(keys_dir "$name")/owner.key ]] || {
                    echo "the owner key of $name was not made"; return 0
                }
                ;;
            harness:* | install:*)
                name=${need#*:}
                [[ -e $OUT/.up/$name ]] || {
                    echo "$need is not up"; return 0
                }
                # marked up once, but an earlier tier may have left it down since (round_install.sh)
                if [[ $need == install:* ]] && declare -F install_ready > /dev/null && ! install_ready "$name"; then
                    install_down_reason "$name"; return 0
                fi
                ;;
            gpu:*)
                name=$(need_card "$tier" "${need#gpu:}")
                nvidia-smi -i "$name" --query-gpu=index --format=csv,noheader > /dev/null 2>&1 || {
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

# tier_clean TIER: nothing a tier wrote in an earlier attempt into this --out survives into the next: a tier that is
# killed by its timeout, or never starts, must read as NOT RUN and not as the old green result. The logs are the
# tier's own (`<tier>.log` is truncated by tier_run). The second stage of fe-ui-acceptance keeps the first stage's file.
tier_clean() {
    local tier=$1 file
    rm -rf -- "$OUT/extract/$tier"
    rm -f -- "$OUT/ids_$tier".* "$OUT/collect_$tier.log"
    for file in "$OUT/$tier".*; do
        [[ -e $file || -L $file ]] || continue
        [[ $file == "$OUT/$tier.log" ]] && continue
        [[ $tier == fe-ui-acceptance && $UI_STAGE == apply && $file == "$OUT/$tier.prepare.xml" ]] && continue
        rm -rf -- "$file"
    done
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
    reason=$(known_red_reason "$tier")
    if [[ -n $reason ]]; then
        known_red_skip "$tier" "$reason"
        return 0
    fi
    if [[ $DRY == 1 ]]; then
        local needs
        reason=$(tier_excluded_reason "$tier")
        if [[ -n $reason ]]; then
            printf '== tier %s NOT RUN: %s\n' "$tier" "$reason"
            excluded_collect_ids "$tier"
            return 0
        fi
        needs=$(tier_get "$tier" needs | paste -sd, -)
        printf '== tier %s (track %s, needs: %s)\n' "$tier" "$(tier_get "$tier" round)" "${needs:-nothing}"
        "$fn"
        return 0
    fi
    tier_clean "$tier"
    : > "$OUT/$tier.log"
    reason=$(check_needs "$tier")
    if [[ -n $reason ]]; then
        printf 'NOT RUN: %s\n' "$reason" >> "$OUT/$tier.log"
        printf 'rc=4\n' >> "$OUT/$tier.log"
        printf '%s\t4\tNOT RUN: %s\n' "$tier" "$reason" >> "$OUT/status.tsv"
        [[ -n $(tier_excluded_reason "$tier") ]] && excluded_collect_ids "$tier"
        return 0
    fi
    local start key
    key=$(reuse_key "$tier")
    start=$(date -u +%FT%TZ)
    export_tier_inputs "$tier"
    # the acceptance run makes its work folder with mktemp: in the round's folder it is part of the evidence
    local tier_paths
    tier_paths=$(tier_get "$tier" paths)
    if grep -qx scripts/release/acceptance_run.sh <<< "$tier_paths"; then
        mkdir -p "$OUT/tmp/$tier"
        TMPDIR="$OUT/tmp/$tier" "$fn"
    else
        "$fn"
    fi
    unset_tier_inputs
    rm -rf -- "$(nextest_extract_dir "$tier")"
    printf 'rc=%s\n' "$TIER_RC" >> "$OUT/$tier.log"
    printf '%s\t%s\t%s\t%s\n' "$tier" "$TIER_RC" "$start" "$(date -u +%FT%TZ)" >> "$OUT/status.tsv"
    LAST_TIER=$tier
    reuse_keep "$tier" "$key"
    ((TIER_RC == 0)) || collect_tier_evidence "$tier"
}

# collect_tier_evidence TIER: the stacks and installs a red tier needed, saved while they still hold what happened.
collect_tier_evidence() {
    local tier=$1 need
    while IFS= read -r need; do
        case $need in
            harness:*) evidence_collect "${need#*:}" "$tier" ;;
            install:*) evidence_collect "inst-${need#*:}" "$tier" ;;
        esac
    done < <(tier_get "$tier" needs)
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
    # a stage that takes the latest stack down, or one that failed, is the last chance to read it
    local latest=""
    ((${#TRACK_RECIPES[@]} == 0)) || latest=${TRACK_RECIPES[-1]}
    [[ -n $latest && $stage == *-down ]] && evidence_collect "$latest" "$stage"
    if [[ -n $NODE_BLOCKED ]]; then
        printf 'NOT RUN: %s\n' "$NODE_BLOCKED" >> "$OUT/$stage.log"
        TIER_RC=4
    else
        "$fn"
    fi
    if ((TIER_RC != 0)) && [[ -z $NODE_BLOCKED && $stage != *-down ]] && ((${#TRACK_RECIPES[@]} > 0)); then
        evidence_collect "${TRACK_RECIPES[-1]}" "$stage"
    fi
    printf 'rc=%s\n' "$TIER_RC" >> "$OUT/$stage.log"
    printf '%s\t%s\n' "$stage" "$TIER_RC" >> "$OUT/status.tsv"
    LAST_TIER=$stage
    if [[ -n $marker ]]; then
        ((TIER_RC == 0)) && mark_up "$marker"
    fi
    return 0
}

mark_up() { [[ $DRY == 1 ]] || : > "$OUT/.up/$1"; }
mark_down() { [[ $DRY == 1 ]] || rm -f "$OUT/.up/$1"; }

# -- teardown ---------------------------------------------------------------------------------------------

# A stack or an install that the round starts first writes the shell text that takes it down, <out>/.down/<name>.sh
# (register_down), before it starts anything. The end of phase 4 and the exit trap of round.sh both run these files
# (teardown_all): an interrupt, a die or a failed `up` leaves no stack behind, and a down that failed stays on the
# list. `docker compose down -v` removes the containers, the networks and the volumes the project's compose files
# declare (https://docs.docker.com/reference/cli/docker/compose/down/), so a recipe names the same -f files as the up.
register_down() {
    [[ $DRY == 1 ]] && return 0
    mkdir -p "$OUT/.down"
    printf '#!/bin/bash\nset -e\ncd %q\n%s\n' "$ROOT" "$2" > "$OUT/.down/$1.sh"
    TRACK_RECIPES+=("$1")
}

# teardown_all: run every recipe, its evidence saved first (green or red); installs are kept while a UI stage is
# pending (<out>/.keep-installs), and an install named by --keep stays (<out>/.keep).
teardown_all() {
    local file name rc=0
    for file in "$OUT"/.down/*.sh; do
        [[ -f $file ]] || continue
        name=$(basename "$file" .sh)
        [[ $name == inst-* && -e $OUT/.keep-installs ]] && continue
        [[ -e $OUT/.keep/$name ]] && continue
        evidence_collect "$name" teardown
        if timeout --kill-after=30 900 bash "$file" >> "$OUT/cleanup.log" 2>&1; then
            rm -f "$file" "$OUT/.up/${name#inst-}" "$OUT/.up/$name"
        else
            printf 'teardown of %s failed; its recipe stays: %s\n' "$name" "$file" >&2
            rc=1
        fi
    done
    return "$rc"
}

# start_of PID: the start time of the process, field 22 of /proc/PID/stat (proc_pid_stat(5); the command name, field 2,
# may hold spaces, so the fields are counted from its closing bracket). Non-zero when there is no such process. A pid
# number is used again; a pid with its start time is not.
start_of() {
    local stat
    local -a field
    { stat=$(< "/proc/$1/stat"); } 2> /dev/null || return 1
    read -r -a field <<< "${stat##*) }"
    printf '%s' "${field[19]}"
}

# still_is PID START: is PID still the process that was recorded?
still_is() { [[ -n $2 && $(start_of "$1") == "$2" ]]; }

# record_track PID: a track on disk too, for the round that cleans up after one that was killed (clean_dead_rounds).
record_track() {
    mkdir -p "$OUT/.tracks"
    printf '%s %s\n' "$1" "$(start_of "$1")" > "$OUT/.tracks/$1"
}

# kill_tracks: stop the tracks (they would go on to the next step) and every running step, then wait for both, so that
# nothing is taken down while an installer or a `compose up` still creates it. A step is a timeout(1), which leads a
# process group of its own and passes the signal to it; a group that is still there after STOP_WAIT_S is killed. A pid
# file that does not name a process with its recorded start time is left alone: that number is someone else's now.
kill_tracks() {
    local pid start file end
    local -a tracks=() groups=()
    for pid in "${TRACK_PIDS[@]}" "${DETACHED_PIDS[@]}"; do
        still_is "$pid" "${PID_START[$pid]:-}" || continue
        kill -TERM "$pid" 2> /dev/null
        tracks+=("$pid")
    done
    for file in "$OUT"/.tracks/* "$OUT"/.pids/*; do
        [[ -f $file ]] || continue
        read -r pid start < "$file"
        still_is "$pid" "$start" || continue
        kill -TERM "$pid" 2> /dev/null
        groups+=("$pid")
    done
    for pid in "${tracks[@]}"; do timeout 120 tail --pid="$pid" -f /dev/null 2> /dev/null; done
    end=$((SECONDS + STOP_WAIT_S))
    for pid in "${groups[@]}"; do
        while kill -0 -- "-$pid" 2> /dev/null; do
            ((SECONDS < end)) || {
                kill -KILL -- "-$pid" 2> /dev/null
                break
            }
            sleep 0.2
        done
    done
}

# -- inputs ---------------------------------------------------------------------------------------------

# The inputs file is text (NAME=value lines, `export NAME=value` accepted, `#` comments, `[package]` headers); nothing
# in it is executed, but a value's ${NAME:-word}, ${NAME:+word} and $NAME are read from the environment once, here
# (lib/expand_value.sh, the one copy the device runner uses too), so every tier gets the same plain value
# (`LD_LIBRARY_PATH=/libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}` is `/libs` or `/libs:<the old value>`). The lines before the first header are the round's inputs; the per-package sections are read by the GPU
# runner itself (gpu_device_tests.sh --env-file). An input that a tier names in its `needs` (`input:NAME`) is exported
# to the tiers that name it only; the others are the shared pool every tier gets (a secret, a database address or the
# owner's data folder never reaches a tier that did not ask for it).
load_inputs() {
    [[ -f $INPUTS_FILE ]] || return 0
    local line name value section=''
    while IFS= read -r line; do
        # a value under a [section] header belongs to that section's reader (scripts/native_parity/run_real.py): kept
        # as `section.NAME`, for `input:section.NAME` needs, and never in the pool a tier is given
        if [[ $line =~ ^\[([a-z0-9_]+)\][[:space:]]*$ ]]; then
            section=${BASH_REMATCH[1]}.
            continue
        fi
        line=${line#export }
        [[ -z $line || $line == \#* || $line != *=* ]] && continue
        name=${line%%=*}
        value=${line#*=}
        [[ $name =~ ^[A-Za-z_][A-Za-z0-9_]*$ && -n $value ]] || continue
        # the preflight checks the paths the file names, not the ones the shell's own variables add (a stale host loader path)
        INPUT_RAW[$section$name]=$value
        value=$(expand_value "$value")
        [[ -n $value ]] || continue
        INPUT_VALUES[$section$name]=$value
        [[ -n $section ]] || INPUT_NAMES+=("$name")
    done < "$INPUTS_FILE"
}

input_value() { printf '%s' "${INPUT_VALUES[$1]:-}"; }

# The names some tier asks for by `input:NAME`.
scoped_input_names() {
    local tier
    while IFS= read -r tier; do tier_get "$tier" needs; done < <(tier_names) | sed -n 's/^input://p' | sort -u
}

# tier_input_names TIER: the pool plus what the tier itself asks for.
tier_input_names() {
    local tier=$1 name scoped
    scoped=$(scoped_input_names)
    for name in "${INPUT_NAMES[@]}"; do
        grep -qx -- "$name" <<< "$scoped" || printf '%s\n' "$name"
    done
    # a `section.NAME` input is read from the file by the tier's own script, not exported
    tier_get "$tier" needs | sed -n 's/^input://p' | while IFS= read -r name; do
        [[ $name != *.* && -n $(input_value "$name") ]] && printf '%s\n' "$name"
    done
}

EXPORTED_INPUTS=()
export_tier_inputs() {
    local name
    EXPORTED_INPUTS=()
    while IFS= read -r name; do
        [[ -n $name ]] || continue
        export "$name=$(input_value "$name")"
        EXPORTED_INPUTS+=("$name")
    done < <(tier_input_names "$1" | sort -u)
}
unset_tier_inputs() {
    local name
    for name in "${EXPORTED_INPUTS[@]}"; do unset "$name"; done
    EXPORTED_INPUTS=()
}

# keys_dir PROJECT: where the owner key of an install or stack of the round is kept (mode 600 files, never printed).
keys_dir() { printf '%s/keys/%s' "$OUT" "$1"; }

# -- load sampler ---------------------------------------------------------------------------------------

# free_gb: the free space of the disk that holds the round's folder, in GB.
free_gb() { df --output=avail -BG "$OUT" | tail -1 | tr -dc '0-9'; }

# One line a minute: epoch, 1-minute load, used RAM (MB), used GPU memory per card (MB, comma separated).
# Bounded by the round's own timeout; stopped by round.sh's exit trap, and by itself when the round is gone: a killed
# round runs no trap ($$ is the round's pid in this background shell too).
sample_load() {
    local file=$1 bound=$2 end
    end=$((SECONDS + bound))
    printf 'epoch\tload1\tram_used_mb\tgpu_used_mb\n' > "$file"
    while ((SECONDS < end)) && kill -0 "$$" 2> /dev/null; do
        printf '%s\t%s\t%s\t%s\n' "$(date +%s)" "$(cut -d' ' -f1 /proc/loadavg)" \
            "$(free -m | awk '/^Mem:/ {print $3}')" \
            "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | paste -sd, -)" >> "$file"
        sleep "${ROUND_SAMPLE_SECONDS:-60}"
    done
}
