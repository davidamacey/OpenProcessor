#!/bin/bash
# shellcheck disable=SC2034  # the settings below are read by the sourced libraries
# The test round: every tier of scripts/test/tiers.toml run once on the merged tree, then one verdict.
#
#   scripts/test/round.sh [--out DIR] [--expect-head SHA] [--inputs FILE] [--only TIER,...] [--phase 0|1|2|3|4]
#                         [--set NAME] [--scan always] [--snapshot-from DIR]
#                         [--resume-green] [--keep NAME] [--final]
#                         [--mac-host HOST] [--device-udid UDID --team ID] [--ui-stage prepare|apply]
#                         [--preflight] [--dry-run] [--help]
#
#   --out DIR         the round's folder (default artifacts_local/rounds/<utc>/): <tier>.xml (JUnit), <tier>.log (its
#                     steps; the exit code on the last line), build-*.log and stack-*.log, status.tsv, head.txt,
#                     load.tsv (1-minute load, used RAM, GPU memory, every 60 s), verdict.txt, tiers.txt (the
#                     round's own tier list). An --out that already holds finished builds (.built/) keeps them: a
#                     resumed round does not rebuild. A later call on it with neither --only nor --set
#                     (--phase 4, --ui-stage apply) takes its tiers from tiers.txt, so it judges what ran.
#   --expect-head SHA the commit the round must run on (default: HEAD now); the tree must be clean before and after
#   --inputs FILE     the host's real paths, NAME=value lines (default scripts/test/test_inputs.env of the MAIN checkout,
#                     git-ignored; scripts/test/test_inputs.env.example names each). Never executed. It must not set
#                     OP_API_KEY: the round makes the owner key of each install and stack itself. Optional inputs of the
#                     acceptance run: OP_R3_VIDEO_DIR, OP_R3_VLM_ID, OP_R3_METRICS_URL (each turns one phase on).
#   --only TIERS      only these tiers (comma list), plus the builds and stacks they need
#   --set NAME        only the tiers of a named set (the `[sets]` table of scripts/test/tiers.toml); not with --only
#   --scan always     a final round: the image scan runs whatever its inputs did (exports ROUND_SCAN, read by
#                     scripts/test/lib/round_build.sh); refused while scripts/test/known_red.tsv has a row
#   --snapshot-from DIR  where the round takes the snapshot of the earlier release from (exports ROUND_SNAPSHOT_FROM,
#                     read by scripts/test/lib/round_install.sh)
#   --resume-green    on an --out of the same head: a tier whose last status.tsv row is 0 and whose JUnit file exists is
#                     not run again, and no stack or install is brought up for it alone
#   --keep NAME       leave the install NAME (inst-op-r3-inst or inst-op-r3-v070) and its images up after the round;
#                     repeatable, and remembered in the --out until `--phase cleanup`
#   --final           the last round on this host: the cleanup also stops the shared seed server when no other project
#                     uses its image
#   --phase N         one phase: 0 build, 1 CPU tracks + GPU 0 + Mac, 2 stacks, 3 installs, 4 verdict and cleanup
#                     (default: all, in that order), or `cleanup`: on the --out of a round, take down what was kept
#                     and clean up
#   --mac-host HOST   the ssh alias of the Mac build host (default macstudio)
#   --device-udid UDID, --team ID   the cabled phone and the signing team of tier ios-device
#   --ui-stage STAGE  tier fe-ui-acceptance: `prepare` writes the contact sheets, `apply` (after the coordinator
#                     wrote the verdicts) clicks them and trains; neither: prepare, and the tier stays NOT RUN
#   --preflight       only the preflight (about a minute: tools, inputs, disk, free ports, linked environments, nextest
#                     profiles, scripts the plan calls, GPUs, the Mac); exit 3 when anything is wrong. A real round runs it first.
#   --dry-run         print every command, run nothing and touch nothing; a command line that appears twice is an error
#
# The tiers, their selection, their junit file, the hooks each covers, what each needs and the track that runs
# it are in scripts/test/tiers.toml, read through tiers.py. A tier is one function
# `tier_<name>` in scripts/test/lib/round_*.sh. Phases (plan docs/design/v080_rust/20_test_integrity_plan.md,
# section 5): 0 builds everything once (images, nextest archives, the release binary, the video engine's ctest);
# 1 runs the CPU tracks (A cores 0-15, B 16-25, C 26-37, D 38-47, each pinned with taskset) and GPU 0 side by side,
# and starts the two long tracks, db-scale and the Mac, which run on through phases 2 and 3 and are waited for in
# phase 4; 2 the stacks (each its own compose project op-r3-*, its own 147xx ports, its own owner key); 3 the installs
# (ports chosen free by the preflight; owner keys made through each install's own CLI); 4 the verdict
# (scripts/dev/gate_verdict.py: results, exit codes, the partition of tests into tiers) and the cleanup (stacks and installs
# down, cargo clean). An interrupt or a failure runs the same teardown. The installs stay up while fe-ui-acceptance waits
# for its second stage; after it, `--only fe-ui-acceptance --ui-stage apply` and then `--phase 4` judge the whole round.
# Environment set for every tier: OP_GATE_STRICT=1 (an unlisted skip fails), CARGO_TARGET_DIR (the round's own
# folder: <cargo cache folder>/round3, the folder is ROUND_CARGO_ROOT or git config op.cargoScratch), OP_SECRETS_DIR (the main checkout's secrets). Every step has a timeout.
# A red is never retried into green: it goes to the fix lane and the next round runs what it touched. A tier with a
# known open red (scripts/test/known_red.tsv) is not run at all, and the verdict stays failed naming it.
# Exit: the verdict's (0 passed, 1 failed, 4 not measured); 2 misuse; 3 a precondition (dirty tree, wrong head,
# a missing tool or file).
#
# Not `set -e`: a failed step is recorded and the tier goes on, as the old gate did.
set -uo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
LIB="$ROOT/scripts/test/lib"
PY=${ROUND_PY:-$ROOT/.venv/bin/python}
OUT=""
EXPECT_HEAD=""
# The main checkout holds what a worktree shares: the secrets folder, the inputs file, the environments.
MAIN_ROOT="$(dirname "$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir)")"
INPUTS_FILE="$MAIN_ROOT/scripts/test/test_inputs.env"
PREFLIGHT_ONLY=0
ONLY=()
SET_NAME=""
PHASE=""
MAC_HOST=macstudio
DEVICE_UDID=""
TEAM_ID=""
UI_STAGE=""
DRY=0
RESUME_GREEN=0
KEEP=()
FINAL=0
FULL_ROUND='# full round' # the first line of the tier list of a round that ran every tier

usage() { sed -n '3,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out)
            OUT=${2:?--out needs a folder}; shift 2
            ;;
        --expect-head)
            EXPECT_HEAD=${2:?--expect-head needs a commit}; shift 2
            ;;
        --inputs)
            INPUTS_FILE=${2:?--inputs needs a file}; shift 2
            ;;
        --only)
            IFS=, read -r -a ONLY <<< "${2:?--only needs tier names}"; shift 2
            ;;
        --set)
            SET_NAME=${2:?--set needs a set name}; shift 2
            ;;
        --scan)
            [[ ${2:-} == always ]] || {
                echo "round.sh: --scan takes always" >&2; exit 2
            }
            export ROUND_SCAN=always; shift 2
            ;;
        --snapshot-from)
            ROUND_SNAPSHOT_FROM=$(cd "${2:?--snapshot-from needs a folder}" && pwd) || exit 2
            export ROUND_SNAPSHOT_FROM; shift 2
            ;;
        --resume-green)
            RESUME_GREEN=1; shift
            ;;
        --keep)
            [[ ${2:-} =~ ^inst-op-r3-[a-z0-9-]+$ ]] || {
                echo "round.sh: --keep takes the name of an install: inst-op-r3-inst or inst-op-r3-v070" >&2; exit 2
            }
            KEEP+=("$2"); shift 2
            ;;
        --final)
            FINAL=1; shift
            ;;
        --phase)
            PHASE=${2:?--phase needs 0 to 4 or a phase name}; shift 2
            ;;
        --mac-host)
            MAC_HOST=${2:?--mac-host needs an ssh host}; shift 2
            ;;
        --device-udid)
            DEVICE_UDID=${2:?--device-udid needs a UDID}; shift 2
            ;;
        --team)
            TEAM_ID=${2:?--team needs a team id}; shift 2
            ;;
        --ui-stage)
            UI_STAGE=${2:?--ui-stage needs prepare or apply}; shift 2
            ;;
        --preflight)
            PREFLIGHT_ONLY=1; shift
            ;;
        --dry-run)
            DRY=1; shift
            ;;
        -h | --help)
            usage; exit 0
            ;;
        *)
            echo "round.sh: unknown argument: $1" >&2
            usage >&2; exit 2
            ;;
    esac
done
[[ -z $UI_STAGE || $UI_STAGE == prepare || $UI_STAGE == apply ]] || {
    echo "round.sh: --ui-stage takes prepare or apply" >&2; exit 2
}
for tool in jq python3 timeout taskset; do
    command -v "$tool" > /dev/null || {
        echo "round.sh: $tool is needed" >&2; exit 3
    }
done

HEAD_SHA=$(git -C "$ROOT" rev-parse HEAD) || {
    echo "round.sh: not a git checkout" >&2; exit 3
}
EXPECT_HEAD=${EXPECT_HEAD:-$HEAD_SHA}
ROUND_SUFFIX="-r3-${HEAD_SHA:0:8}"
ROUND_IMAGE_TAG="$(< "$ROOT/VERSION")$ROUND_SUFFIX"
OUT=${OUT:-$ROOT/artifacts_local/rounds/$(date -u +%Y%m%dT%H%M%SZ)}
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac

export OP_GATE_STRICT=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PATH="$HOME/.cargo/bin:$PATH"
# The folder of the cargo build caches, the one scripts/dev/native_cargo.sh uses (git config op.cargoScratch).
CARGO_ROOT=${ROUND_CARGO_ROOT:-$(git -C "$ROOT" config --get op.cargoScratch || true)}
[[ -n $CARGO_ROOT ]] || {
    echo "round.sh: set ROUND_CARGO_ROOT or git config op.cargoScratch to the folder of the cargo build caches" >&2; exit 3
}
export CARGO_TARGET_DIR="$CARGO_ROOT/round3"
# A worktree has no secrets/: the compose secret mounts read the main checkout's (CLAUDE.md, "Services and compose").
OP_SECRETS_DIR="$MAIN_ROOT/secrets"
export OP_SECRETS_DIR

# shellcheck source=lib/round_core.sh
source "$LIB/round_core.sh"
# shellcheck source=lib/round_build.sh
source "$LIB/round_build.sh"
# shellcheck source=lib/round_host.sh
source "$LIB/round_host.sh"
# shellcheck source=lib/round_stacks.sh
source "$LIB/round_stacks.sh"
# shellcheck source=lib/round_mac.sh
source "$LIB/round_mac.sh"
# shellcheck source=lib/round_install.sh
source "$LIB/round_install.sh"
# shellcheck source=lib/round_preflight.sh
source "$LIB/round_preflight.sh"
# shellcheck source=lib/round_cleanup.sh
source "$LIB/round_cleanup.sh"

[[ -z $PHASE || $PHASE =~ ^[0-4]$ || -n ${EXTRA_PHASES[$PHASE]:-} ]] || die "--phase takes 0 to 4 or one of: ${!EXTRA_PHASES[*]}"

load_tiers
check_known_red
[[ ${ROUND_SCAN:-} != always || -z $(known_red_rows) ]] \
    || die "a final round (--scan always) cannot start while scripts/test/known_red.tsv has a row" 3

declare -A PHASE_TRACKS=(
    [0]="build"
    [1]="cpu-a cpu-b cpu-c cpu-d gpu0 scale mac"
    [2]="stack-gpu stack-live image"
    [3]="inst"
)

if [[ -n $SET_NAME ]]; then
    ((${#ONLY[@]} == 0)) || die "--set and --only both name the tiers: give one"
    members=$(python3 "$ROOT/scripts/test/tiers.py" set "$SET_NAME") || exit 2
    mapfile -t ONLY <<< "$members"
elif ((${#ONLY[@]} == 0)) && [[ -f $OUT/tiers.txt ]] && ! grep -qx "$FULL_ROUND" "$OUT/tiers.txt"; then
    mapfile -t ONLY < "$OUT/tiers.txt"
fi

if ((${#ONLY[@]} > 0)); then
    mapfile -t known < <(python3 "$ROOT/scripts/test/tiers.py" list --round)
    for t in "${ONLY[@]}"; do
        printf '%s\n' "${known[@]}" | grep -qx -- "$t" || {
            echo "round.sh: --only names an unknown tier: $t" >&2; exit 2
        }
    done
fi

# The round's own tier list, <out>/tiers.txt: the tiers of every call on this --out, so a later call that names none
# judges exactly what ran. A round that ran every tier says so and stays judged as a full one.
record_tiers() {
    local list="$OUT/tiers.txt" full=0 names
    { ((${#ONLY[@]} == 0)) || grep -qsx "$FULL_ROUND" "$list"; } && full=1
    names=$({
        [[ -f $list ]] && grep -vx "$FULL_ROUND" "$list"
        if ((${#ONLY[@]} > 0)); then printf '%s\n' "${ONLY[@]}"; else python3 "$ROOT/scripts/test/tiers.py" list --round; fi
    } | awk '!seen[$0]++')
    {
        ((full == 1)) && printf '%s\n' "$FULL_ROUND"
        printf '%s\n' "$names"
    } > "$list"
}

# The rows of status.tsv are of the head in head.txt: a folder of another head has nothing green for this one.
if ((RESUME_GREEN == 1)) && [[ -f $OUT/head.txt && $(head -1 "$OUT/head.txt") == "$HEAD_SHA"* ]]; then
    mark_green
fi

run_track() {
    local track=$1
    CUR_CORES=${TRACK_CORES[$track]:-}
    "track_${track//-/_}"
}

# Does phase N have anything to run for the selected tiers?
phase_has_work() {
    local ph=$1 tier track
    if [[ $ph == 0 ]]; then
        [[ -n $(needed_items) ]] && return 0
    fi
    while IFS= read -r tier; do
        tier_selected "$tier" || continue
        track=$(tier_track "$tier")
        [[ -n $track && ${TRACK_PHASE[$track]:-x} == "$ph" ]] && return 0
    done < <(tier_names)
    return 1
}

run_phase() {
    local ph=$1 track
    phase_has_work "$ph" || return 0
    printf '== phase %s\n' "$ph"
    if [[ $DRY == 1 ]]; then
        for track in ${PHASE_TRACKS[$ph]}; do
            printf '== track %s (cores %s)\n' "$track" "${TRACK_CORES[$track]:-unpinned}"
            run_track "$track"
        done
        return 0
    fi
    local -a pids=()
    local detached
    for track in ${PHASE_TRACKS[$ph]}; do
        run_track "$track" &
        detached=0
        [[ " ${DETACHED_TRACKS[*]} " == *" $track "* ]] && detached=1
        if ((detached == 1)); then DETACHED_PIDS+=($!); else pids+=($!); fi
    done
    TRACK_PIDS=("${pids[@]}")
    local pid
    for pid in "${pids[@]}"; do wait "$pid"; done
    TRACK_PIDS=()
}

# The long tracks started in phase 1 (db-scale, the Mac) finish here, within their own bounds.
wait_detached() {
    local pid
    for pid in "${DETACHED_PIDS[@]}"; do wait "$pid"; done
    DETACHED_PIDS=()
}

# The tiers whose track has a function and whose phase ran must all have been reached; a track name nobody knows is an error.
plan_check() {
    local tier track
    while IFS= read -r tier; do
        tier_selected "$tier" || continue
        track=$(tier_track "$tier")
        [[ -z $track ]] && continue
        declare -F "tier_${tier//-/_}" > /dev/null || die "tier $tier has no runner function tier_${tier//-/_}" 3
        if [[ -z ${TRACK_PHASE[$track]:-} ]]; then
            echo "round.sh: tier $tier names the track $track, which round.sh does not have" >&2
            PLAN_ERRORS=$((PLAN_ERRORS + 1))
        elif [[ -n $PHASE && $PHASE != "${TRACK_PHASE[$track]}" ]]; then
            continue
        elif [[ -z ${RAN[$tier]:-} ]]; then
            echo "round.sh: tier $tier (track $track) is in tiers.toml but its track does not run it" >&2
            PLAN_ERRORS=$((PLAN_ERRORS + 1))
        fi
    done < <(tier_names)
}

run_phases() {
    local ph
    for ph in 0 1 2 3; do
        [[ -n $PHASE && $PHASE != "$ph" ]] && continue
        run_phase "$ph"
    done
    if [[ -z $PHASE || $PHASE == 4 ]]; then
        printf '== phase 4\n'
        phase4
    fi
}

# Phase 4: the long tracks are waited for, the tree is checked clean again, then the verdict (real runs) and the cleanup:
# stacks and installs down, the round's cargo target dir cleaned, the evidence archived, the round's folders and image
# tags removed (lib/round_cleanup.sh).
phase4() {
    CUR_TIER=verdict
    CUR_DIR=$ROOT
    CUR_CORES=""
    if [[ $DRY == 1 ]]; then
        verdict_command
    else
        wait_detached
        tree_after
        verdict_run
    fi
    CUR_TIER=cleanup
    if [[ $DRY == 1 ]]; then
        local p
        for p in op-r3-live op-r3-s3 op-r3-gpu op-r3-scale inst-op-r3-v070 inst-op-r3-inst; do
            stepn "down-$p" 900 bash "$OUT/.down/$p.sh"
        done
    elif ! teardown_all; then
        echo "round.sh: a stack or an install is still up; the recipes to take it down are in $OUT/.down" >&2
    fi
    CUR_DIR="$ROOT/engine"
    if [[ $DRY == 1 || -d $CARGO_TARGET_DIR ]]; then
        stepn cargo-clean 1800 cargo clean
        # a round resumed on this --out must build the release binaries again
        [[ $DRY == 1 ]] || rm -f "$OUT/.built/archive-native-bin"
    fi
    CUR_DIR=$ROOT
    stepn worktrees 60 git worktree list
    CUR_TIER=cleanup
    cleanup_round
}

# The tree is checked again after the round: a fixer hook or a test that wrote a tracked file shows here (head.txt).
tree_after() {
    sed -i '/^dirty-after:/d' "$OUT/head.txt"
    printf 'dirty-after: %s\n' "$(git -C "$ROOT" status --porcelain | wc -l)" >> "$OUT/head.txt"
}

# The verdict reads the round's own tier list: a full round is judged on every tier (the stale skip lines and the
# partition of tests into tiers too); `--phase 4` alone judges the finished folder the same way; a partial run (--only) on
# the tiers it ran. Exit codes of the runners come from status.tsv.
verdict_args() {
    VERDICT_ARGS=(scripts/dev/gate_verdict.py --round "$OUT" --tiers scripts/test/tiers.toml --head-file "$OUT/head.txt"
        --expect-head "$EXPECT_HEAD" --require-clean --status "$OUT/status.tsv")
    if ((${#ONLY[@]} > 0)); then
        VERDICT_ARGS+=(--only "${ONLY[@]}")
    elif [[ -z $PHASE || $PHASE == 4 ]]; then
        VERDICT_ARGS+=(--stale --partition)
    fi
}

verdict_command() {
    verdict_args
    printf '[verdict] %s\n' "$(printf '%q ' "$PY" "${VERDICT_ARGS[@]}")"
}

verdict_run() {
    verdict_args
    (cd "$ROOT" && "$PY" "${VERDICT_ARGS[@]}") > "$OUT/verdict.txt" 2>&1
    VERDICT_RC=$?
    cat "$OUT/verdict.txt"
}

# On any exit, an interrupt or a die included: the tracks and their steps are stopped, then every stack and install the
# round started is taken down (teardown_all; a finished phase 4 left nothing to do). The signal traps turn into an exit so
# this runs once.
# shellcheck disable=SC2317  # called by the trap
on_exit() {
    local rc=$?
    trap - EXIT INT TERM
    [[ -z ${SAMPLER:-} ]] || kill "$SAMPLER" 2> /dev/null
    kill_tracks
    teardown_all || echo "round.sh: some stack or install is still up: $OUT/.down" >&2
    exit "$rc"
}
arm_teardown() {
    trap on_exit EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
}

# A named phase (EXTRA_PHASES) works on the folder of a round, finished or not: it runs no tier and asks nothing of the
# tree. The image tag is that of the folder's head, not of HEAD now.
if [[ -n $PHASE && -n ${EXTRA_PHASES[$PHASE]:-} ]]; then
    if ((DRY != 1)); then
        [[ -f $OUT/head.txt ]] || die "--phase $PHASE works on the folder of a round: $OUT has no head.txt (give --out)" 3
        ROUND_SUFFIX="-r3-$(head -c 8 "$OUT/head.txt")"
        ROUND_IMAGE_TAG="$(< "$ROOT/VERSION")$ROUND_SUFFIX"
        load_inputs
        arm_teardown
    fi
    "${EXTRA_PHASES[$PHASE]}"
    exit $?
fi

if [[ $DRY == 1 ]]; then
    printf 'round plan: head %s, out %s, image tag %s\n' "$HEAD_SHA" "$OUT" "$ROUND_IMAGE_TAG"
    printf 'env: OP_GATE_STRICT=1 CARGO_TARGET_DIR=%s OP_SECRETS_DIR=%s%s\n' "$CARGO_TARGET_DIR" "$OP_SECRETS_DIR" \
        "${ROUND_SCAN:+ ROUND_SCAN=$ROUND_SCAN}${ROUND_SNAPSHOT_FROM:+ ROUND_SNAPSHOT_FROM=$ROUND_SNAPSHOT_FROM}"
    load_inputs # the plan shows the mounts and variables of the inputs file a real round would use
    run_phases
    plan_check
    if ((PLAN_ERRORS > 0)); then
        echo "round.sh: the plan has $PLAN_ERRORS error(s)" >&2
        exit 1
    fi
    exit 0
fi

# -- a real round ------------------------------------------------------------------------------------------

# The preflight alone reads the host and links shared environments; it asks nothing of the tree.
if ((PREFLIGHT_ONLY == 1)); then
    load_inputs
    preflight
    exit $?
fi

[[ $HEAD_SHA == "$EXPECT_HEAD"* ]] || {
    echo "round.sh: HEAD is $HEAD_SHA, not the expected $EXPECT_HEAD" >&2; exit 3
}
[[ -z $(git -C "$ROOT" status --porcelain) ]] || {
    echo "round.sh: the tree is not clean; commit or remove what git status shows" >&2; exit 3
}
# A resumed --out belongs to the head it started on: its builds and its archives are of that tree.
if [[ -e $OUT/head.txt && $(head -1 "$OUT/head.txt") != "$HEAD_SHA"* ]]; then
    echo "round.sh: $OUT was started on $(head -1 "$OUT/head.txt" | cut -d' ' -f1), HEAD is $HEAD_SHA; use another --out" >&2
    exit 3
fi

# The plan is checked first, in a subshell that prints nothing: a repeated command or an unreached tier stops the
# round before it has run anything.
if ! (DRY=1 && run_phases && plan_check && ((PLAN_ERRORS == 0)) ) > /dev/null; then
    echo "round.sh: the plan is wrong; run --dry-run to see why" >&2
    exit 3
fi

load_inputs
mkdir -p "$OUT/archives" "$OUT/.built" "$OUT/.up" "$OUT/.down" "$OUT/stacks" "$OUT/inst" "$OUT/keys"
chmod 700 "$OUT/keys"
apply_keeps
preflight || exit 3
# a new round first removes the image tags the rounds before it left
[[ -f $OUT/tiers.txt ]] || remove_round_images earlier
record_tiers
if [[ ! -e $OUT/head.txt ]]; then
    {
        git -C "$ROOT" log -1 --format='%H %s'
        echo "dirty: $(git -C "$ROOT" status --porcelain | wc -l)"
    } > "$OUT/head.txt"
fi
VERDICT_RC=0

# its `sleep` outlives a kill of the sampler: it must not hold the output the caller reads
sample_load "$OUT/load.tsv" 172800 > /dev/null 2>&1 &
SAMPLER=$!
arm_teardown

run_phases
wait_detached

echo "round finished: $OUT (verdict exit $VERDICT_RC)"
[[ -n $PHASE && $PHASE != 4 ]] && exit 0
exit "$VERDICT_RC"
