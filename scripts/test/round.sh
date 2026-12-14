#!/bin/bash
# shellcheck disable=SC2034  # the settings below are read by the sourced libraries
# The test round: every tier of scripts/test/tiers.toml run once on the merged tree, then one verdict.
#
#   scripts/test/round.sh [--out DIR] [--expect-head SHA] [--inputs FILE] [--only TIER,...] [--phase 0|1|2|3|4]
#                         [--mac-host HOST] [--device-udid UDID --team ID] [--ui-stage prepare|apply]
#                         [--dry-run] [--help]
#
#   --out DIR         the round's folder (default artifacts_local/rounds/<utc>/): <tier>.xml (JUnit), <tier>.log (its
#                     steps; the exit code on the last line), build-*.log and stack-*.log, status.tsv, head.txt,
#                     load.tsv (1-minute load, used RAM, GPU memory, every 60 s), verdict.txt. An --out that
#                     already holds finished builds (.built/) keeps them: a resumed round does not rebuild.
#   --expect-head SHA the commit the round must run on (default: HEAD now); the tree must be clean before and after
#   --inputs FILE     the host's real paths, NAME=value lines (default scripts/test/test_inputs.env, git-ignored;
#                     scripts/test/test_inputs.env.example names each). Never executed.
#   --only TIERS      only these tiers (comma list), plus the builds and stacks they need
#   --phase N         one phase: 0 build, 1 CPU tracks + GPU 0 + Mac, 2 stacks, 3 installs, 4 verdict and cleanup
#                     (default: all, in that order)
#   --mac-host HOST   the ssh alias of the Mac build host (default macstudio)
#   --device-udid UDID, --team ID   the cabled phone and the signing team of tier ios-device
#   --ui-stage STAGE  tier fe-ui-acceptance: `prepare` writes the contact sheets, `apply` (after the coordinator
#                     wrote the verdicts) clicks them and trains; neither: prepare, and the tier stays NOT RUN
#   --dry-run         print every command, run nothing and touch nothing; a command line that appears twice is an error
#
# The tiers, their selection, their junit file, the hooks each covers, what each needs and the track that runs
# it are in scripts/test/tiers.toml, read through tiers.py. A tier is one function
# `tier_<name>` in scripts/test/lib/round_*.sh. Phases (plan docs/design/v080_rust/20_test_integrity_plan.md,
# section 5): 0 builds everything once (images, nextest archives, the release binary, the video engine's ctest);
# 1 runs the CPU tracks (A cores 0-15, B 16-25, C 26-37, D 38-47, each pinned with taskset), GPU 0 and the Mac
# side by side; 2 the stacks (each its own compose project op-r3-*, its own 147xx ports); 3 the installs;
# 4 the verdict (scripts/dev/gate_verdict.py) and the cleanup (stacks down, cargo clean).
# Environment set for every tier: OP_GATE_STRICT=1 (an unlisted skip fails), CARGO_TARGET_DIR (the round's own
# folder: <cargo cache folder>/round3, the folder is ROUND_CARGO_ROOT or git config op.cargoScratch), OP_SECRETS_DIR (the main checkout's secrets). Every step has a timeout.
# A red is never retried into green: it goes to the fix lane and the next round runs what it touched.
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
INPUTS_FILE="$ROOT/scripts/test/test_inputs.env"
ONLY=()
PHASE=""
MAC_HOST=macstudio
DEVICE_UDID=""
TEAM_ID=""
UI_STAGE=""
DRY=0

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
        --phase)
            PHASE=${2:?--phase needs 0 to 4}; shift 2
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
[[ -z $PHASE || $PHASE =~ ^[0-4]$ ]] || {
    echo "round.sh: --phase takes 0 to 4" >&2; exit 2
}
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
OP_SECRETS_DIR="$(dirname "$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir)")/secrets"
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

declare -A PHASE_TRACKS=(
    [0]="build"
    [1]="cpu-a cpu-b cpu-c cpu-d gpu0 mac"
    [2]="stack-gpu stack-live image"
    [3]="inst"
)

if ((${#ONLY[@]} > 0)); then
    mapfile -t known < <(tier_names)
    for t in "${ONLY[@]}"; do
        printf '%s\n' "${known[@]}" | grep -qx -- "$t" || {
            echo "round.sh: --only names an unknown tier: $t" >&2; exit 2
        }
    done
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
    for track in ${PHASE_TRACKS[$ph]}; do
        run_track "$track" &
        pids+=($!)
    done
    local pid
    for pid in "${pids[@]}"; do wait "$pid"; done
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

# Phase 4: the verdict (real runs), then the cleanup: stacks down, the round's cargo target dir cleaned.
phase4() {
    CUR_TIER=verdict
    CUR_DIR=$ROOT
    CUR_CORES=""
    local p
    if [[ $DRY == 1 ]]; then
        verdict_command
    else
        verdict_run
    fi
    CUR_TIER=cleanup
    for p in "${R3_PROJECTS[@]}"; do
        [[ $DRY == 1 || -e $OUT/.up/$p ]] && stepn "down-$p" 900 docker compose -p "$p" down -v --remove-orphans
    done
    CUR_DIR="$ROOT/engine"
    stepn cargo-clean 1800 cargo clean
    CUR_DIR=$ROOT
    stepn worktrees 60 git worktree list
}

# A full round is judged with the round's own tier list (every tier needs a junit); a partial one with the junit
# files of the selected tiers only, since the others did not run.
verdict_command() {
    local line
    if ((${#ONLY[@]} == 0)) && [[ -z $PHASE ]]; then
        line=$(printf '%q ' "$PY" scripts/dev/gate_verdict.py --round "$OUT" --tiers scripts/test/tiers.toml --stale \
            --expect-head "$EXPECT_HEAD" --require-clean)
    else
        line=$(printf '%q ' "$PY" scripts/dev/gate_verdict.py --head-file "$OUT/head.txt")
        line+="--junit <the junit file of each selected tier>"
    fi
    printf '[verdict] %s\n' "$line"
}

verdict_run() {
    local -a cmd
    if ((${#ONLY[@]} == 0)) && [[ -z $PHASE ]]; then
        cmd=("$PY" scripts/dev/gate_verdict.py --round "$OUT" --tiers scripts/test/tiers.toml --stale
            --expect-head "$EXPECT_HEAD" --require-clean)
    else
        local -a files=()
        local tier f
        while IFS= read -r tier; do
            tier_selected "$tier" || continue
            f="$OUT/$(tier_get "$tier" junit)"
            [[ -f $f ]] && files+=(--junit "$f")
        done < <(tier_names)
        cmd=("$PY" scripts/dev/gate_verdict.py --head-file "$OUT/head.txt" "${files[@]}")
    fi
    (cd "$ROOT" && "${cmd[@]}") > "$OUT/verdict.txt" 2>&1
    VERDICT_RC=$?
    cat "$OUT/verdict.txt"
}

if [[ $DRY == 1 ]]; then
    printf 'round plan: head %s, out %s, image tag %s\n' "$HEAD_SHA" "$OUT" "$ROUND_IMAGE_TAG"
    printf 'env: OP_GATE_STRICT=1 CARGO_TARGET_DIR=%s OP_SECRETS_DIR=%s\n' "$CARGO_TARGET_DIR" "$OP_SECRETS_DIR"
    run_phases
    plan_check
    if ((PLAN_ERRORS > 0)); then
        echo "round.sh: the plan has $PLAN_ERRORS error(s)" >&2
        exit 1
    fi
    exit 0
fi

# -- a real round ------------------------------------------------------------------------------------------

[[ $HEAD_SHA == "$EXPECT_HEAD"* ]] || {
    echo "round.sh: HEAD is $HEAD_SHA, not the expected $EXPECT_HEAD" >&2; exit 3
}
[[ -z $(git -C "$ROOT" status --porcelain) ]] || {
    echo "round.sh: the tree is not clean; commit or remove what git status shows" >&2; exit 3
}

# The plan is checked first, in a subshell that prints nothing: a repeated command or an unreached tier stops the
# round before it has run anything.
if ! (DRY=1 && run_phases && plan_check && ((PLAN_ERRORS == 0)) ) > /dev/null; then
    echo "round.sh: the plan is wrong; run --dry-run to see why" >&2
    exit 3
fi

mkdir -p "$OUT/archives" "$OUT/.built" "$OUT/.up" "$OUT/stacks" "$OUT/inst"
if [[ ! -e $OUT/head.txt ]]; then
    {
        git -C "$ROOT" log -1 --format='%H %s'
        echo "dirty: $(git -C "$ROOT" status --porcelain | wc -l)"
    } > "$OUT/head.txt"
fi
load_inputs
VERDICT_RC=0

sample_load "$OUT/load.tsv" 172800 &
SAMPLER=$!
# shellcheck disable=SC2317  # called by the trap
stop_sampler() { kill "$SAMPLER" 2> /dev/null; }
trap stop_sampler EXIT

run_phases

echo "round finished: $OUT (verdict exit $VERDICT_RC)"
[[ -n $PHASE && $PHASE != 4 ]] && exit 0
exit "$VERDICT_RC"
