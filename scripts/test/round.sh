#!/bin/bash
# shellcheck disable=SC2034  # the settings below are read by the sourced libraries
# The test round: every tier of scripts/test/tiers.toml run once on the merged tree, then one verdict.
#
#   scripts/test/round.sh [--out DIR] [--expect-head SHA] [--inputs FILE] [--only TIER,...] [--phase 0|1|2|3|4]
#                         [--set NAME] [--scan always] [--true-fresh] [--snapshot-from DIR]
#                         [--resume-green] [--no-reuse] [--keep NAME]
#                         [--mac-host HOST] [--device-udid UDID --team ID] [--ui-stage prepare|apply] [--ui-judge anthropic]
#                         [--loaded-host] [--preflight] [--dry-run] [--help]
#
#   --out DIR         the round's folder (default artifacts_local/rounds/<utc>/): <tier>.xml (JUnit), <tier>.log (its
#                     steps; the exit code on the last line), build-*.log and stack-*.log, status.tsv, head.txt,
#                     load.tsv (1-minute load, used RAM, GPU memory, every 60 s), disk.txt (free space before and
#                     after), verdict.txt, tiers.txt (the
#                     round's own tier list). An --out that already holds finished builds (.built/) keeps them: a
#                     resumed round does not rebuild. A later call on it with neither --only nor --set
#                     (--phase 4, --ui-stage apply) takes its tiers from tiers.txt, so it judges what ran.
#   --expect-head SHA the commit the round must run on (default: HEAD now); the tree must be clean before and after
#   --inputs FILE     the host's real paths, NAME=value lines (default scripts/test/test_inputs.env of the MAIN checkout,
#                     git-ignored; scripts/test/test_inputs.env.example names each). Never executed. It must not set
#                     OP_API_KEY: the round makes the owner key of each install and stack itself. Optional inputs of the
#                     acceptance run: OP_R3_VIDEO_DIR, OP_R3_VLM_ID, OP_R3_METRICS_URL (each turns one phase on).
#                     A `release-*` set requires OP_R3_VLM_ID: the preflight refuses the set without it.
#   --only TIERS      only these tiers (comma list), plus the builds and stacks they need
#   --set NAME        only the tiers of a named set (the `[sets]` table of scripts/test/tiers.toml); not with --only
#   --scan always     a final round: the image scan runs whatever its inputs did (exports ROUND_SCAN, read by
#                     scripts/test/lib/round_build.sh) and every tier runs, as with --no-reuse; refused while
#                     scripts/test/known_red.tsv has a row
#   --true-fresh      the round before a publish: the installs of this version build everything again. No
#                     converted models and no engines of an earlier round are used (exports ROUND_TRUE_FRESH, read by
#                     scripts/test/lib/round_install.sh), and no tier result is reused. The frozen 0.7.0 install may
#                     still come from its snapshot
#   --snapshot-from DIR  where the round takes the snapshot of the earlier release from (exports ROUND_SNAPSHOT_FROM,
#                     read by scripts/test/lib/round_install.sh)
#   --resume-green    on an --out of the same head: a tier whose last status.tsv row is 0 and whose JUnit file exists is
#                     not run again, and no stack or install is brought up for it alone
#   --no-reuse        run every selected tier. Without it a tier whose recorded green result is of the same content (its
#                     files, its command, its inputs outside the repository) is not run: its report is copied into the
#                     --out and status.tsv says `reused` and the head it was proven on (lib/round_reuse.sh). Which files
#                     a tier depends on: scripts/test/tier_inputs.toml; which tiers a change reaches:
#                     `make tiers-affected DB_BASE=<ref>`. An install named by --keep is brought up, so its tiers run
#   --keep NAME       leave the install NAME (inst-op-r3-inst or inst-op-r3-v070) and its images up after the round;
#                     repeatable, and remembered in the --out until `--phase cleanup`
#   --phase N         one phase: 0 build, 1 CPU tracks + GPU 0 + Mac, 2 stacks, 3 installs, 4 verdict and cleanup
#                     (default: all), or a named one on the --out of a round: `cleanup` takes down what was kept and
#                     cleans up; `speed`, `shots` and `owner-stack` are the release steps (lib/round_release.sh), on a
#                     round run with `--keep inst-op-r3-inst` (speed and shots read the fresh install).
#                     A phase is a group of nodes, not a barrier: a full round starts each node as soon as what it
#                     waits for has ended
#   --mac-host HOST   the ssh alias of the Mac build host (default macstudio)
#   --device-udid UDID, --team ID   the cabled phone and the signing team of tier ios-device
#   --ui-stage STAGE  tier fe-ui-acceptance: `prepare` writes the contact sheets, `apply` (after the coordinator
#                     wrote the verdicts) clicks them and trains; neither: prepare, and the tier stays NOT RUN
#   --ui-judge anthropic  a hosted model writes the verdicts (scripts/research/judge_ui_sheets.py), so prepare, judge and apply run in
#                     one go. Public photos only: the inputs file must say OP_UI_ACCEPTANCE_PUBLIC_DATA=1
#   --loaded-host     go on although the 1-minute load is above five sixths of the cores (the preflight refuses then:
#                     tests with time limits fail on a loaded host)
#   --preflight       only the preflight (about a minute: tools, inputs, disk, free ports, linked environments, nextest
#                     profiles, scripts the plan calls, GPUs, the Mac); exit 3 when anything is wrong. A real round runs it first.
#   --dry-run         print every command, run nothing and touch nothing; a command line that appears twice is an error
#
# The tiers, their selection, their junit file, the hooks each covers, what each needs and the track that runs
# it are in scripts/test/tiers.toml, read through tiers.py. A tier is one function
# `tier_<name>` in scripts/test/lib/round_*.sh. The groups (plan docs/design/v080_rust/20_test_integrity_plan.md,
# section 5; the scheduler: 32_release_completion_plan.md section 5.4): 0 builds everything once (images, nextest
# archives, the release binary, the video engine's ctest); 1 the CPU tracks (A cores 0-15, B 16-25, D then C 26-47,
# each pinned with taskset), GPU 0 and the two long tracks, db-scale and the Mac, which nothing waits for before the
# verdict; 2 the stacks (each its own compose project op-r3-*, its own 147xx ports, its own owner key); 3 the three
# install tracks (a fresh one on GPU 2, the 0.7.0 upgrade on OP_ROUND_UPGRADE_CARD, a fresh small one on GPU 1; ports
# chosen free by the preflight; owner keys made through each install's own CLI); 4 the verdict (scripts/dev/gate_verdict.py: results, exit
# codes, the partition of tests into tiers) and the cleanup (stacks and installs down, cargo clean). An interrupt or a
# failure runs the same teardown. The fresh install stays up while fe-ui-acceptance waits for its second stage; after it,
# `--only fe-ui-acceptance --ui-stage apply` and then `--phase 4` judge the whole round.
# OP_ROUND_DEVICE_CARD=N (environment, default 2; card 0 is other projects' on this host) is the card of the device
# tests: their TensorRT engines, the tiers rust-gpu-device and native-parity-real and their `gpu:0` need. Where N is
# a card another node uses (1: the stacks and the small install, 2: the fresh install), that node waits for the
# device tests.
# OP_ROUND_SEGMENTER_CARD=N (environment, 2 or 0, default 2) is the card of the real segmenter of tier py-gpu, beside
# the engine of card 1. Where N is the device card, stack-gpu waits for the device tests.
# OP_ROUND_UPGRADE_CARD=N (environment, 2 or 0, default 2) is the card of the 0.7.0 install and of the upgrade tiers.
# On 2 it takes turns with the fresh install: the upgrade waits for the fresh install's tiers, stops it, and starts it
# again where something still needs it (a pending UI stage, --keep). On 0 the two run at the same time, which is the
# faster round; two of these installs never fit one 48 GB card. The snapshot of the 0.7.0 install is per card number.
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
DEVICE_CARD=${OP_ROUND_DEVICE_CARD:-2}
[[ $DEVICE_CARD =~ ^[0-9]+$ ]] || {
    echo "round.sh: OP_ROUND_DEVICE_CARD is a card number, not '$DEVICE_CARD'" >&2
    exit 2
}
UPGRADE_CARD=${OP_ROUND_UPGRADE_CARD:-2}
[[ $UPGRADE_CARD == [02] ]] || {
    echo "round.sh: OP_ROUND_UPGRADE_CARD is 2 or 0 (a 48 GB card), not '$UPGRADE_CARD'" >&2
    exit 2
}
SEGMENTER_CARD=${OP_ROUND_SEGMENTER_CARD:-2}
[[ $SEGMENTER_CARD == [02] ]] || {
    echo "round.sh: OP_ROUND_SEGMENTER_CARD is 2 or 0 (not the engine's card 1), not '$SEGMENTER_CARD'" >&2
    exit 2
}
DEVICE_UDID=""
TEAM_ID=""
UI_STAGE=""
UI_JUDGE=""
DRY=0
RESUME_GREEN=0
REUSE=1
KEEP=()
LOADED_HOST=0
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
            export ROUND_SCAN=always
            REUSE=0; shift 2
            ;;
        --true-fresh)
            export ROUND_TRUE_FRESH=1
            REUSE=0; shift
            ;;
        --snapshot-from)
            ROUND_SNAPSHOT_FROM=$(cd "${2:?--snapshot-from needs a folder}" && pwd) || exit 2
            export ROUND_SNAPSHOT_FROM; shift 2
            ;;
        --resume-green)
            RESUME_GREEN=1; shift
            ;;
        --no-reuse)
            REUSE=0; shift
            ;;
        --keep)
            [[ ${2:-} =~ ^inst-op-r3-[a-z0-9-]+$ ]] || {
                echo "round.sh: --keep takes the name of an install: inst-op-r3-inst or inst-op-r3-v070" >&2; exit 2
            }
            KEEP+=("$2"); shift 2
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
        --ui-judge)
            [[ ${2:-} == anthropic ]] || {
                echo "round.sh: --ui-judge takes anthropic" >&2; exit 2
            }
            UI_JUDGE=$2; shift 2
            ;;
        --loaded-host)
            LOADED_HOST=1; shift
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
[[ -z $UI_JUDGE || -z $UI_STAGE ]] || {
    echo "round.sh: --ui-judge runs both stages; it does not go with --ui-stage" >&2; exit 2
}
# the scheduler blocks in `wait -n -p` (bash 5.1)
((BASH_VERSINFO[0] > 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] >= 1))) || {
    echo "round.sh: bash 5.1 or newer is needed" >&2; exit 3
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
# shellcheck source=lib/round_reuse.sh
source "$LIB/round_reuse.sh"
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
# shellcheck source=lib/round_transcript.sh
source "$LIB/round_transcript.sh"
# shellcheck source=lib/round_lock.sh
source "$LIB/round_lock.sh"
# shellcheck source=lib/round_preflight.sh
source "$LIB/round_preflight.sh"
# shellcheck source=lib/round_images.sh
source "$LIB/round_images.sh"
# shellcheck source=lib/round_cleanup.sh
source "$LIB/round_cleanup.sh"
# shellcheck source=lib/round_release.sh
source "$LIB/round_release.sh"

[[ -z $PHASE || $PHASE =~ ^[0-4]$ || -n ${EXTRA_PHASES[$PHASE]:-} ]] || die "--phase takes 0 to 4 or one of: ${!EXTRA_PHASES[*]}"

load_tiers
check_known_red
[[ ${ROUND_SCAN:-} != always || -z $(known_red_rows) ]] \
    || die "a final round (--scan always) cannot start while scripts/test/known_red.tsv has a row" 3

# the device tests share their card with these nodes (round_core.sh, NODE_AFTER)
case $DEVICE_CARD in
    1)
        NODE_AFTER['engines-0']+=" engines-1"
        NODE_AFTER['stack-gpu']+=" gpu0"
        ;;
    2) NODE_AFTER['fresh-setup']+=" gpu0" ;;
esac
((SEGMENTER_CARD != DEVICE_CARD)) || NODE_AFTER['stack-gpu']+=" gpu0"
# round_core.sh has the 0.7.0 install on the fresh install's card; on card 0 it is made beside the fresh one, after the
# device tests when they are told onto that card too
if ((UPGRADE_CARD == 0)); then
    NODE_AFTER['v070-setup']="images bundle"
    ((DEVICE_CARD != 0)) || NODE_AFTER['v070-setup']+=" gpu0"
fi

declare -A PHASE_TRACKS=(
    [0]="build"
    [1]="cpu-a cpu-b cpu-c cpu-d gpu0 scale mac"
    [2]="stack-gpu stack-live image"
    [3]="bundle fresh-setup inst-fresh v070-setup inst-v070 inst-small inst-v070-card12"
    [speed]="speed" # no full round walks it: `--phase speed` (lib/round_release.sh)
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
        # no pipe: under pipefail a `grep -q` that leaves at its match fails the writer, and so the pipeline
        grep -qx -- "$t" <<< "$(printf '%s\n' "${known[@]}")" || {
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
[[ -n $PHASE && -n ${EXTRA_PHASES[$PHASE]:-} ]] || mark_reused

# -- the scheduler ---------------------------------------------------------------------------------------------
# A node is a build item or a track. It starts as soon as what it waits for (NODE_AFTER, round_core.sh) has ended; the
# round's main shell blocks in `wait -n -p` until one node ends, so nothing polls (bash manual, "Job Control Builtins",
# wait). A node whose hard need failed (NODE_NEEDS) runs blocked: its tiers and stages are NOT RUN with the reason.
# The dry run walks the same graph one node at a time, so its order is one a real round may take.

NODES=()
NODE_ITEMS=""
declare -A NODE_ACTIVE=() NODE_STATE=() NODE_PHASE=()

is_build_item() { [[ " ${BUILD_ITEMS[*]} " == *" $1 "* ]]; }

# Is a selected tier one of this track's?
track_selected() {
    local tier
    while IFS= read -r tier; do
        tier_selected "$tier" && return 0
    done < <(tiers_where round "$1")
    return 1
}

installs_needed() {
    needs_install op-r3-inst || needs_install op-r3-v070 || needs_install op-r3-small || tier_selected installs-small
}

# node_has_work NODE ITEMS: is the node part of this run? ITEMS: the build items the selected tiers ask for.
node_has_work() {
    local node=$1 items=$2
    case "$node" in
        # every install runs the round's images, whatever its tiers name; images that are built are scanned
        images | scan | sizes) is_build_item "$node" && { grep -qx -- "$node" <<< "$items" || installs_needed; } ;;
        bundle) installs_needed ;;
        fresh-setup) needs_install op-r3-inst ;;
        v070-setup | inst-v070) needs_install op-r3-v070 ;;
        inst-small) needs_install op-r3-small || tier_selected installs-small ;;
        *)
            if is_build_item "$node"; then grep -qx -- "$node" <<< "$items"; else track_selected "$node"; fi
            ;;
    esac
}

# The nodes of the selected phases that have work, in the order of the tables (which is an order they can run in).
select_nodes() {
    local phase node
    local -a candidates
    NODE_ITEMS=$(needed_items)
    NODES=()
    NODE_ACTIVE=()
    NODE_STATE=()
    for phase in 0 1 2 3; do
        [[ -n $PHASE && $PHASE != "$phase" ]] && continue
        read -r -a candidates <<< "${PHASE_TRACKS[$phase]}"
        ((phase != 0)) || candidates=("${BUILD_ITEMS[@]}" "${candidates[@]}")
        for node in "${candidates[@]}"; do
            node_has_work "$node" "$NODE_ITEMS" || continue
            NODES+=("$node")
            NODE_ACTIVE[$node]=1
            NODE_PHASE[$node]=$phase
            NODE_STATE[$node]=pending
        done
    done
}

# node_waits NODE: the nodes of this run it waits for, one per line (a name may repeat). A node that is not part of the
# run passes on what holds its card or cores. An archive holds neither, so it is not passed on: a node that reads one
# names it itself.
node_waits() {
    local before passed
    for before in ${NODE_AFTER[$1]:-}; do
        if [[ -n ${NODE_ACTIVE[$before]:-} ]]; then
            echo "$before"
        else
            while IFS= read -r passed; do
                [[ -z $passed || $passed == archive-* ]] || echo "$passed"
            done < <(node_waits "$before")
        fi
    done
}

node_ready() {
    local before
    while IFS= read -r before; do
        [[ ${NODE_STATE[$before]} == 'done' || ${NODE_STATE[$before]} == failed ]] || return 1
    done < <(node_waits "$1")
}

# node_blocked NODE: why the node cannot run, or status 1. A hard need failed: a node of this run, or a build item
# that an earlier phase of this --out should have built (its marker is the record; a phased run has no other). Or the
# card it would take over is still held by a stack or an install whose teardown did not succeed.
node_blocked() {
    local need log held
    for need in ${NODE_NEEDS[$1]:-}; do
        if [[ -n ${NODE_ACTIVE[$need]:-} ]]; then
            [[ ${NODE_STATE[$need]} == failed ]] || continue
            log=$need.log
            is_build_item "$need" && log=build-$need.log
            [[ $need != bundle ]] || log=installs-prepare.log
            printf 'the node %s failed (see %s)' "$need" "$log"
            return 0
        fi
        is_build_item "$need" && node_has_work "$need" "$NODE_ITEMS" && [[ ! -e $OUT/.built/$need ]] || continue
        printf '%s is not built in this --out (phase 0; see build-%s.log)' "$need" "$need"
        return 0
    done
    for held in ${NODE_TAKES_OVER[$1]:-}; do
        [[ -f $OUT/.down/$held.sh ]] || continue
        printf 'the card is still held: %s was not taken down (recipe %s)' "$held" "$OUT/.down/$held.sh"
        return 0
    done
    return 1
}

run_track() {
    local track=$1
    CUR_CORES=${TRACK_CORES[$track]:-}
    "track_${track//-/_}"
}

# run_node NODE: the node's work; non-zero when what other nodes need of it is not there.
run_node() {
    local node=$1
    if is_build_item "$node"; then
        # the archives run side by side and unpinned: each cargo gets a share of the host's cores
        [[ $node == archive-* ]] && export CARGO_BUILD_JOBS=16
        # ROUND_SCAN=always opens a scan a kept --out has marked done (scan_reopen, round_build.sh)
        [[ $node != scan ]] || scan_reopen
        item_run "$node"
        [[ $DRY == 1 || -e $OUT/.built/$node ]]
        return
    fi
    TIER_RC=0
    run_track "$node"
    [[ $node != bundle ]] || ((TIER_RC == 0))
}

# skip_node NODE REASON: nothing of a blocked node runs; its item, tiers and stages are recorded with the reason.
skip_node() {
    local node=$1 reason=$2
    if is_build_item "$node"; then
        printf 'NOT RUN: %s\nrc=4\n' "$reason" > "$OUT/build-$node.log"
        printf 'build-%s\t4\tNOT RUN: %s\n' "$node" "$reason" >> "$OUT/status.tsv"
    else
        (
            NODE_BLOCKED=$reason
            run_node "$node"
        )
    fi
}

# The dry run's line of a node: its group, its cores and what it waits for in this run.
node_header() {
    local node=$1 waits cores=unpinned
    waits=$(node_waits "$node" | awk '!seen[$0]++' | paste -sd, - | sed 's/,/, /g')
    [[ -z ${TRACK_CORES[$node]:-} ]] || cores="cores ${TRACK_CORES[$node]}"
    printf '== node %s (phase %s, %s, after: %s)\n' "$node" "${NODE_PHASE[$node]}" "$cores" "${waits:-nothing}"
}

# node_event NODE EVENT: a real round keeps when each node started and ended (<out>/nodes.tsv).
node_event() {
    local at
    at=$(date -u +%FT%TZ)
    printf '== node %s %s %s\n' "$1" "$2" "$at"
    printf '%s\t%s\t%s\n' "$1" "$2" "$at" >> "$OUT/nodes.tsv"
}

# drop_pid ARRAY PID
drop_pid() {
    local -n list=$1
    local pid
    local -a kept=()
    for pid in "${list[@]}"; do
        [[ $pid == "$2" ]] || kept+=("$pid")
    done
    list=("${kept[@]}")
}

# Start every node whose waits have ended, block until one ends, and again. It returns when nothing is pending and only
# the detached tracks still run (wait_detached joins them). TRACK_PIDS and DETACHED_PIDS hold what kill_tracks stops.
schedule() {
    local node phase='' pid ended rc pending progressed reason
    local -a running
    local -A node_of=()
    TRACK_PIDS=()
    while :; do
        pending=0
        progressed=0
        for node in "${NODES[@]}"; do
            [[ ${NODE_STATE[$node]} == pending ]] || continue
            if ! node_ready "$node"; then
                pending=1
                continue
            fi
            progressed=1
            if [[ $DRY == 1 ]]; then
                if [[ ${NODE_PHASE[$node]} != "$phase" ]]; then
                    phase=${NODE_PHASE[$node]}
                    printf '== phase %s\n' "$phase"
                fi
                node_header "$node"
                run_node "$node"
                NODE_STATE[$node]='done'
            elif reason=$(node_blocked "$node"); then
                node_event "$node" "blocked: $reason"
                skip_node "$node" "$reason"
                NODE_STATE[$node]=failed
            else
                node_event "$node" start
                run_node "$node" &
                pid=$!
                PID_START[$pid]=$(start_of "$pid")
                record_track "$pid"
                node_of[$pid]=$node
                NODE_STATE[$node]=running
                if [[ " ${DETACHED_TRACKS[*]} " == *" $node "* ]]; then
                    DETACHED_PIDS+=("$pid")
                else
                    TRACK_PIDS+=("$pid")
                fi
            fi
        done
        ((pending == 1 || ${#TRACK_PIDS[@]} > 0)) || break
        running=("${TRACK_PIDS[@]}" "${DETACHED_PIDS[@]}")
        if ((${#running[@]} == 0)); then
            ((progressed == 1)) || die "the node table has a cycle: some node never becomes ready" 3
            continue
        fi
        ended=''
        wait -n -p ended "${running[@]}"
        rc=$?
        [[ -n $ended ]] || die "waiting for a node failed (status $rc)" 3
        node=${node_of[$ended]}
        NODE_STATE[$node]='done'
        ((rc == 0)) || NODE_STATE[$node]=failed
        drop_pid TRACK_PIDS "$ended"
        drop_pid DETACHED_PIDS "$ended"
        node_event "$node" "${NODE_STATE[$node]}"
    done
}

# The long tracks (db-scale, the Mac) that still run finish here, within their own bounds.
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

# The nodes of phases 0 to 3 (or of --phase), then phase 4.
run_phases() {
    select_nodes
    schedule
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
        for p in op-r3-live op-r3-s3 op-r3-gpu op-r3-scale inst-op-r3-v070 inst-op-r3-inst inst-op-r3-small; do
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
# round started is taken down (teardown_all; a finished phase 4 left nothing to do), then its big folders and temp files go
# (lib/round_cleanup.sh). The signal traps turn into an exit so
# this runs once.
# shellcheck disable=SC2317  # called by the trap
on_exit() {
    local rc=$?
    trap - EXIT
    trap '' INT TERM # a second Ctrl-C must not cut the cleanup short
    [[ -z ${SAMPLER:-} ]] || { still_is "$SAMPLER" "${SAMPLER_START:-}" && kill "$SAMPLER" 2> /dev/null; }
    kill_tracks
    teardown_all || echo "round.sh: some stack or install is still up: $OUT/.down" >&2
    [[ ! -f $OUT/.running ]] || clean_stopped_round "$$" # a finished round has cleaned up, or left it to its next phase
    exit "$rc"
}
arm_teardown() {
    trap on_exit EXIT
    trap 'trap "" INT TERM; exit 130' INT
    trap 'trap "" INT TERM; exit 143' TERM
}

# A named phase (EXTRA_PHASES) works on the folder of a round, finished or not: it runs no tier and asks nothing of the
# tree. The image tag is that of the folder's head, not of HEAD now.
if [[ -n $PHASE && -n ${EXTRA_PHASES[$PHASE]:-} ]]; then
    if ((DRY != 1)); then
        [[ -f $OUT/head.txt ]] || die "--phase $PHASE works on the folder of a round: $OUT has no head.txt (give --out)" 3
        ROUND_SUFFIX="-r3-$(head -c 8 "$OUT/head.txt")"
        ROUND_IMAGE_TAG="$(< "$ROOT/VERSION")$ROUND_SUFFIX"
        [[ $PHASE != speed ]] || ROUND_HOST_LOCK='' take_host_lock || exit 3 # it measures time
        arm_teardown
    fi
    load_inputs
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
take_host_lock || exit 3
clean_dead_rounds # before the preflight: it refuses the stacks and the full disk a killed round leaves
rm -rf -- "${OUT:?}/.pids" "$OUT/.tracks"
preflight || exit 3
# a new round first removes the image tags the rounds before it left
[[ -f $OUT/tiers.txt ]] || remove_round_images earlier
record_tiers
restore_reused
[[ -s $OUT/disk_before.txt ]] || free_gb > "$OUT/disk_before.txt"
if [[ ! -e $OUT/head.txt ]]; then
    {
        git -C "$ROOT" log -1 --format='%H %s'
        echo "dirty: $(git -C "$ROOT" status --porcelain | wc -l)"
    } > "$OUT/head.txt"
fi
VERDICT_RC=0

start_running
# not on the round's own output: its sleep outlives the round, and whoever reads the round would wait for it
sample_load "$OUT/load.tsv" 172800 > /dev/null 2>&1 &
SAMPLER=$!
SAMPLER_START=$(start_of "$SAMPLER")
arm_teardown

run_phases
wait_detached
end_running

echo "disk: $(< "$OUT/disk_before.txt") GB free before the round, $(free_gb) GB after" | tee "$OUT/disk.txt"
if [[ -n $PHASE && $PHASE != 4 ]]; then
    echo "round finished: $OUT (phase $PHASE only, no verdict: read status.tsv)"
    exit 0
fi
echo "round finished: $OUT (verdict exit $VERDICT_RC)"
exit "$VERDICT_RC"
