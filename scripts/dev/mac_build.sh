#!/bin/bash
# Build and test the iOS app on the Mac build host over ssh, and leave the Mac exactly as it was found.
#
#   scripts/dev/mac_build.sh [--dry-run] [--host <ssh host>] [--timeout <seconds>] [--results <dir>] [--input NAME=DIR]... <name> [command [args...]]
#   scripts/dev/mac_build.sh --help
#
# <name>      a short name for this run (lower-case letters, digits, dashes; a branch name with its slash turned
#             into a dash is fine). It names the scratch folder ~/op-build/<name> on the Mac, the simulators
#             (opsim-<name>-*) and the results folder; two runs with one name never overlap.
# command     a script inside the repository, run from the repository root on the Mac with simple arguments.
#             Default: phone/ios/scripts/test.sh (lint, core build, xcodegen, the unit and UI schemes on an
#             iPhone simulator). phone/ios/scripts/screens.sh and build_core.sh work the same way.
# --host      the ssh host alias of the Mac (default $OP_MAC_HOST, else macstudio).
# --timeout   seconds the command may run (default $OP_MAC_TIMEOUT_S, else 3000).
# --results   where the summaries and logs come back to (default <repo>/.claude/tmp/mac_build-<name>/); the
#             *.xcresult bundles stay on the Mac and are deleted with it.
# --input     NAME=DIR, repeatable: a folder of this host that is not in git (a test input, for example screen
#             references) is shipped with tar over the same ssh to <scratch>/inputs/NAME, next to src, and
#             deleted with the scratch. NAME is lower-case letters, digits, _ and -; DIR must exist here. The
#             command runs from <scratch>/src, so it names the folder as ../inputs/NAME.
# --dry-run   print what would happen and touch nothing.
#
# What a run does:
#   1. claims ~/op-build/<name> on the Mac (refuses when it exists: another run holds that name);
#   2. copies the working tree of phone/, engine/ and contracts/ (git-tracked and new,
#      not-ignored files, so uncommitted edits are built; no .git, target/, node_modules or .venv) into it;
#   3. installs an isolated Rust toolchain in the scratch folder (its own RUSTUP_HOME and CARGO_HOME) with the
#      version engine/rust-toolchain.toml pins and the targets aarch64-apple-ios, aarch64-apple-ios-sim,
#      aarch64-linux-android and x86_64-linux-android (phone/android/scripts/build_core.sh needs the last two);
#   4. runs the command with OP_BUILD_ROOT, OP_DERIVED_DATA, OP_RESULTS_DIR, OP_SIM_PREFIX, CARGO_TARGET_DIR and
#      TMPDIR all inside the scratch folder, under a timeout;
#   5. copies the results back, then CLEANS UP (also on error, interrupt or timeout): stops what still runs from
#      the scratch folder, deletes the simulators named opsim-<name>-*, the DerivedData folders of this run's
#      workspace and the scratch folder, and prints the proof (no ~/op-build, no opsim simulator).
# The Mac's own Photos library, Apple ID and simulators are never touched (signing is used only by a device build, see
# phone/ios/scripts/install_device.sh); nothing is
# installed globally and sudo is never used. Tools the run needs (Xcode, xcodegen, SwiftLint) are the ones the
# Mac already has.
#
# Exit codes: the command's own; 124 timeout; 2 usage; 90 the name is already in use; 93 the Mac was not clean
# afterwards; 1 other.
set -euo pipefail

HOST=${OP_MAC_HOST:-macstudio}
TIMEOUT_S=${OP_MAC_TIMEOUT_S:-3000}
RESULTS=""
INPUTS=() # NAME=DIR pairs, checked after the options are read
DRY=0
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SHIP_PATHS=(phone engine contracts)
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=4)

die() {
    echo "mac_build: $*" >&2
    exit "${2:-2}"
}

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h | --help)
            usage
            exit 0
            ;;
        --dry-run) DRY=1 ;;
        --host)
            [[ $# -ge 2 ]] || die "--host needs a value"
            HOST=$2
            shift
            ;;
        --timeout)
            [[ $# -ge 2 ]] || die "--timeout needs a value"
            TIMEOUT_S=$2
            shift
            ;;
        --results)
            [[ $# -ge 2 ]] || die "--results needs a value"
            RESULTS=$2
            shift
            ;;
        --input)
            [[ $# -ge 2 ]] || die "--input needs NAME=DIR"
            INPUTS+=("$2")
            shift
            ;;
        --)
            shift; break
            ;;
        -*) die "unknown option: $1" ;;
        *) break ;;
    esac
    shift
done

[[ $# -ge 1 ]] || {
    usage >&2
    exit 2
}
NAME=$1
shift
COMMAND=("$@")
[[ ${#COMMAND[@]} -gt 0 ]] || COMMAND=(phone/ios/scripts/test.sh)

[[ $NAME =~ ^[a-z0-9][a-z0-9-]{0,39}$ ]] || die "bad name '$NAME' (lower-case letters, digits and dashes, at most 40)"
[[ $HOST =~ ^[A-Za-z0-9._@-]+$ ]] || die "bad host '$HOST'"
[[ $TIMEOUT_S =~ ^[0-9]+$ && $TIMEOUT_S -ge 1 ]] || die "--timeout must be a number of seconds"
[[ ${COMMAND[0]} =~ ^phone/[A-Za-z0-9_./-]+\.sh$ && ${COMMAND[0]} != *..* ]] || die "the command must be a phone/**.sh script"
[[ -f $REPO/${COMMAND[0]} ]] || die "no such script in the repository: ${COMMAND[0]}"
for word in "${COMMAND[@]:1}"; do
    [[ $word =~ ^[A-Za-z0-9_./=:,+-]+$ ]] || die "argument '$word' has characters other than letters, digits and _./=:,+-"
done
declare -A INPUT_DIRS=()
INPUT_NAMES=()
for spec in "${INPUTS[@]}"; do
    in_name=${spec%%=*}
    in_dir=${spec#*=}
    [[ $spec == *=* && $in_name =~ ^[a-z0-9][a-z0-9_-]{0,39}$ ]] || die "bad --input '$spec' (NAME=DIR, NAME lower-case letters, digits, _ and -, at most 40)"
    [[ -d $in_dir ]] || die "--input $in_name: '$in_dir' is not a folder on this host"
    [[ -z ${INPUT_DIRS[$in_name]:-} ]] || die "--input $in_name given twice"
    INPUT_DIRS[$in_name]=$(cd "$in_dir" && pwd)
    INPUT_NAMES+=("$in_name")
done
[[ -n $RESULTS ]] || RESULTS=$REPO/.claude/tmp/mac_build-$NAME
SCRATCH="op-build/$NAME" # relative to the Mac user's home, where ssh starts

if [[ $DRY == 1 ]]; then
    cat << EOF
mac_build dry run
  host:      $HOST
  scratch:   ~/$SCRATCH on the Mac (deleted at the end)
  ship:      ${SHIP_PATHS[*]} from $REPO (git-tracked and new files)
  command:   ${COMMAND[*]} (timeout ${TIMEOUT_S}s)
$(for n in "${INPUT_NAMES[@]}"; do echo "  input:     $n from ${INPUT_DIRS[$n]} to ~/$SCRATCH/inputs/$n (the command sees ../inputs/$n)"; done)
  simulators: opsim-$NAME-* (deleted at the end)
  results:   $RESULTS
EOF
    exit 0
fi

# The part that runs on the Mac, sent over ssh as the script of `bash -s`: nothing is stored there.
read -r -d '' REMOTE << 'REMOTE_EOF' || true
set -euo pipefail
sub=$1 name=$2
shift 2
home=$HOME
scratch=$home/op-build/$name
case "$scratch" in "$home"/op-build/?*) ;; *) echo "refusing odd scratch path $scratch" >&2; exit 1 ;; esac
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

case "$sub" in
  run)
    timeout_s=$1
    shift
    export RUSTUP_HOME=$scratch/tools/rustup CARGO_HOME=$scratch/tools/cargo
    export PATH="$CARGO_HOME/bin:$PATH"
    mkdir -p "$RUSTUP_HOME" "$CARGO_HOME/bin" "$scratch/run/tmp"
    ls "$home/Library/Developer/Xcode/DerivedData" >"$scratch/run/derived_before.txt" 2>/dev/null || true
    # rustup is one program that installs itself when started under the name rustup-init.
    cp "$home/.cargo/bin/rustup" "$scratch/run/tmp/rustup-init"
    "$scratch/run/tmp/rustup-init" -y --no-modify-path --profile minimal --default-toolchain none >/dev/null 2>&1
    channel=$(sed -nE 's/^channel *= *"([^"]+)".*/\1/p' "$scratch/src/engine/rust-toolchain.toml")
    [[ -n $channel ]] || { echo "no channel in engine/rust-toolchain.toml" >&2; exit 1; }
    rustup toolchain install "$channel" --profile minimal -c rustfmt -c clippy \
      -t aarch64-apple-ios -t aarch64-apple-ios-sim -t aarch64-linux-android -t x86_64-linux-android
    rustup default "$channel" >/dev/null
    export OP_BUILD_ROOT=$scratch/run OP_DERIVED_DATA=$scratch/run/derived OP_RESULTS_DIR=$scratch/run/results
    export OP_SIM_PREFIX=opsim-$name CARGO_TARGET_DIR=$scratch/run/target TMPDIR=$scratch/run/tmp
    mkdir -p "$OP_DERIVED_DATA" "$OP_RESULTS_DIR"
    cd "$scratch/src"
    # macOS has no timeout(1): a watchdog stops the run's process group when the time is up.
    set -m
    "$@" &
    pid=$!
    ( sleep "$timeout_s"; kill -TERM -- "-$pid" 2>/dev/null; sleep 10; kill -KILL -- "-$pid" 2>/dev/null ) &
    dog=$!
    status=0
    wait "$pid" || status=$?
    kill -- "-$dog" 2>/dev/null || true
    [[ $status -ne 143 ]] || status=124
    exit "$status"
    ;;
  results)
    if cd "$scratch/run/results" 2>/dev/null; then
      tar -cf - --exclude='*.xcresult' .
    else
      tar -cf - -T /dev/null
    fi
    ;;
  clean)
    pkill -f "op-build/$name/" 2>/dev/null || true
    sleep 1
    prefix=opsim-$name-
    xcrun simctl list devices | sed -nE "s/^ *$prefix.* \\(([0-9A-F-]{36})\\) \\(.*/\\1/p" | while read -r udid; do
      xcrun simctl shutdown "$udid" >/dev/null 2>&1 || true
      xcrun simctl delete "$udid" >/dev/null 2>&1 || true
    done
    dd=$home/Library/Developer/Xcode/DerivedData
    for dir in "$dd"/*/; do
      [[ -f ${dir}info.plist ]] || continue
      workspace=$(plutil -extract WorkspacePath raw -o - "${dir}info.plist" 2>/dev/null || true)
      case "$workspace" in "$scratch"/*) rm -rf "${dir%/}" ;; esac
    done
    rm -rf "$scratch"
    rmdir "$home/op-build" 2>/dev/null || true
    ;;
  check)
    dirty=0
    if [[ -e $home/op-build/$name ]]; then echo "DIRTY ~/op-build/$name still exists"; dirty=1; fi
    left=$(xcrun simctl list devices | grep -c "opsim-$name-" || true)
    if [[ $left -ne 0 ]]; then echo "DIRTY $left simulator(s) named opsim-$name-*"; dirty=1; fi
    [[ $dirty -eq 0 ]] || exit 1
    echo "CLEAN: no ~/op-build/$name, 0 opsim-$name-* simulators"
    ;;
  *) echo "unknown subcommand $sub" >&2; exit 2 ;;
esac
REMOTE_EOF

remote() { # <subcommand> <args...>: the remote script on stdin of bash -s
    printf '%s\n' "$REMOTE" | "${SSH[@]}" "$HOST" bash -s -- "$1" "$NAME" "${@:2}"
}

CLAIMED=0
cleanup() {
    local status=$?
    trap - EXIT INT TERM
    if [[ $CLAIMED == 1 ]]; then
        echo "== cleanup on $HOST"
        remote clean || echo "mac_build: cleanup reported an error" >&2
        if ! remote check; then status=93; fi
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

echo "== claim ~/$SCRATCH on $HOST"
if ! "${SSH[@]}" "$HOST" "mkdir -p op-build && mkdir '$SCRATCH' && mkdir '$SCRATCH/src' '$SCRATCH/inputs'"; then
    die "could not claim ~/$SCRATCH (name already in use, or the Mac is unreachable)" 90
fi
CLAIMED=1

echo "== ship the working tree"
cd "$REPO"
git ls-files -z --cached --others --exclude-standard -- "${SHIP_PATHS[@]}" \
    | while IFS= read -r -d '' file; do [[ -e $file ]] && printf '%s\0' "$file"; done \
    | tar --null -T - -cf - \
    | "${SSH[@]}" "$HOST" "tar -xf - -C '$SCRATCH/src'"

for n in "${INPUT_NAMES[@]}"; do
    echo "== ship input $n"
    tar -C "${INPUT_DIRS[$n]}" -cf - . \
        | "${SSH[@]}" "$HOST" "mkdir '$SCRATCH/inputs/$n' && tar -xf - -C '$SCRATCH/inputs/$n'"
done

echo "== run: ${COMMAND[*]} (timeout ${TIMEOUT_S}s)"
STATUS=0
mkdir -p "$RESULTS"
remote run "$TIMEOUT_S" "${COMMAND[@]}" 2>&1 | tee "$RESULTS/mac_build.log" || STATUS=${PIPESTATUS[0]}

echo "== results to $RESULTS"
remote results | tar -xf - -C "$RESULTS" || echo "mac_build: no results to copy back" >&2
[[ -f $RESULTS/summary.txt ]] && cat "$RESULTS/summary.txt"
echo "== exit $STATUS"
exit "$STATUS"
