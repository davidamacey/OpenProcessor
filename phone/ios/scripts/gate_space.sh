#!/usr/bin/env bash
# The free-up-space and delete-sync gate row on a simulator (chapter 16; run by the coordinator at the gate on the
# Mac against the op-combined stack, never by a lane and never through scripts/dev/mac_build.sh):
#
#   phone/ios/scripts/gate_space.sh run --stack <compose project> --server <https url> --library <slug>
#
# Needs the simulator gate_backup.sh prepared and ran ("$OP_SIM_PREFIX-gate-<stack>"): the app signed in to the
# stack, full photo access, its photos backed up. The server's API key for the checks is read from the environment
# variable OP_GATE_KEY (a library read key; never passed as an argument and never printed).
#
# run  1. asks the stack's trash for its photo count (GET {L}/trash?kind=photo, the "total");
#      2. runs the UI test SpaceGateTests on the simulator with OP_GATE=1: the app opens Free up space, confirms the
#         offer it names (a count the server proved byte for byte), answers the system's question, and opens the
#         Deleting review; it writes {"offered", "freed", "deleting_shown"} to $OP_RESULTS_DIR/gate_space/report.json;
#      3. checks that the library still holds every photo (free-up never changes the library: the trash count is
#         unchanged) and that the report names a freed count when the offer was not empty.
#      The delete-sync acts (trash on the server after deleting on the phone, delete here after deleting on the
#      server, undo) change the library on purpose, so they are the owner's walk (artifacts_local/reports/lanes/IOS4/
#      owner_walk.md), not part of this row.
# Output: $OP_RESULTS_DIR/gate_space/ (report.json, trash_before.json, trash_after.json, test.log, result.xcresult).
# Environment as test.sh (lib.sh): OP_DERIVED_DATA, OP_RESULTS_DIR, OP_SIM_PREFIX.
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

usage() {
    sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
}

COMMAND=${1:-}
[[ -n $COMMAND ]] || {
    usage
    exit 2
}
shift
STACK="" SERVER="" LIBRARY=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --stack)
            STACK=${2:?--stack needs a compose project name}
            shift
            ;;
        --server)
            SERVER=${2:?--server needs the https address of the stack}
            shift
            ;;
        --library)
            LIBRARY=${2:?--library needs the library slug}
            shift
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *) die "unknown argument: $1" 2 ;;
    esac
    shift
done

case "$COMMAND" in
    -h | --help)
        usage
        exit 0
        ;;
    run) ;;
    *) die "unknown command: $COMMAND" 2 ;;
esac
[[ -n $STACK && -n $SERVER && -n $LIBRARY ]] || die "--stack, --server and --library are required" 2
[[ ${OP_GATE_KEY:-} != "" ]] || die "OP_GATE_KEY (a library read key) is not set" 2
require_mac

OUT="$OP_RESULTS_DIR/gate_space"
mkdir -p "$OUT"
SIM_NAME="$OP_SIM_PREFIX-gate-$STACK"
UDID=$(xcrun simctl list devices | grep -F "$SIM_NAME (" | head -1 | sed -E 's/.*\(([0-9A-F-]{36})\).*/\1/')
[[ -n $UDID ]] || die "no simulator $SIM_NAME: run gate_backup.sh prepare and run first" 4

# The key goes in a curl config file read from stdin, so it never appears in a process list.
trash_total() { # <output file>: the stack's trash count of photos
    printf 'header = "Authorization: Bearer %s"\n' "$OP_GATE_KEY" \
        | curl --silent --show-error --fail --max-time 30 --config - \
            "$SERVER/curation/projects/$LIBRARY/library/trash?kind=photo&limit=1" > "$1"
    python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["total"])' "$1"
}

say "trash before"
BEFORE=$(trash_total "$OUT/trash_before.json")

say "free up and review on the gate simulator"
build_core
generate_project
rm -rf "$OUT/result.xcresult" "$OUT/report.json"
status=0
TEST_RUNNER_OP_GATE=1 TEST_RUNNER_OP_GATE_OUT="$OUT/report.json" \
    xcodebuild test -project "$IOS_DIR/Cropwright.xcodeproj" -scheme CropwrightUITests \
    -destination "id=$UDID" -derivedDataPath "$OP_DERIVED_DATA" -resultBundlePath "$OUT/result.xcresult" \
    -only-testing:CropwrightUITests/SpaceGateTests > "$OUT/test.log" 2>&1 || status=$?
tail -10 "$OUT/test.log"
[[ $status -eq 0 ]] || die "the walk failed (exit $status): see $OUT/test.log" 8

say "checks"
AFTER=$(trash_total "$OUT/trash_after.json")
[[ $BEFORE == "$AFTER" ]] || die "freeing up space changed the library's trash: $BEFORE before, $AFTER after" 9
python3 - "$OUT/report.json" << 'PY'
import json, sys
report = json.load(open(sys.argv[1]))
offered, freed = report.get("offered", 0), report.get("freed", 0)
assert report.get("deleting_shown") == 1, "the Deleting review did not open"
assert freed == offered, f"offered {offered} but freed {freed}"
print(f"gate_space: offered {offered}, freed {freed}, the library's trash unchanged")
PY
