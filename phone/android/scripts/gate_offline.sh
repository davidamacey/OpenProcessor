#!/usr/bin/env bash
# The offline row of the phone gate for Android (chapter 16 section 15, the Offline row; chapter 17 INTERFACE section 14):
# after a sync and the opening of up to 100 photos, with the gate stack stopped, the timeline, the favourites and the
# albums read, the opened previews open again, an uncached preview fails with the core's offline sentence, and the
# picture cache stays within its cap while 3,000 previews pass through it. Run by the coordinator at the gate, on a
# host with an emulator (the Mac build host) and the gate stack reachable from it.
#
#   OP_GATE_KEY=<device key> phone/android/scripts/gate_offline.sh --server <url> --library <slug> \
#       --stop-stack '<command that stops the gate stack>' [--serial <adb serial>] [--dry-run]
#
#   --server       the gate stack's address as the emulator reaches it (the host is 10.0.2.2 from an emulator)
#   --library      the library slug the device key belongs to
#   --stop-stack   a command that stops the gate stack; run between the two halves
#   --serial       the adb device (default: the only one connected)
#   --dry-run      print what would run, run nothing
# The device key is read from OP_GATE_KEY and never written to the result file. Results: $OP_RESULTS_DIR/gate_offline.txt.
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

SERVER="" LIBRARY="" STOP="" SERIAL="" DRY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --server) SERVER=${2:?--server needs a URL} && shift ;;
        --library) LIBRARY=${2:?--library needs a slug} && shift ;;
        --stop-stack) STOP=${2:?--stop-stack needs a command} && shift ;;
        --serial) SERIAL=${2:?--serial needs a device} && shift ;;
        --dry-run) DRY=1 ;;
        -h | --help)
            sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) die "unknown argument: $1" 2 ;;
    esac
    shift
done
[[ -n $SERVER && -n $LIBRARY && -n $STOP ]] || die "--server, --library and --stop-stack are required" 2
[[ -n ${OP_GATE_KEY:-} || $DRY == 1 ]] || die "OP_GATE_KEY (the device key) is not set" 2

RUNNER=io.github.davidamacey.cropwright.test/androidx.test.runner.AndroidJUnitRunner
TEST=io.github.davidamacey.cropwright.browse.OfflineGateTest
ADB=(adb)
[[ -z $SERIAL ]] || ADB=(adb -s "$SERIAL")
OUT="$OP_RESULTS_DIR/gate_offline.txt"
: > "$OUT"

run() {
    echo "+ $*" >> "$OUT"
    [[ $DRY == 1 ]] && {
        echo "+ $*"; return 0
    }
    "$@"
}

# One instrumented half; the instrument command's own words decide: "OK (1 test)" or a failure.
half() {
    local phase=$1 log
    log=$("${ADB[@]}" shell am instrument -w -e class "$TEST" -e phase "$phase" -e server "$SERVER" -e library "$LIBRARY" \
        -e key "${OP_GATE_KEY:-dry-run}" "$RUNNER" 2>&1) || true
    # The key stays out of the result file.
    echo "== $phase" >> "$OUT"
    echo "${log//"${OP_GATE_KEY:-dry-run}"/<key>}" >> "$OUT"
    grep -q '^OK (1 test)' <<< "$log" || die "the $phase half failed: see $OUT" 8
    say "$phase half: OK"
}

say "build the app and its tests"
run gradle :app:assembleDebug :app:assembleDebugAndroidTest
APP=$(ls "$ANDROID_DIR"/app/build/outputs/apk/debug/*.apk 2> /dev/null | head -1 || true)
TESTAPK=$(ls "$ANDROID_DIR"/app/build/outputs/apk/androidTest/debug/*.apk 2> /dev/null | head -1 || true)
[[ $DRY == 1 || (-n $APP && -n $TESTAPK) ]] || die "the debug APKs were not built" 3
run "${ADB[@]}" install -r -t "${APP:-app.apk}"
run "${ADB[@]}" install -r -t "${TESTAPK:-test.apk}"

if [[ $DRY == 1 ]]; then
    echo "+ adb shell am instrument -w -e class $TEST -e phase warm -e server $SERVER -e library $LIBRARY -e key <key> $RUNNER"
    echo "+ bash -c '$STOP'"
    echo "+ adb shell am instrument -w -e class $TEST -e phase offline ... $RUNNER"
    exit 0
fi
say "with the stack up: sync, 3,000 previews through the cap, 100 previews opened"
half warm
say "stop the gate stack"
bash -c "$STOP"
say "with the stack gone: lists, opened previews, the offline sentence"
half offline
echo "gate_offline: OK" | tee -a "$OUT"
