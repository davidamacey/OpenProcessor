#!/usr/bin/env bash
# The last release's Android app, for the upgrade step of gate_e2e.sh: the debug APK and the test APK of its source
# tree, with this tree's PairingGateTest (the step pairs the old app through it, and the release did not ship it).
#
#   phone/android/scripts/build_old.sh --tree DIR
#
#   --tree  the release's source: phone/, its Rust workspace and contracts/ (git archive of the tag). Its
#           PairingGateTest is written there.
# Runs on the Mac build host through scripts/dev/mac_build.sh, the tree as --input. Results: $OP_RESULTS_DIR/app.apk
# and test.apk.
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

TREE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tree) TREE=${2:?--tree needs a folder} && shift ;;
        -h | --help)
            sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) die "unknown argument: $1" 2 ;;
    esac
    shift
done
[[ -f $TREE/phone/android/scripts/build_core.sh ]] || die "--tree must hold the release's phone/android (see --help)" 2

PAIRING=app/src/androidTest/java/io/github/davidamacey/cropwright/PairingGateTest.kt
OLD=$(cd "$TREE/phone/android" && pwd)
cp "$ANDROID_DIR/$PAIRING" "$OLD/$PAIRING"
say "core of the release"
"$OLD/scripts/build_core.sh"
say "apps of the release"
ANDROID_DIR=$OLD # gradle() of lib.sh runs the wrapper of this folder
gradle :app:assembleDebug :app:assembleDebugAndroidTest
cp "$OLD/app/build/outputs/apk/debug/app-debug.apk" "$OP_RESULTS_DIR/app.apk"
cp "$OLD/app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk" "$OP_RESULTS_DIR/test.apk"
