#!/usr/bin/env bash
# Every screen in every state as PNG files, made on the JVM (Layoutlib, no emulator) by Compose Preview
# Screenshot Testing through AGP test suites (https://developer.android.com/studio/preview/compose-screenshot-testing-with-testsuites):
#
#   phone/android/scripts/screens.sh [--only <name prefix>]
#
# Each `@PreviewTest @ScreenMatrix` function in app/src/screenshotTest renders at 360, 411 and 600 dp, at the
# default font scale and at 200 percent (chapter 17 INTERFACE section 13, rules 2 and 5).
# This script WRITES the references (app/src/screenshotTestDefaultDebug/reference, committed): run it after a change of
# look that was meant, and commit the pictures with the change. `scripts/test.sh` compares against them.
# Output: $OP_RESULTS_DIR/screens/<state>_<size>.png and a count in $OP_RESULTS_DIR/screens-summary.txt.
#   --only <prefix>   keep only the files whose state name starts with the prefix (for example `Settings`, `Timeline`,
#                     `Albums`, `Viewer`, `Info`, `Space`, `Deleting` or `BackupStatus`)
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

ONLY=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --only)
            ONLY=${2:?--only needs a prefix}
            shift
            ;;
        -h | --help)
            sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) die "unknown argument: $1" 2 ;;
    esac
    shift
done
ensure_core

say "screenshots"
# The update task renders every preview and writes the images; a render error fails the task.
gradle :app:updateDebugScreenshotTestDefaultTestSuite

OUT="$OP_RESULTS_DIR/screens"
rm -rf "$OUT"
mkdir -p "$OUT"
count=0
while IFS= read -r -d '' png; do
    name=$(basename "$png")
    [[ -z $ONLY || $name == "$ONLY"* ]] || continue
    # <State>_<size>_<hash>_0.png -> <State>_<size>.png
    clean=$(echo "$name" | sed -E 's/_[0-9a-f]{8}_[0-9]+\.png$/.png/')
    cp "$png" "$OUT/$clean"
    count=$((count + 1))
done < <(find "$ANDROID_DIR/app/src/screenshotTestDefaultDebug/reference" -name '*.png' -print0)
echo "screenshots: $count" | tee "$OP_RESULTS_DIR/screens-summary.txt"
[[ $count -gt 0 ]] || die "no screenshots were made" 7
