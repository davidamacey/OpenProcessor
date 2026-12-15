#!/usr/bin/env bash
# Every screen in every state as PNG files, made on the JVM (Layoutlib, no emulator) by Compose Preview
# Screenshot Testing through AGP test suites (https://developer.android.com/studio/preview/compose-screenshot-testing-with-testsuites):
#
#   phone/android/scripts/screens.sh [--only <name prefix>]
#
# Each `@PreviewTest @ScreenMatrix` function in app/src/screenshotTest renders at 360, 411 and 600 dp, at the
# default font scale and at 200 percent (chapter 17 INTERFACE section 13, rules 2 and 5).
# This script MAKES new references after a change of look that was meant. The references are not in git (a test
# input, OP_PHONE_REFS_ANDROID): the new ones come back in $OP_RESULTS_DIR/reference with their checksum list
# $OP_RESULTS_DIR/screens_reference.sha256. Copy the folder over the input, commit the list as
# phone/android/screens_reference.sha256 with the change. `scripts/test.sh` compares against them.
# Output: $OP_RESULTS_DIR/screens/<state>_<size>.png, the reference folder and list, and a count in
# $OP_RESULTS_DIR/screens-summary.txt.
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
# The update task renders every preview and writes the images into the (git-ignored) reference folder; a render error
# fails the task. Stale pictures of an earlier run would pass for new ones, so start from an empty folder.
rm -rf "$REFS_DIR"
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
done < <(find "$REFS_DIR" -name '*.png' -print0)
rm -rf "$OP_RESULTS_DIR/reference"
mkdir -p "$OP_RESULTS_DIR/reference"
cp -R "$REFS_DIR"/. "$OP_RESULTS_DIR/reference"/
(cd "$OP_RESULTS_DIR/reference" && find . -type f | sed 's#^\./##' | LC_ALL=C sort | xargs shasum -a 256) > "$OP_RESULTS_DIR/screens_reference.sha256"
rm -rf "$REFS_DIR"
echo "screenshots: $count" | tee "$OP_RESULTS_DIR/screens-summary.txt"
[[ $count -gt 0 ]] || die "no screenshots were made" 7
