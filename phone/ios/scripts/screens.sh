#!/usr/bin/env bash
# Every screen of the app in every state, as PNG files, on the Mac build host (through scripts/dev/mac_build.sh):
#
#   phone/ios/scripts/screens.sh [--device <name>] [--only <state prefix>]
#
# For each simulator (iPhone SE (3rd generation), iPhone 17, iPhone 17 Pro Max, or the one named with
# --device) the stub-mode UI test `ScreenshotTests` takes each screen in each state at the default and the
# largest accessibility text size, in portrait and landscape; `BrowseScreenshotTests` does the same for the
# browse screens, `BackupScreenshotTests` for the Backup tab and its album picker, `HdrScreenshotTests` for the
# viewer of an HDR photo and `SpaceScreenshotTests` for the status card, free up space and the deleting review.
# `LandscapeScreenshotTests` proves that a landscape picture is upright and whole.
# Output: $OP_RESULTS_DIR/screens/<device>/<state>_<text size>_<orientation>.png, simulator.json (the device and runtime
# the pictures came from) and a count per device. `python3 scripts/dev/compare_screens.py` compares a device's folder
# with the reference pictures (the folder named by OP_PHONE_REFS_IOS, not in git; checksums in
# phone/ios/screens/reference.sha256) on the Linux host once mac_build.sh copied the results back; `--update` makes
# new references and the new checksum list from a run.
#   --device <name>   one simulator (its Xcode device name) instead of all three
#   --only <prefix>   only the states whose name starts with it (for example `settings`)
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

DEVICES=("iPhone SE (3rd generation)" "iPhone 17" "iPhone 17 Pro Max")
ONLY=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --device)
            DEVICES=("${2:?--device needs a name}")
            shift
            ;;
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
require_mac
build_core
generate_project

say "build for testing"
xcodebuild build-for-testing -project "$IOS_DIR/Cropwright.xcodeproj" -scheme CropwrightUITests \
    -destination "generic/platform=iOS Simulator" -derivedDataPath "$OP_DERIVED_DATA" \
    > "$OP_RESULTS_DIR/screens-build.log" 2>&1 || {
        tail -30 "$OP_RESULTS_DIR/screens-build.log"
        die "the build failed" 7
    }

trap sims_remove EXIT
ONLY_CLASSES=()
while read -r arg; do ONLY_CLASSES+=("$arg"); done < <(screenshot_test_args -only-testing)
STATUS=0
for device in "${DEVICES[@]}"; do
    tag=$(echo "$device" | tr -c 'A-Za-z0-9\n' '-' | sed 's/-*$//')
    shots="$OP_RESULTS_DIR/screens/$tag"
    mkdir -p "$shots"
    say "screens: $device"
    udid=$(sim_create "$tag" "$device")
    sim_info "$udid" "$device" "$shots/simulator.json"
    status=0
    TEST_RUNNER_OP_SHOT_DIR="$shots" TEST_RUNNER_OP_SHOT_ONLY="$ONLY" \
        xcodebuild test-without-building -project "$IOS_DIR/Cropwright.xcodeproj" -scheme CropwrightUITests \
        -destination "id=$udid" -derivedDataPath "$OP_DERIVED_DATA" \
        -resultBundlePath "$OP_RESULTS_DIR/screens-$tag.xcresult" \
        "${ONLY_CLASSES[@]}" \
        > "$OP_RESULTS_DIR/screens-$tag.log" 2>&1 || status=$?
    tail -8 "$OP_RESULTS_DIR/screens-$tag.log"
    echo "$device: $(find "$shots" -name '*.png' | wc -l | tr -d ' ') screenshots (exit $status)" \
        | tee -a "$OP_RESULTS_DIR/screens-summary.txt"
    [[ $status -eq 0 ]] || STATUS=1
    sims_remove
done
exit "$STATUS"
