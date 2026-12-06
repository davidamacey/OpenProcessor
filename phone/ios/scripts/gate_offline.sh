#!/usr/bin/env bash
# The offline promise of the browse screens, on the Mac build host (run by the coordinator at the gate):
#
#   phone/ios/scripts/gate_offline.sh [--device <name>]
#
# Runs the stub-mode UI test `OfflineReopenTests` on one simulator (default iPhone 17): a first run reads the
# library and downloads a photo's original; a second run starts with the server unreachable, shows the same
# grid from the phone's own copy and shows the downloaded original again without the server.
# It proves the cache path with the core's stub server. It does not use a live stack or the radio.
# Output: $OP_RESULTS_DIR/gate-offline.xcresult and a count line in $OP_RESULTS_DIR/summary.txt.
#   --device <name>   the simulator's Xcode device name instead of iPhone 17
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

DEVICE="iPhone 17"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --device)
            DEVICE=${2:?--device needs a name}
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

trap sims_remove EXIT
UDID=$(sim_create gate-offline "$DEVICE")
rm -rf "$OP_RESULTS_DIR/gate-offline.xcresult"
status=0
TEST_RUNNER_OP_GATE_OFFLINE=1 \
    xcodebuild test -project "$IOS_DIR/Cropwright.xcodeproj" -scheme CropwrightUITests \
    -destination "id=$UDID" -derivedDataPath "$OP_DERIVED_DATA" \
    -resultBundlePath "$OP_RESULTS_DIR/gate-offline.xcresult" \
    -only-testing:CropwrightUITests/OfflineReopenTests > "$OP_RESULTS_DIR/gate-offline.log" 2>&1 || status=$?
tail -15 "$OP_RESULTS_DIR/gate-offline.log"
summarise "$OP_RESULTS_DIR/gate-offline.xcresult" gate-offline || status=1
exit "$status"
