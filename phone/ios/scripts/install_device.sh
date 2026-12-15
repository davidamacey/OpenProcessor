#!/usr/bin/env bash
# Build the iOS app signed for a cabled phone and install it, on the Mac build host through scripts/dev/mac_build.sh:
#
#   phone/ios/scripts/install_device.sh --device-udid <udid> --team <id> [--debug]
#
# The build is the normal app, not a stub build (stub mode is a launch argument the tests pass). Nothing is
# launched, signed in or backed up: the person opens the app and pairs it as phone_device_testing.md says.
#   --device-udid  the phone (`xcrun devicectl list devices`; cabled, unlocked, Developer Mode on)
#   --team         the Apple development team id that signs the build (not stored anywhere in the tree)
#   --debug        a debug core and Debug configuration (faster to build, slower to run); default is release
# Signing runs in the Mac user's login session (lib.sh in_login_session), so the login keychain must be unlocked there.
# Remove the app again with `xcrun devicectl device uninstall app --device <udid> <bundle id>`.
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

DEVICE_UDID="" TEAM="" CONFIG=Release CORE_FLAGS=()
while [[ $# -gt 0 ]]; do
    arg=$1
    shift
    case "$arg" in
        --device-udid) DEVICE_UDID=${1:?--device-udid needs a UDID} && shift ;;
        --team) TEAM=${1:?--team needs a team id} && shift ;;
        --debug) CONFIG=Debug CORE_FLAGS=(--debug) ;;
        -h | --help)
            sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) die "unknown argument: $arg" 2 ;;
    esac
done
require_mac
[[ -n $DEVICE_UDID && -n $TEAM ]] || die "--device-udid and --team are required" 2

say "core"
"$IOS_DIR/scripts/build_core.sh" ${CORE_FLAGS[@]+"${CORE_FLAGS[@]}"}
generate_project
say "build ($CONFIG)"
in_login_session "$OP_RESULTS_DIR/build.log" xcodebuild build -project "$IOS_DIR/Cropwright.xcodeproj" \
    -scheme Cropwright -configuration "$CONFIG" -destination "id=$DEVICE_UDID" -derivedDataPath "$OP_DERIVED_DATA" \
    -allowProvisioningUpdates "OP_DEVELOPMENT_TEAM=$TEAM" || {
        tail -40 "$OP_RESULTS_DIR/build.log"
        die "the build failed (log in $OP_RESULTS_DIR/build.log)" 7
    }
APP="$OP_DERIVED_DATA/Build/Products/$CONFIG-iphoneos/Cropwright.app"
[[ -d $APP ]] || die "no app at $APP" 8
[[ $CONFIG == Debug || ! -e $APP/apple_gainmap_v1.jpg ]] || die "the UI tests' samples are in the Release app" 8
say "install"
xcrun devicectl device install app --device "$DEVICE_UDID" "$APP"
xcrun devicectl device info apps --device "$DEVICE_UDID" --bundle-id io.github.davidamacey.cropwright
