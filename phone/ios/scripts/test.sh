#!/usr/bin/env bash
# The iOS app's checks, run on the Mac build host through tools/mac_build.sh:
#
#   phone/ios/scripts/test.sh [--probe] [--lint-only] [--dead-code-only] [--unit-only] [--ui-class <Name>]... [--device-udid <udid> --team <id>]
#
# Steps: SwiftLint and swift-format run over the app; the core and project are built; Periphery scans the
# app for unused code; then the unit tests and the stub-mode UI tests run on a simulator named with $OP_SIM_PREFIX. Honours the variables of
# mac_build.sh (OP_BUILD_ROOT, OP_DERIVED_DATA, OP_RESULTS_DIR, OP_SIM_PREFIX, CARGO_TARGET_DIR, TMPDIR).
# Results: $OP_RESULTS_DIR/summary.txt (counts per group) and one JSON summary per group. A simulator run passes with
# the four device-only skips of lib.sh (DEVICE_ONLY_SKIPS: HDR display, Live Text) and fails on any other skip; a device
# run allows no skip.
#   --probe       print the tools and runtimes of the host and stop
#   --lint-only   lint, no build
#   --dead-code-only  lint, core and project build, the Periphery scan, and stop (no tests)
#   --unit-only   no UI tests
#   --ui-class    only these UI test classes (for example SpaceUITests, or Class/testMethod), and no unit tests; repeatable
#   --device-udid run the UI tests on the phone with this UDID (cabled, unlocked, Developer Mode on; `xcrun devicectl
#                 list devices`) instead of a simulator; needs --team, the Apple development team that signs the build.
#                 The screen sweep (the *ScreenshotTests classes, screens.sh) is left out of a device run: it launches the app
#                 once per screen, state and text size, and its images come from the simulators.
#                 The app and the UI test runner stay installed on the phone: remove them with `xcrun devicectl device
#                 uninstall app`. The tests run in stub mode: nothing of the phone's own library is read.
#                 Signing runs in the Mac user's login session, so the login keychain must be unlocked there.
#   --team        the Apple development team id for --device-udid (not stored anywhere in the tree)
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

PROBE=0 LINT_ONLY=0 DEAD_CODE_ONLY=0 UNIT_ONLY=0 UI_CLASSES=() DEVICE_UDID="" TEAM=""
while [[ $# -gt 0 ]]; do
    arg=$1
    shift
    case "$arg" in
        --probe) PROBE=1 ;;
        --lint-only) LINT_ONLY=1 ;;
        --dead-code-only) DEAD_CODE_ONLY=1 ;;
        --unit-only) UNIT_ONLY=1 ;;
        --ui-class) UI_CLASSES+=("CropwrightUITests/${1:?--ui-class needs a test class}") && shift ;;
        --device-udid) DEVICE_UDID=${1:?--device-udid needs a UDID} && shift ;;
        --team) TEAM=${1:?--team needs a team id} && shift ;;
        -h | --help)
            sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) die "unknown argument: $arg" 2 ;;
    esac
done
require_mac
[[ -z $DEVICE_UDID || -n $TEAM ]] || die "--device-udid needs --team" 2
[[ -z $DEVICE_UDID || $UNIT_ONLY == 0 ]] || die "--device-udid runs UI tests only" 2
: > "$OP_RESULTS_DIR/summary.txt"
probe_tools | tee "$OP_RESULTS_DIR/tools.txt"
[[ $PROBE == 1 ]] && exit 0

lint() {
    say "lint"
    cd "$IOS_DIR"
    if command -v swiftlint > /dev/null 2>&1; then
        swiftlint lint --strict --quiet --config .swiftlint.yml Cropwright CropwrightTests CropwrightUITests
        echo "swiftlint: clean" | tee -a "$OP_RESULTS_DIR/summary.txt"
    else
        echo "swiftlint: NOT RUN (not installed for the build user)" | tee -a "$OP_RESULTS_DIR/summary.txt"
    fi
    xcrun swift-format lint --strict --recursive --configuration .swift-format \
        Cropwright CropwrightTests CropwrightUITests
    echo "swift-format: clean" | tee -a "$OP_RESULTS_DIR/summary.txt"
}

lint
[[ $LINT_ONLY == 1 ]] && exit 0

build_core
generate_project

# Unused code: the app scheme is built for a simulator (the app only, no test targets), then Periphery reads the
# index store of that build; its settings are in .periphery.yml. Building here, not through Periphery, keeps the
# build inside $OP_DERIVED_DATA, where mac_build.sh removes it (Periphery's own build folder is in ~/Library/Caches).
# Any finding fails the run; a suppression is a `// periphery:ignore - <reason>` comment on the declaration.
dead_code() {
    say "dead code"
    local periphery
    periphery=$(ensure_periphery)
    xcodebuild build -project "$IOS_DIR/Cropwright.xcodeproj" -scheme Cropwright \
        -destination 'generic/platform=iOS Simulator' -derivedDataPath "$OP_DERIVED_DATA" \
        CODE_SIGNING_ALLOWED=NO COMPILER_INDEX_STORE_ENABLE=YES > "$OP_RESULTS_DIR/periphery_build.log" 2>&1 \
        || {
            tail -30 "$OP_RESULTS_DIR/periphery_build.log"
            die "the app did not build for the Periphery scan" 8
        }
    (cd "$IOS_DIR" && "$periphery" scan --skip-build --index-store-path "$OP_DERIVED_DATA/Index.noindex/DataStore" \
        --disable-update-check) 2>&1 | tee "$OP_RESULTS_DIR/periphery.log"
    echo "periphery: clean" | tee -a "$OP_RESULTS_DIR/summary.txt"
}
dead_code
[[ $DEAD_CODE_ONLY == 1 ]] && exit 0
trap sims_remove EXIT
if [[ -n $DEVICE_UDID ]]; then
    UDID=$DEVICE_UDID
    SIGNING=(-allowProvisioningUpdates "OP_DEVELOPMENT_TEAM=$TEAM")
else
    UDID=$(sim_create unit "iPhone 17")
fi

run_group() { # <label> <scheme> [-only-testing:<target/class>...]
    local label=$1 scheme=$2
    shift 2
    say "$label"
    rm -rf "$OP_RESULTS_DIR/$label.xcresult"
    local status=0
    if [[ -n $DEVICE_UDID ]]; then
        in_login_session "$OP_RESULTS_DIR/$label.log" xcodebuild test -project "$IOS_DIR/Cropwright.xcodeproj" -scheme "$scheme" \
            -destination "id=$UDID" -derivedDataPath "$OP_DERIVED_DATA" \
            -resultBundlePath "$OP_RESULTS_DIR/$label.xcresult" "${SIGNING[@]}" "$@" || status=$?
    else
        xcodebuild test -project "$IOS_DIR/Cropwright.xcodeproj" -scheme "$scheme" \
            -destination "id=$UDID" -derivedDataPath "$OP_DERIVED_DATA" \
            -resultBundlePath "$OP_RESULTS_DIR/$label.xcresult" "$@" > "$OP_RESULTS_DIR/$label.log" 2>&1 || status=$?
    fi
    tail -15 "$OP_RESULTS_DIR/$label.log"
    summarise "$OP_RESULTS_DIR/$label.xcresult" "$label" "$([[ -n $DEVICE_UDID ]] || echo simulator)" || status=1
    return "$status"
}

STATUS=0
if [[ -n $DEVICE_UDID && ${#UI_CLASSES[@]} -eq 0 ]]; then
    skips=()
    while read -r arg; do skips+=("$arg"); done < <(screenshot_test_args -skip-testing)
    run_group ui CropwrightUITests "${skips[@]}" || STATUS=1
    exit "$STATUS"
fi
if [[ ${#UI_CLASSES[@]} -gt 0 ]]; then
    only=()
    for class in "${UI_CLASSES[@]}"; do only+=("-only-testing:$class"); done
    run_group ui CropwrightUITests "${only[@]}" || STATUS=1
    exit "$STATUS"
fi
run_group unit Cropwright || STATUS=1
if [[ $UNIT_ONLY == 0 ]]; then
    run_group ui CropwrightUITests || STATUS=1
fi
exit "$STATUS"
