#!/usr/bin/env bash
# The iOS app's checks, run on the Mac build host through scripts/dev/mac_build.sh:
#
#   phone/ios/scripts/test.sh [--probe] [--lint-only] [--dead-code-only] [--unit-only] [--skip-screens | --screens-only [--part K/N]] [--ui-class <Name>]... [--only <state prefix>] [--device-udid <udid> --team <id>]
#
# Steps: SwiftLint and swift-format run over the app; the core and project are built; Periphery scans the
# app for unused code; the string catalog is checked to hold exactly the sentences of the code; then the unit tests
# and the stub-mode UI tests run on a simulator named with $OP_SIM_PREFIX. Honours the variables of
# mac_build.sh (OP_BUILD_ROOT, OP_DERIVED_DATA, OP_RESULTS_DIR, OP_SIM_PREFIX, CARGO_TARGET_DIR, TMPDIR).
# Results: $OP_RESULTS_DIR/summary.txt (counts per group, and the name of every skipped test), one JSON summary per
# group and, for every group of a simulator or a device run, <group>.tests.json (`xcrun xcresulttool get test-results
# tests`: every test with its result and duration), which the gate verdict reads. A simulator run reports a skip by name
# and the verdict judges it (the HDR display and Live Text tests skip there by design and are covered by the device run,
# gate_skips.txt); a device run allows none.
# The screen sweep (every `*ScreenshotTests` class) writes its pictures to $OP_RESULTS_DIR/screens/<device>/ on a
# simulator run, with simulator.json (device and runtime); `python3 scripts/dev/compare_screens.py` compares them with
# the reference pictures (the folder named by OP_PHONE_REFS_IOS, not in git; checksums in
# phone/ios/screens/reference.sha256) on the Linux host, after mac_build.sh copied them back.
# Every test is bounded: xcodebuild runs with test timeouts on, so a test that stalls fails by name after
# $OP_TEST_ALLOWANCE_S seconds (default 300; a class may ask for more with `executionTimeAllowance`, up to
# $OP_TEST_MAX_ALLOWANCE_S, default 1800). The log of each group is streamed one line per test while it runs and kept
# in full in $OP_RESULTS_DIR/<group>.log.
#   --probe       print the tools and runtimes of the host and stop
#   --lint-only   lint, no build
#   --dead-code-only  lint, core and project build, the Periphery scan and the string catalog check, and stop (no tests)
#   --unit-only   no UI tests
#   --skip-screens  the unit tests and the UI tests except the screen-generating classes (every `*ScreenshotTests`)
#   --screens-only  only the screen-generating UI test classes: no lint, Periphery scan or unit tests (the CI job that
#                 runs them beside the one that runs --skip-screens; together they run every test once)
#   --part        with --screens-only, only every Nth of those classes from the Kth on (1/2 and 2/2: the CI job runs the
#                 walk on two machines, because one needs over an hour)
#   --only        with the screen sweep, only the states whose name starts with the prefix (for example `settings`)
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

PROBE=0 LINT_ONLY=0 DEAD_CODE_ONLY=0 UNIT_ONLY=0 SKIP_SCREENS=0 SCREENS_ONLY=0 UI_CLASSES=() DEVICE_UDID="" TEAM="" ONLY="" PART=""
while [[ $# -gt 0 ]]; do
    arg=$1
    shift
    case "$arg" in
        --probe) PROBE=1 ;;
        --lint-only) LINT_ONLY=1 ;;
        --dead-code-only) DEAD_CODE_ONLY=1 ;;
        --unit-only) UNIT_ONLY=1 ;;
        --skip-screens) SKIP_SCREENS=1 ;;
        --screens-only) SCREENS_ONLY=1 ;;
        --part) PART=${1:?--part needs K/N} && shift ;;
        --only) ONLY=${1:?--only needs a state prefix} && shift ;;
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
[[ -z $DEVICE_UDID || -z $ONLY ]] || die "--only belongs to the screen sweep, which a device run leaves out" 2
[[ $SKIP_SCREENS == 0 || $SCREENS_ONLY == 0 ]] || die "--skip-screens and --screens-only exclude each other" 2
[[ $SKIP_SCREENS == 0 && $SCREENS_ONLY == 0 || (${#UI_CLASSES[@]} -eq 0 && $UNIT_ONLY == 0 && -z $DEVICE_UDID) ]] \
    || die "--skip-screens and --screens-only stand alone (no --ui-class, --unit-only or --device-udid)" 2
if [[ -n $PART ]]; then
    [[ $SCREENS_ONLY == 1 ]] || die "--part belongs to --screens-only" 2
    [[ $PART =~ ^([1-9])/([1-9])$ && ${BASH_REMATCH[1]} -le ${BASH_REMATCH[2]} ]] || die "--part is K/N, K from 1 to N: $PART" 2
fi
: > "$OP_RESULTS_DIR/summary.txt"
probe_tools | tee "$OP_RESULTS_DIR/tools.txt"
[[ $PROBE == 1 ]] && exit 0

lint() {
    say "lint"
    cd "$IOS_DIR"
    if command -v swiftlint > /dev/null 2>&1; then
        swiftlint lint --strict --quiet --config .swiftlint.yml Cropwright CropwrightTests CropwrightUITests CropwrightGate
        echo "swiftlint: clean" | tee -a "$OP_RESULTS_DIR/summary.txt"
    else
        echo "swiftlint: NOT RUN (not installed for the build user)" | tee -a "$OP_RESULTS_DIR/summary.txt"
    fi
    xcrun swift-format lint --strict --recursive --configuration .swift-format \
        Cropwright CropwrightTests CropwrightUITests CropwrightGate
    echo "swift-format: clean" | tee -a "$OP_RESULTS_DIR/summary.txt"
}

[[ $SCREENS_ONLY == 1 ]] || lint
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
[[ $SCREENS_ONLY == 1 ]] || dead_code

# The string catalog: every sentence the compiler finds in the app (SWIFT_EMIT_LOC_STRINGS writes them as .stringsdata
# files during the build above) is a key of Localizable.xcstrings, and the catalog holds no other key. `xcrun
# xcstringstool help sync` merges them into an empty catalog, which must bear the table's name (Localizable), so its
# keys are exactly the sentences in the code.
string_catalog() {
    say "string catalog"
    local file found=() code="$OP_RESULTS_DIR/strings_in_code/Localizable.xcstrings"
    while IFS= read -r -d '' file; do found+=("$file"); done < <(find "$OP_DERIVED_DATA/Build/Intermediates.noindex/Cropwright.build" \
        -path '*/Cropwright.build/*' -name '*.stringsdata' -print0)
    [[ ${#found[@]} -gt 0 ]] || die "the build wrote no .stringsdata files" 8
    mkdir -p "${code%/*}"
    echo '{"sourceLanguage":"en","strings":{},"version":"1.0"}' > "$code"
    xcrun xcstringstool sync "$code" --stringsdata "${found[@]}"
    python3 - "$code" "$IOS_DIR/Cropwright/Localizable.xcstrings" << 'PY' || die "Localizable.xcstrings does not match the sentences in the code" 8
import json
import sys

code, catalog = (set(json.load(open(path))["strings"]) for path in sys.argv[1:3])
for key in sorted(catalog - code):
    print(f"in the catalog, not in the code: {key!r}")
for key in sorted(code - catalog):
    print(f"missing from the catalog: {key!r}")
if not code:
    print("no sentence was read from the build")
sys.exit(1 if code != catalog or not code else 0)
PY
    echo "string catalog: matches the code" | tee -a "$OP_RESULTS_DIR/summary.txt"
}
[[ $SCREENS_ONLY == 1 ]] || string_catalog
[[ $DEAD_CODE_ONLY == 1 ]] && exit 0
trap sims_remove EXIT
SIM_DEVICE="iPhone 17"
if [[ -n $DEVICE_UDID ]]; then
    UDID=$DEVICE_UDID
    SIGNING=(-allowProvisioningUpdates "OP_DEVELOPMENT_TEAM=$TEAM")
else
    UDID=$(sim_create unit "$SIM_DEVICE")
    # The sweep's pictures go where screens.sh puts them for this device; the test fails without the folder. xcodebuild
    # hands a variable named TEST_RUNNER_<name> to the test runner as <name>.
    SHOTS="$OP_RESULTS_DIR/screens/$(echo "$SIM_DEVICE" | tr -c 'A-Za-z0-9\n' '-' | sed 's/-*$//')"
    rm -rf "$SHOTS"
    mkdir -p "$SHOTS"
    sim_info "$UDID" "$SIM_DEVICE" "$SHOTS/simulator.json"
    export TEST_RUNNER_OP_SHOT_DIR="$SHOTS" TEST_RUNNER_OP_SHOT_ONLY="$ONLY"
fi

# Test timeouts: https://developer.apple.com/documentation/xctest/xctestcase/executiontimeallowance (see `man
# xcodebuild`, -test-timeouts-enabled). The allowance is rounded up to whole minutes.
TIMEOUTS=(-test-timeouts-enabled YES
    -default-test-execution-time-allowance "${OP_TEST_ALLOWANCE_S:-300}"
    -maximum-test-execution-time-allowance "${OP_TEST_MAX_ALLOWANCE_S:-1800}")

# One line per test as it starts and ends, so a log shows which test is running; the full output goes to the file.
progress() { grep --line-buffered -E "^Test Case .*(started|passed|failed)|error:|\*\* TEST|^Testing started" || true; }

run_group() { # <label> <scheme> [-only-testing:<target/class>...]
    local label=$1 scheme=$2
    shift 2
    say "$label"
    rm -rf "$OP_RESULTS_DIR/$label.xcresult"
    local status=0
    if [[ -n $DEVICE_UDID ]]; then
        in_login_session "$OP_RESULTS_DIR/$label.log" xcodebuild test -project "$IOS_DIR/Cropwright.xcodeproj" -scheme "$scheme" \
            -destination "id=$UDID" -derivedDataPath "$OP_DERIVED_DATA" "${TIMEOUTS[@]}" \
            -resultBundlePath "$OP_RESULTS_DIR/$label.xcresult" "${SIGNING[@]}" "$@" || status=$?
    else
        xcodebuild test -project "$IOS_DIR/Cropwright.xcodeproj" -scheme "$scheme" \
            -destination "id=$UDID" -derivedDataPath "$OP_DERIVED_DATA" "${TIMEOUTS[@]}" \
            -resultBundlePath "$OP_RESULTS_DIR/$label.xcresult" "$@" 2>&1 | tee "$OP_RESULTS_DIR/$label.log" | progress || status=$?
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
    for class in "${UI_CLASSES[@]}"; do
        [[ -z $DEVICE_UDID || $class != *ScreenshotTests* ]] || die "$class is the screen sweep: it runs on simulators only" 2
        only+=("-only-testing:$class")
    done
    run_group ui CropwrightUITests "${only[@]}" || STATUS=1
    exit "$STATUS"
fi
if [[ $SCREENS_ONLY == 1 ]]; then
    only=()
    while read -r arg; do only+=("$arg"); done < <(screenshot_test_args -only-testing "$PART")
    run_group ui CropwrightUITests "${only[@]}" || STATUS=1
    exit "$STATUS"
fi
run_group unit Cropwright || STATUS=1
if [[ $UNIT_ONLY == 0 ]]; then
    skip=()
    if [[ $SKIP_SCREENS == 1 ]]; then
        while read -r arg; do skip+=("$arg"); done < <(screenshot_test_args -skip-testing)
    fi
    # An empty array is unbound under bash 3.2 (the Mac's) with set -u, hence the ${skip[@]+...} form.
    run_group ui CropwrightUITests ${skip[@]+"${skip[@]}"} || STATUS=1
fi
exit "$STATUS"
