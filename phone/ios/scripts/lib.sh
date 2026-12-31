# Shared by test.sh and screens.sh (sourced, never run): the Mac build host's environment, the core and
# project build, and the simulators. Everything it writes goes under the folders mac_build.sh names
# (OP_BUILD_ROOT, OP_DERIVED_DATA, OP_RESULTS_DIR, TMPDIR); every simulator carries OP_SIM_PREFIX.
# shellcheck shell=bash

IOS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
OP_DERIVED_DATA=${OP_DERIVED_DATA:-$IOS_DIR/.derived}
OP_RESULTS_DIR=${OP_RESULTS_DIR:-$IOS_DIR/.results}
OP_SIM_PREFIX=${OP_SIM_PREFIX:-opsim-local}
mkdir -p "$OP_DERIVED_DATA" "$OP_RESULTS_DIR"

say() { echo "== $*"; }
die() {
    echo "error: $*" >&2
    exit "${2:-1}"
}

require_mac() {
    [[ $(uname -s) == Darwin ]] || die "this runs on the Mac build host: scripts/dev/mac_build.sh <lane> $0" 3
}

# Names and versions of every tool the run uses (the first thing to read when a run fails early).
probe_tools() {
    say "tools"
    sw_vers 2> /dev/null || true
    xcodebuild -version 2>&1 || true
    local tool
    for tool in xcodegen swiftlint cargo rustup; do
        if command -v "$tool" > /dev/null 2>&1; then
            echo "$tool: $(command -v "$tool") $("$tool" --version 2>&1 | head -1)"
        else
            echo "$tool: MISSING"
        fi
    done
    xcrun swift-format --version 2>&1 | head -1 || echo "swift-format: MISSING"
    rustup target list --installed 2> /dev/null || true
    xcrun simctl list runtimes available 2>&1 | head -20 || true
    xcrun simctl list devicetypes 2>&1 | grep -E "iPhone SE \(3rd|iPhone 17" || true
}

# screenshot_classes: the UI test classes of the screen sweep, one per line. A file CropwrightUITests/**/<Name>ScreenshotTests.swift
# holds the class of its file name. screens.sh runs exactly these on simulators (one app launch per screen, state and text
# size: minutes per class); test.sh leaves them out of a device run, where every launch sets up an automation session of
# 10 to 100 s and the sweep's images come from the simulators.
screenshot_classes() {
    find "$IOS_DIR/CropwrightUITests" -name '*ScreenshotTests.swift' -print | sed 's|.*/||; s|\.swift$||' | sort
}

# screenshot_test_args <-only-testing|-skip-testing> [K/N]: that xcodebuild option for each screen sweep class, one per
# line; with K/N only every Nth class from the Kth on, so the parts 1/N to N/N hold every class once.
screenshot_test_args() {
    local class part=${2:-1/1} at=0
    while read -r class; do
        ((at % ${part#*/} == ${part%/*} - 1)) && echo "$1:CropwrightUITests/$class"
        at=$((at + 1))
    done < <(screenshot_classes)
}

# in_login_session <log> <command...>: runs the command as a launchd job in the Mac user's login (gui) domain, with no
# window, and returns its exit status; its output goes to <log>. Code signing needs this: the login keychain the person
# unlocked is usable there, while an ssh session cannot read the signing key (errSecInternalComponent). Nothing is
# typed or stored: the keychain must already be unlocked on the Mac. The user may bootstrap a job into its own gui
# domain (https://developer.apple.com/library/archive/technotes/tn2083/_index.html, "Daemons and Agents"; man
# launchctl). Bounded by OP_LOGIN_TIMEOUT_S (default 1500).
in_login_session() {
    local log=$1 dir label var status deadline
    shift
    dir=$(mktemp -d "${TMPDIR:-/tmp}/login.XXXXXX")
    label=op.build.$(basename "$dir")
    {
        echo '#!/bin/bash'
        for var in PATH HOME OP_BUILD_ROOT OP_DERIVED_DATA OP_RESULTS_DIR OP_SIM_PREFIX CARGO_TARGET_DIR TMPDIR; do
            printf 'export %s=%q\n' "$var" "${!var:-}"
        done
        printf 'cd %q\n' "$PWD"
        printf '%q ' "$@"
        printf '>%q 2>&1\n' "$log"
        printf 'echo $? >%q\n' "$dir/status"
    } > "$dir/run.sh"
    cat > "$dir/job.plist" << PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>Label</key><string>$label</string>
<key>ProgramArguments</key><array><string>/bin/bash</string><string>$dir/run.sh</string></array>
<key>RunAtLoad</key><true/>
</dict></plist>
PLIST
    launchctl bootstrap "gui/$(id -u)" "$dir/job.plist" || die "no login session to run the command in (is the Mac user logged in?)" 9
    deadline=$((SECONDS + ${OP_LOGIN_TIMEOUT_S:-1500}))
    until [[ -s $dir/status ]]; do
        ((SECONDS < deadline)) || {
            launchctl bootout "gui/$(id -u)/$label" 2> /dev/null || true
            die "the login-session command did not finish in time ($*)" 9
        }
        sleep 2
    done
    launchctl bootout "gui/$(id -u)/$label" 2> /dev/null || true
    status=$(< "$dir/status")
    rm -rf "$dir"
    return "$status"
}

# The phone core's xcframework and Swift bindings (phone/ios/Generated), debug profile: the tests do
# not need the optimised library, and the build host builds it from nothing every run.
build_core() {
    say "core"
    "$IOS_DIR/scripts/build_core.sh" --debug
}

generate_project() {
    say "project"
    command -v xcodegen > /dev/null 2>&1 || die "xcodegen is not installed for the build user" 4
    (cd "$IOS_DIR" && xcodegen generate --spec project.yml --quiet)
}

# runtime_id <device type id>: the newest available iOS simulator runtime that runs this device type. A Mac can also
# have a runtime made for one new phone, of the same version and later in the list, which refuses every other type.
runtime_id() {
    xcrun simctl list -j runtimes | python3 -c '
import json
import sys

fits = [
    r
    for r in json.load(sys.stdin)["runtimes"]
    if r.get("platform") == "iOS"
    and r["isAvailable"]
    and sys.argv[1] in {t["identifier"] for t in r.get("supportedDeviceTypes", [])}
]
fits.sort(key=lambda r: [int(part) for part in r["version"].split(".")])
if fits:
    print(fits[-1]["identifier"])
' "$1"
}

# device_type_id <name>: e.g. "iPhone 17 Pro Max" -> com.apple.CoreSimulator.SimDeviceType.iPhone-17-Pro-Max
device_type_id() {
    xcrun simctl list devicetypes | grep -F "$1 (" | head -1 | sed -E 's/.*\((com\.apple[^)]*)\)$/\1/'
}

# sim_create <tag> <device name>: a simulator named with the prefix, booted; prints its UDID.
sim_create() {
    local tag=$1 name=$2 type runtime udid
    type=$(device_type_id "$name")
    runtime=$(runtime_id "$type")
    [[ -n $type && -n $runtime ]] || die "no simulator device type '$name' or no iOS runtime that runs it" 5
    udid=$(xcrun simctl create "$OP_SIM_PREFIX-$tag" "$type" "$runtime")
    xcrun simctl boot "$udid" > /dev/null 2>&1 || true
    xcrun simctl bootstatus "$udid" -b > /dev/null 2>&1 || true
    # A fixed status bar (time, battery, signal): the screen pictures compare against references, and the clock moves.
    # `xcrun simctl help status_bar`
    xcrun simctl status_bar "$udid" override --time "9:41" --dataNetwork wifi --wifiMode active --wifiBars 3 \
        --cellularMode active --cellularBars 4 --operatorName "" --batteryState charged --batteryLevel 100 > /dev/null
    echo "$udid"
}

# Removes every simulator carrying OP_SIM_PREFIX. Found by name, not from a list kept in the shell: sim_create
# runs inside $(...), so a list it appended to would be lost with that subshell.
sims_remove() {
    local udid
    while read -r udid; do
        [[ -n $udid ]] || continue
        xcrun simctl shutdown "$udid" > /dev/null 2>&1 || true
        xcrun simctl delete "$udid" > /dev/null 2>&1 || true
    done < <(xcrun simctl list devices | sed -nE "s/^ *$OP_SIM_PREFIX-.* \\(([0-9A-F-]{36})\\) \\(.*/\\1/p")
}

# Periphery, the Swift unused-code scanner (https://github.com/peripheryapp/periphery, MIT, the last open-source
# release; the project moved to a commercial product in 2026, so the pin is deliberate). The Mac has no copy
# and nothing is installed globally: the release binary is fetched into the run's scratch folder, checked against
# the pinned digest and removed with it. The index also depends on the Xcode compiler:
# 27 stops counting a `$state` projection as a read, so a `// periphery:ignore` that Xcode 26 needs is superfluous (and
# fails strict). Keep a @State read and written by name in the type that owns it and use no ignore for it.
PERIPHERY_VERSION=3.8.0
PERIPHERY_SHA256=07d4e286e31dd79164df39097e0b59f533c94badbe18158464a455ea88a166d7

# ensure_periphery: prints the path of the pinned periphery binary, fetching it first when the run has none.
ensure_periphery() {
    local dir="${OP_BUILD_ROOT:-$IOS_DIR/.derived}/tools/periphery-$PERIPHERY_VERSION" zip
    if [[ ! -x $dir/periphery ]]; then
        mkdir -p "$dir"
        zip="$dir/periphery.zip"
        curl -fsSL --max-time 300 -o "$zip" \
            "https://github.com/peripheryapp/periphery/releases/download/$PERIPHERY_VERSION/periphery-$PERIPHERY_VERSION.zip" \
            || die "could not download periphery $PERIPHERY_VERSION" 7
        [[ $(shasum -a 256 "$zip" | cut -d' ' -f1) == "$PERIPHERY_SHA256" ]] || die "periphery $PERIPHERY_VERSION: digest mismatch" 7
        unzip -q -o "$zip" -d "$dir" && rm -f "$zip"
        chmod +x "$dir/periphery"
    fi
    echo "$dir/periphery"
}

# skipped_tests <tests.json>: the Class/test name of each test case skipped in the document that
# `xcrun xcresulttool get test-results tests` writes, one per line.
skipped_tests() {
    python3 - "$1" << 'PY'
import json
import sys


def walk(nodes):
    for node in nodes:
        if node.get("nodeType") == "Test Case" and node.get("result") == "Skipped":
            yield (node.get("nodeIdentifier") or node.get("name", "")).removesuffix("()")
        yield from walk(node.get("children", []))


for name in walk(json.load(open(sys.argv[1])).get("testNodes", [])):
    print(name)
PY
}

# sim_info <udid> <device name> <file>: the simulator's device name and runtime, as JSON, next to the pictures it took.
# The pictures compare only against references of the same device and runtime (scripts/dev/compare_screens.py reads it).
sim_info() {
    xcrun simctl list -j devices runtimes | python3 -c '
import json
import sys

listing, udid, name = json.load(sys.stdin), sys.argv[1], sys.argv[2]
runtimes = {r["identifier"]: r for r in listing["runtimes"]}
for runtime_id, devices in listing["devices"].items():
    if any(device["udid"] == udid for device in devices):
        runtime = runtimes[runtime_id]
        print(json.dumps({"device": name, "runtime": runtime["name"], "build": runtime["buildversion"]}, indent=2))
' "$1" "$2" > "$3"
}

# summarise <xcresult> <label> [simulator]: the counts from the result bundle into $OP_RESULTS_DIR/<label>.json and the
# console, and the test list (every test with its result and duration) into $OP_RESULTS_DIR/<label>.tests.json, for a
# simulator and a device run alike. Returns 1 unless something ran and nothing failed. A skipped test is named in the
# summary; a simulator run may skip (the device-only tests are judged by the gate verdict: a skip passes only when
# gate_skips.txt lists it as covered by the device run), a device run allows none.
summarise() {
    local bundle=$1 label=$2 where=${3:-} json="$OP_RESULTS_DIR/$2.json" total passed failed skipped name
    xcrun xcresulttool get test-results summary --path "$bundle" > "$json" 2> /dev/null \
        || die "no test summary in $bundle" 6
    xcrun xcresulttool get test-results tests --path "$bundle" > "$OP_RESULTS_DIR/$label.tests.json" 2> /dev/null \
        || die "no test list in $bundle" 6
    total=$(plutil -extract totalTestCount raw -o - "$json" 2> /dev/null || echo 0)
    passed=$(plutil -extract passedTests raw -o - "$json" 2> /dev/null || echo 0)
    failed=$(plutil -extract failedTests raw -o - "$json" 2> /dev/null || echo 0)
    skipped=$(plutil -extract skippedTests raw -o - "$json" 2> /dev/null || echo 0)
    echo "$label: total $total, passed $passed, failed $failed, skipped $skipped" | tee -a "$OP_RESULTS_DIR/summary.txt"
    while read -r name; do
        [[ -n $name ]] && echo "$label: skipped $name" | tee -a "$OP_RESULTS_DIR/summary.txt"
    done < <(skipped_tests "$OP_RESULTS_DIR/$label.tests.json")
    [[ $total -gt 0 && $failed -eq 0 ]] || return 1
    [[ $where == simulator || $skipped -eq 0 ]]
}
