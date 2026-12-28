#!/usr/bin/env bash
# The iPhone app end to end on a simulator, against a real server (phone/e2e/ios_gate.py holds the steps): pairing, a
# first backup with kills and a server loss, Live Photos, playing them, a new photo, an edit, the counts against the server, albums and favorites,
# offline browsing, deletes both ways, free up space, change library, forget and connect again, sign out, the
# upgrade from the last release's app, and access to chosen photos only. No step needs a person.
#
#   phone/ios/scripts/gate_e2e.sh --account DIR --seed DIR [--old DIR]
#
#   --account  a folder with account.json ({"base_url", "email", "password", "ca"}) of a TEST server's owner and the
#              CA file it names; the run makes three new libraries there
#   --seed     the photos: ios_first/ and upgrade_later/ (a NAME.jpg beside a NAME.mov is one Live Photo). ios_first/ needs
#              at least 13 photos named IMG_* (fewer are refused at the start), a Live Photo, CLIP_1.mp4 (a few seconds of moving picture) and a film of about 0.9 GB: the server is taken
#              away while files are sent, and a run where all of them were through by then fails. upgrade_later/ needs two
#              JPEG files, which the run also turns into HEIC (`sips`)
#   --old      the last release's source tree (phone/, its Rust workspace, contracts/): its app is built with this
#              tree's CropwrightGate and upgraded in the last step; without it that step fails
# Runs on the Mac build host through scripts/dev/mac_build.sh, the folders as --input. The run prints `GATE server down`
# and `GATE server up`: stop and start the test server on those lines (a simulator has no network switch of its own).
# Results: $OP_RESULTS_DIR/steps.json, one log per act, and summary.txt.
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

ACCOUNT="" SEED="" OLD=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --account) ACCOUNT=${2:?--account needs a folder} && shift ;;
        --seed) SEED=${2:?--seed needs a folder} && shift ;;
        --old) OLD=${2:?--old needs a folder} && shift ;;
        -h | --help)
            sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) die "unknown argument: $1" 2 ;;
    esac
    shift
done
[[ -d $ACCOUNT && -d $SEED ]] || die "--account and --seed must be folders" 2
require_mac

build_gate() { # <ios folder> <derived data>: the app and the gate's tests for a simulator
    say "build $1"
    (cd "$1" && xcodegen generate --spec project.yml --quiet)
    xcodebuild build-for-testing -project "$1/Cropwright.xcodeproj" -scheme CropwrightGate \
        -destination 'generic/platform=iOS Simulator' -derivedDataPath "$2" > "$OP_RESULTS_DIR/$(basename "$2").log" 2>&1 \
        || {
            grep -E 'error:' "$OP_RESULTS_DIR/$(basename "$2").log" | head -20
            die "the build of $1 failed" 7
        }
}

build_core
build_gate "$IOS_DIR" "$OP_DERIVED_DATA/gate"
OLD_ARGS=()
if [[ -n $OLD ]]; then
    OLD=$(cd "$OLD" && pwd)
    version=$(sed -nE 's/^ *MARKETING_VERSION: "(.*)"/\1/p' "$OLD/phone/ios/project.yml")
    cp -R "$IOS_DIR/CropwrightGate" "$OLD/phone/ios/"
    sed -E "s/^( *MARKETING_VERSION: ).*/\1\"$version\"/" "$IOS_DIR/project.yml" > "$OLD/phone/ios/project.yml"
    "$OLD/phone/ios/scripts/build_core.sh" --debug
    build_gate "$OLD/phone/ios" "$OP_DERIVED_DATA/gate_old"
    OLD_ARGS=(--old-products "$OP_DERIVED_DATA/gate_old/Build/Products")
fi

trap sims_remove EXIT
UDID=$(sim_create gate "iPhone 17")
say "steps"
status=0
PYTHONDONTWRITEBYTECODE=1 python3 "$IOS_DIR/../e2e/ios_gate.py" --udid "$UDID" --account "$ACCOUNT/account.json" --seed "$SEED" \
    --products "$OP_DERIVED_DATA/gate/Build/Products" --out "$OP_RESULTS_DIR" ${OLD_ARGS[@]+"${OLD_ARGS[@]}"} \
    | tee "$OP_RESULTS_DIR/summary.txt" || status=$?
exit "$status"
