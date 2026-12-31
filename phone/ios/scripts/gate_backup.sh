#!/usr/bin/env bash
# The backup gate row on a simulator (chapter 16; run by the coordinator at the gate on the Mac, never by a lane
# and never through scripts/dev/mac_build.sh):
#
#   phone/ios/scripts/gate_backup.sh prepare --stack <compose project>
#   phone/ios/scripts/gate_backup.sh run --stack <compose project> --photos <folder> --device <device id>
#                                        [--run-seconds <n>]
#   phone/ios/scripts/gate_backup.sh clean --stack <compose project>
#
# prepare  builds the app (the core, the project, a simulator build), makes a simulator named
#          "$OP_SIM_PREFIX-gate-<stack>", installs the app and stops: sign the app in to the stack by hand once
#          (the system browser's sign-in cannot be scripted), choose the library, allow full photo access.
# run      refuses unless the app holds a library (it was signed in); adds every photo and video of --photos to
#          the simulator's library with `xcrun simctl addmedia` (a NAME.jpg/.heic beside a NAME.mov is added as
#          one Live Photo); launches the app, lets it back up for --run-seconds (default 300), terminates it,
#          three times (each relaunch must go on from what the core recorded); then writes the asset list
#          EK16's compare row reads (scripts/bench/phone_eval.py --row compare --assets <file> --device <id>):
#          {"device": <--device, as the stack's Phones page shows it>, "assets": [{ref, role, of, file, sha256, favourite, albums}]}, one entry per added
#          file, a Live Photo's clip as role "motion" of its still. Output: $OP_RESULTS_DIR/gate_backup/.
# clean    shuts down and deletes the gate simulator.
#
# The background-task launch cannot be simulated on a simulator (Apple's debugger commands work only on a device);
# that row is a device row of the gate log.
# Environment as test.sh (lib.sh): OP_DERIVED_DATA, OP_RESULTS_DIR, OP_SIM_PREFIX.
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

usage() {
    sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
}

COMMAND=${1:-}
[[ -n $COMMAND ]] || {
    usage
    exit 2
}
shift
STACK="" PHOTOS="" DEVICE="" RUN_SECONDS=300
while [[ $# -gt 0 ]]; do
    case "$1" in
        --stack)
            STACK=${2:?--stack needs a compose project name}
            shift
            ;;
        --photos)
            PHOTOS=${2:?--photos needs a folder}
            shift
            ;;
        --device)
            DEVICE=${2:?--device needs the device id}
            shift
            ;;
        --run-seconds)
            RUN_SECONDS=${2:?--run-seconds needs a number}
            shift
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *) die "unknown argument: $1" 2 ;;
    esac
    shift
done
[[ -n $STACK ]] || die "--stack is required" 2
[[ $RUN_SECONDS =~ ^[0-9]+$ && $RUN_SECONDS -le 1800 ]] || die "--run-seconds is a number up to 1800" 2
require_mac

BUNDLE_ID=io.github.davidamacey.cropwright
SIM_NAME="$OP_SIM_PREFIX-gate-$STACK"
OUT="$OP_RESULTS_DIR/gate_backup"
mkdir -p "$OUT"

gate_udid() {
    xcrun simctl list devices | grep -F "$SIM_NAME (" | head -1 | sed -E 's/.*\(([0-9A-F-]{36})\).*/\1/'
}

prepare() {
    build_core
    generate_project
    say "build"
    xcodebuild build -project "$IOS_DIR/Cropwright.xcodeproj" -scheme Cropwright \
        -destination "generic/platform=iOS Simulator" -derivedDataPath "$OP_DERIVED_DATA" > "$OUT/build.log" 2>&1 \
        || {
            tail -30 "$OUT/build.log"
            die "the build failed" 7
        }
    local udid app
    udid=$(gate_udid)
    if [[ -z $udid ]]; then
        udid=$(xcrun simctl create "$SIM_NAME" "$(device_type_id "iPhone 17")" "$(runtime_id "$(device_type_id "iPhone 17")")")
    fi
    xcrun simctl boot "$udid" > /dev/null 2>&1 || true
    xcrun simctl bootstatus "$udid" -b > /dev/null
    app=$(find "$OP_DERIVED_DATA/Build/Products" -maxdepth 2 -name Cropwright.app -path '*iphonesimulator*' | head -1)
    [[ -n $app ]] || die "no simulator build of Cropwright.app under $OP_DERIVED_DATA" 7
    xcrun simctl install "$udid" "$app"
    say "prepared $SIM_NAME ($udid): open it in Simulator, sign in to $STACK, choose the library, allow full access"
}

# The library slug the signed-in app stored (empty when it was never signed in).
stored_library() {
    local container plist
    container=$(xcrun simctl get_app_container "$1" "$BUNDLE_ID" data 2> /dev/null) || return 0
    plist="$container/Library/Preferences/$BUNDLE_ID.plist"
    [[ -f $plist ]] || return 0
    plutil -extract library_slug raw -o - "$plist" 2> /dev/null || true
}

add_media() { # <udid>: every photo and video of $PHOTOS; a still with a same-named .mov is one Live Photo
    local udid=$1 file base clip
    while IFS= read -r -d '' file; do
        base=${file%.*}
        case "${file##*.}" in
            mov | MOV) [[ -e $base.jpg || -e $base.JPG || -e $base.heic || -e $base.HEIC ]] && continue ;;
        esac
        clip=""
        for candidate in "$base.mov" "$base.MOV"; do
            [[ $file != "$candidate" && -e $candidate ]] && clip=$candidate
        done
        if [[ -n $clip ]]; then
            xcrun simctl addmedia "$udid" "$file" "$clip"
        else
            xcrun simctl addmedia "$udid" "$file"
        fi
    done < <(find "$PHOTOS" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.heic' \
        -o -iname '*.png' -o -iname '*.mov' -o -iname '*.mp4' \) -print0 | sort -z)
}

write_assets() { # <device id>: the asset list of the added files
    python3 - "$PHOTOS" "$1" "$OUT/assets.json" << 'PY'
import hashlib, json, pathlib, sys
folder, device, out = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()
stills = {'.jpg', '.jpeg', '.heic', '.png'}
files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in stills | {'.mov', '.mp4'})
names = {p.stem for p in files if p.suffix.lower() in stills}
assets = []
for p in files:
    clip = p.suffix.lower() == '.mov' and p.stem in names
    entry = {'ref': ('motion:' if clip else 'original:') + p.stem, 'role': 'motion' if clip else 'original',
             'file': str(p), 'sha256': digest(p), 'favourite': False, 'albums': []}
    if clip:
        entry['of'] = 'original:' + p.stem
    assets.append(entry)
out.write_text(json.dumps({'device': device, 'assets': assets}, indent=2))
print(f'{len(assets)} assets -> {out}')
PY
}

run() {
    [[ -d $PHOTOS ]] || die "--photos must be a folder" 2
    [[ -n $DEVICE ]] || die "--device is required (the device id on the stack's Phones page)" 2
    local udid round
    udid=$(gate_udid)
    [[ -n $udid ]] || die "no simulator $SIM_NAME: run prepare first" 4
    [[ -n $(stored_library "$udid") ]] || die "the app on $SIM_NAME is not signed in: sign it in by hand (see prepare)" 4
    say "add media"
    add_media "$udid"
    for round in 1 2 3; do
        say "run $round of 3 ($RUN_SECONDS s)"
        xcrun simctl launch --terminate-running-process "$udid" "$BUNDLE_ID" > "$OUT/launch-$round.log"
        sleep "$RUN_SECONDS"
        xcrun simctl terminate "$udid" "$BUNDLE_ID" || true
    done
    write_assets "$DEVICE"
    say "now: scripts/bench/phone_eval.py --row compare --assets $OUT/assets.json --device $DEVICE"
}

clean() {
    local udid
    udid=$(gate_udid)
    [[ -n $udid ]] || return 0
    xcrun simctl shutdown "$udid" > /dev/null 2>&1 || true
    xcrun simctl delete "$udid"
}

case "$COMMAND" in
    prepare) prepare ;;
    run) run ;;
    clean) clean ;;
    -h | --help) usage ;;
    *) die "unknown command: $COMMAND" 2 ;;
esac
