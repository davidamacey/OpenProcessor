#!/usr/bin/env bash
# The Android free-up-space and delete-sync gate: drives the app on an emulator (or a test phone) that has already
# backed up a seed (gate_backup.sh) and writes the facts the coordinator compares with the server. Run only by the
# coordinator at the gate; a lane never runs it, and nothing here touches docker or the server directly.
#
#   phone/android/scripts/gate_space.sh free-up|delete-up --library SLUG --out FILE [--serial emulator-5554]
#       [--apk app-debug.apk] [--names a.jpg,b.jpg] [--wait 300]
#
#   free-up      Settings: "Free up space after" 0 days; Backup > Free up space; reads the offered count and size, taps
#                "Free up", the app's confirmation and the system's own question ("Allow"), waits for "Space freed".
#                Out: {"offered": N, "offered_text": "...", "after": [<ref of every photo still on the phone>]}.
#                The kit then checks that every offered photo was proved on the server and that nothing else went.
#   delete-up    --names: files under /sdcard/DCIM that are removed from the phone (and the media store scanned);
#                "Back up now" lets the core see the deletion; Deleting: the switch "Deleting here deletes in the
#                library" is turned on, "Move N photos to the library's trash" and its confirmation are tapped, then
#                "Undo" once and the move again. Out: {"offered_text": "...", "moved_text": "...", "restored_text": "..."}.
#
# The app must be connected and have backed up the seed. `ref` is "<kind>:<SHA-256 of 'external_primary:<id>'>" as in
# gate_backup.sh.
set -euo pipefail

PKG=io.github.davidamacey.cropwright
MODE="" LIBRARY="" OUT="" SERIAL="" APK="" NAMES="" WAIT=300

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() {
    echo "error: $*" >&2
    exit "${2:-1}"
}

while (($#)); do
    case "$1" in
        free-up | delete-up) MODE=$1 ;;
        --library)
            LIBRARY=${2:?}; shift
            ;;
        --out)
            OUT=${2:?}; shift
            ;;
        --serial)
            SERIAL=${2:?}; shift
            ;;
        --apk)
            APK=${2:?}; shift
            ;;
        --names)
            NAMES=${2:?}; shift
            ;;
        --wait)
            WAIT=${2:?}; shift
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *) die "unknown argument: $1" 2 ;;
    esac
    shift
done
[[ -n $MODE && -n $LIBRARY && -n $OUT ]] || die "a mode, --library and --out are required" 2
[[ $MODE != delete-up || -n $NAMES ]] || die "delete-up needs --names" 2

ADB=(adb)
[[ -n $SERIAL ]] && ADB=(adb -s "$SERIAL")
export ANDROID_HOME=${ANDROID_HOME:-$HOME/Android/Sdk}
export PATH="$ANDROID_HOME/platform-tools:$PATH"
command -v adb > /dev/null || die "adb is not installed (set ANDROID_HOME)" 3
WORK=$(mktemp -d "${TMPDIR:-/tmp}/gate_space.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
"${ADB[@]}" get-state > /dev/null || die "no device" 5
[[ -n $APK ]] && "${ADB[@]}" install -r -g "$APK" > /dev/null

# --- the UI: find a node whose whole text matches a regular expression and tap its centre (the last match with
# "last", for a dialog's button that repeats the text of a button behind it)
dump() {
    "${ADB[@]}" shell uiautomator dump /sdcard/gate_ui.xml > /dev/null
    "${ADB[@]}" pull /sdcard/gate_ui.xml "$WORK/ui.xml" > /dev/null
}
find_text() { # <regex> [last]: prints "<text>|<cx> <cy>" of the first (or last) enabled match
    python3 -I - "$WORK/ui.xml" "$1" "${2:-first}" << 'PY'
import re, sys, xml.etree.ElementTree as ET
found = []
for node in ET.parse(sys.argv[1]).iter("node"):
    text = node.get("text") or ""
    if re.fullmatch(sys.argv[2], text) and node.get("enabled") == "true":
        l, t, r, b = map(int, re.findall(r"\d+", node.get("bounds")))
        found.append(f"{text}|{(l + r) // 2} {(t + b) // 2}")
if found:
    print(found[-1] if sys.argv[3] == "last" else found[0])
PY
}
tap_text() { # <regex> [last]
    dump
    local found
    found=$(find_text "$1" "${2:-first}")
    [[ -n $found ]] || return 1
    # shellcheck disable=SC2086
    "${ADB[@]}" shell input tap ${found#*|}
}
wait_text() { # <text or prefix*>: prints the matched text
    local deadline=$((SECONDS + WAIT)) found
    while ((SECONDS < deadline)); do
        dump
        found=$(find_text "$1")
        [[ -n $found ]] && {
            echo "${found%|*}"; return 0
        }
        sleep 3
    done
    die "'$1' did not appear within ${WAIT}s" 6
}
start_app() {
    "${ADB[@]}" shell am start -n "$PKG/.MainActivity" > /dev/null
    sleep 3
}
open_backup_tab() {
    start_app
    tap_text "Backup" || die "no Backup tab (is the app connected?)" 7
    sleep 1
}

for permission in READ_MEDIA_IMAGES READ_MEDIA_VIDEO READ_MEDIA_VISUAL_USER_SELECTED ACCESS_MEDIA_LOCATION POST_NOTIFICATIONS; do
    "${ADB[@]}" shell pm grant "$PKG" "android.permission.$permission" 2> /dev/null || true
done

refs_on_phone() {
    {
        "${ADB[@]}" shell content query --uri content://media/external/images/media --projection _id
        "${ADB[@]}" shell content query --uri content://media/external/video/media --projection _id
    } > "$WORK/ids.txt"
    python3 -I - "$WORK/ids.txt" << 'PY'
import hashlib, json, re, sys
refs = []
for line in open(sys.argv[1]).read().splitlines():
    found = re.search(r"_id=(\d+)", line)
    if found:
        refs.append(hashlib.sha256(f"external_primary:{found.group(1)}".encode()).hexdigest())
print(json.dumps(sorted(refs)))
PY
}

case $MODE in
    free-up)
        echo "== 0 days"
        start_app
        tap_text "Settings" || die "no Settings tab" 7
        tap_text "Free up space after" || die "no 'Free up space after' row" 7
        tap_text "0 days" || die "no '0 days' choice" 7
        echo "== free up space"
        open_backup_tab
        tap_text "Free up space" || die "no 'Free up space' row" 7
        wait_text "Free up [0-9].*" > "$WORK/button.txt"
        offered_text=$(cat "$WORK/button.txt")
        dump
        count=$(python3 -I - "$WORK/ui.xml" << 'PY'
import sys, xml.etree.ElementTree as ET
texts = [n.get("text") for n in ET.parse(sys.argv[1]).iter("node") if n.get("text")]
i = texts.index("Photos") if "Photos" in texts else -1
print(texts[i + 1] if i >= 0 and i + 1 < len(texts) else 0)
PY
        )
        tap_text "Free up [0-9].*"
        wait_text "Delete [0-9]+ photos?" > /dev/null
        tap_text "Delete [0-9]+ photos?" last || die "no confirmation button" 7
        wait_text "Allow" > /dev/null
        tap_text "Allow" || die "no system 'Allow' button" 7
        wait_text "Space freed" > /dev/null
        python3 -I - "$OUT" "$count" "$offered_text" "$(refs_on_phone)" << 'PY'
import json, sys
out, count, text, after = sys.argv[1:5]
json.dump({"offered": int(count), "offered_text": text, "after": json.loads(after)}, open(out, "w"), indent=2)
PY
        ;;
    delete-up)
        echo "== delete on the phone: $NAMES"
        IFS=, read -ra files <<< "$NAMES"
        for name in "${files[@]}"; do
            "${ADB[@]}" shell "find /sdcard/DCIM -name '$name' -delete"
        done
        "${ADB[@]}" shell content call --uri content://media/ --method scan_volume --arg external_primary > /dev/null
        open_backup_tab
        tap_text "Back up now" || die "no enabled 'Back up now' button" 7
        sleep 30
        tap_text "Deleting" || die "no 'Deleting' row" 7
        tap_text "Deleting here deletes in the library" || die "no switch" 7
        offered=$(wait_text "Move [0-9]+ photos? to the library's trash")
        tap_text "Move [0-9]+ photos? to the library's trash"
        wait_text "Move th[a-z]+ [0-9]+ photos? to the server's trash too\\?" > /dev/null
        tap_text "Move [0-9]+ photos? to the library's trash" last
        moved=$(wait_text "Moved .*")
        tap_text "Undo" || die "no Undo button" 7
        restored=$(wait_text "Restored .*")
        python3 -I - "$OUT" "$offered" "$moved" "$restored" << 'PY'
import json, sys
out, offered, moved, restored = sys.argv[1:5]
json.dump({"offered_text": offered, "moved_text": moved, "restored_text": restored}, open(out, "w"), indent=2)
PY
        ;;
esac
echo "== done: $OUT"
