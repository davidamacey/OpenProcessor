#!/usr/bin/env bash
# The Android backup gate: seeds an emulator (or a test phone) with a folder of photos, runs the app's backup against
# a server, hurts it, and exports the asset list the evaluation kit compares with the server
# (`scripts/bench/phone_eval.py --row compare --platform android --assets <out> --device <device_id>`).
# Run only by the coordinator at the gate; a lane never runs it.
#
#   phone/android/scripts/gate_backup.sh --stack op-ch17-gate --seed DIR --out FILE --library SLUG
#       [--serial emulator-5554] [--apk app-debug.apk] [--server-url https://host:4603] [--wait 900]
#
#   --stack      the compose project of the server under test (named in the output; nothing here touches docker)
#   --seed       a folder of folders: DIR/<folder>/<file>.{jpg,mp4,...} is pushed to /sdcard/DCIM/<folder>/; a file
#                DIR/<folder>/<file>.json may hold {"favourite": true, "motion": true, "edited_of": "<other file name>"}
#   --out        where the asset list is written ({"assets": [...], "run": {...}})
#   --library    the library slug the app is connected to (its run log is under that name)
#   --apk        a debug build to install first (the run log is read through `run-as`, which needs a debug build)
#   --server-url optional: checked for reachability from this host before the run
#   --wait       seconds to wait for each backup run (default 900)
#
# The app must already be connected to the server (the connect flow signs in through the browser and is done once by
# hand per emulator image; the app keeps it). The script then:
#   1. pushes the seed, has MediaStore scan it, grants the four photo permissions;
#   2. starts the app and presses "Back up now"; force-stops the app three times while it uploads, pressing the button
#      again each time (kills); switches the network off for 65 s once (upload_paused_seconds);
#   3. waits for the run to finish, lets the periodic WorkManager job run once (`cmd jobscheduler run`);
#   4. presses "Back up now" a second time with nothing new: the run log's bytes of that run are second_run_bytes;
#   5. writes the list: per original {ref, role, file, sha256, favourite, albums[, motion, edited_of]} and the run facts
#      {kills, upload_paused_seconds, second_run_bytes, periodic_runs, user_initiated_runs, media_access} read from the
#      app's run log (media_access: full or selected).
# `ref` is what the core sends the server: "<kind>:<SHA-256 of 'external_primary:<MediaStore id>'>" (the core's
# item_ref and the app's AssetRef).
set -euo pipefail

PKG=io.github.davidamacey.cropwright
STACK="" SEED="" OUT="" LIBRARY="" SERIAL="" APK="" SERVER_URL="" WAIT=900

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() {
    echo "error: $*" >&2
    exit "${2:-1}"
}

while (($#)); do
    case "$1" in
        --stack)
            STACK=${2:?}; shift
            ;;
        --seed)
            SEED=${2:?}; shift
            ;;
        --out)
            OUT=${2:?}; shift
            ;;
        --library)
            LIBRARY=${2:?}; shift
            ;;
        --serial)
            SERIAL=${2:?}; shift
            ;;
        --apk)
            APK=${2:?}; shift
            ;;
        --server-url)
            SERVER_URL=${2:?}; shift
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
[[ -n $STACK && -n $SEED && -n $OUT && -n $LIBRARY ]] || die "--stack, --seed, --out and --library are required" 2
[[ -d $SEED ]] || die "no seed folder: $SEED" 2

ADB=(adb)
[[ -n $SERIAL ]] && ADB=(adb -s "$SERIAL")
export ANDROID_HOME=${ANDROID_HOME:-$HOME/Android/Sdk}
export PATH="$ANDROID_HOME/platform-tools:$PATH"
command -v adb > /dev/null || die "adb is not installed (set ANDROID_HOME)" 3
WORK=$(mktemp -d "${TMPDIR:-/tmp}/gate_backup.XXXXXX")
trap 'rm -rf "$WORK"' EXIT

echo "== backup gate against stack $STACK (library $LIBRARY)"
if [[ -n $SERVER_URL ]]; then
    curl --silent --show-error --fail --max-time 10 --output /dev/null "$SERVER_URL/health" \
        || die "the server does not answer at $SERVER_URL" 4
fi
"${ADB[@]}" get-state > /dev/null || die "no device" 5
[[ -n $APK ]] && "${ADB[@]}" install -r -g "$APK" > /dev/null

# --- the seed: push, scan, permissions
echo "== seed"
"${ADB[@]}" shell rm -rf "/sdcard/DCIM/gate_seed"
while IFS= read -r -d '' file; do
    rel=${file#"$SEED"/}
    [[ $rel == *.json ]] && continue
    "${ADB[@]}" shell mkdir -p "/sdcard/DCIM/$(dirname "$rel")"
    "${ADB[@]}" push "$file" "/sdcard/DCIM/$rel" > /dev/null
done < <(find "$SEED" -type f -print0)
"${ADB[@]}" shell content call --uri content://media/ --method scan_volume --arg external_primary > /dev/null
for permission in READ_MEDIA_IMAGES READ_MEDIA_VIDEO READ_MEDIA_VISUAL_USER_SELECTED ACCESS_MEDIA_LOCATION POST_NOTIFICATIONS; do
    "${ADB[@]}" shell pm grant "$PKG" "android.permission.$permission" 2> /dev/null || true
done

# --- the UI: find a node by its text in a uiautomator dump and tap its centre
tap_text() {
    "${ADB[@]}" shell uiautomator dump /sdcard/gate_ui.xml > /dev/null
    "${ADB[@]}" pull /sdcard/gate_ui.xml "$WORK/ui.xml" > /dev/null
    local point
    point=$(python3 -I - "$WORK/ui.xml" "$1" << 'PY'
import re, sys, xml.etree.ElementTree as ET
for node in ET.parse(sys.argv[1]).iter("node"):
    if node.get("text") == sys.argv[2] and node.get("enabled") == "true":
        l, t, r, b = map(int, re.findall(r"\d+", node.get("bounds")))
        print((l + r) // 2, (t + b) // 2)
        break
PY
    )
    [[ -n $point ]] || return 1
    # shellcheck disable=SC2086
    "${ADB[@]}" shell input tap $point
}
start_app() { "${ADB[@]}" shell am start -n "$PKG/.MainActivity" > /dev/null; }
run_log() { "${ADB[@]}" exec-out run-as "$PKG" cat "files/cropwright/$LIBRARY/run_log.json" 2> /dev/null || echo '{}'; }
field() { python3 -I -c 'import json,sys; print(json.load(sys.stdin).get(sys.argv[1], 0))' "$1"; }
wait_for_run() { # <user_initiated_runs before>
    local deadline=$((SECONDS + WAIT))
    while ((SECONDS < deadline)); do
        (($(run_log | field user_initiated_runs) > $1)) && return 0
        sleep 5
    done
    die "the backup run did not finish within ${WAIT}s" 6
}
press_back_up_now() {
    start_app
    sleep 3
    tap_text "Back up now" || die "no enabled 'Back up now' button on screen (is the app connected and allowed?)" 7
}

# --- the run: three kills and a network pause, then to the end
echo "== run"
before=$(run_log | field user_initiated_runs)
kills=0
press_back_up_now
for _ in 1 2 3; do
    sleep 20
    "${ADB[@]}" shell am force-stop "$PKG"
    kills=$((kills + 1))
    press_back_up_now
done
"${ADB[@]}" shell svc wifi disable
sleep 65
"${ADB[@]}" shell svc wifi enable
wait_for_run "$before"

echo "== periodic job"
job=$("${ADB[@]}" shell dumpsys jobscheduler | python3 -I -c '
import re, sys
for line in sys.stdin:
    m = re.search(r"JOB #\w+/(\d+):.*io\.github\.davidamacey\.cropwright/androidx\.work\.impl\.background\.systemjob\.SystemJobService", line)
    if m:
        print(m.group(1))
        break
')
[[ -n $job ]] && "${ADB[@]}" shell cmd jobscheduler run -f "$PKG" "$job" > /dev/null
sleep 30

echo "== second run, nothing new"
before=$(run_log | field user_initiated_runs)
press_back_up_now
wait_for_run "$before"
log=$(run_log)
second=$(field last_run_bytes <<< "$log")
periodic=$(field periodic_runs <<< "$log")
user=$(field user_initiated_runs <<< "$log")
access=$(field media_access <<< "$log")

# --- the asset list
echo "== export"
"${ADB[@]}" shell content query --uri content://media/external/images/media --projection _id:_display_name:relative_path > "$WORK/images.txt"
"${ADB[@]}" shell content query --uri content://media/external/video/media --projection _id:_display_name:relative_path > "$WORK/videos.txt"
python3 -I - "$SEED" "$WORK/images.txt" "$WORK/videos.txt" "$OUT" "$kills" 65 "$second" "$periodic" "$user" "$access" << 'PY'
import hashlib, json, pathlib, re, sys

seed, images, videos, out = (pathlib.Path(p) for p in sys.argv[1:5])
kills, paused, second, periodic, user = (int(v) for v in sys.argv[5:10])
access = "selected" if sys.argv[10] == "partial" else sys.argv[10]


def rows(path, kind):
    for line in path.read_text().splitlines():
        found = dict(re.findall(r"(\w+)=([^,]*)", line))
        if "_id" in found:
            yield kind, found["_id"], found.get("_display_name", ""), found.get("relative_path", "")


assets, by_name = [], {}
for kind, media_id, name, folder in [*rows(images, "photo"), *rows(videos, "video")]:
    files = list(seed.rglob(name))
    if not files:
        continue
    file = files[0]
    meta = {}
    sidecar = file.with_suffix(".json")
    if sidecar.exists():
        meta = json.loads(sidecar.read_text())
    local_ref = hashlib.sha256(f"external_primary:{media_id}".encode()).hexdigest()
    asset = {
        "ref": f"{kind}:{local_ref}",
        "role": "original",
        "file": str(file),
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "favourite": bool(meta.get("favourite")),
        "albums": [folder.strip("/").rsplit("/", 1)[-1]] if folder.strip("/") else [],
    }
    if meta.get("motion"):
        asset["motion"] = True
    if meta.get("edited_of"):
        asset["edited_of_name"] = meta["edited_of"]
    by_name[name] = asset
    assets.append(asset)
for asset in assets:
    original = by_name.get(asset.pop("edited_of_name", ""))
    if original:
        asset["edited_of"] = original["ref"]
run = {
    "kills": kills,
    "upload_paused_seconds": paused,
    "second_run_bytes": second,
    "periodic_runs": periodic,
    "user_initiated_runs": user,
    "media_access": access,
}
out.write_text(json.dumps({"assets": assets, "run": run}, indent=2))
print(f"{len(assets)} assets, run {run}")
PY
echo "== done: $OUT"
