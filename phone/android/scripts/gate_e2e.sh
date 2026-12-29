#!/usr/bin/env bash
# The Android app end to end on an emulator, against a real server (phone/e2e/android_gate.py holds the steps):
# pairing, a first backup with kills and a network loss, a large film, motion photos, edits, the counts against the
# server, albums and favorites, offline browsing, deletes both ways, free up space, change library, forget and
# reconnect, sign out, and the upgrade from the last release's app. No step needs a person.
#
#   phone/android/scripts/gate_e2e.sh --account DIR --seed DIR --old DIR [--reverse PORT]...
#
#   --account  a folder with account.json ({"base_url", "email", "password", "ca"}) of a TEST server's owner and the
#              CA file it names; the run makes three new libraries there
#   --seed     the photos: first/, edited/, later/, upgrade/, upgrade_later/, each with <folder>/<file>. A file's
#              modification time is the time the photo was taken, as a camera leaves it: Android takes no other
#              file's date of capture for true, and the app then counts its age from the day it came to the phone
#   --old      app.apk and test.apk, the debug builds of the last release with this tree's PairingGateTest
#              (scripts/build_old.sh makes them)
#   --reverse  a port of this computer that the emulator reaches as its own localhost (adb reverse), for a server
#              the account names as https://localhost:PORT
# This tree's app is built here; all four are signed with a key made for the run, so the upgrade installs over the old app.
# Runs on the Mac build host (an arm64 emulator) through scripts/dev/mac_build.sh, the folders as --input. The emulator
# is made for the run and removed. Results: $OP_RESULTS_DIR/steps.json, the screens in shots/, and summary.txt.
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

ACCOUNT="" SEED="" OLD=""
REVERSE=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --account) ACCOUNT=${2:?--account needs a folder} && shift ;;
        --seed) SEED=${2:?--seed needs a folder} && shift ;;
        --old) OLD=${2:?--old needs a folder} && shift ;;
        --reverse) REVERSE+=(--reverse "${2:?--reverse needs a port}") && shift ;;
        -h | --help)
            sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) die "unknown argument: $1" 2 ;;
    esac
    shift
done
[[ -d $ACCOUNT && -d $SEED && -f $OLD/app.apk && -f $OLD/test.apk ]] || die "--account, --seed and --old must be folders (see --help)" 2

export PATH="$ANDROID_HOME/platform-tools:$ANDROID_HOME/emulator:$PATH"
IMAGE=$(cd "$ANDROID_HOME" && find system-images/android-36* -maxdepth 2 -name arm64-v8a -path '*google*' | sort | head -1)
[[ -n $IMAGE ]] || die "no arm64 system image of Android 16 under $ANDROID_HOME/system-images" 3
export ANDROID_USER_HOME=${ANDROID_USER_HOME:-$(mktemp -d "${TMPDIR:-/tmp}/android.XXXXXX")}
export ANDROID_AVD_HOME=$ANDROID_USER_HOME/avd
AVD=$ANDROID_AVD_HOME/gate.avd
BUILDS=$ANDROID_USER_HOME/builds
PORT=5584
SERIAL=emulator-$PORT
mkdir -p "$AVD"
printf 'avd.ini.encoding=UTF-8\npath=%s\n' "$AVD" > "$ANDROID_AVD_HOME/gate.ini"
cat > "$AVD/config.ini" << EOF
abi.type=arm64-v8a
hw.cpu.arch=arm64
hw.cpu.ncore=4
hw.ramSize=4096
hw.lcd.width=1080
hw.lcd.height=2400
hw.lcd.density=420
hw.keyboard=yes
hw.gpu.enabled=yes
disk.dataPartition.size=12G
image.sysdir.1=$IMAGE/
tag.id=$(basename "$(dirname "$IMAGE")")
EOF

EMULATOR=""
stop_emulator() {
    adb -s "$SERIAL" emu kill > /dev/null 2>&1 || true
    [[ -z $EMULATOR ]] || wait "$EMULATOR" 2> /dev/null || true
    rm -rf "$AVD" "$ANDROID_AVD_HOME/gate.ini"
}
trap stop_emulator EXIT

say "apps"
ensure_core
gradle :app:assembleDebug :app:assembleDebugAndroidTest
mkdir -p "$BUILDS/new" "$BUILDS/old"
APKS=$ANDROID_DIR/app/build/outputs/apk
KEY=$BUILDS/key.p12 SIGNER=("$ANDROID_HOME"/build-tools/*/apksigner)
keytool -genkeypair -keystore "$KEY" -storepass gate-only -alias gate -keyalg RSA -validity 30 -dname CN=gate 2> /dev/null
sign() { "${SIGNER[${#SIGNER[@]} - 1]}" sign --ks "$KEY" --ks-pass pass:gate-only --out "$2" "$1"; }
sign "$APKS"/debug/app-debug.apk "$BUILDS/new/app.apk"
sign "$APKS"/androidTest/debug/app-debug-androidTest.apk "$BUILDS/new/test.apk"
for apk in app test; do sign "$OLD/$apk.apk" "$BUILDS/old/$apk.apk"; done

say "emulator ($IMAGE)"
emulator -avd gate -port "$PORT" -no-window -no-audio -no-boot-anim -no-snapshot -gpu swiftshader_indirect \
    > "$OP_RESULTS_DIR/emulator.log" 2>&1 &
EMULATOR=$!
deadline=$((SECONDS + 420))
until [[ $(adb -s "$SERIAL" shell getprop sys.boot_completed 2> /dev/null | tr -d '\r') == 1 ]]; do
    kill -0 "$EMULATOR" 2> /dev/null || die "the emulator stopped: see emulator.log" 5
    ((SECONDS < deadline)) || die "the emulator did not start in time" 5
    sleep 3
done
for scale in window_animation_scale transition_animation_scale animator_duration_scale; do
    adb -s "$SERIAL" shell settings put global "$scale" 0
done
adb -s "$SERIAL" shell svc power stayon true
adb -s "$SERIAL" shell wm dismiss-keyguard

say "steps"
status=0
PYTHONDONTWRITEBYTECODE=1 python3 "$ANDROID_DIR/../e2e/android_gate.py" --serial "$SERIAL" --account "$ACCOUNT/account.json" \
    --seed "$SEED" --builds "$BUILDS" --out "$OP_RESULTS_DIR" ${REVERSE[@]+"${REVERSE[@]}"} | tee "$OP_RESULTS_DIR/summary.txt" || status=$?
exit "$status"
