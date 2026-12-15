#!/usr/bin/env bash
# Build the Android app as an APK a person installs on their own phone (docs/phone_device_testing.md).
#
#   phone/android/scripts/build_apk.sh [--dry-run]
#
# Builds the core for arm64-v8a (every phone made in the last years) and x86_64 (an emulator), then
# `gradle :app:assembleDebug` and copies the APK to $OP_RESULTS_DIR/cropwright-debug.apk (default
# phone/android/.results/). A debug build is signed by the Android Gradle plugin with the debug key
# (https://developer.android.com/studio/publish/app-signing#debug-mode), so it installs with `adb install`
# or by opening the file on the phone, and it is the build that trusts the certificate authority an install
# made for itself (app/src/main/res/xml/network_security_config.xml). Runs on the Linux host or the Mac;
# through scripts/dev/mac_build.sh the file comes back to .claude/tmp/mac_build-<name>/.
# Needs what test.sh needs: a JDK 21, the Android SDK and NDK (lib.sh), cargo-ndk and the Rust targets.
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

case "${1:-}" in
    "") ;;
    --dry-run)
        echo "would build the core, run gradle :app:assembleDebug and copy the APK to $OP_RESULTS_DIR"
        exit 0
        ;;
    -h | --help)
        sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
        exit 0
        ;;
    *) die "unknown argument: $1" 2 ;;
esac

ensure_core
say "assembleDebug"
gradle :app:assembleDebug
apk=$(ls "$ANDROID_DIR"/app/build/outputs/apk/debug/*.apk 2> /dev/null | head -1 || true)
[[ -n $apk ]] || die "gradle made no APK under app/build/outputs/apk/debug" 6
cp -- "$apk" "$OP_RESULTS_DIR/cropwright-debug.apk"
echo "APK: $OP_RESULTS_DIR/cropwright-debug.apk ($(wc -c < "$OP_RESULTS_DIR/cropwright-debug.apk") bytes)"
