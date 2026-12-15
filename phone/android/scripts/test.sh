#!/usr/bin/env bash
# The Android app's checks:
#
#   phone/android/scripts/test.sh [--lint-only] [--unit-only] [--device] [--apk-only]
#
# Default (any host, Linux included): ktlint, Android Lint, then the JVM unit tests of the app and of the core
# (`:core`, against the host build of the Rust core) and the screen states against their references. --device adds the instrumented tests of both (Compose UI tests
# and the core's bindings tests on the Gradle managed device `pixel6api36`, stub mode): those need an
# emulator, so they run on the Mac build host through scripts/dev/mac_build.sh (the Linux host has no KVM). The managed
# device is removed afterwards (`cleanManagedDevices`).
# Results: $OP_RESULTS_DIR/summary.txt (counts per group).
#   --lint-only   ktlint and Android Lint, no tests
#   --unit-only   no instrumented tests (the default; named for symmetry with the iOS script)
#   --device      the instrumented tests too
#   --apk-only    no checks: build the debug APK for a phone (build_apk.sh), so the build host's one sanctioned
#                 command can make it; the file comes back in the results folder as cropwright-debug.apk
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

LINT_ONLY=0 DEVICE=0 APK_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --lint-only) LINT_ONLY=1 ;;
        --unit-only) DEVICE=0 ;;
        --device) DEVICE=1 ;;
        --apk-only) APK_ONLY=1 ;;
        -h | --help)
            sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) die "unknown argument: $arg" 2 ;;
    esac
done
: > "$OP_RESULTS_DIR/summary.txt"
if [[ $APK_ONLY == 1 ]]; then
    exec "$ANDROID_DIR/scripts/build_apk.sh"
fi
ensure_core

say "lint"
gradle ktlintCheck :app:lintDebug
echo "ktlint and Android Lint: clean" | tee -a "$OP_RESULTS_DIR/summary.txt"
[[ $LINT_ONLY == 1 ]] && exit 0

# The JVM tests open the real core against its stub server: they load the Linux build through JNA.
say "core for this host"
"$ANDROID_DIR/scripts/build_core.sh" --host --debug

say "unit tests"
gradle :app:testDebugUnitTest :core:testDebugUnitTest
summarise unit "$ANDROID_DIR/app/build/test-results/testDebugUnitTest"
summarise core-unit "$ANDROID_DIR/core/build/test-results/testDebugUnitTest"

# The screen states against their committed references (the AGP test-suite task of suite `screenshotTest`, target
# Default, variant debug; it renders on the JVM with Layoutlib, no emulator). A picture that differs, or a preview with no
# reference, fails the task; `scripts/screens.sh` rewrites the references after a change of look meant to be.
# https://developer.android.com/studio/preview/compose-screenshot-testing-with-testsuites
say "screenshot tests"
gradle :app:testDebugScreenshotTestDefaultTestSuite
# The suite task writes its JUnit XML under intermediates (its test-results folder holds only Gradle's binary results).
summarise screenshots "$ANDROID_DIR/app/build/intermediates/debug/testDebugScreenshotTestDefaultTestSuite/results"

if [[ $DEVICE == 1 ]]; then
    trap 'gradle cleanManagedDevices >/dev/null 2>&1 || true' EXIT
    say "instrumented tests"
    gradle :app:pixel6api36DebugAndroidTest :core:pixel6api36DebugAndroidTest
    summarise instrumented "$ANDROID_DIR/app/build/outputs/androidTest-results/managedDevice/debug/pixel6api36"
    summarise core-instrumented "$ANDROID_DIR/core/build/outputs/androidTest-results/managedDevice/debug/pixel6api36"
fi
