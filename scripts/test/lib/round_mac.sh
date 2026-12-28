# shellcheck shell=bash
# shellcheck disable=SC2034  # the globals are read by round.sh and the other libraries
# The Mac track of scripts/test/round.sh (plan 20 section 5.2): the iOS and Android checks run on the Mac build
# host through scripts/dev/mac_build.sh, one run at a time (the script claims ~/op-build/<name> and cleans the Mac up
# afterwards). Results come back into <out>/<tier>.d/; the iOS simulator results are converted to JUnit by
# junit_from_xcresult.py (the tests JSON test.sh writes for every group), the Gradle result files
# are merged.

# _mac TIER_NAME TIMEOUT_S SCRIPT [args...]: the script on the Mac, its results into <out>/<tier>.d/. The words of
# MAC_OPTS (for example --input NAME=DIR) go to mac_build.sh itself, before the run name.
MAC_OPTS=()
_mac() {
    local name=$1 timeout_s=$2
    shift 2
    stepn mac-build "$timeout_s" scripts/dev/mac_build.sh --host "$MAC_HOST" --timeout "$timeout_s" --results "$OUT/$CUR_TIER.d" "${MAC_OPTS[@]}" "$name" "$@"
}

# _ios_junit FILE: every <group>.tests.json the run brought back into <out>/<tier>.d/ converted on its own
# (junit_from_xcresult.py takes one document), then merged into the tier's FILE. A conversion that fails, or a
# run that brought no tests JSON back, fails the tier: an iOS tier never passes without its measured tests.
_ios_junit() {
    [[ $DRY == 1 ]] && return 0
    local json xml
    local -a files=()
    for json in "$OUT/$CUR_TIER.d"/*.tests.json; do
        [[ -e $json ]] || continue
        xml=${json%.tests.json}.junit.xml
        stepn "junit-$(basename "${json%.tests.json}")" 300 "$PY" scripts/dev/junit_from_xcresult.py "$json" -o "$xml"
        [[ -s $xml ]] && files+=("$xml")
    done
    if ((${#files[@]} == 0)); then
        stepn junit-none 10 bash -c 'echo "no <group>.tests.json came back from the Mac" >&2; exit 1'
        return 0
    fi
    stepn junit-merge 300 "$PY" scripts/test/lib/round_junit.py --out "$OUT/$1" --suite "$CUR_TIER" --merge "${files[@]}"
}

tier_ios_unit_ui() {
    _mac r3-ios-unit 7200 phone/ios/scripts/test.sh --skip-screens
    _ios_junit "$(tier_get ios-unit-ui junit)"
}

# The screens as PNG files, compared with the reference pictures (compare_screens.py reads the folder named by
# OP_PHONE_REFS_IOS and checks it against the committed phone/ios/screens/reference.sha256 first).
tier_ios_screens() {
    _mac r3-ios-screens 7200 phone/ios/scripts/test.sh --screens-only
    step compare 1800 "$PY" scripts/dev/compare_screens.py --run "$OUT/ios-screens.d/screens/iPhone-17" \
        --references-root "$(input_value OP_PHONE_REFS_IOS)"
    _ios_junit "$(tier_get ios-screens junit)"
}

# The phone is cabled to the Mac, unlocked, Developer Mode on; the Release app is put back on it afterwards.
tier_ios_device() {
    if [[ $DRY != 1 && (-z $DEVICE_UDID || -z $TEAM_ID) ]]; then
        echo "NOT RUN: --device-udid and --team are needed" >> "$OUT/$CUR_TIER.log"
        TIER_RC=4
        return 0
    fi
    _mac r3-ios-device 7200 phone/ios/scripts/test.sh --device-udid "${DEVICE_UDID:-<udid>}" --team "${TEAM_ID:-<team>}"
    _ios_junit "$(tier_get ios-device junit)"
    stepn reinstall-release 3600 scripts/dev/mac_build.sh --host "$MAC_HOST" --results "$OUT/ios-install.d" r3-ios-install \
        phone/ios/scripts/install_device.sh --device-udid "${DEVICE_UDID:-<udid>}" --team "${TEAM_ID:-<team>}"
}

# Gradle writes <module>/build/test-results/<task>/*.xml (https://docs.gradle.org/current/userguide/java_testing.html#test_reporting);
# the ones that came back are merged into the tier's file.
_gradle_junit() {
    [[ $DRY == 1 ]] && return 0
    local -a files
    mapfile -t files < <(find "$OUT/$CUR_TIER.d" -type f -path '*/test-results/*.xml' | LC_ALL=C sort)
    if ((${#files[@]} == 0)); then
        stepn junit-none 10 bash -c 'echo "no test result file came back from the Mac" >&2; exit 1'
        return 0
    fi
    stepn junit-merge 300 "$PY" scripts/test/lib/round_junit.py --out "$OUT/$1" --suite "$CUR_TIER" --merge "${files[@]}"
}

tier_android_unit_core_device() {
    _mac r3-android 7200 phone/android/scripts/test.sh --device --skip-screens
    _gradle_junit "$(tier_get android-unit-core-device junit)"
}

# The references are the input OP_PHONE_REFS_ANDROID (the folder the paths of screens_reference.sha256 start from). The Mac
# has no copy of it, so mac_build.sh ships it as the named input android_refs; the command runs from <scratch>/src and
# finds it at ../inputs/android_refs. test.sh checks it against screens_reference.sha256 before the screenshot task.
tier_android_screens() {
    MAC_OPTS=(--input "android_refs=$(input_value OP_PHONE_REFS_ANDROID)")
    _mac r3-android-screens 7200 phone/android/scripts/test.sh --screens-only --references ../inputs/android_refs
    MAC_OPTS=()
    _gradle_junit "$(tier_get android-screens junit)"
}

track_mac() {
    tier_run ios-unit-ui
    tier_run ios-screens
    tier_run ios-device
    tier_run android-unit-core-device
    tier_run android-screens
}
