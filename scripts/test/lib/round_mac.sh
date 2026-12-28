# shellcheck shell=bash
# shellcheck disable=SC2034  # the globals are read by round.sh and the other libraries
# The Mac track of scripts/test/round.sh (plan 20 section 5.2): the iOS and Android checks run on the Mac build
# host through scripts/dev/mac_build.sh, one run at a time (the script claims ~/op-build/<name> and cleans the Mac up
# afterwards). Results come back into <out>/<tier>.d/; the iOS simulator results are converted to JUnit by
# junit_from_xcresult.py (the tests JSON test.sh writes for every group), the Gradle result files
# are merged. The phone gates (ios-gate, android-gate) drive the apps against the round's fresh install, so they run in
# the inst-fresh track (round_install.sh), which may find the mac track still at work: the lock below gives the Mac to
# one of them at a time (flock(1)).

# How long a step waits for the Mac while the round's other track holds it.
MAC_WAIT_S=28800

# _mac TIER_NAME TIMEOUT_S SCRIPT [args...]: the script on the Mac, its results into <out>/<tier>.d/. The words of
# MAC_OPTS (for example --input NAME=DIR) go to mac_build.sh itself, before the run name.
MAC_OPTS=()
_mac() {
    local name=$1 timeout_s=$2
    shift 2
    stepn mac-build "$((timeout_s + MAC_WAIT_S))" flock -o -w "$MAC_WAIT_S" "$OUT/.mac.lock" \
        scripts/dev/mac_build.sh --host "$MAC_HOST" --timeout "$timeout_s" --results "$OUT/$CUR_TIER.d" "${MAC_OPTS[@]}" "$name" "$@"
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
    stepn reinstall-release "$((3600 + MAC_WAIT_S))" flock -o -w "$MAC_WAIT_S" "$OUT/.mac.lock" \
        scripts/dev/mac_build.sh --host "$MAC_HOST" --results "$OUT/ios-install.d" r3-ios-install \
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

# _phone_gate PLATFORM: the app of one phone against op-r3-inst (scripts/dev/phone_gate.py): the seed, the last
# release's apps, the owner's account, the run on the Mac, then one JUnit case per step of the gate. A step that fails
# leaves the ones after it out, but not the JUnit file (every step of the gate is then a failure) and not the removal of
# what was made (the seed holds a film of 0.9 GB, the account a password).
_phone_gate() {
    local platform=$1 work="$OUT/$CUR_TIER.work" results="$OUT/$CUR_TIER.d"
    local -a gate=("$PY" -m scripts.dev.phone_gate) turn=(flock -o -w "$MAC_WAIT_S" "$OUT/.mac.lock")
    stepn seed 1800 "${gate[@]}" seed --platform "$platform" --source data/samples/coco_va/images --out "$work/seed"
    ((TIER_RC != 0)) || stepn old "$((MAC_WAIT_S + 4800))" "${turn[@]}" "${gate[@]}" old --platform "$platform" \
        --cache "$MAIN_ROOT/.claude/cache/phone-gate" --out "$work/old" --host "$MAC_HOST" --timeout 3600
    ((TIER_RC != 0)) || stepn account 120 "${gate[@]}" account --install "$(INST_DIR fresh)" \
        --keys "$(keys_dir op-r3-inst)" --base-url "$(inst_cw_url)" --out "$work/account"
    ((TIER_RC != 0)) || stepn gate "$((MAC_WAIT_S + 12600))" "${turn[@]}" "${gate[@]}" run --platform "$platform" \
        --install "$(INST_DIR fresh)" --project op-r3-inst --seed "$work/seed" --account "$work/account" \
        --old "$work/old" --results "$results" --host "$MAC_HOST" --timeout 10800
    stepn junit 300 "${gate[@]}" junit --platform "$platform" --results "$results" --out "$OUT/$(tier_get "$CUR_TIER" junit)"
    stepn remove-inputs 600 rm -rf "$work"
}

tier_ios_gate() { _phone_gate ios; }
tier_android_gate() { _phone_gate android; }

track_mac() {
    tier_run ios-unit-ui
    tier_run ios-screens
    tier_run ios-device
    tier_run android-unit-core-device
    tier_run android-screens
}
