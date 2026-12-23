# Shared by test.sh and screens.sh (sourced, never run): the environment, the Gradle call, and the counts.
# On the Mac build host scripts/dev/mac_build.sh sets OP_BUILD_ROOT, OP_RESULTS_DIR, TMPDIR and CARGO_TARGET_DIR; the
# Gradle home and the emulator's home go inside OP_BUILD_ROOT, so the build host's cleanup removes them.
# shellcheck shell=bash

ANDROID_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OP_RESULTS_DIR=${OP_RESULTS_DIR:-$ANDROID_DIR/.results}
mkdir -p "$OP_RESULTS_DIR"
export ANDROID_HOME=${ANDROID_HOME:-$HOME/Android/Sdk}
export ANDROID_NDK_HOME=${ANDROID_NDK_HOME:-$ANDROID_HOME/ndk/28.2.13676358}
if [[ -n ${OP_BUILD_ROOT:-} ]]; then
    export GRADLE_USER_HOME=${GRADLE_USER_HOME:-$OP_BUILD_ROOT/.gradle}
    export ANDROID_USER_HOME=${ANDROID_USER_HOME:-$OP_BUILD_ROOT/.android}
fi
# Gradle needs a JDK with a compiler (javac); a JRE alone is refused. Take JAVA_HOME if it has one, else the Mac's
# JDK 21, else one Gradle's toolchain download left in ~/.gradle/jdks.
find_jdk() {
    local candidate
    for candidate in "${JAVA_HOME:-}" "$(/usr/libexec/java_home -v 21 2> /dev/null || true)" "$HOME"/.gradle/jdks/*; do
        if [[ -n $candidate && -x $candidate/bin/javac ]]; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}
JAVA_HOME=$(find_jdk) || {
    echo "error: no JDK with javac (set JAVA_HOME, or unpack a JDK 21 under ~/.gradle/jdks)" >&2
    exit 3
}
export JAVA_HOME
export PATH="$JAVA_HOME/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

say() { echo "== $*"; }
die() {
    echo "error: $*" >&2
    exit "${2:-1}"
}

# gradle <args...>: the wrapper, under nice, with a ceiling on the run (OP_GRADLE_TIMEOUT_S, default 1500).
gradle() {
    (cd "$ANDROID_DIR" && nice -n 19 timeout "${OP_GRADLE_TIMEOUT_S:-1500}" ./gradlew --console=plain --no-daemon --max-workers=4 "$@")
}

# core_is_stale: true when the generated bindings are missing or older than a Rust source of the core or its FFI
# (bindings left from a build of an older tree make the app fail to compile against names that are not there).
core_is_stale() {
    local generated=$ANDROID_DIR/core/generated/kotlin engine=$ANDROID_DIR/../../engine
    [[ -d $generated ]] || return 0
    [[ -n $(find "$engine/crates/op_phone_core" "$engine/crates/op_phone_ffi" "$engine/Cargo.lock" -type f \
        \( -name '*.rs' -o -name Cargo.toml -o -name Cargo.lock \) -newer "$generated" -print -quit) ]]
}

# The native core and its Kotlin bindings (scripts/build_core.sh, lane PC17) must exist, and match this tree,
# before anything compiles.
ensure_core() {
    if core_is_stale; then
        say "core"
        "$ANDROID_DIR/scripts/build_core.sh"
    fi
}

# name_failures <results dir>: one line per failed test: its class, its name and what it said.
name_failures() {
    python3 -I - "$1" << 'PY'
import pathlib
import sys
import xml.etree.ElementTree as ET

for file in sorted(pathlib.Path(sys.argv[1]).glob("*.xml")):
    for case in ET.parse(file).iter("testcase"):
        for bad in [*case.findall("failure"), *case.findall("error")]:
            lines = (bad.text or bad.get("message") or "").strip().splitlines()
            own = [line.strip() for line in lines if f"{case.get('classname')}." in line][:1]
            print(f"  FAILED {case.get('classname')}.{case.get('name')}: {' '.join(lines[:1] + own)[:400]}")
PY
}

# summarise <label> <results dir>: counts from the JUnit XML files; fails unless something ran, nothing failed
# and nothing was skipped (a skipped test is a test that did not prove anything).
summarise() {
    local label=$1 dir=$2 total=0 failed=0 skipped=0 t f s file
    [[ -d $dir ]] || die "no test results in $dir" 6
    mkdir -p "$OP_RESULTS_DIR/test-results/$label"
    for file in "$dir"/*.xml; do
        [[ -e $file ]] || continue
        cp "$file" "$OP_RESULTS_DIR/test-results/$label/"
        t=$(grep -o 'tests="[0-9]*"' "$file" | head -1 | tr -dc 0-9)
        f=$(grep -o 'failures="[0-9]*"' "$file" | head -1 | tr -dc 0-9)
        f=$((${f:-0} + $(grep -o 'errors="[0-9]*"' "$file" | head -1 | tr -dc 0-9)))
        s=$(grep -o 'skipped="[0-9]*"' "$file" | head -1 | tr -dc 0-9)
        total=$((total + ${t:-0}))
        failed=$((failed + f))
        skipped=$((skipped + ${s:-0}))
    done
    echo "$label: total $total, failed $failed, skipped $skipped" | tee -a "$OP_RESULTS_DIR/summary.txt"
    [[ $failed -eq 0 ]] || name_failures "$dir" | tee -a "$OP_RESULTS_DIR/summary.txt"
    [[ $total -gt 0 && $failed -eq 0 && $skipped -eq 0 ]]
}

# The screen references are not in git: they are a test input (a folder named by OP_PHONE_REFS_ANDROID, or the
# --references argument) and git keeps their checksum list. The screenshot plugin reads its references from the
# fixed source set folder app/src/screenshotTestDefaultDebug/reference (the folder of the variant and the test suite
# `Default`), so stage_references checks the input against the list and copies it there (git-ignored), and
# drop_references removes it again.
REFS_LIST="$ANDROID_DIR/screens_reference.sha256"
REFS_DIR="$ANDROID_DIR/app/src/screenshotTestDefaultDebug/reference"
REFS_STAGED=0

# verify_references <dir>: every file of the folder is in the list with its hash, and every listed file is there.
verify_references() {
    local dir=$1 found listed
    [[ -d $dir ]] || die "the references folder $dir is not there (OP_PHONE_REFS_ANDROID)" 4
    [[ -f $REFS_LIST ]] || die "the checksum list $REFS_LIST is missing" 4
    (cd "$dir" && shasum -a 256 -c --quiet "$REFS_LIST") || die "the references in $dir do not match $REFS_LIST" 4
    found=$(cd "$dir" && find . -type f | wc -l | tr -d ' ')
    listed=$(wc -l < "$REFS_LIST" | tr -d ' ')
    [[ $found == "$listed" ]] || die "the references in $dir hold $found files, the list names $listed" 4
}

# stage_references [dir]: dir, else $OP_PHONE_REFS_ANDROID; fails closed when neither is set.
stage_references() {
    local dir=${1:-${OP_PHONE_REFS_ANDROID:-}}
    [[ -n $dir ]] || die "OP_PHONE_REFS_ANDROID is not set (the folder of the Android screen references; or pass --references DIR)" 4
    verify_references "$dir"
    rm -rf "$REFS_DIR"
    mkdir -p "$REFS_DIR"
    cp -R "$dir"/. "$REFS_DIR"/
    REFS_STAGED=1
}

drop_references() {
    [[ $REFS_STAGED == 1 ]] && rm -rf "$REFS_DIR"
    REFS_STAGED=0
    return 0
}
