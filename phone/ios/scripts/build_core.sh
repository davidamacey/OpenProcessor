#!/usr/bin/env bash
# Build the phone core for iOS: the static libraries, the Swift bindings and OPPhoneCore.xcframework.
#
#   phone/ios/scripts/build_core.sh [--debug] [--with-intel-sim] [--dry-run]
#
# Runs on a Mac with Xcode and the Rust targets aarch64-apple-ios and aarch64-apple-ios-sim
# (x86_64-apple-ios too with --with-intel-sim): `rustup target add <target>` once; the script only
# checks and names what is missing, it installs nothing. On the build host it is started by
# scripts/dev/mac_build.sh, which sets OP_BUILD_ROOT, CARGO_TARGET_DIR and TMPDIR; they are honoured here.
#
# Output (never committed; phone/ios/Generated/ is ignored):
#   phone/ios/Generated/Swift/OPPhoneCore.swift        the generated bindings (compile into the app)
#   phone/ios/Generated/OPPhoneCore.xcframework        the static libraries and the C module
#
# How: `cargo build -p op_phone_ffi` per target (staticlib), then `uniffi-bindgen-swift` in library
# mode over a built library for the Swift file, the header and the modulemap
# (https://mozilla.github.io/uniffi-rs/latest/swift/uniffi-bindgen-swift.html), then
# `xcodebuild -create-xcframework -library .. -headers ..`
# (https://developer.apple.com/documentation/xcode/creating-a-multi-platform-binary-framework-bundle).
set -euo pipefail

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

PROFILE=release
INTEL=0
DRY=0
for arg in "$@"; do
    case "$arg" in
        --debug) PROFILE=debug ;;
        --with-intel-sim) INTEL=1 ;;
        --dry-run) DRY=1 ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            echo "unknown argument: $arg" >&2
            usage >&2
            exit 2
            ;;
    esac
done

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
NATIVE=$ROOT/engine
GENERATED=$ROOT/phone/ios/Generated
FRAMEWORK=$GENERATED/OPPhoneCore.xcframework
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$NATIVE/target}
export IPHONEOS_DEPLOYMENT_TARGET=${IPHONEOS_DEPLOYMENT_TARGET:-18.0}
# Empty in a debug build; the `+` form keeps `set -u` from failing on it in the macOS system bash 3.2.
CARGO_PROFILE_FLAG=()
[[ $PROFILE == release ]] && CARGO_PROFILE_FLAG=(--release)

DEVICE_TARGET=aarch64-apple-ios
SIM_TARGETS=(aarch64-apple-ios-sim)
[[ $INTEL == 1 ]] && SIM_TARGETS+=(x86_64-apple-ios)
LIB=libop_phone_ffi.a

run() {
    echo "+ $*"
    [[ $DRY == 1 ]] || "$@"
}

if [[ $DRY == 0 ]]; then
    [[ $(uname -s) == Darwin ]] || {
        echo "build_core.sh builds for Apple platforms: run it on the Mac build host (scripts/dev/mac_build.sh)." >&2
        exit 3
    }
    # engine/rust-toolchain.toml pins the toolchain: ask rustup from there, not from the caller's directory
    installed=$(cd "$NATIVE" && rustup target list --installed)
    for target in "$DEVICE_TARGET" "${SIM_TARGETS[@]}"; do
        grep -qx "$target" <<< "$installed" || {
            echo "missing Rust target $target: run 'rustup target add $target'" >&2
            exit 4
        }
    done
fi

cd "$NATIVE"
for target in "$DEVICE_TARGET" "${SIM_TARGETS[@]}"; do
    run cargo build -p op_phone_ffi --lib --locked ${CARGO_PROFILE_FLAG[@]+"${CARGO_PROFILE_FLAG[@]}"} --target "$target"
done

run rm -rf "$GENERATED"
run mkdir -p "$GENERATED/Swift" "$GENERATED/Headers" "$GENERATED/slices"
BUILT=$CARGO_TARGET_DIR/$DEVICE_TARGET/$PROFILE/$LIB
BINDGEN=(cargo run -q -p op_phone_ffi --locked --features bindgen ${CARGO_PROFILE_FLAG[@]+"${CARGO_PROFILE_FLAG[@]}"}
    --bin uniffi-bindgen-swift --)
run "${BINDGEN[@]}" "$BUILT" "$GENERATED/Swift" --swift-sources
# A library xcframework (`-library`, not a framework bundle) wants a plain `module` map named
# module.modulemap; `--xcframework` would write `framework module`, which is for bundles.
run "${BINDGEN[@]}" "$BUILT" "$GENERATED/Headers" --headers --modulemap \
    --module-name OPPhoneCoreFFI --modulemap-filename module.modulemap

# The simulator slice: one library, or the arm64 and x86_64 libraries joined.
SIM_LIBS=()
for target in "${SIM_TARGETS[@]}"; do
    SIM_LIBS+=("$CARGO_TARGET_DIR/$target/$PROFILE/$LIB")
done
SIM_SLICE=$GENERATED/slices/sim/$LIB
run mkdir -p "$GENERATED/slices/device" "$GENERATED/slices/sim"
run cp "$BUILT" "$GENERATED/slices/device/$LIB"
if ((${#SIM_LIBS[@]} > 1)); then
    run lipo -create "${SIM_LIBS[@]}" -output "$SIM_SLICE"
else
    run cp "${SIM_LIBS[0]}" "$SIM_SLICE"
fi

run xcodebuild -create-xcframework \
    -library "$GENERATED/slices/device/$LIB" -headers "$GENERATED/Headers" \
    -library "$SIM_SLICE" -headers "$GENERATED/Headers" \
    -output "$FRAMEWORK"
run rm -rf "$GENERATED/slices"

if [[ $DRY == 0 ]]; then
    echo "xcframework: $FRAMEWORK"
    du -sk "$FRAMEWORK" | awk '{printf "xcframework size: %d KiB\n", $1}'
    find "$FRAMEWORK" -name "$LIB" -exec du -k {} + | awk '{printf "  slice %s: %d KiB\n", $2, $1}'
fi
