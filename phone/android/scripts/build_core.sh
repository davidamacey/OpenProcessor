#!/usr/bin/env bash
# Build the phone core for Android: the shared library per ABI and the Kotlin bindings.
#
#   phone/android/scripts/build_core.sh [--debug] [--abi arm64-v8a|x86_64]... [--host] [--dry-run]
#
# Runs on the Linux build host or the Mac (JDK is not needed here; the Android NDK is): set
# ANDROID_NDK_HOME (default $ANDROID_HOME/ndk/28.2.13676358, ANDROID_HOME defaulting to
# ~/Android/Sdk) and have the Rust targets installed: `rustup target add aarch64-linux-android
# x86_64-linux-android` (the script names what is missing and installs nothing). With no --abi it
# builds both ABIs: arm64-v8a (devices) and x86_64 (the emulator on an Intel or Linux host).
# --host builds nothing for Android: it builds the library for this machine into
# core/generated/host, where the JVM unit tests of :core load it through JNA.
#
# Output (never committed; both folders are ignored by phone/android/core/.gitignore):
#   phone/android/core/src/main/jniLibs/<abi>/libop_phone_ffi.so   the library, loaded by JNA
#   phone/android/core/generated/kotlin/                           the generated bindings (a source folder of :core)
#   phone/android/core/generated/host/libop_phone_ffi.{so,dylib}     with --host: the library for this machine
#
# How: `cargo ndk` builds op_phone_ffi (cdylib) per ABI into a jniLibs folder
# (https://github.com/bbqsrc/cargo-ndk), at API level 30 (the app's minSdk, CARGO_NDK_PLATFORM);
# NDK r28 links 16 KB page aligned by default
# (https://developer.android.com/guide/practices/page-sizes). Then `uniffi-bindgen generate
# --library <the built .so> --language kotlin` writes the bindings; the generator reads UniFFI's
# metadata from the library and uniffi.toml's [bindings.kotlin]
# (https://mozilla.github.io/uniffi-rs/latest/kotlin/configuration.html). On the build host the
# CARGO_TARGET_DIR of the environment is honoured.
#
# Why the release library is built unstripped and stripped afterwards: the generator finds UniFFI's metadata in the
# library's symbol table (the symbols named UNIFFI_META_*; uniffi_bindgen's macro_metadata/extract.rs reads the ELF
# .symtab). The workspace's release profile sets `strip = "symbols"` (engine/Cargo.toml), which removes that table,
# and the generator then stops with "No UniFFI metadata found". So the library is built with the profile's strip
# turned off (`CARGO_PROFILE_RELEASE_STRIP=none`, https://doc.rust-lang.org/cargo/reference/config.html#profile),
# read by the generator, and only the copies cargo-ndk placed in jniLibs are stripped, with the NDK's llvm-strip: the
# shipped library is as small as the profile makes it, and the dynamic symbol table JNA needs stays.
set -euo pipefail

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

PROFILE=release
DRY=0
HOST=0
ABIS=()
while (($#)); do
    case "$1" in
        --debug) PROFILE=debug ;;
        --dry-run) DRY=1 ;;
        --host) HOST=1 ;;
        --abi)
            shift
            [[ ${1:-} =~ ^(arm64-v8a|x86_64)$ ]] || {
                echo "--abi takes arm64-v8a or x86_64" >&2
                exit 2
            }
            ABIS+=("$1")
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done
((${#ABIS[@]})) || ABIS=(arm64-v8a x86_64)

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
NATIVE=$ROOT/engine
CORE=$ROOT/phone/android/core
JNILIBS=$CORE/src/main/jniLibs
GENERATED=$CORE/generated/kotlin
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$NATIVE/target}
export ANDROID_HOME=${ANDROID_HOME:-$HOME/Android/Sdk}
export ANDROID_NDK_HOME=${ANDROID_NDK_HOME:-$ANDROID_HOME/ndk/28.2.13676358}
export CARGO_NDK_PLATFORM=30
CARGO_PROFILE_FLAG=()
[[ $PROFILE == release ]] && CARGO_PROFILE_FLAG=(--release)

triple() {
    case "$1" in
        arm64-v8a) echo aarch64-linux-android ;;
        x86_64) echo x86_64-linux-android ;;
    esac
}

run() {
    echo "+ $*"
    [[ $DRY == 1 ]] || "$@"
}

if [[ $DRY == 0 && $HOST == 0 ]]; then
    [[ -d $ANDROID_NDK_HOME ]] || {
        echo "the Android NDK is not at $ANDROID_NDK_HOME: install 'ndk;28.2.13676358' with sdkmanager or set ANDROID_NDK_HOME" >&2
        exit 3
    }
    command -v cargo-ndk > /dev/null || {
        echo "cargo-ndk is missing: cargo install cargo-ndk --version 4.1.2 --locked" >&2
        exit 3
    }
    # From engine/, so that rust-toolchain.toml's pinned toolchain is the one asked.
    installed=$(cd "$NATIVE" && rustup target list --installed)
    for abi in "${ABIS[@]}"; do
        grep -qx "$(triple "$abi")" <<< "$installed" || {
            echo "missing Rust target $(triple "$abi"): run 'rustup target add $(triple "$abi")'" >&2
            exit 4
        }
    done
fi

if [[ $HOST == 1 ]]; then
    cd "$NATIVE"
    run cargo build -p op_phone_ffi --lib --locked "${CARGO_PROFILE_FLAG[@]}"
    # A cdylib is .dylib on macOS and .so elsewhere; JNA finds either by the library's name.
    HOST_LIB=libop_phone_ffi.so
    [[ $(uname -s) == Darwin ]] && HOST_LIB=libop_phone_ffi.dylib
    run mkdir -p "$CORE/generated/host"
    run cp "$CARGO_TARGET_DIR/$PROFILE/$HOST_LIB" "$CORE/generated/host/"
    exit 0
fi

cd "$NATIVE"
run rm -rf "$JNILIBS" "$GENERATED"
run mkdir -p "$JNILIBS" "$GENERATED"
TARGET_ARGS=()
for abi in "${ABIS[@]}"; do TARGET_ARGS+=(-t "$abi"); done
run env CARGO_PROFILE_RELEASE_STRIP=none \
    cargo ndk "${TARGET_ARGS[@]}" -o "$JNILIBS" build -p op_phone_ffi --lib --locked "${CARGO_PROFILE_FLAG[@]}"

# The bindings do not depend on the ABI: read the first library.
BUILT=$CARGO_TARGET_DIR/$(triple "${ABIS[0]}")/$PROFILE/libop_phone_ffi.so
# The generator runs on the host and is never shipped: always a debug build.
run cargo run -q -p op_phone_ffi --locked --features bindgen \
    --bin uniffi-bindgen -- generate --library "$BUILT" --language kotlin --no-format --out-dir "$GENERATED"

if [[ $PROFILE == release ]]; then
    # The NDK ships llvm-strip under toolchains/llvm/prebuilt/<host>/bin, whichever host this is.
    STRIP=("$ANDROID_NDK_HOME"/toolchains/llvm/prebuilt/*/bin/llvm-strip)
    for abi in "${ABIS[@]}"; do
        run "${STRIP[0]}" "$JNILIBS/$abi/libop_phone_ffi.so"
    done
fi

if [[ $DRY == 0 ]]; then
    for abi in "${ABIS[@]}"; do
        du -k "$JNILIBS/$abi/libop_phone_ffi.so" | awk -v a="$abi" '{printf "library %s: %d KiB\n", a, $1}'
    done
    find "$GENERATED" -name '*.kt' | sort
fi
