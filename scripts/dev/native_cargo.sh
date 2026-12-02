#!/bin/bash
# Run a command (cargo, cargo-deny, rustc, ...) in native/ under the toolchain native/rust-toolchain.toml pins.
#
#   scripts/dev/native_cargo.sh cargo clippy --workspace --all-targets --locked -- -D warnings
#   scripts/dev/native_cargo.sh env 'RUSTDOCFLAGS=-D warnings' cargo doc --workspace --no-deps --locked
#
# Why: rustup picks the toolchain from the working directory (an override file in the directory or a
# parent, https://rust-lang.github.io/rustup/overrides.html). A cargo started at the repository root with
# --manifest-path never sees native/rust-toolchain.toml and falls back to the default toolchain.
# Running from native/ resolves the file, so the pre-commit hooks and a developer agree with CI.
#
# Build output: CARGO_TARGET_DIR when set; else $NATIVE_CARGO_SCRATCH/<checkout folder name>; else
# <git common dir>/native-target/<checkout folder name>, which lies outside every worktree (git's
# common dir is the main checkout's .git), so a hook run leaves no multi-GB native/target behind.
# Debug info: line tables only unless the caller set CARGO_PROFILE_{DEV,TEST}_DEBUG (backtraces keep file
# and line; full debug info made each checkout's build folder about 8 GB).
set -euo pipefail

if [[ $# -eq 0 || ${1:-} == --help || ${1:-} == -h ]]; then
  sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
  [[ $# -eq 0 ]] && exit 2
  exit 0
fi

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export PATH="$HOME/.cargo/bin:$PATH"
if [[ -z ${CARGO_TARGET_DIR:-} ]]; then
  SCRATCH=${NATIVE_CARGO_SCRATCH:-$(cd "$ROOT" && realpath "$(git rev-parse --git-common-dir)")/native-target}
  CARGO_TARGET_DIR="$SCRATCH/$(basename "$ROOT")"
  export CARGO_TARGET_DIR
fi
export CARGO_PROFILE_DEV_DEBUG=${CARGO_PROFILE_DEV_DEBUG:-line-tables-only}
export CARGO_PROFILE_TEST_DEBUG=${CARGO_PROFILE_TEST_DEBUG:-line-tables-only}
cd "$ROOT/native"
exec "$@"
