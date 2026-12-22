#!/bin/bash
# Run the tests, clippy or doc of the engine crates a commit changes plus their dependents (plan 11 section 2.2).
#
#   scripts/dev/native_cargo_scoped.sh test|clippy|doc [FILE...]
#
# The pre-commit hooks cargo-test, cargo-clippy and cargo-doc call this with the files pre-commit passes
# (pass_filenames, https://pre-commit.com/#hooks-pass_filenames). scripts/codegen/cargo_affected.py turns the
# files into `-p crate ...` (changed crates and their reverse dependencies from `cargo metadata`) or
# `--workspace` (Cargo.lock, the workspace Cargo.toml, a toolchain file, .cargo/, an unowned engine file,
# a merge whose first-parent diff is unknown); nothing to run exits 0. The commands, scoped:
#   test    cargo nextest run <scope> --locked --no-tests=pass (https://nexte.st/docs/running/), then, for the
#           crates of the scope with a library target, cargo test --doc <scope> --locked (nextest runs no doc
#           tests). NEXTEST_TEST_THREADS sets the thread count, default 16. CI runs `cargo test --workspace`.
#   clippy  cargo clippy <scope> --all-targets --locked -- -D warnings
#   doc     RUSTDOCFLAGS='-D warnings' cargo doc <scope> --no-deps --locked
# OP_CARGO_SCOPE=workspace forces the whole workspace (the wave runner; CI runs it whole on its own).
set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
fi

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
mode=${1:-}
[[ $mode == test || $mode == clippy || $mode == doc ]] || {
    echo "usage: native_cargo_scoped.sh test|clippy|doc [FILE...]" >&2
    exit 2
}
shift

py=python3
[[ -x $ROOT/.venv/bin/python ]] && py=$ROOT/.venv/bin/python
scope=$("$py" "$ROOT/scripts/codegen/cargo_affected.py" "$@")
if [[ -z $scope ]]; then
    echo "native_cargo_scoped: no Rust crate to $mode"
    exit 0
fi

# $scope and $doc are `--workspace` or `-p a -p b`: word splitting is the point.
# shellcheck disable=SC2086
case $mode in
    test)
        doc=$("$py" "$ROOT/scripts/codegen/cargo_affected.py" --format doctest-args "$@")
        "$ROOT/scripts/dev/native_cargo.sh" env "NEXTEST_TEST_THREADS=${NEXTEST_TEST_THREADS:-16}" \
            cargo nextest run $scope --locked --no-tests=pass
        [[ -z $doc ]] || exec "$ROOT/scripts/dev/native_cargo.sh" cargo test --doc $doc --locked
        ;;
    clippy) exec "$ROOT/scripts/dev/native_cargo.sh" cargo clippy $scope --all-targets --locked -- -D warnings ;;
    doc) exec "$ROOT/scripts/dev/native_cargo.sh" env 'RUSTDOCFLAGS=-D warnings' cargo doc $scope --no-deps --locked ;;
esac
