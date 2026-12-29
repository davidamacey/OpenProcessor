#!/bin/bash
# =============================================================================
# preflight.sh - release checklist step 1, in one run
# =============================================================================
# Usage: scripts/release/preflight.sh [--version X.Y.Z] [--out DIR] [--timeout SECONDS]
#
# Run from a clean checkout of the release commit. Refuses a dirty tree, checks that VERSION equals
# --version (default: the VERSION file) and that CHANGELOG.md and frontend/CHANGELOG.md have a
# [X.Y.Z] section. Then runs, each under `timeout` with its own log in --out (default: a mktemp dir):
#   ancestry    scripts/release/check_release_ancestry.py: the latest v* tag is an ancestor of HEAD
#   precommit   prek --all-files, SKIP = the cargo fmt, clippy, doc, test, deny and shear hooks (the CI
#               `native` job covers them)
#   prepush     prek --all-files --hook-stage pre-push
#   contracts   scripts/codegen/generate_contracts.py --check
#   naming      scripts/codegen/check_naming_leaks.py
#   versions    tests/test_version_consistency.py
#   docs        scripts/docs/check_docs_vs_code.py
#   trivy_fs    trivy fs, exactly as security-scan.yml (plus skip-dirs for node_modules and venvs)
# Prints "== <step> rc=N" per step and a summary; exits 1 if any step failed, 2 on a refused start.
#
# Python comes from ${PY:-.venv/bin/python}, prek from ${PREK:-.venv/bin/prek};
# both are called directly, never sourced. Needs the tools the CI pre-commit job needs (go,
# golangci-lint, hadolint, actionlint, shellcheck, shfmt, Docker), trivy, cargo, a JDK and the Android SDK.
# =============================================================================
set -uo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PY:-.venv/bin/python}"
PREK="${PREK:-.venv/bin/prek}"
# CI's pre-commit job also skips cargo-check-device-tests, engine-kernels, standards-guard-tests and
# ktlint-android, because other CI jobs run them. They are not skipped here: none needs a GPU, and the
# preflight has no other step that runs them.
CARGO_SKIP="cargo-fmt,cargo-clippy,cargo-doc,cargo-test,cargo-deny,cargo-deny-advisories,cargo-shear"
VERSION=""
OUT=""
STEP_TIMEOUT=3600

usage() { awk '/^# ====/ { n++; next } n == 2 { sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"; }
die() {
    echo "preflight: $*" >&2; exit 2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --version)
            VERSION="${2:?--version needs X.Y.Z}"; shift 2
            ;;
        --out)
            OUT="${2:?--out needs a directory}"; shift 2
            ;;
        --timeout)
            STEP_TIMEOUT="${2:?--timeout needs seconds}"; shift 2
            ;;
        -h | --help)
            usage; exit 0
            ;;
        *) die "unknown argument: $1 (see --help)" ;;
    esac
done

cd "$SRC" || die "cannot cd to $SRC"
[[ -f VERSION ]] || die "no VERSION file in $SRC"
have="$(tr -d '[:space:]' < VERSION)"
VERSION="${VERSION#v}"
VERSION="${VERSION:-$have}"
[[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "version '$VERSION' is not X.Y.Z"

[[ -z "$(git status --porcelain)" ]] || die "working tree is dirty; run from a clean checkout of the release commit"
[[ "$have" == "$VERSION" ]] || die "VERSION is '$have', expected '$VERSION'"
for f in CHANGELOG.md frontend/CHANGELOG.md; do
    grep -q "^## \[${VERSION}\]" "$f" 2> /dev/null || die "$f has no [${VERSION}] section"
done

[[ -n "$OUT" ]] || OUT="$(mktemp -d)"
mkdir -p "$OUT" || die "cannot create $OUT"
echo "preflight: commit $(git rev-parse --short HEAD) version $VERSION logs in $OUT"

failed=()
step() {
    local name="$1"
    shift
    local rc=0
    timeout "$STEP_TIMEOUT" "$@" > "${OUT}/${name}.log" 2>&1 || rc=$?
    echo "== ${name} rc=${rc}"
    [[ "$rc" == 0 ]] || failed+=("$name")
}

step ancestry "$PY" scripts/release/check_release_ancestry.py
step precommit env "SKIP=${CARGO_SKIP}" "$PREK" run --all-files
step prepush "$PREK" run --all-files --hook-stage pre-push
step contracts "$PY" scripts/codegen/generate_contracts.py --check
step naming "$PY" scripts/codegen/check_naming_leaks.py
step versions "$PY" -m pytest -q --no-cov -p no:cacheprovider tests/test_version_consistency.py
step docs "$PY" scripts/docs/check_docs_vs_code.py
step trivy_fs trivy fs --severity CRITICAL,HIGH --ignore-unfixed \
    --ignorefile scripts/release/trivy-allowlist.txt --exit-code 1 \
    --skip-dirs node_modules --skip-dirs .venv --skip-dirs venv --skip-dirs frontend/e2e/.venv .

if [[ ${#failed[@]} -gt 0 ]]; then
    echo "preflight FAILED: ${failed[*]} (logs in ${OUT})"
    exit 1
fi
echo "preflight OK: 8 steps passed (logs in ${OUT})"
