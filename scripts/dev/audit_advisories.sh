#!/bin/bash
# Known-vulnerability check of the pinned dependencies that cargo-deny does not cover.
#
#   scripts/dev/audit_advisories.sh [pip|npm|all]     (default: all)
#
# pip: pip-audit over every pinned requirements file the images and the test harness install, one run
#      per file (https://github.com/pypa/pip-audit; `--no-deps` because every line is an exact pin,
#      which tests/test_requirements_contract.py enforces). A vulnerability id the owner accepted is in
#      scripts/release/pip-audit-allowlist.txt as "ID # reason" and passed as `--ignore-vuln`.
# npm: `npm audit --audit-level=high --package-lock-only` in frontend/ and docs-site/ (the lock file is
#      read, nothing is installed; https://docs.npmjs.com/cli/v11/commands/npm-audit). Dev dependencies
#      count: the build tools run on a contributor's machine and in CI.
#
# Why next to cargo-deny and the Trivy filesystem scan: Trivy reads only a file named requirements.txt and
# leaves dev dependencies of an npm lock file out, so requirements-test.txt, requirements-ml.txt, the
# side-car requirements and the dev tree of frontend/ and docs-site/ were unchecked. It needs the network
# (PyPI and the npm registry), so the pre-commit hooks run at push, as `cargo-deny-advisories` does,
# and CI runs it in the Security Scan workflow, which also runs weekly: a new advisory is found without a
# code change. pip-audit needs a Python 3.12 on PATH: it asks pip for the wheels these pins resolve to.
set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
fi

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"

what=${1:-all}
case $what in
    pip | npm | all) ;;
    *)
        echo "usage: $0 [pip|npm|all]" >&2
        exit 2
        ;;
esac

# The pinned files the images and the harness install; the research folders under scripts/ are not shipped.
REQUIREMENTS=(
    requirements/requirements.txt
    requirements/requirements-test.txt
    requirements/requirements-ml.txt
    requirements/requirements-export.txt
    requirements/requirements-bench.txt
    docker/library-render/requirements.txt
    docker/trainer/requirements.txt
    scripts/curation/bakeoff/requirements.txt
    frontend/e2e/requirements.txt
)
ALLOWLIST=scripts/release/pip-audit-allowlist.txt

# audit_one FILE LOG [OPTION...]: pip-audit over one file. pip downloads what it resolves, and a download that breaks off
# is not a finding: such a run is tried again, three times in all. A run that found something is never repeated.
audit_one() {
    local file=$1 log=$2 try
    shift 2
    for try in 1 2 3; do
        pip-audit --no-deps --progress-spinner off "$@" -r "$file" > "$log" 2>&1 && return 0
        ! grep -qE '^Found [0-9]+ known vulnerabilit' "$log" || return 1
        ((try == 3)) || sleep "${AUDIT_RETRY_SECONDS:-10}"
    done
    return 1
}

audit_pip() {
    command -v pip-audit > /dev/null || {
        echo "pip-audit not found: pip install pip-audit==2.10.1" >&2
        return 1
    }
    local ignores=() id failed=0 file
    while IFS= read -r id; do
        ignores+=(--ignore-vuln "$id")
    done < <(sed -E 's/[[:space:]]*#.*$//; /^[[:space:]]*$/d' "$ALLOWLIST")
    # One pip-audit per file, side by side: each asks pip for its own wheels and waits on the network, so the
    # files do not compete for the CPU (nine in a row took 220 s, in parallel the slowest file sets the time).
    # `--disable-pip` would be faster still but audits only the lines of the file (118 packages of
    # requirements-test.txt) and not what pip resolves from them (253): an old package that only another one
    # asks for would pass.
    local out pids=() i=0
    out=$(mktemp -d)
    for file in "${REQUIREMENTS[@]}"; do
        audit_one "$file" "$out/$i.log" ${ignores[@]+"${ignores[@]}"} &
        pids+=($!)
        i=$((i + 1))
    done
    for ((i = 0; i < ${#REQUIREMENTS[@]}; i++)); do
        echo "pip-audit: ${REQUIREMENTS[$i]}"
        wait "${pids[$i]}" || failed=1
        cat "$out/$i.log"
    done
    rm -rf "$out"
    return "$failed"
}

audit_npm() {
    command -v npm > /dev/null || {
        echo "npm not found" >&2
        return 1
    }
    local dir failed=0
    for dir in frontend docs-site; do
        echo "npm audit: $dir"
        (cd "$dir" && npm audit --audit-level=high --package-lock-only) || failed=1
    done
    return "$failed"
}

status=0
if [[ $what == pip || $what == all ]]; then audit_pip || status=1; fi
if [[ $what == npm || $what == all ]]; then audit_npm || status=1; fi
exit "$status"
