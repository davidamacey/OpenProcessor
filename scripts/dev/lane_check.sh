#!/bin/bash
# What a lane runs, green, before it hands back: every hook of both stages over every file the lane changed.
#
#   scripts/dev/lane_check.sh [--base <ref>] [--print]
#
#   --base <ref>  where the lane started; the range is merge-base(<ref>, HEAD)..HEAD (default: int/v080)
#   --print       print the two pre-commit commands and exit 0 without running them
#   -h, --help    this text
#
# It runs, from the repository root, with the project's own pre-commit (.venv/bin/pre-commit, else the main checkout's):
#   pre-commit run --from-ref <merge-base> --to-ref HEAD                      the commit-stage hooks
#   pre-commit run --hook-stage pre-push --from-ref <merge-base> --to-ref HEAD  the push-stage hooks (guard tests, svelte-check, ...)
# Both run even when the first is red, so one run names every failure. Hooks without a file filter (`always_run`,
# the ratchets) run whatever the range holds; a hook scoped by `files:` runs when the lane touched one of its files.
# Exit 0 only when both are green; the last line is one summary. Committed work only: a dirty tracked file fails
# the run, because --from-ref/--to-ref check commits, not the working tree.
#
# Why: hooks run only on the files of a commit, merges ran none, and a whole-repo check went red on main weeks
# after the lane that broke it was green (docs/development/code_standards.md, "Hooks"). The coordinator still runs
# `pre-commit run --all-files` and the pre-push stage on the integration branch after each merge batch.
# Docs: https://pre-commit.com/#pre-commit-run (--from-ref, --to-ref, --hook-stage).
set -euo pipefail

usage() {
    sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
}

base=int/v080
print_only=0
while [[ $# -gt 0 ]]; do
    case $1 in
        -h | --help)
            usage
            exit 0
            ;;
        --base)
            [[ $# -ge 2 ]] || {
                echo "usage: lane_check.sh [--base <ref>] [--print]  (--base needs a ref)" >&2
                exit 2
            }
            base=$2
            shift 2
            ;;
        --print)
            print_only=1
            shift
            ;;
        *)
            echo "usage: lane_check.sh [--base <ref>] [--print]  (unknown argument: $1)" >&2
            exit 2
            ;;
    esac
done

root=$(git rev-parse --show-toplevel)
cd "$root"

merge_base=$(git merge-base "$base" HEAD) || {
    echo "lane_check: no merge base of '$base' and HEAD; pass --base <ref>" >&2
    exit 2
}

pre_commit=${PRE_COMMIT:-$root/.venv/bin/pre-commit}
if [[ ! -x $pre_commit ]]; then
    # a worktree shares the main checkout's environment
    common=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
    pre_commit=$common/.venv/bin/pre-commit
fi

range=(--from-ref "$merge_base" --to-ref HEAD)
cmd_commit=("$pre_commit" run "${range[@]}" --show-diff-on-failure)
cmd_push=("$pre_commit" run --hook-stage pre-push "${range[@]}" --show-diff-on-failure)

if [[ $print_only -eq 1 ]]; then
    echo "${cmd_commit[*]//$pre_commit/pre-commit}"
    echo "${cmd_push[*]//$pre_commit/pre-commit}"
    exit 0
fi

[[ -x $pre_commit ]] || {
    echo "lane_check: no pre-commit at $pre_commit (set PRE_COMMIT)" >&2
    exit 2
}

if [[ -n $(git status --porcelain --untracked-files=no) ]]; then
    echo "lane_check: FAIL (tracked files are modified; commit them, the check reads commits)" >&2
    exit 1
fi

files=$(git diff --name-only "$merge_base" HEAD | wc -l)
failed=()
"${cmd_commit[@]}" || failed+=(pre-commit)
"${cmd_push[@]}" || failed+=(pre-push)

if [[ ${#failed[@]} -eq 0 ]]; then
    echo "lane_check: OK ($files files changed since ${merge_base:0:10}; stages pre-commit and pre-push green)"
else
    echo "lane_check: FAIL (stage ${failed[*]} red; $files files changed since ${merge_base:0:10})"
    exit 1
fi
