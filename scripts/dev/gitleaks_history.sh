#!/bin/bash
# The push-stage secret scan: every commit of the history, or on a push only the commits the remote does not have.
#
# A commit the remote has was scanned by the push that brought it, and CI and the test round scan the whole history
# (`--all-files`, which sets no refs). So a push scans `<pushed commit> --not --remotes=<remote>`
# (https://git-scm.com/docs/git-log#Documentation/git-log.txt---remotesltpatterngt), given to gitleaks as `--log-opts`
# (https://github.com/gitleaks/gitleaks#git). The refs come from the hook runner: PRE_COMMIT_FROM_REF and
# PRE_COMMIT_TO_REF (https://pre-commit.com/#pre-push), PRE_COMMIT_REMOTE_NAME.
#
# The whole history is scanned whenever the answer for an old commit can have changed or is unknown: no refs, a base
# commit this clone does not have (the first push of a branch), or another gitleaks version, ignore list or
# configuration than at the base.
set -euo pipefail

scan=(gitleaks git --redact --no-banner --log-level warn)
from=${PRE_COMMIT_FROM_REF:-}
to=${PRE_COMMIT_TO_REF:-}

# rules_of COMMIT: everything that decides what gitleaks reports
rules_of() {
    git show "$1:.pre-commit-config.yaml" | grep -A1 'gitleaks/gitleaks$'
    git ls-tree "$1" -- .gitleaksignore .gitleaks.toml
}

if [[ -n $from && -n $to ]] && git cat-file -e "$from^{commit}" 2> /dev/null \
    && git cat-file -e "$to^{commit}" 2> /dev/null \
    && rules=$(rules_of "$from") && [[ $rules == "$(rules_of "$to")" ]]; then
    exec "${scan[@]}" --log-opts="$(git rev-parse "$to") --not --remotes${PRE_COMMIT_REMOTE_NAME:+=$PRE_COMMIT_REMOTE_NAME}"
fi
exec "${scan[@]}"
