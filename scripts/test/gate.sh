#!/bin/bash
# The merged-tree gate: every check a merge can break, side by side, one table, one exit code.
#
#   scripts/test/gate.sh [--base REF] [--cores N] [--only TRACK[,TRACK]] [--changed] [--print] [--help]
#
#   --base REF    what the frontend and rust tracks compare HEAD with (default: the commit of the last green gate on
#                 this branch, else the branch's upstream)
#   --cores N     the CPUs to share out (default: all). Give a smaller number while other work runs on the host.
#   --only LIST   run these tracks alone; the run then does not count as a green gate
#   --changed     the fast loop (make test-changed): the offline and db tracks run the test files the change since the
#                 base can affect (affected_offline_tests.py, affected_db_tests.py) and precommit the hooks of the
#                 changed files; the run does not count as a green gate
#   --print       print each track's command and exit
#
# Tracks, all started at once, each with its own log:
#   offline       make test             the Docker-free suite
#   db            make test-db          the db tier and the event-cursor tests; the seed server is used when it is up
#   rust          the cargo hooks of .pre-commit-config.yaml over the engine files that changed since the base (each
#                 hook takes the changed crates and their dependents); not run when none changed
#   frontend      npm run check, then vitest; not run when neither frontend/ nor contracts/ changed
#   contracts     make contracts-check, then the docs against the code
#   precommit     every other commit-stage hook on all files, in a throwaway worktree of HEAD: a hook that rewrites a
#                 file cannot change what the other tracks are testing, so it need not wait for them
#
# It tests commits: a tree with uncommitted changes to tracked files is refused. Exit 0: every track that ran is
# green; 1: a track is red (the table names its log); 2: misuse. This is the check between merges. The round
# (scripts/test/round.sh) is the release's: it also builds images and runs the live, GPU and install tiers.
set -euo pipefail

usage() { sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'; }

misuse() {
    echo "gate: $1" >&2
    exit 2
}

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
MAIN=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
ALL_TRACKS=(offline db rust frontend contracts precommit)
CARGO_HOOKS=(cargo-fmt cargo-clippy cargo-doc cargo-test cargo-check-device-tests cargo-deny cargo-shear engine-kernels)

base=''
cores=$(nproc)
only=''
print_only=0
changed=0
while [[ $# -gt 0 ]]; do
    case $1 in
        -h | --help)
            usage
            exit 0
            ;;
        --base | --cores | --only)
            [[ $# -ge 2 ]] || misuse "$1 needs a value"
            declare "${1#--}=$2"
            shift 2
            ;;
        --changed)
            changed=1
            shift
            ;;
        --print)
            print_only=1
            shift
            ;;
        *) misuse "unknown argument: $1 (see --help)" ;;
    esac
done
[[ $cores =~ ^[0-9]+$ && $cores -ge 4 ]] || misuse "--cores takes a number of 4 or more"
tracks=("${ALL_TRACKS[@]}")
if [[ -n $only ]]; then
    IFS=, read -ra tracks <<< "$only"
    for track in "${tracks[@]}"; do
        [[ " ${ALL_TRACKS[*]} " == *" $track "* ]] || misuse "no track '$track' (one of: ${ALL_TRACKS[*]})"
    done
fi

head=$(git rev-parse HEAD)
branch=$(git rev-parse --abbrev-ref HEAD)
green_file=$MAIN/.claude/cache/gate/${branch//\//_}.green
if [[ -z $base ]]; then
    base=$(cat "$green_file" 2> /dev/null || true)
    git merge-base --is-ancestor "${base:-none}" HEAD 2> /dev/null \
        || base=$(git rev-parse --verify --quiet '@{upstream}') \
        || misuse "no earlier green gate on $branch and no upstream; pass --base REF"
fi
git rev-parse --verify --quiet "$base^{commit}" > /dev/null || misuse "no commit '$base'"
mapfile -t engine_files < <(git diff --name-only --diff-filter=d "$base...HEAD" -- engine/ 'models/*/config.pbtxt')
frontend_changed=$(git diff --name-only "$base...HEAD" -- frontend/ contracts/ | head -n 1 || true)

# The two test tiers take most of the CPUs; the db tier waits on its servers, which need cores of their own.
offline_workers=$((cores * 2 / 5))
db_workers=$((cores / 3))
rest=$((cores / 8 > 2 ? cores / 8 : 2))

out=$ROOT/.claude/tmp/gate/$(date -u +%Y%m%dT%H%M%SZ)
hooks_tree=$MAIN/.claude/worktrees/gate-hooks-$$
skipped_hooks=$(
    IFS=,
    echo "${CARGO_HOOKS[*]},api-contracts-drift"
)

track_offline() {
    [[ $changed -eq 1 ]] || {
        make test TEST_WORKERS="$offline_workers"; return
    }
    local files=$out/offline-files.txt
    .venv/bin/python scripts/test/affected_offline_tests.py --base "$base" > "$files"
    [[ $(head -n 1 "$files") != tests/ ]] || {
        make test TEST_WORKERS="$offline_workers"; return
    }
    [[ ! -s $files ]] || make test-files TEST_WORKERS="$offline_workers" TEST_FILES="$files"
}
track_db() {
    if [[ $changed -eq 1 ]]; then
        make test-db-affected DB_WORKERS="$db_workers" DB_BASE="$base"
    else
        make test-db DB_WORKERS="$db_workers"
    fi
}
track_rust() {
    CARGO_BUILD_JOBS=$rest NEXTEST_TEST_THREADS=$rest .venv/bin/prek run "${CARGO_HOOKS[@]}" --files "${engine_files[@]}"
}
track_frontend() (
    cd frontend
    rc=0
    npm run check || rc=1
    npx vitest run --maxWorkers="$rest" || rc=1
    exit "$rc"
)
track_contracts() {
    local rc=0
    make contracts-check || rc=1
    .venv/bin/python scripts/docs/check_docs_vs_code.py || rc=1
    return "$rc"
}
track_precommit() (
    git worktree add --quiet --detach "$hooks_tree" "$head"
    trap 'git -C "$ROOT" worktree remove --force "$hooks_tree"' EXIT
    for shared in .venv frontend/node_modules docs-site/node_modules; do
        ln -s "$MAIN/$shared" "$hooks_tree/$shared"
    done
    cd "$hooks_tree"
    local -a range=(--all-files)
    # a run over a range of commits leaves deleted files out, so a deletion runs all of them
    if [[ $changed -eq 1 && -z $(git diff --name-only --no-renames --diff-filter=D "$base...$head") ]]; then
        range=(--from-ref "$base" --to-ref "$head")
    fi
    # mypy's cache outlives the throwaway tree (https://mypy.readthedocs.io/en/stable/config_file.html#confval-cache_dir)
    MYPY_CACHE_DIR=$MAIN/.claude/cache/gate/mypy PREK_CONCURRENT_HOOKS=$rest SKIP=$skipped_hooks \
        .venv/bin/prek run "${range[@]}" --show-diff-on-failure
)

not_needed() {
    case $1 in
        rust) [[ ${#engine_files[@]} -gt 0 ]] || echo "no engine file changed since ${base:0:12}" ;;
        frontend) [[ -n $frontend_changed ]] || echo "no frontend or contract file changed since ${base:0:12}" ;;
    esac
}

if [[ $print_only -eq 1 ]]; then
    for track in "${tracks[@]}"; do
        echo "== $track: $(not_needed "$track")"
        declare -f "track_$track" | sed '1,2d;$d'
    done
    echo "== workers: offline $offline_workers, db $db_workers, the others $rest each; base ${base:0:12}"
    exit 0
fi
[[ -z $(git status --porcelain --untracked-files=no) ]] || misuse "commit first: the gate tests HEAD, and tracked files differ from it"

mkdir -p "$out" "$MAIN/.claude/cache/gate"
declare -A pid_of note_of
stop_all() {
    trap - INT TERM
    for pid in "${pid_of[@]}"; do kill -TERM -- "-$pid" 2> /dev/null || true; done
    wait
    echo "gate: stopped" >&2
    exit 130
}
trap stop_all INT TERM

echo "gate: $branch ${head:0:12}, base ${base:0:12}, $cores CPUs; logs in $out"
set -m # each track is a process group of its own, so stopping the gate stops what the track started
for track in "${tracks[@]}"; do
    note_of[$track]=$(not_needed "$track")
    [[ -z ${note_of[$track]} ]] || continue
    (
        start=$SECONDS
        rc=0
        # a child shell, so `set -e` holds inside the track although its result is tested
        ("track_$track") > "$out/$track.log" 2>&1 < /dev/null || rc=$?
        echo "$rc $((SECONDS - start))" > "$out/$track.exit"
        echo "gate: $track finished with $rc after $((SECONDS - start)) s"
    ) &
    pid_of[$track]=$!
done
wait
set +m

red=0
printf '\n%-10s %-8s %7s  %s\n' track result seconds detail
for track in "${tracks[@]}"; do
    if [[ -n ${note_of[$track]} ]]; then
        printf '%-10s %-8s %7s  %s\n' "$track" 'not run' - "${note_of[$track]}"
        continue
    fi
    # a track that left no result was killed: red
    read -r rc seconds < "$out/$track.exit" 2> /dev/null || { rc=killed seconds=-; }
    result=ok
    if [[ $rc != 0 ]]; then
        result=RED
        red=1
    fi
    counts=$(grep -aE '^=+ .*(passed|failed|error).* in |^ +Tests +|Summary \[' "$out/$track.log" | tr -s '= ' | paste -sd ';' || true)
    printf '%-10s %-8s %7s  %s\n' "$track" "$result" "$seconds" "${counts:-$out/$track.log}"
done
if [[ $red -eq 1 ]]; then
    echo
    grep -aHE '^(FAILED|ERROR) |\.\.\.Failed$|^ +FAIL ' "$out"/*.log | sed "s|^$out/||" | cut -c1-240 | head -n 100 || true
    echo "gate: RED; logs in $out"
    exit 1
fi
[[ -n $only || $changed -eq 1 ]] || echo "$head" > "$green_file"
echo "gate: green at $head"
