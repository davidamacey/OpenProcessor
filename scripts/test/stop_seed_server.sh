#!/bin/bash
# Take the seed server of the database tests away (docker/test/compose.seed.yml), with everything in it: its data is in
# memory. Only the containers of its own compose project are touched, and none while a test run still uses the server.
# Exit 0 when it is gone or was not there, 3 when it stays.
set -e

PROJECT=op-test-seed
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PY=${ROUND_PY:-$ROOT/.venv/bin/python}

of_project=(--filter "label=com.docker.compose.project=$PROJECT")
[[ -n $(docker ps -a -q "${of_project[@]}") ]] || exit 0
if [[ -n $(docker ps -q "${of_project[@]}") ]]; then
    runs=$(cd "$ROOT" && PYTHONPATH=tests "$PY" -m fixtures.seed_server live-runs) || {
        echo "the test database server does not say who uses it: it is left as it is" >&2
        exit 3
    }
    if [[ -n $runs ]]; then
        printf 'the test database server is left running, a test run uses it:\n%s\n' "$runs"
        exit 3
    fi
fi
# from a folder without a compose file: the project alone names what goes
cd /
docker compose -p "$PROJECT" down --volumes
echo "the test database server and its data are gone"
