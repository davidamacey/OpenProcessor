#!/usr/bin/env python3
"""Is the stack steady? The check every browser run of the chapter 4 gate makes first.

A restarting container keeps its port open and answers one request in three: a single health 200 says
nothing, and a browser run on it reads as dozens of failing routes. This asks for a window of evidence:

  1. `GET /curation/health` answers 200 `--health-count` times (default 3), `--health-gap` seconds apart
     (default 5), on the API (`--api`) and, when given, on the Cropwright origin (`--front`);
  2. with `--project` (the compose project name, always explicit: the default project is the live one),
     no container of the project changes its `RestartCount` or leaves `running` during `--window`
     seconds (default 20), read with `docker inspect`;
  3. through `--front`: `GET /` answers 200 with an HTML shell and the first script it names answers
     200 with a body.

    ch4_stack_steady.py --api http://127.0.0.1:4703 [--front http://127.0.0.1:5184] [--project op-c4]

The login of a Cropwright behind basic auth is `OP_CROPWRIGHT_LIVE_USER` plus
`OP_CROPWRIGHT_LIVE_PASSWORD_FILE`. Exit codes: 0 steady, 3 unsteady (the JSON names why), 2 misuse. Every
wait is bounded by the options; nothing is written.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess  # nosec B404  `docker` with a list of arguments, no shell
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final


sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ch4_live_api import ApiError, LiveApi  # a sibling script, not a package

from scripts.lib import api_auth


HEALTH_PATH: Final = '/curation/health'
EXIT_STEADY, EXIT_MISUSE, EXIT_UNSTEADY = 0, 2, 3
DOCKER_TIMEOUT_S: Final = 60
_SCRIPT_SRC: Final = re.compile(r'<script[^>]+src="([^"]+)"|href="(/[^"]+\.js)"')


def docker_states(project: str) -> dict[str, tuple[int, str]]:
    """`container name -> (RestartCount, State.Status)` for every container of the compose project."""
    ids = subprocess.run(  # nosec B603 B607  argv list, docker from PATH
        ['docker', 'compose', '-p', project, 'ps', '-aq'],
        capture_output=True,
        text=True,
        timeout=DOCKER_TIMEOUT_S,
        check=False,
    ).stdout.split()
    if not ids:
        return {}
    done = subprocess.run(  # nosec B603 B607  argv list, docker from PATH
        ['docker', 'inspect', '-f', '{{.Name}} {{.RestartCount}} {{.State.Status}}', *ids],
        capture_output=True,
        text=True,
        timeout=DOCKER_TIMEOUT_S,
        check=False,
    )
    states = {}
    for line in done.stdout.splitlines():
        name, count, status = line.split()
        states[name.lstrip('/')] = (int(count), status)
    return states


def check_health(
    api: LiveApi, label: str, count: int, gap_s: float, sleep: Callable[[float], None]
) -> list[str]:
    problems = []
    for attempt in range(count):
        if attempt:
            sleep(gap_s)
        status, _body = api.get_raw(HEALTH_PATH)
        if status != 200:
            problems.append(f'{label}: health answered {status} on try {attempt + 1} of {count}')
    return problems


def check_restarts(
    project: str,
    window_s: float,
    sleep: Callable[[float], None],
    states: Callable[[str], dict[str, tuple[int, str]]] = docker_states,
) -> list[str]:
    before = states(project)
    if not before:
        return [f'compose project {project!r} has no container (wrong -p name?)']
    sleep(window_s)
    after = states(project)
    problems = []
    for name, (count, _status) in before.items():
        now = after.get(name)
        if now is None:
            problems.append(f'{name}: gone during the window')
        elif now[0] != count:
            problems.append(f'{name}: RestartCount {count} -> {now[0]} during the window')
        elif now[1] != 'running' and not _is_oneshot(name):
            problems.append(f'{name}: {now[1]}, not running')
    return problems


def _is_oneshot(name: str) -> bool:
    """Init and export containers exit 0 by design; a compose project name is not a place to guess
    more, so only the init job is exempt (the installer's `volumes-init`)."""
    return 'volumes-init' in name


def check_shell(front: LiveApi) -> list[str]:
    status, body = front.get_raw('/')
    if status != 200 or b'<html' not in body.lower():
        return [f'front: GET / answered {status} without an HTML shell']
    match = _SCRIPT_SRC.search(body.decode(errors='replace'))
    if match is None:
        return ['front: the shell names no script']
    asset = match.group(1) or match.group(2)
    path = asset if asset.startswith('/') else f'/{asset}'
    status, content = front.get_raw(path)
    if status != 200 or not content:
        return [f'front: the first script {path} answered {status}']
    return []


def run_checks(
    api: LiveApi,
    front: LiveApi | None,
    project: str | None,
    *,
    health_count: int = 3,
    health_gap_s: float = 5.0,
    window_s: float = 20.0,
    sleep: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Every reason the stack is not steady; empty when it is."""
    problems = check_health(api, 'api', health_count, health_gap_s, sleep)
    if front is not None:
        problems += check_health(front, 'front', health_count, health_gap_s, sleep)
        problems += check_shell(front)
    if project:
        problems += check_restarts(project, window_s, sleep)
    return problems


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--api', required=True)
    api_auth.add_api_key_argument(parser)
    parser.add_argument('--front')
    parser.add_argument('--project', help='the compose project name (explicit, never the default)')
    parser.add_argument('--health-count', type=int, default=3)
    parser.add_argument('--health-gap', type=float, default=5.0)
    parser.add_argument('--window', type=float, default=20.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.health_count < 1 or args.window < 0 or args.health_gap < 0:
        sys.stderr.write('ch4_stack_steady: counts and times must not be negative\n')
        return EXIT_MISUSE
    try:
        api = LiveApi(args.api, headers=api_auth.headers_for(args.api, args))
        front = LiveApi(args.front) if args.front else None
    except ApiError as exc:  # an address or a login that cannot be used is misuse
        sys.stderr.write(f'ch4_stack_steady: {exc}\n')
        return EXIT_MISUSE
    problems = run_checks(
        api,
        front,
        args.project,
        health_count=args.health_count,
        health_gap_s=args.health_gap,
        window_s=args.window,
    )
    report: dict[str, Any] = {'steady': not problems, 'problems': problems}
    sys.stdout.write(json.dumps(report, indent=2) + '\n')
    return EXIT_UNSTEADY if problems else EXIT_STEADY


if __name__ == '__main__':
    sys.exit(main())
