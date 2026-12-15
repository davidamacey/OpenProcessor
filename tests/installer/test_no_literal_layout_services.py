"""No command of the installer, the CLI or the Makefile names a service one layout moves into the combined container.

On the home layout `api-py`, `jobs-beat`, `worker`, `worker-fast` and the two curation stream workers are members of
the combined `api` container, and the split services of those names sit in the profiles `split-app` and
`split-workers`. Naming a service on a compose command line enables its profile
(https://docs.docker.com/compose/how-tos/profiles/, "Auto-starting profiles and dependency resolution"), so a literal
`dc exec api-py ...` on home would start a second, split copy of the API next to the combined one. Every command
that addresses the Python API goes through the helpers of scripts/lib/compose_files.sh (``compose_python_service``,
``dc_py_exec``, ``dc_py_run``); a line that must name one anyway ends with ``# layout-ok: <reason>``.

The guard covers openprocessor, the Makefile, scripts/lib/, scripts/setup.sh, scripts/release/ and
setup-openprocessor.sh. It leaves out docs, tests, engine/, docker/bench/, scripts/research/ and scripts/bench/ (the
benchmarks address the scale layout and say so in their headers).
"""

from __future__ import annotations

import re
import subprocess
from typing import TYPE_CHECKING

import pytest
from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path


LAYOUT_SERVICES = (
    'api-py',
    'jobs-beat',
    'worker',
    'worker-fast',
    'curation-detection-worker',
    'curation-vlm-worker',
)
GUARDED = (
    'openprocessor',
    'Makefile',
    'setup-openprocessor.sh',
    'scripts/setup.sh',
    *sorted(str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / 'scripts/lib').glob('*.sh')),
    *sorted(str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / 'scripts/release').rglob('*.sh')),
)
NAME = re.compile(r'(?<![\w./-])(' + '|'.join(map(re.escape, LAYOUT_SERVICES)) + r')(?![\w./-])')
# A compose command line: dc, docker compose or the Makefile's compose variables, with one of the verbs that name services.
COMMAND = re.compile(r'(\bdc\b|docker compose|\$\((?:DEV_)?COMPOSE\))')
VERB = re.compile(
    r'(?<![\w-])(exec|run|up|restart|ps|stop|logs|pull|rm|kill|build|--scale)(?![\w-])'
)
FOR_LIST = re.compile(r'^\s*for \w+ in\b(?P<items>.*?)(?:;\s*do\b|$)')


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """The lines of a script with each backslash continuation joined to its first line."""
    out: list[tuple[int, str]] = []
    pending = ''
    start = 0
    for number, raw in enumerate(text.splitlines(), 1):
        if not pending:
            start = number
        line = raw.rstrip()
        if line.endswith('\\'):
            pending += line[:-1] + ' '
            continue
        out.append((start, pending + line))
        pending = ''
    return out


def _flagged(text: str) -> list[tuple[int, str]]:
    found = []
    for number, line in _logical_lines(text):
        if re.search(r'#\s*layout-ok:\s*\S', line):
            continue
        code = re.sub(r'\s#.*$', '', line)
        if code.lstrip().startswith('#') or not NAME.search(code):
            continue
        in_list = FOR_LIST.match(code)
        if (COMMAND.search(code) and VERB.search(code)) or (
            in_list and NAME.search(in_list['items'])
        ):
            found.append((number, line.strip()))
    return found


def _violations(path: str) -> list[str]:
    return [f'{path}:{n}: {line}' for n, line in _flagged((REPO_ROOT / path).read_text())]


@pytest.mark.parametrize('path', GUARDED)
def test_no_command_names_a_layout_moved_service(path: str) -> None:
    assert _violations(path) == []


def test_the_guard_sees_what_it_is_meant_to_see() -> None:
    """The matcher catches the shapes of the old call sites and passes the helpers and the marker."""
    sample = (
        'dc exec -T api-py python -m x\n'
        'dc run --rm --no-deps -T -w /app api-py python -m x\n'
        'dc restart curation-detection-worker curation-vlm-worker\n'
        'for svc in api-py frame-engine postgres; do\n'
        'for _ in 1 2 3; do kill_member worker; done\n'
        '$(DEV_COMPOSE) restart api-py \\\n'
        '    jobs-beat\n'
        'dc up -d api-py # layout-ok: scale only\n'
        'dc_py_exec "$dir" python -m x\n'
        'echo "restart api-py"\n'
        'API_SERVICE := api-py\n'
        '# dc exec api-py in a comment\n'
    )
    assert [n for n, _ in _flagged(sample)] == [1, 2, 3, 4, 6]


# --- the helpers --------------------------------------------------------------------------------------


def _helper(layout: str, call: str, tmp_path: Path) -> list[str]:
    (tmp_path / '.env').write_text(f'OP_LAYOUT={layout}\n')
    (tmp_path / 'deploy' / 'compose').mkdir(parents=True, exist_ok=True)
    (tmp_path / 'deploy/compose/docker-compose.home.yml').write_text('services: {}\n')
    script = (
        f'source "{REPO_ROOT}/scripts/lib/compose_files.sh"; '
        'dc() { printf "%s\\n" "$@"; }; '
        f'{call.replace("DIR", str(tmp_path))}'
    )
    done = subprocess.run(
        ['bash', '-c', script],
        check=True,
        capture_output=True,
        text=True,
        env={'PATH': '/usr/bin:/bin'},
        timeout=60,
    )
    return done.stdout.splitlines()


def test_the_python_service_is_api_on_home_and_api_py_on_scale(tmp_path: Path) -> None:
    assert _helper('home', 'compose_python_service DIR', tmp_path) == ['api']
    assert _helper('scale', 'compose_python_service DIR', tmp_path) == ['api-py']


def test_a_one_off_on_home_overrides_the_supervisor_entrypoint(tmp_path: Path) -> None:
    """With /init as the entrypoint a `run` would boot the whole bundle (a second front, workers and beat) and
    run the command as CMD (`docker compose run --entrypoint`)."""
    home = _helper('home', 'dc_py_run DIR -- python -m scripts.admin.users list', tmp_path)
    assert home == [
        'run', '--rm', '--no-deps', '-T', '-w', '/app', '--entrypoint', '', 'api',
        'python', '-m', 'scripts.admin.users', 'list',
    ]  # fmt: skip
    scale = _helper('scale', 'dc_py_run DIR -- python -m scripts.admin.users list', tmp_path)
    assert scale == [
        'run', '--rm', '--no-deps', '-T', '-w', '/app', 'api-py',
        'python', '-m', 'scripts.admin.users', 'list',
    ]  # fmt: skip


def test_run_options_go_before_the_service(tmp_path: Path) -> None:
    out = _helper('home', 'dc_py_run DIR -v /a:/out -- python -m x', tmp_path)
    assert out.index('-v') < out.index('api') < out.index('python')
    assert out[out.index('--entrypoint') + 1] == ''


def test_exec_addresses_the_python_service_of_the_layout(tmp_path: Path) -> None:
    assert _helper('home', 'dc_py_exec DIR printenv X', tmp_path) == [
        'exec',
        '-T',
        'api',
        'printenv',
        'X',
    ]
    assert _helper('scale', 'dc_py_exec DIR printenv X', tmp_path) == [
        'exec', '-T', 'api-py', 'printenv', 'X',
    ]  # fmt: skip


def test_a_run_without_a_command_is_refused(tmp_path: Path) -> None:
    script = (
        f'source "{REPO_ROOT}/scripts/lib/compose_files.sh"; dc() {{ echo ran; }}; '
        f'dc_py_run "{tmp_path}"'
    )
    done = subprocess.run(
        ['bash', '-c', script], check=False, capture_output=True, text=True, timeout=60
    )
    assert done.returncode != 0
    assert done.stdout == ''
