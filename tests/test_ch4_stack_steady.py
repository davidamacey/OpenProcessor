"""The steady-stack preflight (scripts/validation/ch4_stack_steady.py) against a fake origin and a
fake `docker`: a restarting container or a flapping health answer is exit 3, never a pass."""

from __future__ import annotations

import http.server
import json
import os
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'validation' / 'ch4_stack_steady.py'
SHELL = (
    b'<!doctype html><html><head><script type="module" src="/_app/start.js"></script></head></html>'
)

DOCKER = """#!/bin/bash
# `docker compose -p P ps -aq` lists one container; `docker inspect` answers its restart count, which
# grows by one per call when FAKE_RESTART=1.
case "$1" in
  compose) [[ "${FAKE_EMPTY:-0}" == 1 ]] || echo abc123 ;;
  inspect)
    n=$(cat "$FAKE_COUNT" 2>/dev/null || echo 0)
    [[ "${FAKE_RESTART:-0}" == 1 ]] && n=$((n + 1))
    echo "$n" > "$FAKE_COUNT"
    echo "/op-api $n running"
    ;;
esac
"""


class Origin:
    """`/curation/health`, a shell and one script; `health` lists the statuses to answer in turn."""

    def __init__(
        self, health: list[int], shell: bytes = SHELL, retry_after: str | None = None
    ) -> None:
        self.health = list(health)
        self.retry_after = retry_after
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args: object) -> None:
                pass

            def _answer(self) -> None:
                if self.path == '/curation/health':
                    status = outer.health.pop(0) if len(outer.health) > 1 else outer.health[0]
                    body = b'{}'
                elif self.path == '/':
                    status, body = 200, shell
                elif self.path == '/_app/start.js':
                    status, body = 200, b'console.log(1)'
                else:
                    status, body = 404, b''
                self.send_response(status)
                if status == 503 and outer.retry_after is not None:
                    self.send_header('Retry-After', outer.retry_after)
                self.end_headers()
                self.wfile.write(body)

        for verb in ('do_GET',):  # the handler's own method name
            setattr(Handler, verb, Handler._answer)
        self.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> Origin:
        self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.server.shutdown()
        self.thread.join(timeout=5)


@pytest.fixture
def docker_env(tmp_path):
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    docker = bindir / 'docker'
    docker.write_text(DOCKER)
    docker.chmod(docker.stat().st_mode | stat.S_IXUSR)
    env = {k: v for k, v in os.environ.items() if not k.startswith('OP_CROPWRIGHT')}
    return {
        **env,
        'PATH': f'{bindir}:{env["PATH"]}',
        'FAKE_COUNT': str(tmp_path / 'count'),
        'OP_API_KEY': 'op_abcdefgh_' + 'c3' * 32,
    }


def run(url: str, env: dict[str, str], *extra: str) -> tuple[int, dict]:
    done = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            '--api',
            url,
            '--front',
            url,
            '--health-gap',
            '0.05',
            '--window',
            '0.1',
            *extra,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return done.returncode, json.loads(done.stdout) if done.stdout else {'stderr': done.stderr}


def test_a_stack_that_answers_and_does_not_restart_is_steady(docker_env):
    with Origin([200]) as origin:
        code, report = run(origin.url, docker_env, '--project', 'op-c4')
    assert code == 0, report
    assert report == {'steady': True, 'problems': []}


def test_a_container_that_restarts_during_the_window_is_unsteady(docker_env):
    with Origin([200]) as origin:
        code, report = run(origin.url, {**docker_env, 'FAKE_RESTART': '1'}, '--project', 'op-c4')
    assert code == 3
    assert any('RestartCount 1 -> 2' in p for p in report['problems']), report


def test_one_bad_health_answer_among_three_is_unsteady(docker_env):
    with Origin([200, 503, 200]) as origin:
        code, report = run(origin.url, docker_env)
    assert code == 3
    assert any('health answered 503 on try 2 of 3' in p for p in report['problems']), report


def test_a_busy_health_answer_that_says_to_ask_again_is_asked_again(docker_env):
    with Origin([200, 503, 200], retry_after='0') as origin:
        code, report = run(origin.url, docker_env)
    assert code == 0, report
    assert report == {'steady': True, 'problems': []}


def test_a_shell_that_names_no_script_is_unsteady(docker_env):
    with Origin([200], shell=b'<html><body>starting</body></html>') as origin:
        code, report = run(origin.url, docker_env)
    assert code == 3
    assert any('names no script' in p for p in report['problems'])


def test_a_project_with_no_container_is_reported_not_passed(docker_env):
    with Origin([200]) as origin:
        code, report = run(origin.url, {**docker_env, 'FAKE_EMPTY': '1'}, '--project', 'typo')
    assert code == 3
    assert any('no container' in p for p in report['problems'])


def test_an_unreachable_stack_is_unsteady(docker_env):
    code, report = run('http://127.0.0.1:9', docker_env)
    assert code == 3
    assert any('health answered 0' in p for p in report['problems'])


def test_nonsense_options_are_misuse(docker_env):
    with Origin([200]) as origin:
        assert run(origin.url, docker_env, '--health-count', '0')[0] == 2
