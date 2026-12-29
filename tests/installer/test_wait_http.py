"""`wait_http` (`scripts/lib/api_ready.sh`) stops when the container it waits on is gone.

`curl`, `sleep` and `dc` are shell functions here, so no clock, network or container run. `dc` answers
`compose ps` from a list of answers, one per read; the last one repeats.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from installer_harness import REPO_ROOT, run_bash


if TYPE_CHECKING:
    import subprocess
    from pathlib import Path

LIB = REPO_ROOT / 'scripts' / 'lib' / 'api_ready.sh'

RUNNING = '{"ID":"c1","Service":"vlm","State":"running","ExitCode":0}'
EXITED = '{"ID":"c1","Service":"vlm","State":"exited","ExitCode":1}'
CRASHING = '{"ID":"c1","Service":"vlm","State":"restarting","ExitCode":1}'
CLEAN_RESTART = '{"ID":"c1","Service":"vlm","State":"restarting","ExitCode":0}'


def _wait(
    tmp_path: Path, answers: list[str], *, service: str = 'vlm', oom: str = 'false'
) -> subprocess.CompletedProcess:
    (tmp_path / 'answers').write_text(''.join(f'{a}\n' for a in answers))
    script = f"""
source scripts/lib/colors.sh
source {LIB}
curl() {{ return 22; }}
sleep() {{ echo "$1" >> "{tmp_path}/sleeps"; }}
docker() {{ echo "docker $*" >> "{tmp_path}/calls"; echo {oom}; }}
dc() {{
    echo "dc $*" >> "{tmp_path}/calls"
    case "$1" in
        ps)
            local n total
            n=$(grep -c '^dc ps' "{tmp_path}/calls")
            total=$(wc -l < "{tmp_path}/answers")
            ((n > total)) && n=$total
            sed -n "${{n}}p" "{tmp_path}/answers"
            ;;
        logs) echo "the last words of the container" ;;
    esac
}}
wait_http http://vlm.test/health 1200 '' -fsS '' {service}
echo "rc=$?"
"""
    return run_bash(script, env={'PATH': '/usr/bin:/bin', 'HOME': str(tmp_path)})


def _waited(tmp_path: Path) -> int:
    return sum(int(line) for line in (tmp_path / 'sleeps').read_text().split())


def test_wait_http_ends_when_the_container_exited(tmp_path: Path) -> None:
    done = _wait(tmp_path, [RUNNING, EXITED])
    assert 'rc=1' in done.stdout, done.stdout + done.stderr
    # read at 30 s (running) and at 60 s (exited): nothing is waited after that
    assert _waited(tmp_path) == 60
    out = done.stdout + done.stderr
    assert 'vlm' in out
    assert 'exited' in out
    assert 'the last words of the container' in out
    assert 'dc logs --no-color --tail 30 vlm' in (tmp_path / 'calls').read_text()


def test_wait_http_ends_on_a_crash_loop(tmp_path: Path) -> None:
    done = _wait(tmp_path, [CRASHING])
    assert 'rc=1' in done.stdout, done.stdout + done.stderr
    assert _waited(tmp_path) == 30


def test_wait_http_ends_on_a_restart_after_an_out_of_memory_kill(tmp_path: Path) -> None:
    done = _wait(tmp_path, [CLEAN_RESTART], oom='true')
    assert 'rc=1' in done.stdout, done.stdout + done.stderr
    assert _waited(tmp_path) == 30
    assert 'out of memory' in done.stdout + done.stderr


@pytest.mark.parametrize('answer', [RUNNING, CLEAN_RESTART, ''])
def test_wait_http_keeps_waiting_for_a_container_that_may_still_answer(
    tmp_path: Path, answer: str
) -> None:
    done = _wait(tmp_path, [answer])
    assert 'rc=1' in done.stdout
    assert _waited(tmp_path) == 1200


def test_wait_http_without_a_service_never_asks_docker(tmp_path: Path) -> None:
    done = _wait(tmp_path, [EXITED], service="''")
    assert 'rc=1' in done.stdout
    assert _waited(tmp_path) == 1200
    assert not (tmp_path / 'calls').exists()


def test_run_health_names_the_service_of_each_long_wait() -> None:
    """`run_health` passes the compose service for the three waits that sit on one container."""
    text = (REPO_ROOT / 'setup-openprocessor.sh').read_text()
    body = text[text.index('    run_health() {') : text.index('# --- 5.3 Uninstall / purge ---')]
    for service in ('vlm', 'curation-mlflow'):
        assert f"-fsS '' {service}" in body, service
    # the segmenter's wait is its container's own healthcheck: `loaded` is false while it loads on demand
    assert 'compose_wait_healthy 600 segmenter' in body
    assert '"loaded":true' not in body
