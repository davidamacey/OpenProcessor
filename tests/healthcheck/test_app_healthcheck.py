"""The combined container's health check, fed what ``s6-svstat`` prints.

Docs: https://skarnet.org/software/s6/s6-svstat.html (``-o up,ready,updownfor`` prints three words).
The container is healthy when the front and uvicorn are up and the front answers; a worker or the beat
that is down is reported by ``--members`` and does not change the health.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest


_SCRIPT = Path(__file__).resolve().parents[2] / 'scripts' / 'healthcheck' / 'app_healthcheck.py'
_spec = importlib.util.spec_from_file_location('app_healthcheck', _SCRIPT)
assert _spec is not None
assert _spec.loader is not None
check = importlib.util.module_from_spec(_spec)
# a dataclass looks its module up by name while it is built
sys.modules[_spec.name] = check
_spec.loader.exec_module(check)


def _done(
    stdout: str = '', returncode: int = 0, stderr: str = ''
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


class FakeS6:
    """Stands in for ``subprocess.run``: an ``s6-svstat`` per member, the front probe and the pool check."""

    def __init__(
        self,
        states: dict[str, str],
        *,
        front_answers: bool = True,
        pool_ok: bool = True,
    ) -> None:
        self.states = states
        self.front_answers = front_answers
        self.pool_ok = pool_ok
        self.calls: list[list[str]] = []

    def __call__(self, argv: Sequence[str], **_: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(argv))
        if argv[0] == '/command/s6-svstat':
            member = Path(argv[-1]).name
            return _done(self.states[member] + '\n')
        if argv[0] == 'op-server':
            return _done(
                returncode=0 if self.front_answers else 1, stderr='502 from the Python API'
            )
        return _done('1 live child process(es)', 0 if self.pool_ok else 1)


ALL_UP = {
    'front': 'true true 500',
    'api-py': 'true true 480',
    'worker': 'true true 470',
    'worker-fast': 'true true 460',
    'beat': 'true true 450',
    'curation-detection': 'true true 440',
    'curation-vlm': 'true true 430',
}


def test_up_front_and_python_api_answering_is_healthy() -> None:
    run = FakeS6(ALL_UP)
    assert check.check(run) == (True, '')
    assert ['/command/s6-svstat', '-o', 'up,ready,updownfor', '/run/service/front'] in run.calls
    assert ['op-server', 'health', '--path', '/', '--timeout-s', '8'] in run.calls


@pytest.mark.parametrize('member', ['front', 'api-py'])
def test_the_front_or_uvicorn_down_is_unhealthy(member: str) -> None:
    run = FakeS6({**ALL_UP, member: 'false false 3'})
    healthy, why = check.check(run)
    assert not healthy
    assert member in why


@pytest.mark.parametrize('member', ['worker', 'worker-fast', 'beat', 'curation-vlm'])
def test_a_member_down_does_not_make_the_container_unhealthy(member: str) -> None:
    assert check.check(FakeS6({**ALL_UP, member: 'false false 3'})) == (True, '')


def test_the_front_not_answering_is_unhealthy_even_when_s6_says_up() -> None:
    healthy, why = check.check(FakeS6(ALL_UP, front_answers=False))
    assert not healthy
    assert '502 from the Python API' in why


def test_an_unreadable_s6_state_is_unhealthy_not_guessed() -> None:
    with pytest.raises(check.HealthcheckError, match='front'):
        check.check(FakeS6({**ALL_UP, 'front': 'garbage'}))


def test_main_exits_1_with_the_reason_and_0_when_healthy(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(check, 'check', lambda: (False, 'front is down'))
    assert check.main([]) == 1
    assert 'front is down' in capsys.readouterr().err
    monkeypatch.setattr(check, 'check', lambda: (True, ''))
    assert check.main([]) == 0


def test_main_exits_1_when_a_probe_cannot_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken() -> tuple[bool, str]:
        msg = 'front: s6-svstat gave exit 111'
        raise check.HealthcheckError(msg)

    monkeypatch.setattr(check, 'check', broken)
    assert check.main([]) == 1
    assert 's6-svstat gave exit 111' in capsys.readouterr().err


def test_members_prints_one_line_per_member_and_its_exit_code_is_the_report(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(check, 'members_report', lambda: (False, ['front: up 5s', 'beat: down']))
    assert check.main(['--members']) == 1
    assert capsys.readouterr().out == 'front: up 5s\nbeat: down\n'


def test_a_member_off_by_tier_is_reported_off_and_is_not_a_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    states = {**ALL_UP, 'curation-detection': 'true true 9', 'curation-vlm': 'true true 9'}
    monkeypatch.setattr(check, 'beat_line', lambda: (True, 'schedule file 4s old'))
    fine, lines = check.members_report(FakeS6(states), {'OP_HOME_CURATION': ''})
    assert fine
    assert 'curation-detection: off (tier)' in lines
    assert 'curation-vlm: off (tier)' in lines
    assert lines[0] == 'front: up 500s'


def test_with_the_tier_on_the_stream_workers_are_reported_up_or_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(check, 'beat_line', lambda: (True, 'schedule file 4s old'))
    fine, lines = check.members_report(FakeS6(ALL_UP), {'OP_HOME_CURATION': '1'})
    assert fine
    assert 'curation-detection: up 440s' in lines
    fine, lines = check.members_report(
        FakeS6({**ALL_UP, 'curation-vlm': 'false false 2'}), {'OP_HOME_CURATION': '1'}
    )
    assert not fine
    assert 'curation-vlm: down' in lines


def test_the_report_has_the_pool_check_of_each_celery_worker_and_the_beat_schedule_age(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(check, 'beat_line', lambda: (True, 'schedule file 4s old'))
    run = FakeS6(ALL_UP)
    _, lines = check.members_report(run, {})
    worker = next(ln for ln in lines if ln.startswith('worker:'))
    assert 'pool ok: 1 live child process(es)' in worker
    assert next(ln for ln in lines if ln.startswith('beat:')).endswith('schedule file 4s old')
    pools = [c for c in run.calls if c[1:2] and c[1].endswith('celery_pool_healthcheck.py')]
    assert [c[-1] for c in pools] == ['worker', 'worker-fast']


def test_a_failing_pool_check_fails_the_report_but_not_the_container_health() -> None:
    run = FakeS6(ALL_UP, pool_ok=False)
    fine, lines = check.members_report(run, {})
    assert not fine
    assert any('pool FAILED' in ln for ln in lines)
    assert check.check(run) == (True, '')


def test_the_beat_schedule_must_exist_and_be_fresh(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(check, 'BEAT_DIR', tmp_path)
    assert check.beat_line() == (False, 'no schedule file yet')
    schedule = tmp_path / 'celerybeat-schedule.db'
    schedule.write_text('x')
    assert check.beat_line()[0]
    old = time.time() - 400
    os.utime(schedule, (old, old))
    ok, text = check.beat_line()
    assert not ok
    assert text.startswith('schedule file 40')
