"""``tests/live/_scale.py``: the re-create call carries the scale overlay and a compose-side wait bound."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING, Any

from tests.live import _scale


if TYPE_CHECKING:
    import pytest


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], dict[str, Any]]] = []

    def __call__(self, *args: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append((args, kwargs))
        return subprocess.CompletedProcess(args, 0, stdout='container-id\n', stderr='')


def test_reconfigure_waits_inside_compose_before_the_process_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = _Recorder()
    monkeypatch.setattr(_scale, 'compose', rec)
    _scale.reconfigure(workers=2, api_replicas=2, jobs_replicas=1)
    ((args, kwargs),) = rec.calls
    assert args[:3] == ('up', '-d', '--wait')
    assert args[args.index('--wait-timeout') + 1] == str(_scale.WAIT_TIMEOUT_S)
    assert args[-len(_scale.SCALED_SERVICES) :] == _scale.SCALED_SERVICES
    assert kwargs['extra_files'] == (_scale.SCALE_FILE,)
    assert kwargs['timeout'] > _scale.WAIT_TIMEOUT_S
    assert kwargs['env']['API_WORKERS'] == '2'
    assert kwargs['env']['OP_API_REPLICAS'] == '2'
    assert kwargs['env']['OP_JOBS_REPLICAS'] == '1'


def test_restore_waits_inside_compose_too(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _Recorder()
    monkeypatch.setattr(_scale, 'compose', rec)
    _scale.restore_base_stack()
    verbs = [c[0][0] for c in rec.calls]
    assert verbs == ['ps', 'rm', 'up']
    up_args, up_kwargs = rec.calls[-1]
    assert '--wait-timeout' in up_args
    assert up_kwargs['timeout'] > _scale.WAIT_TIMEOUT_S
