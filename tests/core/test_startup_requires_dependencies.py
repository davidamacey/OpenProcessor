"""The API refuses to start when the database or the queue is unreachable.

The frame engine is not a startup dependency: it opens its port only after its models load
(minutes), and the routes that need it answer 503 ``engine_unavailable`` meanwhile.

The probes are injected (the conftest binds an all-ready gate for every other test), and the
clock is faked, so a 60 s wait costs nothing.
"""

from __future__ import annotations

import asyncio

import pytest
from fake_clock import ManualClock
from fastapi import FastAPI

from src.app import lifespan as lifespan_module, startup_gate
from src.db.schema_check import DependencyUnavailableError, ProbeFailedError, SchemaNotCurrentError


def _up() -> None:
    return None


def _down() -> None:
    raise ProbeFailedError('ConnectError')


def _probes(down: str | None) -> dict:
    return {n: (_down if n == down else _up) for n in ('database', 'queue')}


@pytest.mark.parametrize('down', ['database', 'queue'])
def test_each_unreachable_dependency_refuses_the_start_naming_it(
    monkeypatch: pytest.MonkeyPatch, down: str
) -> None:
    monkeypatch.setattr(startup_gate, 'startup_probes', lambda: _probes(down))
    fake = ManualClock()
    with pytest.raises(
        DependencyUnavailableError, match=f'dependency_unavailable: {down}'
    ) as caught:
        asyncio.run(startup_gate.require_control_plane(fake.clock()))
    assert caught.value.names == [down]
    assert 'ConnectError' in str(caught.value)
    assert sum(fake.slept) >= 60  # the whole budget was spent before refusing


def test_several_unreachable_dependencies_are_all_named(monkeypatch: pytest.MonkeyPatch) -> None:
    probes = {'database': _down, 'queue': _down}
    monkeypatch.setattr(startup_gate, 'startup_probes', lambda: probes)
    with pytest.raises(DependencyUnavailableError, match='database, queue'):
        asyncio.run(startup_gate.require_control_plane(ManualClock().clock()))


def test_a_dependency_that_comes_up_during_the_wait_lets_the_start_proceed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {'n': 0}

    def flaky() -> None:
        calls['n'] += 1
        if calls['n'] < 4:
            raise ProbeFailedError('starting')

    monkeypatch.setattr(startup_gate, 'startup_probes', lambda: {**_probes(None), 'queue': flaky})
    seen: list[str] = []
    monkeypatch.setattr(startup_gate, 'check_control_plane', lambda: seen.append('checked'))
    asyncio.run(startup_gate.require_control_plane(ManualClock().clock()))
    assert calls['n'] == 4
    assert seen == ['checked']


def test_the_schema_is_checked_only_after_every_dependency_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(startup_gate, 'startup_probes', lambda: _probes('database'))
    monkeypatch.setattr(
        startup_gate, 'check_control_plane', lambda: pytest.fail('checked with the database down')
    )
    with pytest.raises(DependencyUnavailableError):
        asyncio.run(startup_gate.require_control_plane(ManualClock().clock()))


def test_a_stale_schema_refuses_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(startup_gate, 'startup_probes', lambda: _probes(None))

    def stale() -> None:
        raise SchemaNotCurrentError('0000_old', '0001_control_plane')

    monkeypatch.setattr(startup_gate, 'check_control_plane', stale)
    with pytest.raises(SchemaNotCurrentError, match=r'0000_old.*0001_control_plane'):
        asyncio.run(startup_gate.require_control_plane(ManualClock().clock()))


def test_the_lifespan_refuses_before_any_other_startup_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def refuse(_clock: object = None) -> None:
        raise DependencyUnavailableError(['database'], 'refused')

    def started(*_a: object, **_k: object) -> None:
        pytest.fail('a startup step ran although a dependency is down')

    monkeypatch.setattr(lifespan_module, '_preflight', lambda: None)
    monkeypatch.setattr(startup_gate, 'require_control_plane', refuse)
    monkeypatch.setattr(lifespan_module, '_start_pools', started)

    async def run() -> None:
        async with lifespan_module.lifespan(FastAPI()):
            pytest.fail('the application started')

    with pytest.raises(DependencyUnavailableError, match='dependency_unavailable: database'):
        asyncio.run(run())


def test_the_queue_probe_fails_when_the_broker_does_not_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail closed: ``task_queue.ping()`` reports a dead broker as False, never by raising."""
    from src.clients import task_queue

    monkeypatch.setattr(task_queue, 'ping', lambda: False)
    with pytest.raises(ProbeFailedError):
        startup_gate._queue_probe()  # the probe is private to the gate


def test_the_queue_probe_passes_when_the_broker_answers(  # smoke: the probe returns when the broker answers
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.clients import task_queue

    monkeypatch.setattr(task_queue, 'ping', lambda: True)
    startup_gate._queue_probe()


def test_the_frame_engine_is_not_a_startup_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    """Seen live: the engine serves 175 to 498 s after the API starts; a probe for it killed
    every worker. The gate's real probe set holds the database and the queue only."""
    from src.config import frame_engine

    monkeypatch.undo()  # the conftest binds an empty probe set; this test reads the real one
    monkeypatch.setattr(
        frame_engine, 'frame_engine_url', lambda: pytest.fail('the gate asked for the engine url')
    )
    assert set(startup_gate.startup_probes()) == {'database', 'queue'}


def test_the_start_completes_while_the_engine_is_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tritonclient.grpc as frame_engine_grpc

    from src.db import schema_check

    def unreachable(*_a: object, **_k: object) -> None:
        pytest.fail('the gate called the engine')

    monkeypatch.setattr(frame_engine_grpc, 'InferenceServerClient', unreachable)
    monkeypatch.setattr(startup_gate, 'startup_probes', lambda: {'database': _up, 'queue': _up})
    monkeypatch.setattr(schema_check, 'check_control_plane', lambda: None)
    monkeypatch.setattr(startup_gate, 'check_control_plane', lambda: None)
    asyncio.run(startup_gate.require_control_plane(ManualClock().clock()))
