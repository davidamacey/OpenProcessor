"""``scripts/purge_identity_text.py``: its refusals, its job and its exit codes, offline.

The session factory, the job start and the wait are replaced by recorders; the counts come from a
scripted list. Exit codes: 0 done or dry run, 1 the purge failed or left something, 2 refused.
"""

from __future__ import annotations

import argparse
import json
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import purge_identity_text as script
from src.core.exceptions import RequestRejectedError
from src.services.erasure.purge_jobs import PurgeFailedError


PROJECT = uuid.UUID(int=3)
FOUND = {'box_texts': 2, 'box_state': 2, 'claims_text_set': 1}
NONE = dict.fromkeys(FOUND, 0)


def args(*, dry_run: bool = False, yes: bool = False) -> argparse.Namespace:
    return argparse.Namespace(dry_run=dry_run, yes=yes, wait=5.0)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'mode': 'off',
        'marked': True,
        'counts': [FOUND, NONE],
        'started': 0,
        'status': 'completed',
        'start_error': None,
    }

    async def counts(_project: uuid.UUID) -> tuple[str, bool, dict[str, int]]:
        return state['mode'], state['marked'], state['counts'].pop(0)

    @asynccontextmanager
    async def session():
        yield object()

    async def start(_session: Any, kind: str, project: uuid.UUID, *, requested_by: str) -> Any:
        assert (kind, project) == ('identity_text_purge', PROJECT)
        if state['start_error'] is not None:
            raise state['start_error']
        state['started'] += 1
        return SimpleNamespace(job=SimpleNamespace(id=uuid.UUID(int=5)))

    async def wait(_project: uuid.UUID, _job: uuid.UUID, _deadline: float) -> Any:
        return SimpleNamespace(
            id='j', status=state['status'], error_message='boom', result={'photos_seen': 3}
        )

    monkeypatch.setattr(script, '_counts', counts)
    monkeypatch.setattr(script, 'async_session_factory', lambda: session)
    monkeypatch.setattr(script, 'start_job', start)
    monkeypatch.setattr(script, 'wait_for', wait)
    return state


@pytest.mark.asyncio
async def test_a_dry_run_prints_the_counts_and_starts_nothing(
    world: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert await script._run(args(dry_run=True), PROJECT) == 0
    assert json.loads(capsys.readouterr().out) == {'mode': 'off', 'marked': True, 'counts': FOUND}
    assert world['started'] == 0


@pytest.mark.asyncio
async def test_a_library_whose_profile_marks_nothing_refuses_a_real_purge(
    world: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    world['marked'] = False
    assert await script._run(args(yes=True), PROJECT) == 2
    assert world['started'] == 0
    assert 'marks identity text' in capsys.readouterr().err


@pytest.mark.asyncio
async def test_no_flag_refuses_and_starts_nothing(world: dict[str, Any]) -> None:
    assert await script._run(args(), PROJECT) == 2
    assert world['started'] == 0


@pytest.mark.asyncio
async def test_a_mode_that_is_not_off_refuses_a_real_purge(
    world: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    world['mode'] = 'raw'
    assert await script._run(args(yes=True), PROJECT) == 2
    assert world['started'] == 0
    assert 'not off' in capsys.readouterr().err


@pytest.mark.asyncio
async def test_a_purge_that_leaves_nothing_exits_0_and_prints_counts_only(
    world: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert await script._run(args(yes=True), PROJECT) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {'before': FOUND, 'after': NONE, 'job': {'photos_seen': 3}}
    assert world['started'] == 1


@pytest.mark.asyncio
async def test_a_purge_that_leaves_a_row_exits_1(world: dict[str, Any]) -> None:
    world['counts'] = [FOUND, {**NONE, 'box_state': 1}]
    assert await script._run(args(yes=True), PROJECT) == 1


@pytest.mark.asyncio
async def test_a_job_that_did_not_complete_exits_1_with_its_message(
    world: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    world['status'] = 'failed'
    assert await script._run(args(yes=True), PROJECT) == 1
    assert 'boom' in capsys.readouterr().err


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'error',
    [
        RequestRejectedError(409, {'error': 'job_busy'}),
        PurgeFailedError('still running; are the library workers running?'),
    ],
)
async def test_a_busy_group_or_a_late_job_exits_1(world: dict[str, Any], error: Exception) -> None:
    world['start_error'] = error
    assert await script._run(args(yes=True), PROJECT) == 1
