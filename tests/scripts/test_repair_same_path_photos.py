"""``scripts/curation/repair_same_path_photos.py``: the dry run lists and starts nothing, ``--apply`` is the job.

The session factory, the job start and the wait are replaced by recorders, and the survey by a fixed list of plans.
Exit codes: 0 listed or done, 1 the job failed or the start was refused.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.curation import repair_same_path_photos as script
from src.core.exceptions import RequestRejectedError
from src.services.erasure.purge_jobs import PurgeFailedError
from src.services.library import path_repair as pr


PROJECT = uuid.UUID(int=3)
T0 = dt.datetime(2026, 1, 2, 3, 4, tzinfo=dt.UTC)
KEPT_ID = 'a' * 32
DROPPED_ID = 'b' * 32


def _plan(action: pr.Action, key: str = 'source/lib/a.jpg') -> pr.GroupPlan:
    members = (
        pr.Member(10, T0, 0, KEPT_ID),
        pr.Member(11, T0 + dt.timedelta(days=1), 2, DROPPED_ID),
    )
    return pr.GroupPlan(pr.Group(key, members, False), action, 10, (11,))


def args(*, apply: bool = False, include_claimed: bool = False) -> argparse.Namespace:
    return argparse.Namespace(apply=apply, include_claimed=include_claimed, wait=5.0)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'plans': [_plan(pr.Action.REPAIR), _plan(pr.Action.CLAIMS_REFUSED, 'source/lib/b.jpg')],
        'started': [],
        'status': 'completed',
        'start_error': None,
        'asked_claimed': None,
    }

    async def survey(_opener: Any, _project: Any, *, include_claimed: bool) -> Any:
        state['asked_claimed'] = include_claimed
        yield state['plans']

    @asynccontextmanager
    async def session():
        yield object()

    async def start(
        _session: Any, kind: str, project: uuid.UUID, *, params: dict[str, Any], requested_by: str
    ) -> Any:
        assert (kind, project) == ('library_path_repair', PROJECT)
        if state['start_error'] is not None:
            raise state['start_error']
        state['started'].append((params, requested_by))
        return SimpleNamespace(job=SimpleNamespace(id=uuid.UUID(int=5)))

    async def wait(_project: uuid.UUID, _job: uuid.UUID, _deadline: float) -> Any:
        return SimpleNamespace(status=state['status'], result={'photos_removed': 1})

    monkeypatch.setattr(pr, 'survey_pages', survey)
    monkeypatch.setattr(script, 'async_session_factory', lambda: session)
    monkeypatch.setattr(script, 'start_job', start)
    monkeypatch.setattr(script, 'wait_for', wait)
    return state


@pytest.mark.asyncio
async def test_a_dry_run_lists_each_group_and_what_apply_would_do_and_starts_nothing(
    world: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert await script._run(args(), PROJECT) == 0

    out = capsys.readouterr().out
    assert world['started'] == []
    assert 'source/lib/a.jpg' in out
    assert f'would keep photo {KEPT_ID} and remove {DROPPED_ID}' in out
    assert f'photo {KEPT_ID}  stored 2026-01-02 03:04' in out
    assert 'refused: a newer photo holds your decisions' in out
    assert not re.search(r'photo (10|11)\b', out), 'a person never reads an integer photo key'
    assert json.loads(out.splitlines()[-2]) == {
        'repair': 1,
        'combine_left_alone': 0,
        'claims_refused': 1,
    }
    assert 'removed with it' in out.splitlines()[-1]


@pytest.mark.asyncio
async def test_the_dry_run_asks_the_survey_the_same_question_the_job_would(
    world: dict[str, Any],
) -> None:
    await script._run(args(include_claimed=True), PROJECT)

    assert world['asked_claimed'] is True


@pytest.mark.asyncio
async def test_apply_starts_the_job_with_the_claim_choice_and_prints_its_result(
    world: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert await script._run(args(apply=True, include_claimed=True), PROJECT) == 0

    assert world['started'] == [({'include_claimed': True}, script.REQUESTER)]
    assert json.loads(capsys.readouterr().out) == {
        'status': 'completed',
        'job': {'photos_removed': 1},
    }


@pytest.mark.asyncio
async def test_a_job_that_did_not_complete_exits_1(world: dict[str, Any]) -> None:
    world['status'] = 'completed_with_errors'
    assert await script._run(args(apply=True), PROJECT) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'error',
    [
        RequestRejectedError(409, {'error': 'job_busy'}),
        PurgeFailedError('still running; are the library workers running?'),
    ],
)
async def test_a_busy_library_or_a_late_job_exits_1(
    world: dict[str, Any], error: Exception
) -> None:
    world['start_error'] = error
    assert await script._run(args(apply=True), PROJECT) == 1
