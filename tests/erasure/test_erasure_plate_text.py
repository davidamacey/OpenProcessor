"""The plate-text erasure subject takes the plate text of videos (plan 15 section 4.7), offline.

The listed tables go first (the readings of still boxes and the known vehicles), then the ``region`` still boxes and the
alerts found by plate text, each in chunks that stop when a chunk deletes nothing; the audit row names every step. A
photo erase removes the alerts left with no member. The rows themselves are in ``tests/erasure/test_erasure_runner.py``
(pending the wave run)."""

from __future__ import annotations

import inspect
import uuid
from contextlib import asynccontextmanager
from typing import Any, cast

import pytest

import src.db.models
from src.db.base import Base
from src.services.erasure import catalogue, runner


PROJECT = uuid.UUID(int=3)
JOB = uuid.UUID(int=4)


def test_the_listed_tables_hold_the_video_readings_and_the_known_vehicles() -> None:
    assert {(e.table, e.column) for e in catalogue.PLATE_TEXT_TABLES} == {
        ('still_box_texts', 'still_box_key'),
        ('following_known', 'text_fold'),
    }
    assert src.db.models.__all__  # importing the package registers every table
    for entry in catalogue.PLATE_TEXT_TABLES:
        table = Base.metadata.tables[entry.table]
        assert 'project_id' in table.c
        assert entry.column in table.c


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'left': {'still_box_texts': 3, 'following_known': 1, 'region': 5, 'alerts': 2},
        'log': [],
        'finished': None,
        'chunk': 2,
    }

    def take(name: str):
        async def delete(*_a: Any, **_k: Any) -> int:
            n = min(state['chunk'], state['left'][name])
            state['left'][name] -= n
            if n:
                state['log'].append(name)
            return n

        return delete

    @asynccontextmanager
    async def session():
        yield object()

    @asynccontextmanager
    async def tx(_session: Any, _reason: str):
        yield

    async def text_chunk(_session: Any, _project: Any, table: str, _key: str, _limit: int) -> int:
        return await take(table)()

    async def open_row(*_a: Any, **_k: Any) -> Any:
        return runner.repo.JobRow(JOB, PROJECT, runner.repo.RUNNING, {}, ())

    async def finish_chunk(
        _session: Any, _project: Any, _row: Any, counts: dict[str, int], _files: Any
    ) -> None:
        state['counts'] = dict(counts)

    async def noop(*_a: Any, **_k: Any) -> None:
        return None

    async def finish(_job: Any, kind: str, names: tuple[str, ...]) -> None:
        state['finished'] = (kind, names)

    async def result(_job: Any) -> str:
        return 'result'

    monkeypatch.setattr(runner, 'async_session_factory', lambda: session)
    monkeypatch.setattr(runner, 'deployment_tx', tx)
    monkeypatch.setattr(runner, 'open_row', open_row)
    monkeypatch.setattr(runner, 'finish', finish)
    monkeypatch.setattr(runner, 'result_of', result)
    monkeypatch.setattr(runner.repo, 'set_guard', noop)
    monkeypatch.setattr(runner.repo, 'finish_chunk', finish_chunk)
    monkeypatch.setattr(runner.erasure_text, 'delete_text_chunk', text_chunk)
    monkeypatch.setattr(runner.erasure_text, 'delete_region_boxes_chunk', take('region'))
    monkeypatch.setattr(runner, 'delete_text_alerts', take('alerts'))
    return state


@pytest.mark.asyncio
async def test_a_plate_text_erasure_takes_the_lists_then_the_region_boxes_then_the_text_alerts(
    world: dict[str, Any],
) -> None:
    # `result_of` is stubbed to a string, so the served answer is that string
    assert cast('object', await runner.erase_plate_text(JOB, PROJECT)) == 'result'
    assert world['left'] == dict.fromkeys(world['left'], 0)
    assert world['log'] == [
        'still_box_texts',
        'still_box_texts',
        'following_known',
        'region',
        'region',
        'region',
        'alerts',
    ]
    assert world['counts'] == {
        'still_box_texts': 3,
        'following_known': 1,
        'video_still_boxes': 5,
        'following_alerts': 2,
    }
    kind, names = world['finished']
    assert kind == 'plate_text'
    assert names == ('still_box_texts', 'following_known', 'video_still_boxes', 'following_alerts')


@pytest.mark.asyncio
async def test_a_finished_row_is_not_run_again(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def done(*_a: Any, **_k: Any) -> Any:
        return runner.repo.JobRow(JOB, PROJECT, 'done', {}, ())

    monkeypatch.setattr(runner, 'open_row', done)
    await runner.erase_plate_text(JOB, PROJECT)
    assert world['log'] == []
    assert world['finished'] is None


def test_a_photo_erase_removes_the_alerts_left_with_no_member_after_the_photo_delete() -> None:
    """The cascade of the photo delete takes the tracks and their sightings; an alert none names goes after it."""
    source = inspect.getsource(runner._erase_rows)
    assert source.index('repo.delete_photos(') < source.index('delete_memberless_alerts(session')
