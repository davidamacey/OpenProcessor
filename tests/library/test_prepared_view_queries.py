"""The play routes (file, remux, HLS) read a video and its prepared version in one statement.

Each request opens a project transaction already (scope setting, commit); the old read ran
``video_by_image_id`` and then ``lifecycle.view``, one more round trip per request on the hottest routes.
A fake session counts the statements the read sends; the plan of the statement is a database test
(``tests/db/test_video_playables_plans.py``).
"""

from __future__ import annotations

import contextlib
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.services.library.video import prepared_files


pytestmark = pytest.mark.asyncio

PROJECT = uuid.uuid4()
VIDEO = uuid.uuid4()
COLUMNS: dict[str, Any] = {
    'playable_key': 7,
    'state': 'ready',
    'job_id': None,
    'job_status': None,
    'ready_s': 12.5,
    'bytes': 4_000,
    'failure': None,
    'dead': False,
    'since_update_s': 3.0,
    'attempts': 1,
    'facts_digest': None,
}


class FakeResult:
    def __init__(self, row: SimpleNamespace | None) -> None:
        self._row = row

    def first(self) -> SimpleNamespace | None:
        return self._row

    def one_or_none(self) -> SimpleNamespace | None:
        return self._row


class FakeSession:
    """Answers every statement with one row that carries the video and the playable columns."""

    def __init__(self, row: SimpleNamespace | None) -> None:
        self.row = row
        self.statements = 0

    async def execute(self, *_: object, **__: object) -> FakeResult:
        self.statements += 1
        return FakeResult(self.row)


def _factory(session: FakeSession) -> Any:
    @contextlib.asynccontextmanager
    async def opened() -> Any:
        yield session

    return opened


@pytest.fixture(autouse=True)
def no_transaction(monkeypatch: pytest.MonkeyPatch) -> None:
    @contextlib.asynccontextmanager
    async def project_tx(session: object, project: object) -> Any:
        yield session

    monkeypatch.setattr(prepared_files, 'project_tx', project_tx)


def _row(**playable: Any) -> SimpleNamespace:
    video = {'photo_key': 41, '_mapping': {'photo_key': 41}}
    return SimpleNamespace(**video, **{**COLUMNS, **playable})


async def test_a_ready_version_is_read_in_one_statement() -> None:
    session = FakeSession(_row())
    seen = await prepared_files._view(_factory(session), PROJECT, VIDEO, 'remux')
    assert session.statements == 1
    assert seen is not None
    assert (seen.state, seen.playable_key, seen.ready_s, seen.bytes) == ('ready', 7, 12.5, 4_000)


async def test_a_video_with_no_version_is_none_state_in_one_statement() -> None:
    session = FakeSession(_row(playable_key=None))
    seen = await prepared_files._view(_factory(session), PROJECT, VIDEO, 'transcode')
    assert session.statements == 1
    assert seen is not None
    assert (seen.state, seen.playable_key) == ('none', None)


async def test_a_video_this_library_does_not_hold_is_none_in_one_statement() -> None:
    session = FakeSession(None)
    assert await prepared_files._view(_factory(session), PROJECT, VIDEO, 'remux') is None
    assert session.statements == 1
