"""A resent photo whose sidecar edits were never imported: the pending mark finishes it.

The import of a sidecar's edits runs after the group transaction. A process killed in between left the
photo stored and its edits unread, and the resend answered ``duplicate``. The group transaction now
marks the photo (``sidecar_import`` ledger row, ``pending``); these offline tests hold what a resend
does with a mark (the statements are in ``tests/db/test_sidecar_marks_plans.py`` and
``tests/library/test_sidecar_import_db.py``, pending the wave run).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest

from src.clients.photo_path_errors import PhotoPathError, PhotoPathUnavailableError
from src.domain.capture_metadata import CaptureMetadata, unknown_capture
from src.services.library.metadata import sidecar_import


PROJECT = uuid.UUID('11111111-2222-4333-8444-555555555555')
EDITS: dict[str, Any] = {
    'origin': '6f1d0c1e-2b0a-4c53-9a53-0d5f4b7c9e11',
    'title': 'Sunset',
    'keywords': ['Trip'],
}


class _Front:
    """The front's capture call: the answer of each storage key."""

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.asked: list[list[str]] = []

    async def capture(self, keys: list[str]) -> list[Any]:
        self.asked.append(list(keys))
        answer = [self.answers[k] for k in keys]
        if any(isinstance(a, PhotoPathUnavailableError) for a in answer):
            raise PhotoPathUnavailableError('down')
        return answer


class _World:
    """What a resend wrote: the imports it asked for and the marks it cleared."""

    def __init__(self) -> None:
        self.settled: list[int] = []
        self.imported: list[dict[int, Any]] = []


def _finish_world(
    monkeypatch: pytest.MonkeyPatch, marks: list[tuple[int, str]], front: _Front
) -> _World:
    world = _World()

    async def settle(_project: uuid.UUID, keys: list[int]) -> None:
        world.settled += keys

    async def import_edits(
        project: uuid.UUID, edits: dict[int, Any], **_kw: Any
    ) -> sidecar_import.ImportOutcome:
        world.imported.append(edits)
        await settle(project, sorted(edits))
        return sidecar_import.ImportOutcome(len(edits), 0)

    monkeypatch.setattr(sidecar_import, '_settle', settle)
    monkeypatch.setattr(sidecar_import, 'import_after_commit', import_edits)

    async def open_marks(_project: uuid.UUID, _ids: list[str]) -> list[tuple[int, str]]:
        return [m for m in marks if m[0] not in world.settled]

    monkeypatch.setattr(sidecar_import, '_open_marks', open_marks)
    monkeypatch.setattr(sidecar_import.photo_path, 'get_photo_path_client', lambda: front)
    return world


def _read(edits: dict[str, Any] | None) -> CaptureMetadata:
    return CaptureMetadata(exif_status='ok', exported_edits=edits)


def test_a_resend_reads_the_sidecar_again_and_finishes_the_photo_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    front = _Front({'source/a.jpg': _read(dict(EDITS))})
    world = _finish_world(monkeypatch, [(4, 'source/a.jpg')], front)
    first = asyncio.run(sidecar_import.finish_pending(PROJECT, ['img-4']))
    assert (first.imported, world.settled) == (1, [4])
    second = asyncio.run(sidecar_import.finish_pending(PROJECT, ['img-4']))
    assert second.imported == 0
    assert front.asked == [['source/a.jpg']]  # the cleared mark asks nothing
    assert len(world.imported) == 1


def test_a_photo_whose_sidecar_is_gone_or_has_no_edits_is_settled_and_imports_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    front = _Front(
        {
            'source/gone.jpg': PhotoPathError(key='k', kind='not_found', detail='no such file'),
            'source/bare.jpg': _read(None),
        }
    )
    world = _finish_world(monkeypatch, [(1, 'source/gone.jpg'), (2, 'source/bare.jpg')], front)
    done = asyncio.run(sidecar_import.finish_pending(PROJECT, ['img-1', 'img-2']))
    assert done.imported == 0
    assert sorted(world.settled) == [1, 2]
    assert world.imported == []


@pytest.mark.parametrize(
    'answer',
    [
        PhotoPathError(key='k', kind='failed', detail='unavailable'),
        unknown_capture(),
        PhotoPathUnavailableError('down'),
    ],
    ids=['reader outage item', 'unknown capture', 'front down'],
)
def test_a_read_that_failed_for_a_reason_of_its_own_leaves_the_mark_for_the_next_resend(
    monkeypatch: pytest.MonkeyPatch, answer: Any
) -> None:
    world = _finish_world(monkeypatch, [(4, 'source/a.jpg')], _Front({'source/a.jpg': answer}))
    done = asyncio.run(sidecar_import.finish_pending(PROJECT, ['img-4']))
    assert (done.imported, world.settled, world.imported) == (0, [], [])


def test_nothing_is_read_when_no_mark_is_open(monkeypatch: pytest.MonkeyPatch) -> None:
    front = _Front({})
    _finish_world(monkeypatch, [], front)
    asyncio.run(sidecar_import.finish_pending(PROJECT, ['img-4']))
    assert front.asked == []
