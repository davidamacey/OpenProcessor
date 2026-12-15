"""The faces purge removes the blink and smile counts and the ledger rows that say they were made (plan 17 section 3.7,
item 4); offline: the statements are the repository's, the chunk is the purge's own rule.

The faces themselves hold the scores, so their delete takes them; a photo with no face has a counts row of zeros that no
face chunk reaches, so the chunk goes on while counts rows are left even when no face is.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos.projects import ProjectRow
from src.services.erasure import purges, runner
from tests._fake_args import fake_as


PROJECT = fake_as(ProjectRow, SimpleNamespace(id=uuid.uuid4()))


class _Calls:
    def __init__(self, faces: list[Any], traits: list[int]) -> None:
        self.faces, self.traits = faces, traits
        self.forgotten: list[list[int]] = []
        self.taken: list[Any] = []
        self.finished: list[dict[str, int]] = []


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> _Calls:
    state = _Calls(faces=[], traits=[])

    @asynccontextmanager
    async def tx(_session: Any, _reason: str):
        yield None

    class Session:
        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *_exc: object) -> None:
            return None

    async def guard(*_a: Any) -> None:
        return None

    async def first_faces(*_a: Any) -> list[Any]:
        out, state.faces = state.faces, []
        return out

    async def delete_traits(*_a: Any) -> list[int]:
        out, state.traits = state.traits, []
        return out

    async def forget(_s: Any, _p: Any, keys: list[int]) -> None:
        state.forgotten.append(list(keys))

    async def take(_s: Any, _p: Any, faces: list[Any], *_a: Any, **_k: Any):
        state.taken.append(faces)
        return {'faces': len(faces), 'operations': 0}, []

    async def finish(_s: Any, _p: Any, _id: Any, counts: dict[str, int], _entries: Any) -> None:
        state.finished.append(dict(counts))

    monkeypatch.setattr(purges, 'async_session_factory', lambda: Session)
    monkeypatch.setattr(purges, 'deployment_tx', tx)
    monkeypatch.setattr(purges.repo, 'set_guard', guard)
    monkeypatch.setattr(purges.repo, 'finish_chunk', finish)
    monkeypatch.setattr(purges.purge_repo, 'lock_first_faces', first_faces)
    monkeypatch.setattr(purges.purge_repo, 'delete_face_traits', delete_traits)
    monkeypatch.setattr(purges.purge_repo, 'forget_expressions_read', forget)
    monkeypatch.setattr(runner, 'take_faces', take)
    return state


def _row() -> Any:
    return SimpleNamespace(
        id=uuid.uuid4(), project_id=PROJECT.id, state='running', counts={}, pending_files=()
    )


@pytest.mark.asyncio
async def test_a_chunk_deletes_the_counts_and_forgets_the_ledger_rows_of_their_photos(
    calls: _Calls,
) -> None:
    calls.faces, calls.traits = ['f1', 'f2'], [10, 11]
    row, more = await purges._face_chunk(PROJECT, _row())
    assert more
    assert calls.forgotten == [[10, 11]]
    assert row.counts == {'faces': 2, 'operations': 0, 'face_traits': 2}


@pytest.mark.asyncio
async def test_a_photo_with_no_face_still_loses_its_counts(calls: _Calls) -> None:
    calls.faces, calls.traits = [], [10]
    row, more = await purges._face_chunk(PROJECT, _row())
    assert more
    assert calls.taken == []
    assert row.counts['face_traits'] == 1
    assert calls.forgotten == [[10]]


@pytest.mark.asyncio
async def test_nothing_left_ends_the_purge_of_faces(calls: _Calls) -> None:
    row, more = await purges._face_chunk(PROJECT, _row())
    assert not more
    assert calls.finished == []
    assert row.counts == {}


def test_the_audit_counts_name_the_traits() -> None:
    assert 'face_traits' in purges.FACE_COUNTS
