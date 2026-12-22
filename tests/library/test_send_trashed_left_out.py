"""Send to project resolves photos named by id whatever their visibility, then leaves the trashed ones
out and counts them: a trashed photo is not sent, a hidden photo named on purpose is.

Offline: the database reads are replaced by fakes at the seams the service names (the selection
walk, the trash lookup, the session), so the rule is tested without a database; the same rule over
real rows is in ``test_send_to_project.py`` (marker ``db``).
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.db.repos import library_trash
from src.schemas.curation.library_organise import LibrarySelection
from src.schemas.curation.library_people import (
    NewProject,
    NewProjectTarget,
    SendToProjectRequest,
    SendToProjectResponse,
)
from src.services.library import send_to_project as send


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

PROJECT = uuid.uuid4()
IMAGE_ID = '0198c2e0-0000-7000-8000-000000000001'
NOW = dt.datetime(2026, 11, 24, tzinfo=dt.UTC)


@dataclass(frozen=True)
class _Scope:
    """The send's scope: the service replaces its ``exclusion_rules`` for the named walk."""

    exclusion_rules: tuple[object, ...] = ()


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


@asynccontextmanager
async def _tx(_session: Any, _project: uuid.UUID) -> AsyncIterator[None]:
    yield


def _world(
    monkeypatch: pytest.MonkeyPatch,
    *,
    resolved: Sequence[int],
    trashed: Sequence[int],
    videos: Sequence[int] = (),
    blocked: Sequence[int] = (),
) -> list[list[int]]:
    """The walk answers ``resolved`` in two chunks (whatever the visibility, as the named part of the
    resolver does); the trash lookup knows ``trashed``. Returns the key lists each lookup was asked."""
    asked: list[list[int]] = []

    async def scope(*_a: Any) -> _Scope:
        return _Scope()

    async def every_photo_kept(_session: Any, _scope: Any, keys: Sequence[int]) -> list[int]:
        return [k for k in keys if k not in blocked]

    async def count(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(capped=False)

    async def walk(*_a: Any, **_k: Any) -> AsyncIterator[Any]:
        half = len(resolved) // 2
        for part in (resolved[:half], resolved[half:]):
            yield SimpleNamespace(photo_keys=tuple(part))

    async def trashed_at_of(
        _session: Any, _project: uuid.UUID, keys: Sequence[int]
    ) -> dict[int, dt.datetime]:
        asked.append(sorted(keys))
        return {k: NOW for k in keys if k in trashed}

    async def hidden_of(_session: Any, _project: uuid.UUID, _keys: Sequence[int]) -> set[int]:
        return set()

    async def video_keys_among(_session: Any, keys: Sequence[int]) -> tuple[int, ...]:
        return tuple(sorted(k for k in keys if k in videos))

    monkeypatch.setattr(send, 'video_keys_among', video_keys_among)
    monkeypatch.setattr(send, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(send, 'project_tx', _tx)
    monkeypatch.setattr(send, 'selection_scope', scope)
    monkeypatch.setattr(send, 'created_photo_keys', every_photo_kept)
    monkeypatch.setattr(send.query, 'count_selection', count)
    monkeypatch.setattr(send.query, 'resolve_selection', walk)
    monkeypatch.setattr(library_trash, 'trashed_at_of', trashed_at_of)
    monkeypatch.setattr(library_trash, 'hidden_of', hidden_of)
    return asked


SELECTION = LibrarySelection(image_ids=[IMAGE_ID])


@pytest.mark.asyncio
async def test_a_trashed_photo_named_by_id_is_left_out_and_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _world(monkeypatch, resolved=[7, 3, 9, 5], trashed=[9])

    sent = await send.resolve_photos_to_send(PROJECT, SELECTION)

    assert sent.keys == (3, 5, 7)
    assert sent.n_left_out_trashed == 1


@pytest.mark.asyncio
async def test_a_hidden_photo_named_by_id_is_sent_it_is_not_in_the_trash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hidden photos are only filtered out of lists; naming one is a deliberate act."""
    _world(monkeypatch, resolved=[4, 8], trashed=[])

    sent = await send.resolve_photos_to_send(PROJECT, SELECTION)

    assert sent.keys == (4, 8)
    assert sent.n_left_out_trashed == 0


@pytest.mark.asyncio
async def test_a_video_among_the_keys_is_split_out_so_it_is_never_counted_as_a_photo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _world(monkeypatch, resolved=[1, 2, 3, 4], trashed=[], videos=[2, 4])

    sent = await send.resolve_photos_to_send(PROJECT, SELECTION)

    assert (sent.keys, sent.video_keys) == ((1, 3), (2, 4))


@pytest.mark.asyncio
async def test_a_trashed_video_is_left_out_and_counted_like_a_trashed_photo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _world(monkeypatch, resolved=[1, 2, 3, 4], trashed=[4], videos=[2, 4])

    sent = await send.resolve_photos_to_send(PROJECT, SELECTION)

    assert (sent.keys, sent.video_keys, sent.n_left_out_trashed) == ((1, 3), (2,), 1)


@pytest.mark.asyncio
async def test_a_video_the_rules_or_the_locked_folder_keep_in_is_left_out_and_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The created clauses (block and hide rules, the locked folder) run over every key before the videos are split
    out, so a video they take is neither sent nor counted as a photo."""
    _world(monkeypatch, resolved=[1, 2, 3, 4], trashed=[], videos=[2, 4], blocked=[2, 3])

    sent = await send.resolve_photos_to_send(PROJECT, SELECTION)

    assert (sent.keys, sent.video_keys, sent.n_left_out_by_rules) == ((1,), (4,), 2)


@pytest.mark.asyncio
async def test_a_selection_that_is_all_trashed_sends_nothing_and_says_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _world(monkeypatch, resolved=[1, 2], trashed=[1, 2])

    sent = await send.resolve_photos_to_send(PROJECT, SELECTION)

    assert (sent.keys, sent.n_left_out_trashed) == ((), 2)


@pytest.mark.asyncio
async def test_the_trash_is_looked_up_in_bounded_statements_not_one_per_photo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys = list(range(1, 2 * send.LOOKUP_CHUNK + 6))
    asked = _world(monkeypatch, resolved=keys, trashed=[3])

    sent = await send.resolve_photos_to_send(PROJECT, SELECTION)

    assert [len(a) for a in asked] == [send.LOOKUP_CHUNK, send.LOOKUP_CHUNK, 5]
    assert sent.n_left_out_trashed == 1
    assert 3 not in sent.keys


@pytest.mark.asyncio
async def test_the_answer_carries_the_trashed_count_apart_from_the_rules_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _world(monkeypatch, resolved=[1, 2, 3], trashed=[2])

    async def free(_target: Any) -> None:
        return None

    async def held(
        _library: uuid.UUID,
        _target: Any,
        keys: Sequence[int],
        *,
        include_items: bool,
        video_keys: Sequence[int],
    ) -> send.SendCounts:
        assert include_items
        assert tuple(video_keys) == ()
        return send.SendCounts(tuple(keys), 0, {})

    monkeypatch.setattr(send, '_new_slug_is_free', free)
    monkeypatch.setattr(send, 'count_send', held)
    request = SendToProjectRequest(
        selection=SELECTION,
        target=NewProjectTarget(new=NewProject(slug='fresh', display_name='Fresh')),
        dry_run=True,
    )

    answer = await send.send_to_project(PROJECT, request)

    assert (answer.n_photos, answer.n_left_out_trashed, answer.n_left_out_by_rules) == (2, 1, 0)


def test_the_wire_field_is_an_integer_defaulting_to_zero() -> None:
    field = SendToProjectResponse.model_fields['n_left_out_trashed']
    assert field.annotation is int
    assert field.default == 0
