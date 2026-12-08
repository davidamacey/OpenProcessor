"""``GET {L}/people/{person_id}`` under the exclusion rules (audit L1, ruled): a person a hide rule
names is not found, as the people list leaves it out; the face and suggestion counts are those on
the photos in view, so ``Person.face_count`` agrees with the faces list's total.

The DB cases are ``test_exclusion_surfaces.py::test_a_persons_count_cover_and_faces_follow_the_photos_in_view``
and ``::test_a_person_a_hide_rule_names_is_not_found_by_id`` (pending the wave run).
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_people_reads as reads
from src.services.library.exclusion_filters import ViewFilter
from src.services.library.people import listing


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.UUID(int=3)
ROW = reads.PersonRow(
    entity_key=5,
    person_id=uuid.UUID(int=5),
    name='Ana',
    hidden=False,
    photo_count=3,
    revision=1,
    state='active',
    cover_face_id=None,
    cover_key=None,
)


def _install(monkeypatch: pytest.MonkeyPatch, view: ViewFilter) -> list[Any]:
    asked: list[Any] = []

    @asynccontextmanager
    async def no_tx(_session: Any, _project: Any) -> AsyncIterator[None]:
        yield

    async def person(_s: Any, _p: Any, _id: str) -> reads.PersonRow:
        return ROW

    async def the_view(_s: Any, _p: Any) -> ViewFilter:
        return view

    async def counts(_s: Any, _p: Any, key: int, where: Any = (), params: Any = None) -> dict:
        asked.append((key, tuple(where), dict(params or {})))
        return {'assigned': 1, 'suggested': 2}

    async def rows(_s: Any, _p: Any, _v: Any, given: list[Any]) -> list[Any]:
        return given

    async def no_birth_dates(_s: Any, _keys: Any) -> dict:
        return {}

    monkeypatch.setattr(
        listing, 'read_birth_dates', no_birth_dates
    )  # the page reads it since 9685fedff
    monkeypatch.setattr(listing.relations, 'relations_of', AsyncMock(return_value=([], [])))
    monkeypatch.setattr(listing, 'project_tx', no_tx)
    monkeypatch.setattr(listing, 'require_person', person)
    monkeypatch.setattr(listing, 'people_filter', the_view)
    monkeypatch.setattr(listing, 'viewed_rows', rows)
    monkeypatch.setattr(reads, 'face_counts', counts)
    monkeypatch.setattr(reads, 'only_in_locked_photos', AsyncMock(return_value=False))
    return asked


def test_a_person_a_hide_rule_names_is_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, ViewFilter(where=('w',), hidden_persons=frozenset({ROW.entity_key})))
    with pytest.raises(RequestRejectedError) as refused:
        asyncio.run(listing.person_detail(None, PROJECT, str(ROW.person_id)))  # type: ignore[arg-type]
    assert refused.value.status_code == 404


def test_a_write_answers_with_the_page_of_a_person_a_hide_rule_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A merge into, or an edit of, a hidden person is an act on a person the caller named: its
    answer is the page, not the read route's 404 (which was a 404 after the write was done)."""
    _install(monkeypatch, ViewFilter(where=('w',), hidden_persons=frozenset({ROW.entity_key})))
    person = asyncio.run(listing.person_page(None, PROJECT, str(ROW.person_id)))  # type: ignore[arg-type]
    assert (person.name, person.face_count) == ('Ana', 1)


def test_the_face_counts_are_those_on_the_photos_in_view(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _install(monkeypatch, ViewFilter(where=('w',), params={'v': 1}))
    person = asyncio.run(listing.person_detail(None, PROJECT, str(ROW.person_id)))  # type: ignore[arg-type]
    assert asked == [(ROW.entity_key, ('w',), {'v': 1})]
    assert (person.face_count, person.suggested_count) == (1, 2)
