"""``important_people`` applies the one importance rule of the knowledge graph
(``src.domain.graph_people.is_important``): a named person, or one present on enough distinct local days."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, cast

import pytest
from _fakes import FakeResult, FakeSession, Row

from src.db.repos import library_memory_person_reads as person_reads


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


pytestmark = pytest.mark.asyncio

PROJECT = uuid.uuid4()


def _row(key: int, name: str | None, photos: int, days: int) -> Row:
    return Row(person_key=key, name=name, photo_count=photos, n_days=days)


async def test_a_named_person_and_a_person_present_on_enough_days_are_important() -> None:
    session = FakeSession(
        FakeResult(
            [
                _row(1, 'Ana', 40, 0),
                _row(2, None, 30, 3),
                _row(3, None, 20, 2),
                _row(4, 'Bo', 10, 9),
            ]
        )
    )
    found = await person_reads.important_people(cast('AsyncSession', session), PROJECT, 5, 3)
    assert [(p.person_key, p.name, p.photo_count) for p in found] == [
        (1, 'Ana', 40),
        (2, None, 30),
        (4, 'Bo', 10),
    ]


async def test_the_statement_counts_the_days_of_present_at_per_person_and_keeps_the_photo_floor() -> (
    None
):
    session = FakeSession(FakeResult([]))
    await person_reads.important_people(cast('AsyncSession', session), PROJECT, 5, 3)
    sql = session.sql(0)
    assert "relation = 'present_at'" in sql
    assert 'count(DISTINCT' in sql
    assert 'member_count >= ' in sql
    assert session.calls[0][1] == {'project': PROJECT, 'min': 5}
