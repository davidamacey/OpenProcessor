"""The set reads of the graph build as SQL with no database (their plans are ``tests/db/test_memory_plans.py``,
pending the wave run)."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, cast

import pytest
from _fakes import FakeResult, FakeSession, Row

from src.db.repos import graph_reads
from src.domain.graph_people import PresenceRow


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = pytest.mark.asyncio

PROJECT = uuid.uuid4()
START = dt.datetime.fromisoformat('2026-12-01T10:00')


def _db(session: FakeSession) -> AsyncSession:
    return cast('AsyncSession', session)


async def test_a_chunk_is_one_keyset_statement_over_the_shown_photos_of_events() -> None:
    session = FakeSession(FakeResult([]))
    await graph_reads.presence_chunk(_db(session), PROJECT, 40, 2_000)
    assert len(session.calls) == 1, 'one statement per chunk'
    sql = session.sql(0)
    assert 'd.entity_key > ' in sql
    assert 'ORDER BY d.entity_key LIMIT' in sql
    assert 'OFFSET' not in sql
    assert "en.kind = 'event'" in sql
    assert 's.trashed_at IS NULL AND NOT s.hidden AND NOT s.archived' in sql, 'only shown photos'
    assert 'es.merged_into IS NULL AND NOT es.hidden' in sql
    assert session.calls[0][1] == {
        'p': PROJECT,
        'after': 40,
        'n': 2_000,
        'owning': ['assigned', 'confirmed'],
    }


async def test_rows_become_presence_rows_and_an_event_without_a_face_photo_has_no_photo() -> None:
    end = START + dt.timedelta(hours=1)
    session = FakeSession(
        FakeResult(
            [
                Row(
                    event_key=1,
                    start_local=START,
                    end_local=end,
                    n_shown=3,
                    photo_key=10,
                    persons=[5, 6],
                ),
                Row(
                    event_key=2,
                    start_local=START,
                    end_local=end,
                    n_shown=None,
                    photo_key=None,
                    persons=None,
                ),
            ]
        )
    )
    rows = await graph_reads.presence_chunk(_db(session), PROJECT, 0, 10)
    assert rows == [
        PresenceRow(1, START, end, 3, 10, (5, 6)),
        PresenceRow(2, START, end, None, None, ()),
    ]


@pytest.mark.parametrize('limit', [0, -1, graph_reads.MAX_EVENTS + 1])
async def test_a_chunk_is_bounded(limit: int) -> None:
    session = FakeSession()
    with pytest.raises(ValueError, match='limit must be'):
        await graph_reads.presence_chunk(_db(session), PROJECT, 0, limit)
    assert session.calls == []
