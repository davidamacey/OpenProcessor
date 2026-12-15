"""A cover is a photo with a picture to show: never a video the analysis has not made a poster for.

A video's thumbnail is cut from its poster, which the video analysis writes (a video that is queued,
running or refused has none), so ``GET .../images/{id}/thumbnail`` of such a video answers the typed
``source_missing`` 404. Every statement that picks a cover keeps :data:`COVER_READY` in its choice. These
tests read the statements the code sends (no database); the behaviour against rows is in
``tests/library/test_cover_ready_rows.py`` (pending the wave run).
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from src.db.queries.cover_ready import COVER_READY
from src.db.repos import (
    library_albums,
    library_event_reads,
    library_memory_views,
    library_place_reads as place_reads,
    meaning_reads,
)
from tests._fake_args import fake_session


class _Capture:
    """A session that keeps the text and binds of the statements sent to it and answers no rows."""

    def __init__(self) -> None:
        self.statements: list[str] = []

    async def execute(self, statement: Any, params: Any = None) -> Any:
        self.statements.append(str(statement))
        return iter(())


def test_the_ready_test_is_about_the_photo_state_row_and_the_video_poster() -> None:
    assert 's.media_kind' in COVER_READY
    assert 'library_videos' in COVER_READY
    assert 'analysed_at IS NOT NULL' in COVER_READY


@pytest.mark.parametrize('level', ['country', 'admin1', 'locality', 'point'])
def test_a_place_cover_is_the_newest_ready_photo_of_the_group(level: Any) -> None:
    sql = place_reads.places_sql(level, ['s.project_id = :project'], parent=None, after=False)
    assert f'max(s.photo_key) FILTER (WHERE {COVER_READY}) AS cover' in sql
    assert 'max(s.photo_key) AS cover' not in sql


def test_an_event_cover_is_the_first_ready_photo_by_time() -> None:
    session = _Capture()
    asyncio.run(
        library_event_reads.member_summaries(fake_session(session), [1], ['s.project_id = :p'], {})
    )
    [sql] = session.statements
    assert f'FILTER (WHERE {COVER_READY})' in sql
    assert sql.index('FILTER') < sql.index('AS cover')


def test_a_memory_cover_prefers_a_ready_photo_before_any_other_rule() -> None:
    session = _Capture()
    asyncio.run(
        library_memory_views.eligible_covers(
            fake_session(session), _PROJECT, [1], ['s.project_id = :p'], {}
        )
    )
    [sql] = session.statements
    order = sql[sql.index('ORDER BY m.entity_key') :]
    assert order.startswith(f'ORDER BY m.entity_key, NOT {COVER_READY}, ')


def test_an_album_first_photo_cover_is_a_ready_photo() -> None:
    sql = library_albums._rows_sql('entity_state', [])
    lateral = sql[sql.index('LEFT JOIN LATERAL') :]
    assert COVER_READY in lateral


def test_a_thing_cover_is_a_ready_photo() -> None:
    session = _Capture()
    asyncio.run(
        meaning_reads.cover_photos(fake_session(session), _PROJECT, [1], ['s.hidden IS FALSE'], {})
    )
    [sql] = session.statements
    assert f'AND {COVER_READY}' in sql


_PROJECT = __import__('uuid').UUID(int=1)
