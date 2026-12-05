"""The text-line writers send one multi-row INSERT per batch (offline, no database).

The session is a recorder: it keeps every statement and its parameters, so the test proves the
statement count and the row count without a server. A list of parameter sets passed to ``execute``
is a driver ``executemany``, which the server sees as one statement per row; the multi-row
``INSERT ... VALUES (...), (...)`` is one statement and one round trip
(https://docs.sqlalchemy.org/en/20/core/dml.html#sqlalchemy.sql.expression.Insert.values,
"Multiple values"; PostgreSQL 18 ``INSERT``).
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.sql.dml import Insert

from src.db.models.boxes import TextLine
from src.db.repos import video_frames
from src.db.repos.text_search import LINE_INSERT_CHUNK, put_photo_text, replace_item_lines


PROJECT = uuid.uuid4()
LINE = {'text': 'ab', 'box_norm': [0.1, 0.1, 0.2, 0.2], 'confidence': 0.9, 'det_score': 0.8}


class _Rows:
    def __init__(self, rows: list[tuple[int, int]]) -> None:
        self._rows = rows

    def tuples(self) -> _Rows:
        return self

    def all(self) -> list[tuple[int, int]]:
        return self._rows

    def __iter__(self) -> Any:
        return iter(self._rows)


class RecordingSession:
    def __init__(self, photos: dict[int, int] | None = None) -> None:
        self.calls: list[tuple[Any, Any]] = []
        self._photos = photos or {}

    async def execute(self, statement: Any, params: Any = None) -> _Rows:
        self.calls.append((statement, params))
        return _Rows(list(self._photos.items()))

    def text_line_inserts(self) -> list[tuple[Insert, Any]]:
        return [
            (s, p)
            for s, p in self.calls
            if isinstance(s, Insert) and s.table.name == TextLine.__tablename__
        ]


def _bound_rows(statement: Insert) -> int:
    """The row count of the multi-row INSERT: one ``seq`` parameter per row in the compiled statement."""
    params = statement.compile(dialect=postgresql.dialect()).params
    return sum(1 for name in params if name == 'seq' or name.startswith('seq_m'))


def _lines(n: int) -> dict[int, list[dict[str, Any]]]:
    return {1: [dict(LINE) for _ in range(n)]}


@pytest.mark.asyncio
async def test_photo_lines_are_one_insert_for_a_hundred_lines() -> None:
    session = RecordingSession()
    await put_photo_text(session, PROJECT, 7, _lines(100))  # type: ignore[arg-type]
    inserts = session.text_line_inserts()
    assert len(inserts) == 1
    statement, params = inserts[0]
    assert params is None, 'a parameter list is an executemany: one server statement per row'
    assert _bound_rows(statement) == 100


@pytest.mark.asyncio
async def test_photo_lines_beyond_a_chunk_are_one_insert_per_chunk() -> None:
    session = RecordingSession()
    total = LINE_INSERT_CHUNK * 2 + 5
    await put_photo_text(session, PROJECT, 7, _lines(total))  # type: ignore[arg-type]
    inserts = session.text_line_inserts()
    assert len(inserts) == 3
    assert all(params is None for _s, params in inserts)
    assert [_bound_rows(s) for s, _p in inserts] == [LINE_INSERT_CHUNK, LINE_INSERT_CHUNK, 5]


@pytest.mark.asyncio
async def test_item_lines_are_one_insert_for_a_hundred_lines() -> None:
    session = RecordingSession(photos={1: 11})
    await replace_item_lines(session, PROJECT, 7, _lines(100))  # type: ignore[arg-type]
    inserts = session.text_line_inserts()
    assert len(inserts) == 1
    assert inserts[0][1] is None
    assert _bound_rows(inserts[0][0]) == 100


@pytest.mark.asyncio
async def test_no_lines_write_no_insert() -> None:
    session = RecordingSession()
    await put_photo_text(session, PROJECT, 7, {1: []})  # type: ignore[arg-type]
    assert session.text_line_inserts() == []


@pytest.mark.asyncio
async def test_video_frame_lines_are_one_insert_for_a_hundred_lines() -> None:
    session = RecordingSession()
    frames = [
        video_frames.FrameWrite(
            t_s=1.0,
            segment_no=0,
            quality=None,
            motion=None,
            still_key=None,
            vector=None,
            faces=[],
            text_lines=[dict(LINE) for _ in range(100)],
        )
    ]
    await video_frames._store_text(
        session,  # type: ignore[arg-type]
        PROJECT,
        3,
        7,
        {video_frames.frame_time(1.0): 55},
        frames,
    )
    inserts = session.text_line_inserts()
    assert len(inserts) == 1
    assert inserts[0][1] is None
    assert _bound_rows(inserts[0][0]) == 100
