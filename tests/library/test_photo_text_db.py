"""The whole-photo text writer and the search row it feeds, against a real PostgreSQL (pending the wave run).

Run: ``.venv/bin/python -m pytest tests/library/test_photo_text_db.py -m db -q --no-cov``; passes when
every test passes.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import psycopg
import pytest
from _records_world import make_project_row
from sqlalchemy import text

from src.db.repos.search_copy import rebuild_sql, refresh
from src.db.repos.text_search import put_photo_text
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _photo(conn: Any, project: uuid.UUID, name: str) -> int:
    row = conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        "frame, decode_route, source) VALUES (%s, %s, %s, %s, 10, 640, 480, 1, 'gpu', 'test') "
        'RETURNING photo_key',
        (project, uuid.uuid5(project, name), bytes([len(name)]) * 16, f'source/{name}.jpg'),
    ).fetchone()
    return int(row[0])


def _item(conn: Any, project: uuid.UUID, photo_key: int, name: str) -> int:
    row = conn.execute(
        'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, %s, %s) RETURNING item_key',
        (project, photo_key, uuid.uuid5(project, name)),
    ).fetchone()
    return int(row[0])


def _reader(conn: Any) -> int:
    conn.execute(
        'INSERT INTO analysers (kind, name, version, config_sha256) '
        "VALUES ('text_reader', 'frame_engine_photo_text', '1', %s) ON CONFLICT DO NOTHING",
        ('d' * 64,),
    )
    row = conn.execute(
        "SELECT analyser_id FROM analysers WHERE kind = 'text_reader' "
        "AND name = 'frame_engine_photo_text' AND config_sha256 = %s",
        ('d' * 64,),
    ).fetchone()
    return int(row[0])


def _line(words: str, y: float) -> dict[str, Any]:
    return {
        'text': words,
        'box_norm': [0.1, y, 0.5, y + 0.1],
        'polygon': [0.1, y, 0.5, y, 0.5, y + 0.1, 0.1, y + 0.1],
        'det_score': 0.7,
        'rec_score': 0.9,
    }


@pytest.fixture
def seeded(pg_env: Any) -> tuple[uuid.UUID, int, int, int, int]:
    # not the ``world`` fixture: the library conftest overrides that name with an eight-photo dict
    world = make_project_row(pg_env, f'text-{uuid.uuid4().hex[:8]}')
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        reader = _reader(conn)
        first = _photo(conn, world, 'p0')
        second = _photo(conn, world, 'p1')
        crop = _item(conn, world, first, 'i0')
    return world, reader, first, second, crop


async def _read(project: uuid.UUID, sql: str, **args: Any) -> list[Any]:
    async with async_session_factory()() as session, project_tx(session, project):
        return list((await session.execute(text(sql), args)).all())


async def _put(project: uuid.UUID, reader: int, lines: dict[int, list[dict[str, Any]]]) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        await put_photo_text(session, project, reader, lines)
        await refresh(session, sorted(lines))


def test_lines_are_stored_in_reading_order_replaced_and_found_by_word(
    seeded: tuple[uuid.UUID, int, int, int, int],
) -> None:
    project, reader, first, second, _crop = seeded
    asyncio.run(_put(project, reader, {first: [_line('MAIN ST', 0.1), _line('open late', 0.3)]}))
    rows = asyncio.run(
        _read(
            project,
            'SELECT seq, text, item_key, analyser_id FROM text_lines WHERE photo_key = :k '
            'ORDER BY seq',
            k=first,
        )
    )
    assert [tuple(r) for r in rows] == [
        (0, 'MAIN ST', None, reader),
        (1, 'open late', None, reader),
    ]
    found = asyncio.run(
        _read(
            project, "SELECT photo_key FROM photo_search WHERE doc @@ to_tsquery('simple', 'main')"
        )
    )
    assert [r[0] for r in found] == [first]

    asyncio.run(_put(project, reader, {first: [_line('closed', 0.1)], second: []}))
    rows = asyncio.run(
        _read(project, 'SELECT text FROM text_lines WHERE photo_key = :k ORDER BY seq', k=first)
    )
    assert [r[0] for r in rows] == ['closed']
    gone = asyncio.run(
        _read(
            project, "SELECT photo_key FROM photo_search WHERE doc @@ to_tsquery('simple', 'main')"
        )
    )
    assert gone == []


def test_the_crop_lines_of_the_photos_items_are_not_touched(
    seeded: tuple[uuid.UUID, int, int, int, int], pg_env: Any
) -> None:
    project, reader, first, _second, crop = seeded
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO text_lines (project_id, photo_key, item_key, analyser_id, seq, text, box_norm) '
            "VALUES (%s, %s, %s, %s, 0, 'PLATE 1', '{0.1,0.1,0.5,0.2}')",
            (project, first, crop, reader),
        )
    asyncio.run(_put(project, reader, {first: [_line('MAIN ST', 0.1)]}))
    asyncio.run(_put(project, reader, {first: [_line('SIDE ST', 0.1)]}))
    rows = asyncio.run(
        _read(
            project,
            'SELECT text, item_key FROM text_lines WHERE photo_key = :k ORDER BY text',
            k=first,
        )
    )
    assert [tuple(r) for r in rows] == [('PLATE 1', crop), ('SIDE ST', None)]


_ACCENTED = (
    "SELECT photo_key FROM photo_search WHERE doc @@ websearch_to_tsquery('{config}', '{words}')"
)


def test_the_search_copy_finds_a_word_with_or_without_its_accents(
    seeded: tuple[uuid.UUID, int, int, int, int],
) -> None:
    project, reader, first, second, _crop = seeded
    asyncio.run(
        _put(project, reader, {first: [_line('Café Zürich', 0.1)], second: [_line('cafe', 0.1)]})
    )

    def found(words: str) -> list[int]:
        rows = asyncio.run(_read(project, _ACCENTED.format(config='op_simple', words=words)))
        return sorted(r[0] for r in rows)

    assert found('cafe zurich') == [first]
    assert found('CAFÉ ZÜRICH') == [first]
    assert found('café') == sorted([first, second])
    assert found('cafe') == sorted([first, second])


def test_rebuilding_with_the_configuration_makes_a_simple_document_accent_blind(
    seeded: tuple[uuid.UUID, int, int, int, int], pg_env: Any
) -> None:
    project, reader, first, _second, _crop = seeded
    asyncio.run(_put(project, reader, {first: [_line('Café', 0.1)]}))
    plain = _ACCENTED.format(config='op_simple', words='cafe')
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(rebuild_sql('simple'))
        assert asyncio.run(_read(project, plain)) == []
        conn.execute(rebuild_sql('op_simple'))
    assert [r[0] for r in asyncio.run(_read(project, plain))] == [first]
