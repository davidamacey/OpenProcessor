"""``GET {L}/photos/{image_id}/text``: the whole-photo lines with boxes (row J1), and ``has_text_lines``.

The offline tests fake the repository; the database tests (marker ``db``, pending the wave run) prove the
statement CT1 against a real PostgreSQL.

Run the database ones: ``.venv/bin/python -m pytest tests/library/test_photo_text_lines.py -m db -q --no-cov``.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from _identity_text_library import bound_library

from src.db.repos import library_photo_reads as reads
from src.routers.curation import library_photos
from src.schemas.curation.library_organise import PhotoTextLines
from src.services.library import photo_text
from src.services.library.photo_text import text_line_wire


IMAGE_ID = uuid.UUID(int=7).hex


def _row(seq: int = 0, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        'seq': seq,
        'text': '555 0100',
        'box_norm': [0.10, 0.20, 0.40, 0.30],
        'polygon': [0.10, 0.20, 0.40, 0.20, 0.40, 0.30, 0.10, 0.30],
        'rec_score': 0.93,
    }
    row.update(over)
    return row


def test_a_line_is_served_with_its_box_polygon_points_and_score() -> None:
    line = text_line_wire(_row(3))
    assert line is not None
    assert (line.seq, line.text) == (3, '555 0100')
    assert line.score == pytest.approx(0.93)
    assert line.box == pytest.approx([0.10, 0.20, 0.40, 0.30])
    assert line.polygon is not None
    assert [pytest.approx(p) for p in line.polygon] == [
        [0.10, 0.20], [0.40, 0.20], [0.40, 0.30], [0.10, 0.30]
    ]  # fmt: skip


@pytest.mark.parametrize('frame', range(1, 9))
def test_the_stored_box_is_already_in_the_displayed_frame_for_every_orientation(frame: int) -> None:
    """The engine turns the pixels by the EXIF orientation before it reads the text
    (``photos.frame`` says which turn), so ``text_lines.box_norm`` is in the oriented photo the viewer
    shows and the faces' boxes share. A second turn here would put every line of a rotated photo in the
    wrong place; the box of each of the eight frames is served as stored."""
    stored = _row(box_norm=[0.05, 0.60, 0.35, 0.90], polygon=None)
    line = text_line_wire({**stored, 'frame': frame})
    assert line is not None
    assert line.box == pytest.approx([0.05, 0.60, 0.35, 0.90])
    assert line.polygon is None


def test_a_box_a_little_outside_the_photo_is_clamped_to_it() -> None:
    line = text_line_wire(_row(box_norm=[-0.02, 0.90, 0.5, 1.03], polygon=None))
    assert line is not None
    assert line.box == pytest.approx([0.0, 0.90, 0.5, 1.0])


def test_a_line_with_no_area_inside_the_photo_is_left_out() -> None:
    assert text_line_wire(_row(box_norm=[1.2, 0.1, 1.5, 0.2], polygon=None)) is None
    assert text_line_wire(_row(box_norm=[0.3, 0.3, 0.3, 0.4], polygon=None)) is None


def test_an_unscored_line_has_no_score() -> None:
    line = text_line_wire(_row(rec_score=None))
    assert line is not None
    assert line.score is None


class _Reads:
    """Records what the service asks and answers the given rows."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.asked: list[tuple[int, bool]] = []

    async def photo_text_lines(
        self, _session: Any, _project: uuid.UUID, photo_key: int, *, hide_marked: bool, cap: int
    ) -> list[dict[str, Any]]:
        assert cap == 128, 'the engine line cap'
        self.asked.append((photo_key, hide_marked))
        return self.rows


def _fake(monkeypatch: pytest.MonkeyPatch, rows: list[dict[str, Any]], *, admitted: bool) -> _Reads:
    fake = _Reads(rows)
    monkeypatch.setattr(photo_text.reads, 'photo_text_lines', fake.photo_text_lines)

    async def texts_admitted(*_a: Any) -> bool:
        return admitted

    monkeypatch.setattr(photo_text, 'texts_admitted', texts_admitted)
    return fake


@pytest.mark.asyncio
async def test_lines_come_in_reading_order_as_the_repository_gives_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _fake(monkeypatch, [_row(0, text='A'), _row(1, text='B')], admitted=True)
    served = await photo_text.photo_text_lines(None, uuid.uuid4(), IMAGE_ID, 11)  # type: ignore[arg-type]
    assert [ln.text for ln in served.lines] == ['A', 'B']
    assert served.image_id == IMAGE_ID
    assert fake.asked == [(11, False)]


@pytest.mark.asyncio
async def test_while_text_on_objects_is_off_the_read_hides_lines_on_a_marked_box(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _fake(monkeypatch, [], admitted=False)
    await photo_text.photo_text_lines(None, uuid.uuid4(), IMAGE_ID, 11)  # type: ignore[arg-type]
    assert fake.asked == [(11, True)]


@pytest.mark.asyncio
async def test_a_library_hides_lines_on_a_box_only_under_row_off_or_an_off_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _Reads([])
    monkeypatch.setattr(photo_text.reads, 'photo_text_lines', fake.photo_text_lines)
    library = uuid.uuid4()
    with bound_library(monkeypatch, library) as state:
        state['row'] = 'off'
        await photo_text.photo_text_lines(None, library, IMAGE_ID, 11)  # type: ignore[arg-type]
        state['row'] = 'raw'
        await photo_text.photo_text_lines(None, library, IMAGE_ID, 12)  # type: ignore[arg-type]
        state['row'] = None  # no row: on by default
        await photo_text.photo_text_lines(None, library, IMAGE_ID, 13)  # type: ignore[arg-type]
        monkeypatch.setenv('OP_IDENTITY_TEXT_MAX_MODE', 'off')
        await photo_text.photo_text_lines(None, library, IMAGE_ID, 14)  # type: ignore[arg-type]
    assert fake.asked == [(11, True), (12, False), (13, False), (14, True)]
    assert state['profile_reads'] == 0


@pytest.mark.asyncio
async def test_the_info_panels_text_and_flag_apply_the_same_policy_as_the_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _fake(monkeypatch, [_row(0, text='A'), _row(1, text='B')], admitted=False)
    joined, has_lines = await photo_text.info_text(None, uuid.uuid4(), 11)  # type: ignore[arg-type]
    assert fake.asked == [(11, True)]  # the hide is asked for, as the route asks
    assert (joined, has_lines) == ('A\nB', True)


@pytest.mark.asyncio
async def test_a_line_with_no_area_is_text_but_not_a_line_to_pick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake(monkeypatch, [_row(0, text='flat', box_norm=[0.3, 0.3, 0.3, 0.3])], admitted=True)
    assert await photo_text.info_text(None, uuid.uuid4(), 11) == ('flat', False)  # type: ignore[arg-type]
    _fake(monkeypatch, [], admitted=True)
    assert await photo_text.info_text(None, uuid.uuid4(), 11) == ('', False)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_a_photo_with_no_text_answers_an_empty_list(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake(monkeypatch, [], admitted=True)
    served = await photo_text.photo_text_lines(None, uuid.uuid4(), IMAGE_ID, 11)  # type: ignore[arg-type]
    assert served == PhotoTextLines(image_id=IMAGE_ID, lines=[])


@pytest.mark.asyncio
async def test_the_route_is_one_service_call_and_an_unknown_id_is_404(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.exceptions import RequestRejectedError

    @asynccontextmanager
    async def tx(*_a: Any):
        yield

    async def found(_s: Any, _p: Any, image_id: str) -> Any:
        if image_id != IMAGE_ID:
            raise RequestRejectedError(status_code=404, detail=f'image not found: {image_id}')
        return SimpleNamespace(photo_key=11)

    async def served(_s: Any, _p: Any, image_id: str, key: int) -> PhotoTextLines:
        assert key == 11
        return PhotoTextLines(image_id=image_id, lines=[])

    monkeypatch.setattr(library_photos, 'project_tx', tx)
    monkeypatch.setattr(library_photos, 'current_project_id', uuid.uuid4)
    monkeypatch.setattr(library_photos, 'find_photo', found)
    monkeypatch.setattr(library_photos, 'photo_text_lines', served)
    got = await library_photos.get_photo_text_lines(IMAGE_ID, SimpleNamespace())  # type: ignore[arg-type]
    assert got.lines == []
    with pytest.raises(RequestRejectedError) as caught:
        await library_photos.get_photo_text_lines(uuid.UUID(int=8).hex, SimpleNamespace())  # type: ignore[arg-type]
    assert caught.value.status_code == 404


def test_the_statement_names_the_photo_index_and_the_line_cap() -> None:
    sql = str(reads.TEXT_LINES_SQL)
    assert 'item_key IS NULL' in sql
    assert 'ORDER BY tl.seq' in sql
    assert 'LIMIT :cap' in sql


# --- the statement against a real PostgreSQL (pending the wave run) ------------------------------------


def _db_world(pg_env: Any) -> tuple[uuid.UUID, int]:
    """A project with one photo holding three whole-photo lines, one of them on the box of a plate item,
    and one crop line of that item (which is never a whole-photo line)."""
    import psycopg
    from _records_world import make_project_row

    project = make_project_row(pg_env, f'text-{uuid.uuid4().hex[:8]}')
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO analysers (kind, name, version, config_sha256) '
            "VALUES ('text_reader', 'frame_engine_photo_text', '1', %s) ON CONFLICT DO NOTHING",
            ('d' * 64,),
        )
        reader = conn.execute(
            "SELECT analyser_id FROM analysers WHERE kind = 'text_reader' AND config_sha256 = %s",
            ('d' * 64,),
        ).fetchone()[0]  # type: ignore[index]
        photo = conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
            "frame, decode_route, source) VALUES (%s, %s, %s, 'source/a.jpg', 10, 640, 480, 6, 'gpu', 'test') "
            'RETURNING photo_key',
            (project, uuid.uuid5(project, 'a'), b'\x01' * 16),
        ).fetchone()[0]  # type: ignore[index]
        item = conn.execute(
            'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, %s, %s) RETURNING item_key',
            (project, photo, uuid.uuid5(project, 'i')),
        ).fetchone()[0]  # type: ignore[index]
        conn.execute(
            'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, ordinal) '
            "VALUES (%s, %s, 'b0', %s, 'accepted', 0)",
            (project, item, [0.5, 0.5, 0.9, 0.6]),
        )
        for seq, (words, box) in enumerate(
            [
                ('OPEN', [0.1, 0.1, 0.3, 0.2]),
                ('AB12 CDE', [0.52, 0.52, 0.88, 0.58]),
                ('555 0100', [0.1, 0.7, 0.4, 0.8]),
            ]
        ):
            conn.execute(
                'INSERT INTO text_lines (project_id, photo_key, item_key, analyser_id, seq, text, box_norm, '
                'rec_score) VALUES (%s, %s, NULL, %s, %s, %s, %s, 0.9)',
                (project, photo, reader, seq, words, box),
            )
        conn.execute(
            'INSERT INTO text_lines (project_id, photo_key, item_key, analyser_id, seq, text, box_norm) '
            'VALUES (%s, %s, %s, %s, 0, %s, %s)',
            (project, photo, item, reader, 'AB12 CDE', [0.0, 0.0, 1.0, 1.0]),
        )
    return project, int(photo)


async def _lines(project: uuid.UUID, photo: int, *, hide: bool, cap: int = 128) -> list[str]:
    from src.db.session import async_session_factory, project_tx

    async with async_session_factory()() as session, project_tx(session, project):
        rows = await reads.photo_text_lines(session, project, photo, hide_marked=hide, cap=cap)
    return [r['text'] for r in rows]


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_a_plate_line_is_hidden_only_while_text_on_objects_is_off(pg_env: Any) -> None:
    import asyncio

    project, photo = _db_world(pg_env)
    assert asyncio.run(_lines(project, photo, hide=False)) == ['OPEN', 'AB12 CDE', '555 0100']
    assert asyncio.run(_lines(project, photo, hide=True)) == ['OPEN', '555 0100']
    assert asyncio.run(_lines(project, photo, hide=False, cap=2)) == ['OPEN', 'AB12 CDE']


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_the_detail_says_whether_the_photo_has_text_lines(pg_env: Any) -> None:
    import asyncio

    import psycopg

    from src.db.session import async_session_factory, project_tx
    from src.services.library.photo_detail import read_photo_detail

    project, photo = _db_world(pg_env)

    async def has_lines() -> bool:
        async with async_session_factory()() as session, project_tx(session, project):
            detail = await read_photo_detail(session, project, 'store', photo)
        assert detail is not None
        return detail.has_text_lines

    assert asyncio.run(has_lines()) is True
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM text_lines WHERE photo_key = %s', (photo,))
    assert asyncio.run(has_lines()) is False
