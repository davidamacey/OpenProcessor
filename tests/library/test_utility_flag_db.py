"""``photo_state.utility_by_metadata`` against a database (pending the wave run).

The verdict of the metadata utility rule is stored by the ``photo_state`` writer, so a memory's
eligibility reads a column. These tests prove the writer keeps it current when the capture row or the file
name changes, that the set-based backfill of the migration gives the Python rule's answer on every rule, and
that a photo marked is kept out of the pool.
"""

from __future__ import annotations

import datetime as dt
import importlib
import os
import uuid
from typing import Any

import pytest
from _exclusion_worlds import _refold, _sql
from _memories_world import meanings_off, pool

from src.db.repos.photos import NewPhoto, insert_photos
from src.db.session import async_session_factory, project_tx
from src.domain.utility_metadata import utility_by_metadata


pytestmark = [pytest.mark.db, pytest.mark.asyncio]


@pytest.fixture(autouse=True)
def _meanings_off(monkeypatch: pytest.MonkeyPatch) -> None:
    meanings_off(monkeypatch)


# (file name, width, height, camera make, camera model, software)
CASES = [
    ('IMG_0001.jpg', 4000, 3000, 'Canon', 'EOS R5', None),
    ('Screenshot 2024-01-01 at 10.10.10.png', 4000, 3000, None, None, None),
    ('/home/u/pics/Scan 12.jpeg', 4000, 3000, 'Canon', None, None),
    ('Scandinavia.jpg', 4000, 3000, None, None, None),
    ('IMG_0002.jpg', 4000, 3000, 'Canon', 'EOS R5', 'Snagit 2024'),
    ('plain.png', 4000, 3000, None, None, None),
    ('plain.webp', 4000, 3000, 'Pixel', None, None),
    ('plain.PNG', 4000, 3000, '', '', None),
    ('IMG_0003.jpg', 1170, 2532, None, None, None),
    ('IMG_0004.jpg', 2532, 1170, None, None, None),
    ('IMG_0005.jpg', 1170, 2532, None, 'iPhone 14', None),
    (None, 1080, 2400, None, None, None),
    (None, 4000, 3000, None, None, 'Adobe Scan'),
    ('C:\\Users\\u\\scan0001.jpg', 4000, 3000, None, None, None),
]


async def _flags(world: dict[str, Any], keys: list[int]) -> dict[int, bool]:
    return {
        int(k): bool(f)
        for k, f in _sql(
            world['pg'],
            'SELECT photo_key, utility_by_metadata FROM photo_state WHERE photo_key = ANY(%s)',
            keys,
        )
    }


async def _store(world: dict[str, Any]) -> list[int]:
    """One photo per case, stored the way an ingest stores it, its capture row written by hand."""
    from _exclusion_worlds import _analyser

    from src.config.project_context import bind_project
    from src.services.projects.records import record_from_row
    from src.services.projects.store import get_row

    pg, project = world['pg'], world['project']
    ((slug,),) = _sql(pg, 'SELECT slug FROM projects WHERE id = %s', project)
    photos = [
        NewPhoto(
            uuid.uuid4().hex, os.urandom(16), os.urandom(32), f'p/flag-{i}.jpg', 10, w, h, 1,
            'gpu', 'upload', file_name,
        )
        for i, (file_name, w, h, *_rest) in enumerate(CASES)
    ]  # fmt: skip
    with bind_project(record_from_row(await get_row(slug))):
        async with async_session_factory()() as session, project_tx(session, project):
            stored = await insert_photos(session, project, photos)
    keys = [stored[p.image_id] for p in photos]
    parser = _analyser(pg, 'capture_parser')
    when = dt.datetime.combine(dt.date(2019, 6, 20), dt.time(12))
    for key, (_name, _w, _h, make, model, software) in zip(keys, CASES, strict=True):
        _sql(
            pg,
            'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, taken_local, '
            'taken_utc, camera_make, camera_model, software) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)',
            key, project, parser, 'ok', when, when, make, model, software,
        )  # fmt: skip
    await _refold(project, keys)
    return keys


def _expected() -> list[bool]:
    return [
        utility_by_metadata(
            camera_make=make,
            camera_model=model,
            software=software,
            file_name=name,
            width=w,
            height=h,
        )
        is not None
        for name, w, h, make, model, software in CASES
    ]


async def test_the_writer_stores_the_python_rules_verdict_for_every_rule(
    world: dict[str, Any],
) -> None:
    keys = await _store(world)
    flags = await _flags(world, keys)
    assert [flags[k] for k in keys] == _expected()
    assert any(_expected())
    assert not all(_expected())


async def test_the_set_based_backfill_gives_the_python_rules_verdict(world: dict[str, Any]) -> None:
    keys = await _store(world)
    _sql(
        world['pg'],
        'UPDATE photo_state SET utility_by_metadata = false WHERE photo_key = ANY(%s)',
        keys,
    )
    backfill = importlib.import_module('src.db.migrations.versions.0020a_utility_by_metadata')
    _sql(world['pg'], backfill.BACKFILL_SQL)
    flags = await _flags(world, keys)
    assert [flags[k] for k in keys] == _expected()


async def test_a_capture_write_and_a_rename_move_the_verdict_and_the_pool(
    world: dict[str, Any],
) -> None:
    pg, project = world['pg'], world['project']
    photo = world['keys'][4]
    assert photo in await pool(world)
    _sql(pg, "UPDATE photo_capture SET software = 'Greenshot' WHERE photo_key = %s", photo)
    await _refold(project, [photo])
    assert (await _flags(world, [photo]))[photo] is True
    assert photo not in await pool(world)
    _sql(pg, 'UPDATE photo_capture SET software = NULL WHERE photo_key = %s', photo)
    _sql(
        pg,
        "UPDATE photos SET source_identifier = '/a/Screenshot 4.jpg' WHERE photo_key = %s",
        photo,
    )
    await _refold(project, [photo])
    assert (await _flags(world, [photo]))[photo] is True
    _sql(pg, "UPDATE photos SET source_identifier = '/a/IMG_4.jpg' WHERE photo_key = %s", photo)
    await _refold(project, [photo])
    assert (await _flags(world, [photo]))[photo] is False
    assert photo in await pool(world)
