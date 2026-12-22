"""The ``phone`` import kind on a real PostgreSQL (pending the wave run): what the phone describes (capture
time and place, favourite, album names, caption) folds as any source's does, a second identical batch
writes nothing, and a caption the person changed on the server survives a later batch. The kind runs the
library's own ``apply_batch``; there is no second import path."""

from __future__ import annotations

import asyncio
import datetime as dt
from typing import Any

import pytest
from _metadata_world import Shot, World, state, world
from fixtures.job_rows import sql

from src.schemas.curation.library_tidy import ImportItem
from src.services.library import imports
from src.services.library.metadata import text


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

DEVICE = '6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f'
ALBUM = f'{DEVICE}/album/Lisbon'
SHOT = Shot(local='2019-06-14T18:22:05', offset=60)


def _batch(w: World, **kw: Any) -> list[ImportItem]:
    base: dict[str, Any] = {
        'taken_local': '2019-06-15T11:00:00',
        'offset_minutes': 60,
        'latitude': 38.7223,
        'longitude': -9.1393,
        'favourite': True,
        'albums': [ALBUM],
        'description': 'The first pastel de nata',
    }
    return [
        ImportItem(subject_kind='album', source_ref=ALBUM, title='Lisbon'),
        ImportItem(**{'source_ref': f'{DEVICE}/9d2f6c0a41', 'image_id': w.ids[0], **base, **kw}),
    ]


def _claims(pg: Any, key: int) -> int:
    rows = sql(
        pg, "SELECT count(*) FROM claims WHERE photo_key = %s AND actor = 'import:phone'", key
    )
    return int(rows[0][0])


def test_a_phone_batch_writes_time_place_favourite_album_and_caption(pg: Any) -> None:
    async def scenario() -> tuple[World, Any]:
        w = await world(pg, 'import-phone', [SHOT])
        with w.bound():
            return w, await imports.apply_batch(w.project, 'phone', _batch(w))

    w, result = asyncio.run(scenario())
    assert (result.written, result.refused) == (2, 0)
    row = state(pg, w.keys[0])
    assert row['taken_local'] == dt.datetime.fromisoformat('2019-06-15T11:00:00')
    assert (row['lat'], row['lon']) == (38.7223, -9.1393)
    assert row['caption'] == 'The first pastel de nata'
    assert _claims(pg, w.keys[0]) > 0
    kinds = sql(
        pg, 'SELECT DISTINCT source_kind FROM library_import_items WHERE project_id = %s', w.project
    )
    assert kinds == [('phone',)]


def test_a_second_identical_phone_batch_writes_nothing_and_opens_no_operation(pg: Any) -> None:
    async def scenario() -> tuple[World, Any, Any]:
        w = await world(pg, 'import-phone-twice', [SHOT])
        with w.bound():
            first = await imports.apply_batch(w.project, 'phone', _batch(w))
            second = await imports.apply_batch(w.project, 'phone', _batch(w))
        return w, first, second

    w, first, second = asyncio.run(scenario())
    assert first.written == 2
    assert (second.written, second.kept_person_change, second.op_id) == (0, 0, None)
    ops = sql(
        pg,
        "SELECT count(*) FROM label_operations WHERE project_id = %s AND kind = 'library_import'",
        w.project,
    )
    assert ops == [(1,)]


def test_a_photo_edited_on_the_phone_takes_its_id_favourite_and_album_to_the_new_photo(
    pg: Any,
) -> None:
    async def scenario() -> tuple[World, list[Any]]:
        w = await world(pg, 'import-phone-edited', [SHOT, SHOT])
        edited = _batch(w, image_id=w.ids[1])
        with w.bound():
            answers = [await imports.apply_batch(w.project, 'phone', _batch(w))]
            answers += [await imports.apply_batch(w.project, 'phone', edited) for _ in range(2)]
            w_takeout = [
                await imports.apply_batch(w.project, 'takeout', b) for b in (_batch(w), edited)
            ]
        return w, answers + w_takeout

    w, (_first, moved, again, _takeout, refused) = asyncio.run(scenario())
    assert (moved.written, moved.refused) == (1, 0)
    assert (again.written, again.refused, again.op_id) == (0, 0, None)
    for key in w.keys:
        assert sql(pg, 'SELECT favourite FROM photo_state WHERE photo_key = %s', key) == [(True,)]
        assert state(pg, key)['caption'] == 'The first pastel de nata'
    in_album = sql(
        pg,
        "SELECT subject_key FROM membership_state WHERE subject_kind = 'photo' AND subject_key = ANY(%s) "
        'GROUP BY subject_key',
        w.keys,
    )
    assert sorted(k for (k,) in in_album) == sorted(w.keys)
    held = sql(
        pg,
        "SELECT photo_key FROM library_import_items WHERE project_id = %s AND source_kind = 'phone' "
        "AND subject_kind = 'photo'",
        w.project,
    )
    assert held == [(w.keys[1],)]
    assert refused.refused == 1


def test_a_caption_the_person_changed_on_the_server_survives_a_later_batch(pg: Any) -> None:
    async def scenario() -> tuple[World, Any]:
        w = await world(pg, 'import-phone-person', [SHOT])
        with w.bound():
            await imports.apply_batch(w.project, 'phone', _batch(w))
            await text.edit_text(w.project, w.keys, caption='Mine, typed here')
            later = await imports.apply_batch(
                w.project, 'phone', _batch(w, description='Changed on the phone')
            )
        return w, later

    w, later = asyncio.run(scenario())
    assert state(pg, w.keys[0])['caption'] == 'Mine, typed here'
    assert later.kept_person_change == 1
