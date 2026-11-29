"""A library import against a real PostgreSQL (pending the wave run).

``POST {L}/imports/{kind}/batch`` through :func:`src.services.library.imports.apply_batch`: the claims of the
import actor, the hashes each item remembers, the re-run rule (a source change is applied, a person's edit
is kept, a second identical batch writes nothing), one album from two batches at once, and the undo.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from typing import Any

import psycopg
import pytest
from _metadata_world import Shot, World, state, world

from src.db.session import async_session_factory
from src.schemas.curation.library_tidy import ImportItem
from src.services.library import imports, operations
from src.services.library.metadata import text


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

TRIP = 'Google Photos/Trip to Lisbon'
SHOT = Shot(local='2019-06-14T18:22:05', offset=60)  # the file: 17:22:05 UTC


def _rows(pg: Any, sql: str, *params: Any) -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(sql, params).fetchall()


def _photo(w: World, i: int = 0, **kw: Any) -> ImportItem:
    return ImportItem(source_ref=f'Google Photos/IMG_{i:04d}.JPG', image_id=w.ids[i], **kw)


def _album(title: str = 'Trip to Lisbon', ref: str = TRIP, **kw: Any) -> ImportItem:
    return ImportItem(subject_kind='album', source_ref=ref, title=title, **kw)


def _claims(pg: Any, key: int, actor: str = 'import:takeout') -> int:
    rows = _rows(pg, 'SELECT count(*) FROM claims WHERE photo_key = %s AND actor = %s', key, actor)
    return int(rows[0][0])


def _ops(pg: Any, project: Any) -> list[tuple[str, str]]:
    return [
        (r[0], r[1])
        for r in _rows(
            pg,
            "SELECT kind, status FROM label_operations WHERE project_id = %s AND kind = 'library_import' "
            'ORDER BY created_at',
            project,
        )
    ]


def _members(pg: Any, project: Any) -> int:
    rows = _rows(
        pg,
        'SELECT count(*) FROM membership_state m JOIN entities e ON e.entity_key = m.entity_key '
        "WHERE e.project_id = %s AND e.kind = 'album' AND m.subject_kind = 'photo'",
        project,
    )
    return int(rows[0][0])


def _full(w: World, **kw: Any) -> list[ImportItem]:
    base: dict[str, Any] = {
        'taken_utc': '2019-06-15T10:00:00Z',
        'albums': [TRIP],
        'favourite': True,
        'description': 'The first pastel de nata',
        'latitude': 38.7223,
        'longitude': -9.1393,
    }
    return [_album(), _photo(w, **{**base, **kw})]


def test_a_batch_writes_the_time_place_caption_favourite_and_album(pg) -> None:
    async def scenario() -> tuple[World, Any]:
        w = await world(pg, 'import-writes', [SHOT])
        with w.bound():
            return w, await imports.apply_batch(w.project, 'takeout', _full(w))

    w, result = asyncio.run(scenario())
    assert (result.written, result.refused, result.kept_person_change) == (2, 0, 0)
    row = state(pg, w.keys[0])
    assert row['taken_local'] == dt.datetime.fromisoformat(
        '2019-06-15T11:00:00'
    )  # +60, the file's offset
    assert row['taken_utc'] == dt.datetime.fromisoformat('2019-06-15T10:00:00')
    assert (row['lat'], row['lon']) == (38.7223, -9.1393)
    assert row['caption'] == 'The first pastel de nata'
    assert _members(pg, w.project) == 1
    assert _ops(pg, w.project) == [('library_import', 'written')]
    assert result.op_id is not None


def test_a_second_identical_batch_writes_nothing_and_opens_no_operation(pg) -> None:
    async def scenario() -> tuple[World, Any, Any]:
        w = await world(pg, 'import-twice', [SHOT])
        with w.bound():
            first = await imports.apply_batch(w.project, 'takeout', _full(w))
            second = await imports.apply_batch(w.project, 'takeout', _full(w))
        return w, first, second

    w, first, second = asyncio.run(scenario())
    assert first.written == 2
    assert (second.written, second.unchanged, second.kept_person_change, second.op_id) == (
        0,
        2,
        0,
        None,
    )
    assert _ops(pg, w.project) == [('library_import', 'written')]
    assert (
        state(pg, w.keys[0])['revision'] == state(pg, w.keys[0])['revision']
    )  # read twice, same row
    assert _members(pg, w.project) == 1


def test_a_field_changed_at_the_source_is_applied_on_the_next_run(pg) -> None:
    async def scenario() -> tuple[World, Any]:
        w = await world(pg, 'import-changed', [SHOT])
        with w.bound():
            await imports.apply_batch(w.project, 'takeout', _full(w))
            return w, await imports.apply_batch(
                w.project, 'takeout', _full(w, description='Pastel de nata, second try')
            )

    w, again = asyncio.run(scenario())
    assert (again.written, again.kept_person_change) == (1, 0)
    assert state(pg, w.keys[0])['caption'] == 'Pastel de nata, second try'
    assert len(_ops(pg, w.project)) == 2


def test_a_persons_edit_survives_a_rerun_in_which_the_source_also_changed(pg) -> None:
    async def scenario() -> tuple[World, Any, Any]:
        w = await world(pg, 'import-person', [SHOT])
        with w.bound():
            await imports.apply_batch(w.project, 'takeout', _full(w))
            await text.edit_text(w.project, w.keys, caption='Mine, typed here')
            changed = _full(w, description='Google changed it', latitude=41.0, longitude=-8.0)
            first = await imports.apply_batch(w.project, 'takeout', changed)
            second = await imports.apply_batch(w.project, 'takeout', changed)
        return w, first, second

    w, first, second = asyncio.run(scenario())
    row = state(pg, w.keys[0])
    assert row['caption'] == 'Mine, typed here'
    assert (row['lat'], row['lon']) == (41.0, -8.0)  # the place nobody touched follows the source
    assert (first.written, first.kept_person_change) == (1, 1)
    assert (second.written, second.kept_person_change) == (
        0,
        1,
    )  # reported the same way, written never


def test_two_batches_of_the_same_album_at_once_make_one_album(pg) -> None:
    async def scenario() -> World:
        w = await world(pg, 'import-album-race', [SHOT, SHOT])
        with w.bound():
            await asyncio.gather(
                imports.apply_batch(w.project, 'takeout', [_album(), _photo(w, 0, albums=[TRIP])]),
                imports.apply_batch(w.project, 'takeout', [_album(), _photo(w, 1, albums=[TRIP])]),
            )
        return w

    w = asyncio.run(scenario())
    albums = _rows(
        pg, "SELECT count(*) FROM entities WHERE project_id = %s AND kind = 'album'", w.project
    )
    items = _rows(
        pg,
        "SELECT count(*) FROM library_import_items WHERE project_id = %s AND subject_kind = 'album'",
        w.project,
    )
    assert (albums[0][0], items[0][0]) == (1, 1)
    assert _members(pg, w.project) == 2


def test_the_undo_of_a_batch_withdraws_its_claims_and_a_new_run_brings_them_back(pg) -> None:
    async def scenario() -> tuple[World, Any, Any]:
        w = await world(pg, 'import-undo', [SHOT])
        with w.bound():
            first = await imports.apply_batch(w.project, 'takeout', _full(w))
            assert first.op_id is not None
            await operations.undo_operation(w.project, first.op_id)
            gone = state(pg, w.keys[0])
            again = await imports.apply_batch(w.project, 'takeout', _full(w))
        return w, gone, again

    w, gone, again = asyncio.run(scenario())
    assert gone['caption'] is None
    assert gone['taken_local'] == dt.datetime.fromisoformat(
        '2019-06-14T18:22:05'
    )  # the file's again
    assert again.written == 2
    assert state(pg, w.keys[0])['caption'] == 'The first pastel de nata'


def test_an_item_the_library_cannot_take_is_refused_with_a_reason_and_leaves_no_row(pg) -> None:
    async def scenario() -> tuple[World, Any]:
        w = await world(pg, 'import-refused', [SHOT])
        stray = ImportItem(source_ref='gone.jpg', image_id='b' * 32, favourite=True)
        orphan = _photo(w, 0, albums=['Google Photos/Never sent'])
        person = ImportItem(subject_kind='person', source_ref='Ana', title='Ana')
        with w.bound():
            return w, await imports.apply_batch(w.project, 'takeout', [stray, orphan, person])

    w, result = asyncio.run(scenario())
    assert (result.refused, result.written, result.op_id) == (3, 0, None)
    assert len(result.refusals) == 3
    rows = _rows(pg, 'SELECT count(*) FROM library_import_items WHERE project_id = %s', w.project)
    assert rows[0][0] == 0


def test_the_imports_page_lists_newest_first_with_served_words_and_pages_by_cursor(pg) -> None:
    async def scenario() -> tuple[Any, Any]:
        w = await world(pg, 'import-page', [SHOT, SHOT])
        with w.bound():
            await imports.apply_batch(w.project, 'takeout', [_album(), _photo(w, 0, albums=[TRIP])])
            await imports.apply_batch(w.project, 'takeout', [_photo(w, 1, favourite=True)])
            async with async_session_factory()() as session:
                first = await imports.list_imports(session, w.project, cursor=None, limit=2)
            async with async_session_factory()() as session:
                rest = await imports.list_imports(
                    session, w.project, cursor=first.next_cursor, limit=2
                )
        return first, rest

    first, rest = asyncio.run(scenario())
    assert first.imports[0].source_ref.endswith('IMG_0001.JPG')  # imported last
    assert {r.source_label for r in first.imports} == {'Google Takeout'}
    assert {r.subject_label for r in first.imports} <= {'Photo', 'Album'}
    assert first.next_cursor is not None
    assert len(rest.imports) == 1
    assert rest.next_cursor is None
    assert first.total == 3
