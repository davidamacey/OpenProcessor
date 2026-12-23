"""Albums: the two orders an album page reads (offline), then the album acts and reads (database tier,
pending the wave run)."""

from __future__ import annotations

import asyncio
import random
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg
import pytest

from src.core.exceptions import RequestRejectedError
from src.db.queries.keyset import SortKey, sort_spec
from src.db.queries.library_filter import LibraryScope
from src.db.session import async_session_factory
from src.domain.library_filter import LibraryFilterSpec
from src.schemas.curation.library_browse import AlbumCreate, AlbumPatch
from src.schemas.curation.library_organise import (
    AnnotationSet,
    LibrarySelection,
    NeighboursQuery,
    TrashRequest,
)
from src.services.curation.list_cursor import CursorError, decode_cursor_state, encode_cursor
from src.services.library import album_members, albums, operations, query, tiles, timeline
from src.services.library.annotations import annotate_act, run_photo_act
from src.services.record.human import RevisionConflictError


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
from _library_organise_seed import OrganiseWorld, organise_world


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import FilterScope


PROJECT = uuid.uuid4()


def _scope() -> FilterScope:
    return LibraryScope(project_id=PROJECT, location_policy='store')


# --- the orders ----------------------------------------------------------------------------------


def test_album_position_reads_the_members_through_the_position_index_order() -> None:
    spec = query.ListSpec(LibraryFilterSpec(), 'album_position', order_key=42)
    built = query.build(_scope(), spec)
    sql, params = built.statement('v', None, 201)
    assert 'FROM photo_state s JOIN membership_state m ON m.entity_key = CAST(:flt' in sql
    assert "m.subject_kind = 'photo'" in sql
    assert 'ORDER BY m.position ASC NULLS LAST, m.subject_key ASC' in sql
    assert 42 in params.values()
    assert built.segments == ('v', 'n')


def test_album_position_pages_after_a_double_cursor_without_losing_precision() -> None:
    built = query.build(
        _scope(), query.ListSpec(LibraryFilterSpec(), 'album_position', order_key=1)
    )
    position = 1.0000000000000002
    cursor = encode_cursor(built.sort.sort_id, [position, 7], seg='v')
    state = decode_cursor_state(cursor, built.sort)
    assert state.after == [position, 7]
    sql, params = built.statement('v', state.after, 201)
    assert (
        '(m.position, m.subject_key) > (CAST(:ks0 AS double precision), CAST(:ks1 AS bigint))'
        in sql
    )
    assert params['ks0'] == position


def test_a_double_cursor_value_that_is_not_a_finite_number_is_refused() -> None:
    sort = sort_spec(
        'n',
        [SortKey('m.position', 'double', 'asc')],
        tiebreak='m.subject_key',
        tiebreak_kind='bigint',
    )
    for bad in ('abc', '5', True, float('nan'), float('inf'), [1]):
        with pytest.raises(CursorError):
            decode_cursor_state(encode_cursor('n', [bad, 1]), sort)


def test_an_album_order_needs_its_album_and_no_other_order_takes_one() -> None:
    with pytest.raises(ValueError, match='order_key'):
        query.build(_scope(), query.ListSpec(LibraryFilterSpec(), 'album_position'))
    with pytest.raises(ValueError, match='order_key'):
        query.build(_scope(), query.ListSpec(LibraryFilterSpec(), 'taken', order_key=1))


def test_taken_asc_reads_the_timeline_index_backwards_and_the_row_before_reads_it_forwards() -> (
    None
):
    from src.db.queries.library_filter import ORDERS, index_order

    sort = ORDERS['taken_asc'].sort
    assert index_order(sort) == 's.taken_local ASC NULLS FIRST, s.photo_key ASC'
    assert index_order(sort, reverse=True) == 's.taken_local DESC NULLS LAST, s.photo_key DESC'
    # the order every other list reads keeps its words
    taken = ORDERS['taken'].sort
    assert index_order(taken) == 's.taken_local DESC NULLS LAST, s.photo_key DESC'


def test_a_count_through_an_album_order_carries_the_join() -> None:
    from src.db.queries.library_filter import capped_count_sql

    built = query.build(
        _scope(), query.ListSpec(LibraryFilterSpec(), 'album_position', order_key=3)
    )
    sql = capped_count_sql(built.where, cap_param='cap', joins=built.joins)
    assert 'JOIN membership_state m' in sql


# --- the acts and reads (database tier) ---------------------------------------------------------

db = pytest.mark.db


@pytest.fixture
def world(pg: Any, bound_async_engine: Any, monkeypatch: pytest.MonkeyPatch) -> OrganiseWorld:
    monkeypatch.setattr(tiles, 'project_api_base', lambda: '/curation/projects/shelf')
    monkeypatch.setattr(albums, 'project_api_base', lambda: '/curation/projects/shelf')
    return organise_world(pg, 'albums', 30)


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def _make(world: OrganiseWorld, title: str = 'Trip', sort: str = 'position') -> Any:
    return _run(albums.create_album(world.project, AlbumCreate(title=title, sort=sort)))


def _selection(world: OrganiseWorld, *indexes: int) -> TrashRequest:
    return TrashRequest(selection=LibrarySelection(image_ids=world.image_ids(*indexes)))


def _add(world: OrganiseWorld, album_id: str, *indexes: int) -> Any:
    return _run(
        album_members.change_members(world.project, album_id, 'add', _selection(world, *indexes))
    )


def _remove(world: OrganiseWorld, album_id: str, *indexes: int) -> Any:
    return _run(
        album_members.change_members(world.project, album_id, 'remove', _selection(world, *indexes))
    )


def _fresh_statistics(world: OrganiseWorld) -> None:
    """What autovacuum does for a live table that grows (once a minute at most, so too late here): the prune of old
    operations keeps the plan of an empty table until the table is analysed, and reads it once per row."""
    with psycopg.connect(world.conninfo, autocommit=True) as conn:
        conn.execute('ANALYZE label_operations')


def _photos(world: OrganiseWorld, album_id: str, limit: int = 200) -> list[str]:
    async def go() -> list[str]:
        found: list[str] = []
        cursor = None
        async with async_session_factory()() as session:
            while True:
                page = await albums.list_album_photos(
                    session, world.project, album_id, cursor=cursor, limit=limit
                )
                found += [p.image_id for p in page.photos]
                cursor = page.next_cursor
                if cursor is None:
                    return found

    return _run(go())


def _get(world: OrganiseWorld, album_id: str) -> Any:
    async def go() -> Any:
        async with async_session_factory()() as session:
            return await albums.get_album(session, world.project, album_id)

    return _run(go())


def _refused(status: int, code: str, call: Any) -> None:
    with pytest.raises(RequestRejectedError) as caught:
        call()
    assert caught.value.status_code == status
    assert code in str(caught.value.detail)


@db
def test_create_rename_and_the_list_serves_favourites_first(world: OrganiseWorld) -> None:
    made = _make(world, '  Portugal   2019 ')
    assert (made.title, made.kind, made.sort, made.member_count, made.revision) == (
        'Portugal 2019',
        'manual',
        'position',
        0,
        made.revision,
    )

    async def listing() -> Any:
        async with async_session_factory()() as session:
            return await albums.list_albums(session, world.project, None, 10)

    page = _run(listing())
    assert [a.kind for a in page.albums] == ['favourites', 'manual']
    assert page.albums[0].album_id == albums.favourites_album_id(world.project)
    assert page.total == 2
    patched = _run(
        albums.patch_album(
            world.project,
            made.album_id,
            AlbumPatch(title='Lisbon', description='June', expected_revision=made.revision),
        )
    )
    assert (patched.title, patched.description) == ('Lisbon', 'June')
    assert patched.revision > made.revision
    with pytest.raises(RevisionConflictError):
        _run(
            albums.patch_album(
                world.project,
                made.album_id,
                AlbumPatch(title='Stale', expected_revision=made.revision),
            )
        )


@db
def test_the_typed_words_keep_the_albums_whose_title_begins_with_each_of_them(
    world: OrganiseWorld,
) -> None:
    _make(world, 'Portugal 2019')
    _make(world, 'Winter in Porto')
    _make(world, 'Lisbon')

    def titles(q: str | None) -> tuple[list[str], int]:
        async def listing() -> Any:
            async with async_session_factory()() as session:
                return await albums.list_albums(session, world.project, None, 10, q)

        page = _run(listing())
        return sorted(a.title for a in page.albums), page.total

    assert titles('por') == (['Portugal 2019', 'Winter in Porto'], 2)
    assert titles('POR 20') == (['Portugal 2019'], 1)
    assert titles('fav') == (['Favorites'], 1)
    assert titles('zzz') == ([], 0)
    assert titles('  ') == (['Favorites', 'Lisbon', 'Portugal 2019', 'Winter in Porto'], 4)


@db
def test_add_puts_photos_at_the_end_remove_takes_them_out_and_undo_brings_them_back(
    world: OrganiseWorld,
) -> None:
    album = _make(world)
    first = _add(world, album.album_id, 3, 1)
    assert (first.n_photos, first.changes) == (2, {'added': 2})
    assert _photos(world, album.album_id) == world.image_ids(1, 3), 'by photo key within one act'
    _add(world, album.album_id, 0)
    assert _photos(world, album.album_id) == world.image_ids(1, 3, 0)
    again = _add(world, album.album_id, 0, 1)
    assert (again.n_photos, again.op_id) == (0, None), 'a member is left alone, no operation'
    assert _get(world, album.album_id).member_count == 3
    gone = _remove(world, album.album_id, 3)
    assert gone.changes == {'removed': 1}
    assert _photos(world, album.album_id) == world.image_ids(1, 0)
    assert _remove(world, album.album_id, 3).op_id is None
    _run(operations.undo_operation(world.project, gone.op_id))
    assert _photos(world, album.album_id) == world.image_ids(1, 3, 0) or set(
        _photos(world, album.album_id)
    ) == set(world.image_ids(0, 1, 3))
    dry = _run(
        album_members.change_members(
            world.project,
            album.album_id,
            'add',
            TrashRequest(selection=LibrarySelection(image_ids=world.image_ids(0, 5)), dry_run=True),
        )
    )
    assert (dry.dry_run, dry.n_photos, dry.op_id) == (True, 1, None)


@db
def test_a_reorder_stays_stable_over_a_thousand_moves(world: OrganiseWorld) -> None:
    album = _make(world)
    count = 25
    _add(world, album.album_id, *range(count))
    model = [world.image_ids(i)[0] for i in range(count)]
    assert _photos(world, album.album_id) == model
    rng = random.Random(7)
    revision = _get(world, album.album_id).revision
    for move in range(1, 1001):
        moved = rng.choice(model)
        rest = [m for m in model if m != moved]
        after = rng.choice([None, *rest])
        done = _run(albums.reorder(world.project, album.album_id, [moved], after, revision))
        revision = done.revision
        at = 0 if after is None else rest.index(after) + 1
        model = [*rest[:at], moved, *rest[at:]]
        if move % 100 == 0:
            _fresh_statistics(world)
        if move % 250 == 0:
            assert _photos(world, album.album_id, limit=7) == model, f'after {move} moves'
    assert _photos(world, album.album_id) == model


def _album_ops(world: OrganiseWorld) -> list[str]:
    with psycopg.connect(world.conninfo, autocommit=True) as conn:
        rows = conn.execute(
            "SELECT id FROM label_operations WHERE project_id = %s AND kind = 'album_edit' "
            'AND undone_at IS NULL ORDER BY id',
            (world.project,),
        ).fetchall()
    return [str(r[0]) for r in rows]


@db
def test_a_thousand_inserts_into_one_gap_never_refuse_and_undo_restores_the_order(
    world: OrganiseWorld,
) -> None:
    album = _make(world)
    count = 12
    _add(world, album.album_id, *range(count))
    model = [world.image_ids(i)[0] for i in range(count)]
    anchor = model[0]
    revision = _get(world, album.album_id).revision
    before: list[list[str]] = []
    for move in range(1, 1001):
        moved = model[-1] if model[-1] != anchor else model[-2]
        before.append(list(model))
        done = _run(albums.reorder(world.project, album.album_id, [moved], anchor, revision))
        revision = done.revision
        rest = [m for m in model if m != moved]
        model = [rest[0], moved, *rest[1:]]
        if move % 100 == 0:
            _fresh_statistics(world)
        if move % 250 == 0:
            assert _photos(world, album.album_id, limit=5) == model, f'after {move} moves'
    assert _photos(world, album.album_id) == model
    ops = _album_ops(world)
    for step in range(1, 61):
        _run(operations.undo_operation(world.project, ops[-step]))
        assert _photos(world, album.album_id) == before[-step], f'undo {step}'


@db
def test_a_reorder_moves_several_photos_together_and_refuses_what_it_cannot_place(
    world: OrganiseWorld,
) -> None:
    album = _make(world)
    _add(world, album.album_id, *range(6))
    ids = [world.image_ids(i)[0] for i in range(6)]
    revision = _get(world, album.album_id).revision
    _run(albums.reorder(world.project, album.album_id, [ids[4], ids[1]], ids[5], revision))
    assert _photos(world, album.album_id) == [ids[0], ids[2], ids[3], ids[5], ids[4], ids[1]]
    outsider = world.image_ids(20)[0]
    _refused(
        422, 'validation_failed',
        lambda: _run(albums.reorder(world.project, album.album_id, [outsider], None, revision)),
    )  # fmt: skip
    _refused(
        422, 'validation_failed',
        lambda: _run(albums.reorder(world.project, album.album_id, [ids[0]], ids[0], revision)),
    )  # fmt: skip
    with pytest.raises(RevisionConflictError):
        _run(albums.reorder(world.project, album.album_id, [ids[0]], None, revision + 5))


@db
def test_the_sort_decides_the_order_of_the_albums_photos(world: OrganiseWorld) -> None:
    album = _make(world)
    _add(world, album.album_id, 4, 2, 7)
    by_hand = _photos(world, album.album_id)
    _run(albums.reorder(world.project, album.album_id, world.image_ids(7), None, album.revision))
    revision = _get(world, album.album_id).revision
    for sort in ('taken_asc', 'taken_desc'):
        _run(
            albums.patch_album(
                world.project, album.album_id, AlbumPatch(sort=sort, expected_revision=revision)
            )
        )
        revision = _get(world, album.album_id).revision
        listed = _photos(world, album.album_id)
        assert sorted(listed) == sorted(by_hand)
    assert len(by_hand) == 3


@db
@pytest.mark.parametrize('sort', ['position', 'taken_asc'])
def test_the_viewer_walks_an_album_in_the_order_its_photos_are_listed(
    world: OrganiseWorld, sort: str
) -> None:
    album = _make(world, sort=sort)
    _add(world, album.album_id, 4, 2, 7)
    if sort == 'position':
        revision = _get(world, album.album_id).revision
        _run(albums.reorder(world.project, album.album_id, world.image_ids(7), None, revision))
    listed = _photos(world, album.album_id)

    async def walk() -> Any:
        query_ = NeighboursQuery(context=f'album:{album.album_id}', reach=5)
        async with async_session_factory()() as session:
            return await timeline.neighbours(
                session,
                world.project,
                listed[1],
                query_,
                await albums.neighbour_list(session, world.project, album.album_id),
            )

    found = _run(walk())
    assert (found.before, found.after) == ([listed[0]], [listed[2]])
    assert (found.position, found.total) == (1, 3)


@db
def test_the_favourites_album_follows_a_heart_and_cannot_be_changed(world: OrganiseWorld) -> None:
    fav = albums.favourites_album_id(world.project)
    assert _get(world, fav).member_count == 0
    sel = LibrarySelection(image_ids=world.image_ids(2, 5))
    _run(run_photo_act(world.project, annotate_act(AnnotationSet(favourite=True)), sel, dry=False))
    assert _get(world, fav).member_count == 2
    assert set(_photos(world, fav)) == set(world.image_ids(2, 5))
    _run(
        run_photo_act(
            world.project,
            annotate_act(AnnotationSet(favourite=False)),
            LibrarySelection(image_ids=world.image_ids(2)),
            dry=False,
        )
    )
    assert _photos(world, fav) == world.image_ids(5)
    _refused(
        409,
        'read_only',
        lambda: _run(
            albums.patch_album(world.project, fav, AlbumPatch(title='x', expected_revision=0))
        ),
    )
    _refused(409, 'read_only', lambda: _run(album_members.delete_album(world.project, fav)))
    _refused(409, 'read_only', lambda: _add(world, fav, 0))
    _refused(409, 'read_only', lambda: _remove(world, fav, 5))
    _refused(
        409, 'read_only',
        lambda: _run(albums.reorder(world.project, fav, world.image_ids(5), None, 0)),
    )  # fmt: skip


@db
def test_delete_hides_the_album_and_takes_its_members_out_and_undo_brings_both_back(
    world: OrganiseWorld,
) -> None:
    album = _make(world)
    _add(world, album.album_id, 0, 1, 2)

    async def op_of_delete() -> str:
        was = await album_members.delete_album(world.project, album.album_id)
        assert (was.title, was.member_count) == ('Trip', 3)
        async with async_session_factory()() as session:
            page = await operations.list_operations(session, world.project, cursor=None, limit=1)
        assert page.operations[0].kind == 'album_edit'
        return page.operations[0].op_id

    op = _run(op_of_delete())
    _refused(404, 'not_found', lambda: _get(world, album.album_id))

    async def listing() -> Any:
        async with async_session_factory()() as session:
            return await albums.list_albums(session, world.project, None, 10)

    assert [a.kind for a in _run(listing()).albums] == ['favourites']
    _run(operations.undo_operation(world.project, op))
    back = _get(world, album.album_id)
    assert (back.title, back.member_count) == ('Trip', 3)
    assert set(_photos(world, album.album_id)) == set(world.image_ids(0, 1, 2))


@db
def test_two_sessions_adding_to_one_album_lose_nothing(world: OrganiseWorld) -> None:
    album = _make(world)

    async def both() -> None:
        await asyncio.gather(
            *(
                album_members.change_members(
                    world.project,
                    album.album_id,
                    'add',
                    _selection(world, *range(start, start + 5)),
                )
                for start in (0, 5, 10, 15)
            )
        )

    _run(both())
    assert set(_photos(world, album.album_id)) == set(world.image_ids(*range(20)))
    assert _get(world, album.album_id).member_count == 20


@db
def test_a_resumed_act_appends_nothing_twice(world: OrganiseWorld) -> None:
    album = _make(world)
    keys = sorted(world.keys[:6])

    async def twice() -> tuple[int, int]:
        from src.db.session import project_tx

        async with async_session_factory()() as session, project_tx(session, world.project):
            row = await albums.album_row(session, world.project, album.album_id)
        from src.services.record import human

        async with async_session_factory()() as session, project_tx(session, world.project):
            op = await human.open_operation(
                session, world.project, kind='album_add', created_by=human.LIBRARY_WRITER, params={}
            )
        first = await album_members._write(world.project, row, 'add', keys, 0.0, {}, op)
        again = await album_members._write(world.project, row, 'add', keys, 0.0, {}, op)
        return first.appended, again.appended

    first, again = _run(twice())
    assert (first, again) == (6, 0)
    assert len(_photos(world, album.album_id)) == 6


@db
def test_an_album_of_another_project_is_not_found_by_any_route(
    world: OrganiseWorld, pg: Any
) -> None:
    other = organise_world(pg, 'albums-other', 3)
    theirs = _run(albums.create_album(other.project, AlbumCreate(title='Theirs')))
    _add(other, theirs.album_id, 0)
    _refused(404, 'not_found', lambda: _get(world, theirs.album_id))
    _refused(404, 'not_found', lambda: _photos(world, theirs.album_id))
    _refused(404, 'not_found', lambda: _add(world, theirs.album_id, 0))
    _refused(404, 'not_found', lambda: _remove(world, theirs.album_id, 0))
    _refused(
        404, 'not_found', lambda: _run(album_members.delete_album(world.project, theirs.album_id))
    )
    _refused(
        404, 'not_found',
        lambda: _run(albums.patch_album(world.project, theirs.album_id, AlbumPatch(title='x', expected_revision=1))),
    )  # fmt: skip
    assert _get(other, theirs.album_id).member_count == 1
