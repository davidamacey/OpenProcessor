"""A locked photo is on no surface but the folder's own list (chapter 13, INTERFACE section 10).

Offline: the walk over the route table (the folder's list is the one photo list that is not asked to leave
locked photos out), and the folder's list read through the one query builder. The database tier (a library with
a locked photo, every list, count, search and file route) is the second half of this module and runs in the
wave: ``-m db``.
"""

from __future__ import annotations

import datetime as dt
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args
from unittest.mock import AsyncMock, MagicMock

import pytest
from _route_walk import LIBRARY, list_routes, locked_list_routes

from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory, project_tx
from src.domain.account_records import SessionRecord
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_visibility import LOCKED
from src.schemas.curation.library_browse import AlbumCreate
from src.schemas.curation.library_organise import (
    LibraryFilter,
    LibrarySelection,
    TimelineBucketsQuery,
    TimelinePhotosQuery,
    TrashRequest,
    Visibility as WireVisibility,
)
from src.schemas.curation.library_people import PeopleQuery
from src.services.accounts import AccountRefusalError, locked_access
from src.services.curation import image_serving
from src.services.library import (
    album_members,
    albums,
    annotations as photo_acts,
    exclusion_filters,
    locked,
    photo_detail,
    query,
    timeline,
)
from src.services.library.people import listing


sys.path.insert(0, str(Path(__file__).resolve().parent))
from _exclusion_worlds import PHOTOS, _listed, _sql


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from src.domain.library_filter import Visibility


class BuildCalled(BaseException):
    """Raised by the probe in place of ``query.build``; carries the list it was asked for."""

    def __init__(self, spec: query.ListSpec) -> None:
        super().__init__('build')
        self.spec = spec


def _open_session() -> SessionRecord:
    now = dt.datetime.now(dt.UTC)
    return SessionRecord(
        session_key=1,
        id=uuid.uuid4(),
        user_key=1,
        auth_method='password',
        created_at=now,
        last_seen_at=now,
        idle_expires_at=now + dt.timedelta(days=1),
        expires_at=now + dt.timedelta(days=30),
        reauth_at=None,
        elevated_at=now,
        elevated_until=now + dt.timedelta(minutes=10),
        revoked_at=None,
        user_id=uuid.uuid4(),
        role='user',
        is_owner=False,
        state='active',
    )


def test_the_folders_own_list_is_the_one_photo_list_outside_the_view_rule() -> None:
    folder = {r.path.removeprefix(LIBRARY) for r in locked_list_routes()}
    assert folder == {'locked/photos'}
    assert folder.isdisjoint({r.path.removeprefix(LIBRARY) for r in list_routes()})


@pytest.mark.asyncio
async def test_the_folders_list_is_the_locked_list_through_the_one_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @asynccontextmanager
    async def no_tx(_session: Any, _project: Any) -> AsyncIterator[None]:
        yield

    def probe(_scope: Any, spec: query.ListSpec, **_kw: Any) -> Any:
        raise BuildCalled(spec)

    monkeypatch.setattr(locked, 'project_tx', no_tx)
    monkeypatch.setattr(query, 'library_scope', AsyncMock(return_value=MagicMock()))
    monkeypatch.setattr(query, 'build', probe)
    with locked_access.bound(_open_session()), pytest.raises(BuildCalled) as built:
        await locked.list_page(MagicMock(), uuid.uuid4(), q='beach', cursor=None, limit=10)
    spec = built.value.spec
    assert (spec.filter.visibility, spec.filter.text, spec.order) == ('locked', 'beach', 'taken')


@pytest.mark.asyncio
async def test_a_shut_folder_lists_nothing_and_reads_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library_scope = AsyncMock()
    monkeypatch.setattr(query, 'library_scope', library_scope)
    with pytest.raises(AccountRefusalError) as shut:
        await locked.list_page(MagicMock(), uuid.uuid4(), q=None, cursor=None, limit=10)
    assert (shut.value.status, shut.value.code) == (403, 'locked_folder_locked')
    library_scope.assert_not_called()


# --- the database tier: a library with locked photos (pending the wave run) ------------------------

BUCKET = '2019-06'


def _ids(world: dict[str, Any], *indexes: int) -> list[str]:
    return [world['ids'][world['keys'][i]] for i in indexes]


async def _lock(world: dict[str, Any], *indexes: int, into: bool = True) -> Any:
    selection = LibrarySelection(image_ids=_ids(world, *indexes))
    return await photo_acts.run_photo_act(
        world['project'], photo_acts.lock_act(value=into), selection, dry=False
    )


async def _list_keys(world: dict[str, Any], visibility: Visibility) -> list[int]:
    async with async_session_factory()() as session, project_tx(session, world['project']):
        scope = await query.library_scope(session, world['project'])
        spec = query.ListSpec(LibraryFilterSpec(visibility=visibility))
        return (await query.page_keys(session, scope, spec, cursor=None, limit=200)).photo_keys


async def _timeline(world: dict[str, Any]) -> tuple[list[str], int, int]:
    async with async_session_factory()() as session:
        page = await timeline.timeline_photos(
            session, world['project'], TimelinePhotosQuery(bucket=BUCKET, limit=50)
        )
    async with async_session_factory()() as session:
        buckets = await timeline.timeline_buckets(
            session, world['project'], TimelineBucketsQuery(granularity='month')
        )
    return [t.image_id for t in page.photos], page.total, buckets.total


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_locked_photo_is_on_no_list_the_wire_can_ask_for_and_in_the_folder_once(
    world: dict[str, Any],
) -> None:
    """Favourite it first, so even the Favourites list would hold it; then lock it."""
    key = world['keys'][3]
    await photo_acts.run_photo_act(
        world['project'],
        photo_acts.annotate_of({'favourite': True}),
        LibrarySelection(image_ids=_ids(world, 3)),
        dry=False,
    )
    assert key in await _list_keys(world, 'favourites')
    answer = await _lock(world, 3)
    assert answer.n_photos == 1
    for visibility in get_args(WireVisibility):
        assert key not in await _list_keys(world, visibility), visibility
    assert await _list_keys(world, 'locked') == [key]


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_timeline_and_its_counts_leave_a_locked_photo_out_and_count_it_apart(
    world: dict[str, Any], pg: Any
) -> None:
    await _lock(world, 3)
    shown, total, months = await _timeline(world)
    assert world['ids'][world['keys'][3]] not in shown
    assert (len(shown), total, months) == (PHOTOS - 1, PHOTOS - 1, PHOTOS - 1)
    apart = _sql(
        pg,
        'SELECT coalesce(sum(n), 0) FROM sum_timeline_now WHERE project_id = %s AND vis = %s',
        world['project'],
        LOCKED,
    )
    assert apart[0][0] == 1


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_person_only_in_a_locked_photo_is_on_no_list_and_a_count_follows_the_photos_in_view(
    world: dict[str, Any],
) -> None:
    """Ana holds faces on the first two photos, Bo on the third (``make_world``); Ana's second face is
    only suggested there, and a suggested face makes no photo of the person's, so it is confirmed first."""
    project = world['project']
    _listed(world)
    _sql(
        world['pg'],
        "UPDATE face_state fs SET person_state = 'confirmed' FROM faces f "
        'WHERE f.face_key = fs.face_key AND f.photo_key = %s AND fs.project_id = %s',
        world['keys'][1],
        project,
    )
    await _lock(world, 2)
    async with async_session_factory()() as session:
        page = await listing.list_people(session, project, PeopleQuery())
    assert [p.name for p in page.people] == ['Ana']
    await _lock(world, 0)
    async with async_session_factory()() as session:
        page = await listing.list_people(session, project, PeopleQuery())
    ana = next(p for p in page.people if p.name == 'Ana')
    assert ana.photo_count == 1


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_album_counts_and_covers_only_the_photos_in_view(world: dict[str, Any]) -> None:
    project, ids = world['project'], world['ids']
    made = await albums.create_album(project, AlbumCreate(title='June'))
    await album_members.change_members(
        project,
        made.album_id,
        'add',
        TrashRequest(selection=LibrarySelection(image_ids=_ids(world, 0, 3))),
    )
    await _lock(world, 0)
    async with async_session_factory()() as session:
        shown = await albums.get_album(session, project, made.album_id)
    assert shown.member_count == 1
    assert shown.cover_url is not None
    assert ids[world['keys'][3]] in shown.cover_url
    assert ids[world['keys'][0]] not in shown.cover_url


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_id_of_a_locked_photo_names_nothing_to_a_selection_an_export_or_a_send(
    world: dict[str, Any],
) -> None:
    await _lock(world, 3)
    selection = LibrarySelection(image_ids=_ids(world, 3, 4))
    async with async_session_factory()() as session, project_tx(session, world['project']):
        scope = await query.library_scope(session, world['project'])
        keys = [
            k
            async for chunk in query.resolve_selection(session, scope, selection)
            for k in chunk.photo_keys
        ]
        kept = await exclusion_filters.created_photo_keys(
            session, scope, [world['keys'][3], world['keys'][4]]
        )
    assert keys == [world['keys'][4]]
    assert kept == [world['keys'][4]]


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_act_on_a_locked_photo_is_refused_and_changes_nothing(
    world: dict[str, Any],
) -> None:
    await _lock(world, 3)
    selection = LibrarySelection(image_ids=_ids(world, 3))
    for act in (photo_acts.trash_act(), photo_acts.annotate_of({'archived': True})):
        with pytest.raises(AccountRefusalError) as refused:
            await photo_acts.run_photo_act(world['project'], act, selection, dry=False)
        assert (refused.value.status, refused.value.code) == (409, 'photo_locked')
    assert _sql(
        world['pg'],
        'SELECT locked, hidden, archived, trashed_at IS NOT NULL FROM photo_state WHERE photo_key = %s',
        world['keys'][3],
    ) == [(True, True, False, False)]


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_file_routes_answer_404_without_the_folder_open_and_serve_it_with(
    world: dict[str, Any],
) -> None:
    await _lock(world, 3)
    image_id = _ids(world, 3)[0]
    async with async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as shut:
            await image_serving.find_photo(session, world['project'], image_id)
    assert shut.value.status_code == 404
    with locked_access.bound(_open_session()):
        async with async_session_factory()() as session:
            found = await image_serving.find_photo(session, world['project'], image_id)
    assert found.locked is True
    other = _ids(world, 4)[0]
    async with async_session_factory()() as session:
        assert (await image_serving.find_photo(session, world['project'], other)).locked is False


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_detail_of_a_photo_serves_whether_it_is_locked(world: dict[str, Any]) -> None:
    await _lock(world, 3)
    async with async_session_factory()() as session, project_tx(session, world['project']):
        locked_detail = await photo_detail.read_photo_detail(
            session, world['project'], 'store', world['keys'][3]
        )
        other = await photo_detail.read_photo_detail(
            session, world['project'], 'store', world['keys'][4]
        )
    assert locked_detail is not None
    assert other is not None
    assert (locked_detail.annotations.locked, other.annotations.locked) == (True, False)


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_folder_lists_its_photos_searches_inside_and_moving_out_keeps_albums_and_people(
    world: dict[str, Any],
) -> None:
    project = world['project']
    made = await albums.create_album(project, AlbumCreate(title='June'))
    await album_members.change_members(
        project,
        made.album_id,
        'add',
        TrashRequest(selection=LibrarySelection(image_ids=_ids(world, 0))),
    )
    _listed(world)
    await _lock(world, 0)
    with locked_access.bound(_open_session()):
        async with async_session_factory()() as session:
            page = await locked.list_page(session, project, q=None, cursor=None, limit=50)
        assert [t.image_id for t in page.photos] == _ids(world, 0)
        assert page.total == 1
        async with async_session_factory()() as session:
            nothing = await locked.list_page(session, project, q='zzzzzz', cursor=None, limit=50)
        assert nothing.photos == []
    moved = await _lock(world, 0, into=False)
    assert moved.n_photos == 1
    shown, total, _months = await _timeline(world)
    assert world['ids'][world['keys'][0]] in shown
    async with async_session_factory()() as session:
        album = await albums.get_album(session, project, made.album_id)
    assert album.member_count == 1
    async with async_session_factory()() as session:
        people = await listing.list_people(session, project, PeopleQuery())
    assert {p.name for p in people.people} == {'Ana', 'Bo'}
    assert total == PHOTOS


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_move_out_by_filter_takes_out_what_the_folder_holds_and_nothing_else(
    world: dict[str, Any],
) -> None:
    await _lock(world, 3, 4)
    everything = LibrarySelection(filter=LibraryFilter())
    answer = await photo_acts.run_photo_act(
        world['project'], photo_acts.lock_act(value=False), everything, dry=False
    )
    assert answer.n_photos == 2
    assert await _list_keys(world, 'locked') == []
