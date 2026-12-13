"""The share read path (chapter 15 INTERFACE section 6, lane L-SV).

Offline tests read the rules (what each details choice serves, what the wire models can hold, how a failure
of the picture sender is answered). The database tests (``-m db``, pending the wave run) seed the eight-photo
library of the exclusion tests, share it as an album, a link and a partner, and read it through the guard as
the application role, so the database's own binding and read-only transaction are part of every case.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import pytest
from _accounts_rows import person
from _share_world import BASE, MEMBERS, Shared, album_scope, all_photos, make_share
from _sharing_rows import partner
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from test_guard import _visit

from src.core.exceptions import RequestRejectedError
from src.domain.share_details import place_level, served_position, shared_alt
from src.services.sharing import guard, views


# --- offline: what each choice serves ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('details', 'policy', 'level'),
    [
        ('keep', 'store', 'full'),
        ('keep', 'store_coarse', 'town'),
        ('coarse', 'store', 'town'),
        ('coarse', 'store_coarse', 'town'),
        ('drop', 'store', 'none'),
        ('strip', 'store', 'none'),
        ('keep', 'drop', 'none'),
        ('coarse', 'drop', 'none'),
        ('keep', 'a policy nobody wrote', 'none'),
    ],
)
def test_the_place_a_share_serves_is_the_narrower_of_its_choice_and_the_library_policy(
    details: str, policy: str, level: str
) -> None:
    assert place_level(details, policy) == level


def test_a_coarse_position_is_rounded_to_two_places_and_a_none_level_has_none() -> None:
    assert served_position(38.7234, -9.1456, 'full') == (38.7234, -9.1456)
    assert served_position(38.7234, -9.1456, 'town') == (38.72, -9.15)
    assert served_position(38.7234, -9.1456, 'none') is None
    assert served_position(0.001, -0.002, 'town') is None  # rounds to (0, 0): no place at all
    assert served_position(None, 1.0, 'full') is None


def test_the_alt_text_tells_the_date_and_the_town_only_as_far_as_the_choice_serves_them() -> None:
    import datetime as dt

    taken = dt.datetime(2019, 6, 14, 18, 22, 5, tzinfo=dt.UTC)
    assert 'Lisbon' in shared_alt('keep', taken, 'Lisbon', 'full')
    assert 'Lisbon' not in shared_alt('drop', taken, 'Lisbon', 'none')
    assert '2019' in shared_alt('drop', taken, 'Lisbon', 'none')
    assert shared_alt('strip', taken, 'Lisbon', 'none') == 'Photo'
    assert shared_alt('keep', None, None, 'full') == 'Photo with no date'


# --- the database world ---------------------------------------------------------------------------------------


# --- an album ------------------------------------------------------------------------------------------------


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_album_page_holds_exactly_the_shared_photos_in_the_albums_order_across_pages(
    shared: Shared,
) -> None:
    shared.sql('UPDATE photo_state SET hidden = true WHERE photo_key = %s', shared.key(2))
    shared.sql('UPDATE photo_state SET archived = true WHERE photo_key = %s', shared.key(4))
    async with album_scope(shared) as scope:
        first = await views.photo_page(scope, None, 2, base=BASE)
        everything = await all_photos(scope, 2)
    assert [p.image_id for p in everything] == shared.ids([0, 1, 3, 5])
    assert (first.total, first.total_capped, first.total_unknown) == (4, False, False)
    assert first.next_cursor is not None
    assert len(first.photos) == 2
    for photo in everything:
        for url in (photo.thumbnail_url, photo.preview_url, photo.full_url, photo.download_url):
            assert url is not None
            assert url.startswith(f'{BASE}/photos/{photo.image_id}/')
            assert re.search(r'\?c=[0-9a-f]{12}$', url)
            assert '/projects/' not in url


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_photo_put_in_the_trash_or_hidden_after_the_first_page_is_not_on_the_next(
    shared: Shared,
) -> None:
    async with album_scope(shared) as scope:
        first = await views.photo_page(scope, None, 2, base=BASE)
        shared.sql('UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', shared.key(2))
        second = await views.photo_page(scope, first.next_cursor, 4, base=BASE)
    assert [p.image_id for p in second.photos] == shared.ids([3, 4, 5])


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_undated_photo_is_in_an_album_page_and_at_the_end_of_a_partner_page(
    shared: Shared,
) -> None:
    shared.sql('UPDATE photo_state SET taken_local = NULL WHERE photo_key = %s', shared.key(3))
    friend = person(shared.conn)
    partner_id = shared.conn.execute(
        'SELECT partner_id FROM partner_shares WHERE partner_key = %s',
        (partner(shared.conn, shared.lib, friend),),
    ).fetchone()[0]
    async with album_scope(shared) as scope:
        in_album = await all_photos(scope)
    async with guard.partner_binding(str(partner_id), user_key=friend, method='GET') as scope:
        in_library = await all_photos(scope, 3)
    assert shared.ids([3])[0] in [p.image_id for p in in_album]
    dated = [shared.world['ids'][k] for k in reversed(shared.world['keys']) if k != shared.key(3)]
    assert [p.image_id for p in in_library] == [*dated, shared.ids([3])[0]]
    assert in_library[-1].taken is None


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_photos_link_holds_only_its_photos_by_position_and_never_a_hidden_one(
    shared: Shared,
) -> None:
    link_id, _token, found = await _visit(shared.conn, shared.lib)
    link_key = found.link.link_key
    for position, i in enumerate((5, 1, 3)):
        shared.sql(
            'INSERT INTO share_link_photos (link_key, photo_key, project_id, position) '
            'VALUES (%s, %s, %s, %s)',
            link_key, shared.key(i), shared.lib.project, position,
        )  # fmt: skip
    shared.sql('UPDATE photo_state SET hidden = true WHERE photo_key = %s', shared.key(1))
    async with guard.link_binding(str(link_id), found, method='GET') as scope:
        first = await views.photo_page(scope, None, 1, base='/curation/s/x')
        everything = await all_photos(scope, 1)
        count = await views.shared_count(scope)
    assert [p.image_id for p in everything] == shared.ids([5, 3])
    assert first.next_cursor is not None
    assert count.n == 2
    assert all(p.added_by is None for p in everything)


# --- the details choices -----------------------------------------------------------------------------------


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.parametrize('details', ['keep', 'coarse', 'drop', 'strip'])
async def test_each_details_choice_serves_exactly_its_fields(
    world: dict[str, Any], served_real: None, super_conn: Any, details: str
) -> None:
    s = make_share(world, super_conn, details)
    photo = s.key(0)
    s.sql(
        'UPDATE photo_capture SET camera_make = %s, camera_model = %s, lens_model = %s, '
        'focal_length_mm = 50 WHERE photo_key = %s',
        'Canon', 'Canon EOS R6', 'RF 50mm', photo,
    )  # fmt: skip
    s.sql('UPDATE photo_state SET lat = 38.7234, lon = -9.1456 WHERE photo_key = %s', photo)
    async with album_scope(s) as scope:
        detail = await views.photo_detail(scope, s.ids([0])[0], base=BASE)
    table: dict[str, dict[str, Any]] = {
        'keep': {
            'position': [38.7234, -9.1456],
            'camera': 'Canon EOS R6',
            'file': True,
            'taken': True,
        },
        'coarse': {
            'position': [38.72, -9.15],
            'camera': 'Canon EOS R6',
            'file': False,
            'taken': True,
        },
        'drop': {'position': None, 'camera': 'Canon EOS R6', 'file': False, 'taken': True},
        'strip': {'position': None, 'camera': None, 'file': False, 'taken': False},
    }
    served = table[details]
    assert detail.position == served['position']
    assert detail.camera == served['camera']
    assert (detail.lens, detail.exposure) == (
        ('RF 50mm', '50 mm') if served['camera'] else (None, None)
    )
    assert (detail.file_name is not None) == served['file']
    assert (detail.taken is not None) == served['taken']
    assert detail.width > 0
    assert detail.height > 0
    assert detail.can_download
    assert detail.comment_max_length == 2000
    assert not detail.liked_by_me
    if details == 'strip':
        assert detail.alt == 'Photo'
    if details == 'keep':
        assert detail.file_name is not None
        assert '/' not in detail.file_name
    assert detail.people == []


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_photo_of_the_library_outside_the_share_is_the_one_404_for_its_detail(
    shared: Shared,
) -> None:
    async with album_scope(shared) as scope:
        for image_id in (shared.ids([7])[0], 'not-an-id', uuid.uuid4().hex):
            with pytest.raises(RequestRejectedError) as caught:
                await views.photo_detail(scope, image_id, base=BASE)
            assert caught.value.status_code == 404
            assert caught.value.detail['error'] == 'share_not_found'


# --- what is counted, and by whom added -----------------------------------------------------------------------


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_count_and_the_cover_of_an_album_are_those_of_the_shared_photos(
    shared: Shared,
) -> None:
    shared.sql(
        'UPDATE entity_state SET cover_photo_key = %s WHERE entity_key = %s',
        shared.key(0), shared.lib.album,
    )  # fmt: skip
    shared.sql('UPDATE photo_state SET hidden = true WHERE photo_key = %s', shared.key(0))
    shared.sql('UPDATE photo_state SET archived = true WHERE photo_key = %s', shared.key(1))
    async with album_scope(shared) as scope:
        album = await views.shared_album(scope, str(shared.share_id), base=BASE)
    assert album.photo_count == MEMBERS - 2
    assert album.cover_url is not None
    assert re.fullmatch(
        rf'{re.escape(BASE)}/photos/{shared.ids([2])[0]}/thumbnail\?c=[0-9a-f]{{12}}',
        album.cover_url,
    )
    assert (album.role, album.role_label, album.can_add, album.can_edit) == (
        'contributor', 'Contributor', True, False,
    )  # fmt: skip
    assert (album.owner_name, album.comment_max_length) == ('Sam', 2000)


@pytest.mark.db
@pytest.mark.asyncio
async def test_who_added_a_photo_and_what_the_person_may_remove_are_served(
    shared: Shared,
) -> None:
    shared.sql(
        'INSERT INTO share_contributions (share_key, photo_key, project_id, contributor_user_key) '
        'VALUES (%s, %s, %s, %s)',
        shared.lib.share, shared.key(1), shared.lib.project, shared.alice,
    )  # fmt: skip
    shared.sql(
        'INSERT INTO share_contributions (share_key, photo_key, project_id, guest_name) '
        "VALUES (%s, %s, %s, 'Grandma')",
        shared.lib.share, shared.key(2), shared.lib.project,
    )  # fmt: skip
    shared.sql(
        'INSERT INTO share_activity (project_id, share_key, photo_key, kind, author_user_key) '
        "VALUES (%s, %s, %s, 'like', %s)",
        shared.lib.project, shared.lib.share, shared.key(1), shared.alice,
    )  # fmt: skip
    async with album_scope(shared) as scope:
        photos = {p.image_id: p for p in await all_photos(scope, 6)}
        liked = await views.photo_detail(scope, shared.ids([1])[0], base=BASE)
        not_liked = await views.photo_detail(scope, shared.ids([0])[0], base=BASE)
    by_alice, by_guest, by_owner = (photos[i] for i in shared.ids([1, 2, 0]))
    assert by_alice.added_by is not None
    assert by_guest.added_by is not None
    assert by_owner.added_by is not None
    assert (by_alice.added_by.name, by_alice.added_by.kind) == ('Alice', 'person')
    assert (by_guest.added_by.name, by_guest.added_by.kind) == ('Grandma', 'guest')
    assert by_owner.added_by.kind == 'owner'
    assert (by_alice.can_remove, by_guest.can_remove, by_owner.can_remove) == (True, False, False)
    assert (liked.liked_by_me, not_liked.liked_by_me) == (True, False)


@pytest.mark.db
@pytest.mark.asyncio
async def test_what_an_album_share_leaves_out_is_counted_by_reason(shared: Shared) -> None:
    shared.sql('UPDATE photo_state SET hidden = true WHERE photo_key = %s', shared.key(1))
    shared.sql('UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', shared.key(2))
    shared.sql("UPDATE photo_state SET media_kind = 'video' WHERE photo_key = %s", shared.key(3))
    async with album_scope(shared) as scope:
        shared_count = (await views.shared_count(scope)).n
    left = await views.not_shared(shared.lib.project, shared.lib.album)
    by_kind = {r.kind: r.count for r in left.reasons}
    assert by_kind == {'not_shown': 2}  # a video is shared now
    assert left.total == MEMBERS - shared_count == 2
    assert not left.unknown
    assert '2 photos are not shared' in left.sentence


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_share_read_is_a_read_only_transaction(shared: Shared) -> None:
    async with album_scope(shared) as scope, views.share_read(scope) as session:
        with pytest.raises(DBAPIError, match='read-only'):
            await session.execute(text('UPDATE photo_state SET hidden = hidden WHERE false'))
