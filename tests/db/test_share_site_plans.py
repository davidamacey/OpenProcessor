"""Plans of the share statements of ``share_directory``, ``share_links`` and ``share_uploads`` as the application role.

Needs PostgreSQL 18. The world is the one of ``test_sharing_plans`` (a library with an album share, a link and a
session beside neighbours with 100,000 links, 20,000 shares and 100,000 people); each function runs for real in a
transaction that is rolled back, and the plan of every statement it sends is read as the application role
(``_site_plan``): by the unique and primary keys the sharing indexes name, never a sequential scan of a share table.
"""

from __future__ import annotations

import datetime as dt
import os

import pytest
import test_sharing_plans as sharing
from _plan_seed import analyse
from _sharing_rows import Library, bulk_photos, link
from _site_plan import assert_plan, plan_of, reads_by_index, run

from src.db.repos import share_directory, share_links, share_uploads


pytestmark = pytest.mark.db


PG_SEED = sharing.PG_SEED  # the cached seed of the library world
world = sharing.world  # its fixture


SHARE_TABLES = (
    'share_links',
    'share_link_sessions',
    'share_link_photos',
    'album_shares',
    'share_contributions',
)


def _plans(world, read, *, project=True, sync=False):
    lib: Library = world['lib']
    found, plans = run(
        world['conn'],
        lib.project if project else None,
        read,
        sync=sync,
        actor=lib.owner if project else None,
    )
    for plan in plans:
        assert_plan(plan, never_scanned=(*SHARE_TABLES,))
    return found, plans


def test_the_role_of_a_person_is_the_database_function(world) -> None:
    lib: Library = world['lib']
    found, plans = _plans(
        world, lambda s: share_directory.share_role(s, lib.share, world['alice']), project=False
    )
    assert found == 'contributor'
    assert (
        len(plans) == 1
    )  # the rule is the function; its body is planned in test_sharing_plans (S21)


def test_the_own_library_of_a_person_reads_the_member_key(world) -> None:
    lib: Library = world['lib']
    world['conn'].execute("UPDATE projects SET kind = 'library' WHERE id = %s", (lib.project,))
    found, plans = _plans(world, lambda s: share_directory.own_library(s, lib.owner), project=False)
    assert found == lib.project
    assert 'project_members' in plans[0], plans[0]
    assert_plan(plans[0], never_scanned=('project_members',))


def test_an_open_link_is_locked_by_its_key(world) -> None:
    found, plans = _plans(world, lambda s: share_directory.lock_open_link(s, world['link']))
    assert found is True
    reads_by_index(plans[0], 'share_links')


def test_a_session_is_added_trimmed_and_ended_by_its_link(world) -> None:
    lib: Library = world['lib']

    async def read(s):
        key = await share_directory.insert_link_session(
            s,
            project_id=lib.project,
            link_key=world['link'],
            token_hash=os.urandom(32),
            state='open',
            expires_at=dt.datetime.now(dt.UTC) + dt.timedelta(hours=1),
        )
        trimmed = await share_directory.trim_link_sessions(s, world['link'], 1)
        ended = await share_directory.delete_link_sessions(s, world['link'])
        return key, trimmed, ended

    (key, trimmed, ended), plans = _plans(world, read)
    assert key > 0
    assert ended >= 1
    assert trimmed >= 0
    assert len(plans) == 3
    assert 'ix_share_link_sessions_link_key' in plans[1] or 'share_link_sessions' in plans[1], (
        plans[1]
    )
    reads_by_index(plans[2], 'share_link_sessions')


def test_a_share_by_its_wire_id_and_a_link_by_its_key(world) -> None:
    lib: Library = world['lib']
    share_id = (
        world['conn']
        .execute('SELECT share_id FROM album_shares WHERE share_key = %s', (lib.share,))
        .fetchone()[0]
    )
    found, plans = _plans(world, lambda s: share_links.share_key_by_id(s, lib.project, share_id))
    assert found == lib.share
    # the library has one share, so the project's own unique key is as selective as the wire id's
    assert 'uq_album_shares_share_id' in plans[0] or 'uq_album_shares_album' in plans[0], plans[0]
    found, plans = _plans(world, lambda s: share_links.title_of(s, world['link']))
    assert found is None
    reads_by_index(plans[0], 'share_links')


def test_a_link_is_inserted_with_its_photos_changed_and_revoked_by_key(world) -> None:
    lib: Library = world['lib']
    photos = bulk_photos(world['conn'], lib.project, 3)

    async def read(s):
        made = await share_links.insert_link(
            s,
            {
                'project_id': lib.project,
                'target': 'photos',
                'key_hash': os.urandom(32),
                'expires_at': dt.datetime.now(dt.UTC) + dt.timedelta(days=1),
                'details': 'keep',
                'allow_download': True,
            },
        )
        assert made is not None
        await share_links.insert_link_photos(s, lib.project, made[0], photos)
        changed = await share_links.update_link(s, made[0], {'title': 'x'})
        revoked = await share_links.revoke_link(s, made[0], dt.datetime.now(dt.UTC))
        return changed, revoked

    (changed, revoked), plans = _plans(world, read)
    assert (changed, revoked) == (True, True)
    assert len(plans) == 4
    reads_by_index(plans[2], 'share_links')
    reads_by_index(plans[3], 'share_links')


def test_a_guest_name_is_kept_by_the_session_key(world) -> None:
    found, plans = _plans(world, lambda s: share_links.set_guest_name(s, world['session'], 'Ann'))
    assert found is True
    reads_by_index(plans[0], 'share_link_sessions')


def test_every_session_is_deleted_by_a_restore(world) -> None:
    found, plans = run(world['conn'], None, share_links.delete_all_sessions_sync, sync=True)
    assert found >= 1
    assert 'Delete on share_link_sessions' in plans[0], plans[0]


def test_an_upload_holds_its_places_and_settles_them_by_keys(world) -> None:
    lib: Library = world['lib']
    link_key = link(world['conn'], lib, target='album')
    world['conn'].execute(
        'UPDATE share_links SET allow_upload = true, upload_max_files = 5, upload_max_bytes = 500 '
        'WHERE link_key = %s',
        (link_key,),
    )

    async def read(s):
        held = await share_uploads.reserve(s, lib.project, link_key, 2, 200)
        assert held is not None
        counts = await share_uploads.counters(s, lib.project, link_key)
        await share_uploads.settle(s, lib.project, link_key, held, 2, 200)
        return counts

    counts, plans = _plans(world, read)
    assert counts == share_uploads.Counters(5, 500, 2, 200)
    # the locked link row, the sum, the insert, the counts, the link's counts and the delete
    assert len(plans) == 6
    reads_by_index(plans[0], 'share_links')
    reads_by_index(plans[4], 'share_links')


HELD_ELSEWHERE = 50_000
HELD_STALE = 100
"""Reservations are few (uploads in progress and what dead servers left until the hourly sweep); the plans are
read at far more, so a sequential scan would show."""


@pytest.fixture(scope='module')
def held_world(world):
    """Uploads in progress on neighbour links and on other links of the library, a few on the link, and a few
    stale ones."""
    conn, lib = world['conn'], world['lib']
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        'INSERT INTO share_upload_reservations (project_id, link_key, files, bytes, created_at) '
        'SELECT l.project_id, l.link_key, 1, 100, now() FROM share_links l WHERE l.link_key <> %s '
        'ORDER BY l.link_key LIMIT %s',
        (world['link'], HELD_ELSEWHERE),
    )
    conn.execute(
        'INSERT INTO share_upload_reservations (project_id, link_key, files, bytes) '
        'SELECT %s, 700000000 + n, 1, 100 FROM generate_series(1, 5000) n',
        (lib.project,),
    )
    conn.execute(
        'INSERT INTO share_upload_reservations (project_id, link_key, files, bytes, created_at) '
        "SELECT %s, %s, 1, 100, now() - CASE WHEN n <= 4 THEN interval '0' ELSE interval '3 hours' END "
        'FROM generate_series(1, %s) n',
        (lib.project, world['link'], HELD_STALE + 4),
    )
    conn.execute('RESET session_replication_role')
    analyse(conn, 'share_upload_reservations')
    return world


def test_a_links_reservations_are_summed_by_the_link_index(held_world) -> None:
    lib: Library = held_world['lib']
    for statement in (
        share_uploads.held_stmt(lib.project, held_world['link']),
        share_uploads.counters_stmt(lib.project, held_world['link']),
    ):
        found = plan_of(held_world['conn'], statement, project=lib.project)
        assert 'ix_share_upload_reservations_link' in found, found
        reads_by_index(found, 'share_upload_reservations')


def test_a_reservation_is_removed_by_its_key(held_world) -> None:
    lib: Library = held_world['lib']
    found = plan_of(
        held_world['conn'], share_uploads.release_stmt(lib.project, 1), project=lib.project
    )
    assert 'pk_share_upload_reservations' in found, found
    reads_by_index(found, 'share_upload_reservations')


def test_the_sweep_deletes_the_stale_places_by_the_time_index(held_world) -> None:
    removed, plans = run(
        held_world['conn'],
        None,
        lambda s: share_uploads.delete_stale_reservations(s, 500),
    )
    assert removed == HELD_STALE
    assert len(plans) == 1
    assert 'ix_share_upload_reservations_created_at' in plans[0], plans[0]
    reads_by_index(plans[0], 'share_upload_reservations')


def test_an_upload_keeps_its_albums_share_by_the_primary_key(world) -> None:
    conn, lib = world['conn'], world['lib']
    # a library that shares many albums, so reading all its shares is no tie with reading the one
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        'INSERT INTO album_shares (project_id, album_entity_key, details) '
        "SELECT %s, 600000000 + n, 'keep' FROM generate_series(1, 2000) n",
        (lib.project,),
    )
    conn.execute('RESET session_replication_role')
    analyse(conn, 'album_shares')
    found = plan_of(
        conn, share_uploads.keep_share_stmt(lib.project, lib.share), project=lib.project
    )
    assert 'pk_album_shares' in found, found
    reads_by_index(found, 'album_shares')


def test_contributions_are_one_insert_that_skips_a_known_photo(world) -> None:
    lib: Library = world['lib']
    photos = bulk_photos(world['conn'], lib.project, 3)
    _, plans = _plans(
        world,
        lambda s: share_uploads.add_contributions(
            s, lib.project, lib.share, photos, contributor=lib.owner, link_key=None, guest_name=None
        ),
    )
    assert 'Conflict Arbiter Indexes' in plans[0], plans[0]
