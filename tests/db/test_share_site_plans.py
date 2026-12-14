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
from _sharing_rows import Library, bulk_photos
from _site_plan import assert_plan, reads_by_index, run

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
