"""Plans of the partner and notification functions, run as they run in the product (pending the wave run:
PostgreSQL 18), on the worlds of ``test_sharing_plans``."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING

import pytest
import test_sharing_plans as sharing
from _site_plan import capturing, check_captured, undone_session

from src.db.repos import notifications, partner_shares


if TYPE_CHECKING:
    from _sharing_rows import Library

pytestmark = [pytest.mark.db]

PG_SEED = sharing.PG_SEED
world = sharing.world
people_world = sharing.people_world


# --- the repository functions, as they run (a rolled-back transaction, each statement explained) --------------------


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_s14_the_partner_functions_read_and_write_by_their_keys(world) -> None:
    lib: Library = world['lib']
    with capturing() as capture:
        async with undone_session(lib.project) as session:
            capture.step('partners of a library, counted', 'uq_partner_shares_library')
            await partner_shares.count_of_library(session, lib.project)
            capture.step('a partner is added', 'uq_partner_shares_library')
            await partner_shares.insert_partner(
                session,
                lib.project,
                owner_user_key=lib.owner,
                partner_user_key=world['alice'],
                details='keep',
                allow_download=True,
                include_plate_text=False,
            )
            capture.step('a partner is changed', 'pk_partner_shares')
            await partner_shares.update_partner(
                session,
                world['partner'],
                details='keep',
                allow_download=False,
                include_plate_text=False,
            )
            capture.step('a partner is ended', 'pk_partner_shares')
            await partner_shares.delete_partner(session, world['partner'])
    check_captured(world['conn'], capture, project=lib.project, large={'partner_shares'})


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_s18_the_notification_functions_read_and_write_by_their_keys(world) -> None:
    user, now = world['friend'], dt.datetime.now(dt.UTC)
    with capturing() as capture:
        async with undone_session(None) as session:
            capture.step('one row is written', None)
            await notifications.insert_outbox(
                session,
                user_key=user,
                kind='album_shared',
                payload={},
                dedupe_key='plan-one',
                send_after=None,
            )
            capture.step('several rows are written', None)
            await notifications.insert_outbox_many(
                session,
                [
                    notifications.OutboxRow(user, 'album_shared', {}, f'plan-many-{n}', now)
                    for n in range(3)
                ],
            )
            capture.step('the rows of a digest', 'ix_notification_outbox_due')
            await notifications.due_group(
                session, now, user_key=user, kind='photos_added', key_prefix='due-'
            )
            capture.step('rows are ended', 'ix_notification_outbox_due')
            await notifications.finish(session, [1, 2], now, code=None)
            capture.step('a send failed', 'pk_notification_outbox')
            await notifications.fail(session, 1, code='smtp', retry_at=None, now=now)
            capture.step('the kinds switched off', 'pk_notification_prefs')
            await notifications.preferences_off(session, [user, user + 1])
            capture.step('the kinds of a person', 'pk_notification_prefs')
            await notifications.preferences_of(session, user)
            capture.step('a token is remembered', 'pk_notification_prefs')
            await notifications.remember_token(session, user, 'album_shared', b'\x01' * 32)
            capture.step('a choice is stored', 'pk_notification_prefs')
            await notifications.set_preference(session, user, 'album_shared', True, b'\x02' * 32)
            capture.step('a kind is switched off by its token', 'uq_notification_prefs_unsubscribe')
            await notifications.switch_off_by_hash(session, b'\x03' * 32)
            capture.step('the shares an email names', 'uq_album_shares_share_id')
            await notifications.share_facts(session, [uuid.uuid4()])
            capture.step('the names of people', 'uq_users_id')
            await notifications.display_names(session, [uuid.uuid4()])
    check_captured(
        world['conn'],
        capture,
        project=None,
        large={'notification_outbox', 'notification_prefs', 'album_shares', 'users'},
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_s18_the_shared_count_probes_the_photos_by_image_id_and_the_state_by_key(
    people_world,
) -> None:
    owner: Library = people_world['owner']
    with capturing() as capture:
        async with undone_session(owner.project) as session:
            capture.step('photos of an album that pass the rule', 'uq_photos_image_id')
            await notifications.count_shared(
                session,
                project_id=owner.project,
                album_entity_key=people_world['album'],
                image_ids=[uuid.uuid4() for _ in range(20)],
                where_shared=list(sharing.SHARE_RULE),
                params={},
            )
    check_captured(
        people_world['conn'],
        capture,
        project=owner.project,
        large={'photos', 'photo_state', 'membership_state'},
    )
