"""The people leave out the photos a person does not see, against PostgreSQL (pending the wave run: ``-m db``).

The offline half is ``test_people_unlisted_photos.py``: the SQL, the writer's trigger and the route's decision.
"""

from __future__ import annotations

import datetime as dt
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos.gallery_state import rebuild_person_counts
from src.db.session import async_session_factory, project_tx
from src.domain.account_records import SessionRecord
from src.schemas.curation.library_organise import LibrarySelection
from src.schemas.curation.library_people import PeopleQuery
from src.services.accounts import locked_access
from src.services.library import annotations as photo_acts
from src.services.library.people import listing


sys.path.insert(0, str(Path(__file__).resolve().parent))
from _exclusion_worlds import _sql


def _open_folder() -> SessionRecord:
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


def _member_count(world: dict[str, Any], person: str) -> int:
    rows = _sql(
        world['pg'],
        'SELECT es.member_count FROM entity_state es JOIN entities e ON e.entity_key = es.entity_key '
        'WHERE e.entity_id = %s',
        person,
    )
    return int(rows[0][0])


async def _rebuild(world: dict[str, Any]) -> None:
    """The fixture writes its faces past the folds: count them as the rebuild does."""
    async with async_session_factory()() as session, project_tx(session, world['project']):
        await rebuild_person_counts(session, world['project'])


async def _act(world: dict[str, Any], act: Any, *indexes: int) -> None:
    ids = [world['ids'][world['keys'][i]] for i in indexes]
    await photo_acts.run_photo_act(
        world['project'], act, LibrarySelection(image_ids=ids), dry=False
    )


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_stored_count_follows_a_photo_into_and_out_of_the_locked_folder_and_the_trash(
    world: dict[str, Any],
) -> None:
    """Ana holds an assigned face on photo 0 (and a question face on 1, which counts for nobody)."""
    ana = world['ana']
    await _rebuild(world)
    assert _member_count(world, ana) == 1
    await _act(world, photo_acts.lock_act(value=True), 0)
    assert _member_count(world, ana) == 0
    await _act(world, photo_acts.lock_act(value=False), 0)
    assert _member_count(world, ana) == 1
    await _act(world, photo_acts.trash_act(), 0)
    assert _member_count(world, ana) == 0


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_person_only_in_the_locked_folder_is_not_found_by_id_while_it_is_shut(
    world: dict[str, Any],
) -> None:
    await _rebuild(world)
    await _act(world, photo_acts.lock_act(value=True), 2)  # Bo holds one face, on the third photo
    async with async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as shut:
            await listing.person_detail(session, world['project'], world['bo'])
    assert shut.value.status_code == 404
    with locked_access.bound(_open_folder()):
        async with async_session_factory()() as session:
            page = await listing.person_detail(session, world['project'], world['bo'])
    assert page.name == 'Bo'
    async with async_session_factory()() as session:
        listed = await listing.list_people(session, world['project'], PeopleQuery())
    assert [p.name for p in listed.people] == ['Ana']


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_people_list_leaves_a_person_only_in_the_trash_out(world: dict[str, Any]) -> None:
    await _rebuild(world)
    await _act(world, photo_acts.trash_act(), 2)
    async with async_session_factory()() as session:
        listed = await listing.list_people(session, world['project'], PeopleQuery())
    assert [p.name for p in listed.people] == ['Ana']
