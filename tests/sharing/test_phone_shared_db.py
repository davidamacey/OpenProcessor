"""Albums shared with a person, on the phone, on a real PostgreSQL as the application role (pending the wave run;
chapter 17 INTERFACE section 8, lane L-SA).

Two tiers over one library shared three ways (``make_share``): the feed's services (which shares a person reads,
the marks across libraries, the decisions under the owner's rules and the share's ``details``, the backfill
fingerprint) and the phone's media routes through a real app on the real access tables. Rows are arranged as the
superuser; every read is the application's own.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import pytest
from _accounts_rows import person
from _sharing_rows import library
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text
from test_album_roles import as_person, make_client

from src.core.auth import AccessRules, install_account_access
from src.core.error_handlers import request_rejected_response
from src.core.exceptions import RequestRejectedError
from src.db.repos import phone_sync
from src.db.session import async_session_factory, project_tx
from src.routers._access import required_scope, route_class
from src.routers.curation import phone
from src.routers.curation._project_deps import bind_path_project
from src.schemas.curation.phone import SyncStreamRequest
from src.services.phone import feed, shared as phone_shared
from src.services.sharing import credentials


if TYPE_CHECKING:
    from _share_world import Shared

pytestmark = [pytest.mark.db]

TIMEOUT_S = 60
KINDS = ('shared_album.v1', 'shared_album_member.v1')
PAST_THE_GUARD = (200, 503)
"""A picture that passed every check is sent by the image engine, which a database test does not run."""
FILE_NOT_THERE = 'image file not reachable'
"""The seeded photos name a stored file that was never written: a picture past the guard is then refused for
its file, in words no check of the guard uses (the guard's own 404 is ``share_not_found``)."""


def _past_the_guard(answer: Any) -> bool:
    return answer.status_code in PAST_THE_GUARD or (
        answer.status_code == 404 and FILE_NOT_THERE in answer.text
    )


def _run(coro: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coro, TIMEOUT_S))


def _horizon(shared_world: Shared) -> int:
    return int(
        shared_world.conn.execute(
            'SELECT pg_snapshot_xmin(pg_current_snapshot())::text'
        ).fetchone()[0]
    )


async def _lines(person_key: int, kind: str, horizon: int) -> list[Any]:
    readable = await phone_shared.readable_shares(person_key)
    marks = await credentials.shared_marks(person_key, (0, 0, 0), horizon, 1000)
    return await phone_shared.page_lines(person_key, kind, marks, readable, horizon)


def lines_of(s: Shared, person_key: int, kind: str) -> list[Any]:
    return _run(_lines(person_key, kind, _horizon(s)))


# --- which albums a person reads -----------------------------------------------------------------------


def test_a_person_with_a_grant_reads_the_album_and_its_photos(shared: Shared) -> None:
    albums = lines_of(shared, shared.alice, KINDS[0])
    assert [line.type for line in albums] == ['shared_album.v1']
    assert albums[0].data.name == 'Trip'
    assert albums[0].data.share_id == str(shared.share_id)
    assert albums[0].data.count == 6
    members = lines_of(shared, shared.alice, KINDS[1])
    assert len(members) == 6
    assert {line.type for line in members} == {'shared_album_member.v1'}


def test_a_principal_without_a_share_reads_nothing(shared: Shared) -> None:
    stranger = person(shared.conn)
    assert _run(phone_shared.readable_shares(stranger)) == {}
    assert lines_of(shared, stranger, KINDS[0]) == []
    assert lines_of(shared, stranger, KINDS[1]) == []
    assert _run(credentials.shared_marks(stranger, (0, 0, 0), _horizon(shared), 100)) == []


def test_unsharing_removes_the_album_from_the_set_and_the_marks(shared: Shared) -> None:
    before = _run(phone_shared.readable_shares(shared.alice))
    shared.sql('DELETE FROM share_grants WHERE share_key = %s', shared.lib.share)
    assert _run(phone_shared.readable_shares(shared.alice)) == {}
    assert before
    assert lines_of(shared, shared.alice, KINDS[0]) == []


# --- the owner's rules and the share's details ------------------------------------------------------------


def test_a_photo_the_owner_hides_or_trashes_is_a_member_delete_line(shared: Shared) -> None:
    hidden, trashed = shared.key(0), shared.key(1)
    shared.sql('UPDATE photo_state SET hidden = true WHERE photo_key = %s', hidden)
    shared.sql('UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', trashed)
    by_type = [line.type for line in lines_of(shared, shared.alice, KINDS[1])]
    assert by_type.count('shared_album_member.delete.v1') == 2
    assert by_type.count('shared_album_member.v1') == 4


def test_an_archived_photo_is_not_shared(shared: Shared) -> None:
    shared.sql('UPDATE photo_state SET archived = true WHERE photo_key = %s', shared.key(2))
    by_type = [line.type for line in lines_of(shared, shared.alice, KINDS[1])]
    assert by_type.count('shared_album_member.delete.v1') == 1


def test_strip_serves_no_date_place_favourite_or_file_name(shared: Shared) -> None:
    shared.sql("UPDATE album_shares SET details = 'strip' WHERE share_key = %s", shared.lib.share)
    for line in lines_of(shared, shared.alice, KINDS[1]):
        row = line.data
        assert (row.taken_local, row.taken_utc, row.place, row.file_name) == (
            None,
            None,
            None,
            None,
        )
        assert row.alt == 'Photo'
        assert not {'favourite', 'pick', 'note'} & set(row.model_dump())


def test_keep_serves_the_file_name_and_drop_does_not(shared: Shared) -> None:
    keep = [line.data.file_name for line in lines_of(shared, shared.alice, KINDS[1])]
    assert all(name for name in keep)
    shared.sql("UPDATE album_shares SET details = 'drop' WHERE share_key = %s", shared.lib.share)
    drop = [line.data for line in lines_of(shared, shared.alice, KINDS[1])]
    assert all(row.file_name is None and row.place is None for row in drop)


# --- the backfill fingerprint ---------------------------------------------------------------------------------


def test_a_new_grant_changes_the_fingerprint_so_the_device_backfills(shared: Shared) -> None:
    newcomer = person(shared.conn)
    before = phone_shared.fingerprint(_run(phone_shared.readable_shares(newcomer)))
    shared.sql(
        'INSERT INTO share_grants (project_id, share_key, grantee_user_key, role) '
        "VALUES (%s, %s, %s, 'viewer')",
        shared.lib.project,
        shared.lib.share,
        newcomer,
    )
    after = phone_shared.fingerprint(_run(phone_shared.readable_shares(newcomer)))
    assert before != after
    assert phone_shared.start_after((30, before, 0), after) == (0, 0, 0)
    assert phone_shared.start_after((30, after, 0), after) == (30, 0, 0)


# --- row security and the device ------------------------------------------------------------------------------


def test_the_marks_function_refuses_a_transaction_bound_to_a_library(shared: Shared) -> None:
    """Not the system actor in deployment scope: the library's own session cannot ask for another person's marks."""

    async def ask() -> None:
        async with async_session_factory()() as session, project_tx(session, shared.lib.project):
            await phone_sync.shared_marks(session, shared.alice, (0, 0, 0), 2**62, 10)

    with pytest.raises(Exception, match='actor_not_set'):
        _run(ask())


def test_the_application_role_reads_the_marks_of_other_libraries_only_through_the_function(
    shared: Shared,
) -> None:
    async def count() -> int:
        async with async_session_factory()() as session, project_tx(session, shared.lib.project):
            found = await session.execute(text('SELECT count(*) FROM phone_sync_marks'))
            return int(found.scalar_one())

    mine = _run(count())
    marks = _run(credentials.shared_marks(shared.alice, (0, 0, 0), _horizon(shared), 1000))
    assert mine > 0  # the owner's own library holds the marks ...
    other = library(shared.conn, 'recipient', owner=shared.alice).project

    async def count_other() -> int:
        async with async_session_factory()() as session, project_tx(session, other):
            found = await session.execute(text('SELECT count(*) FROM phone_sync_marks'))
            return int(found.scalar_one())

    assert _run(count_other()) == 0  # ... the recipient's library sees none of them
    assert marks  # ... and the function still reaches them for the recipient


def test_another_principals_device_cannot_read_the_share(shared: Shared) -> None:
    mine = library(shared.conn, 'recipient', owner=shared.alice).project
    shared.sql("UPDATE projects SET kind = 'library' WHERE id = %s", mine)
    device = str(uuid.uuid4())
    credential = uuid.uuid4()
    shared.sql(
        'INSERT INTO phone_devices (project_id, device_id, credential_ref, name, platform, os_version, '
        "app_version) VALUES (%s, %s, %s, 'phone', 'ios', '26.1', '1.0')",
        mine,
        device,
        credential,
    )
    body = SyncStreamRequest(device_id=device, kinds=list(KINDS))
    opened = _run(feed.open_stream(mine, body, credential, shared.alice))
    assert opened.person == shared.alice
    with pytest.raises(RequestRejectedError) as refused:
        _run(feed.open_stream(mine, body, uuid.uuid4(), shared.alice))
    assert refused.value.status_code == 404


# --- the media routes through a real app ---------------------------------------------------------------------


@pytest.fixture
def phone_client(
    shared: Shared, api_async_engine: None, monkeypatch: pytest.MonkeyPatch
) -> tuple[TestClient, str]:
    """The phone router under the recipient's own library, on the real access tables and the real guard."""
    base = make_client(shared, monkeypatch)
    mine = library(shared.conn, 'recipient', owner=shared.alice)
    shared.sql("UPDATE projects SET kind = 'library' WHERE id = %s", mine.project)
    app = base.app
    assert isinstance(app, FastAPI)
    install_account_access(app, AccessRules(route_class=route_class, required_scope=required_scope))
    app.exception_handler(RequestRejectedError)(request_rejected_response)
    app.include_router(
        phone.router,
        prefix='/curation/projects/{project}',
        dependencies=[Depends(bind_path_project)],
    )
    return TestClient(app), slug_of_project(shared, mine.project)


def slug_of_project(s: Shared, project: uuid.UUID) -> str:
    return str(s.conn.execute('SELECT slug FROM projects WHERE id = %s', (project,)).fetchone()[0])


def _url(slug: str, s: Shared, image_id: str, tail: str) -> str:
    return f'/curation/projects/{slug}/library/phone/shared/{s.share_id}/photos/{image_id}/{tail}'


def test_a_photo_of_the_share_passes_the_gate_and_a_stranger_gets_the_one_404(
    phone_client: tuple[TestClient, str], shared: Shared
) -> None:
    client, slug = phone_client
    image = shared.ids([0])[0]
    seen = client.get(_url(slug, shared, image, 'preview'), headers=as_person(shared.alice))
    assert _past_the_guard(seen), seen.text
    stranger = person(shared.conn)
    refused = client.get(_url(slug, shared, image, 'preview'), headers=as_person(stranger))
    assert refused.status_code == 404
    assert FILE_NOT_THERE not in refused.text, refused.text


def test_a_photo_the_owner_stops_sharing_is_410_at_once(
    phone_client: tuple[TestClient, str], shared: Shared
) -> None:
    client, slug = phone_client
    image = shared.ids([0])[0]
    shared.sql('UPDATE photo_state SET hidden = true WHERE photo_key = %s', shared.key(0))
    for tail in ('thumbnail', 'preview', 'download'):
        got = client.get(_url(slug, shared, image, tail), headers=as_person(shared.alice))
        assert got.status_code == 410, tail


def test_a_photo_that_is_not_in_the_album_is_410_not_a_leak_of_the_library(
    phone_client: tuple[TestClient, str], shared: Shared
) -> None:
    client, slug = phone_client
    outside = shared.world['ids'][shared.world['keys'][-1]]
    got = client.get(_url(slug, shared, outside, 'preview'), headers=as_person(shared.alice))
    assert got.status_code == 410


def test_the_download_is_refused_when_the_share_allows_none(
    phone_client: tuple[TestClient, str], shared: Shared
) -> None:
    client, slug = phone_client
    shared.sql(
        'UPDATE album_shares SET allow_download = false WHERE share_key = %s', shared.lib.share
    )
    got = client.get(
        _url(slug, shared, shared.ids([0])[0], 'download'), headers=as_person(shared.alice)
    )
    assert got.status_code == 404


def test_a_key_limited_to_one_library_is_refused_on_every_shared_picture_route(
    phone_client: tuple[TestClient, str], shared: Shared
) -> None:
    client, slug = phone_client
    limited = {**as_person(shared.alice), 'x-test-key': f'library.read,{uuid.uuid4()}'}
    for tail in ('thumbnail', 'preview', 'download'):
        got = client.get(_url(slug, shared, shared.ids([0])[0], tail), headers=limited)
        assert got.status_code == 403, tail


def test_a_request_without_a_person_is_401(
    phone_client: tuple[TestClient, str], shared: Shared
) -> None:
    client, slug = phone_client
    assert client.get(_url(slug, shared, shared.ids([0])[0], 'preview')).status_code == 401
