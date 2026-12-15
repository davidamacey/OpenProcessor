"""A recipient reaches a shared library with no library bound and the real config store (chapter 15, wave w14).

Database tier (``-m db``). Every other sharing test stands the config store in with a stub that does nothing, so
none of them saw what the live stack showed: a share route runs before any library is bound, and the guard's
refresh of the config snapshot asked the store for the bound project's snapshot (``ProjectNotBoundError``, a 500) and,
for a visitor who is no person, opened a deployment transaction with no actor (``actor_not_set``, a 500). Here the
config store is the real one over the real database; the library registry is a real one (it reads its snapshot on a thread, which
keeps the request's database actor and so needs one). A person's routes use the test sign-in of ``test_album_roles`` (the real ``_authorize`` and a real
database actor); a guest's use the real ``authenticate`` with a link cookie and no session.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest
from _accounts_rows import person
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from test_album_roles import _sign_in, as_person

from src.config.project_context import current_project_key
from src.core import client_ip
from src.core.auth import AccessRules, authenticate, install_account_access
from src.core.db_session import install_database_error_handlers
from src.core.error_handlers import request_rejected_response
from src.core.exceptions import RequestRejectedError
from src.domain.share_words import link_cookie_name
from src.routers._access import required_scope, route_class
from src.routers.curation._project_deps import install_project_exception_handlers
from src.routers.curation.sharing import link, recipient
from src.routers.internal import ingest
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.internal_ingest import ShareTargetAnswer
from src.services.accounts import sessions
from src.services.config_store import bound_project, reset_config_stores
from src.services.projects.registry import ProjectRegistry
from src.services.sharing import copy, guard, uploads


if TYPE_CHECKING:
    from _share_world import Shared

pytestmark = [pytest.mark.db]

PREFIX = '/internal/ingest/v1'


@pytest.fixture
def real_store(shared_unstubbed: Shared, monkeypatch: pytest.MonkeyPatch) -> Shared:
    """The share of ``make_share`` over the real config store; the library registry is a real one over the test database."""
    registry = ProjectRegistry()
    monkeypatch.setattr(guard, 'get_project_registry', lambda: registry)
    reset_config_stores()
    bound_project._IDS.clear()  # test-only cache reset: a project id of an earlier test
    return shared_unstubbed


@pytest.fixture
def shared_unstubbed(world: dict[str, Any], super_conn: Any) -> Shared:
    from _share_world import make_share

    return make_share(world, super_conn)


def _app(monkeypatch: pytest.MonkeyPatch, *, real_authenticate: bool) -> TestClient:
    monkeypatch.setattr(client_ip._RESOLVED, 'addresses', frozenset())
    monkeypatch.setattr(client_ip, '_resolve', lambda _names: frozenset())
    app = FastAPI(dependencies=[Depends(authenticate if real_authenticate else _sign_in)])
    install_account_access(app, AccessRules(route_class=route_class, required_scope=required_scope))
    app.exception_handler(RequestRejectedError)(request_rejected_response)
    install_project_exception_handlers(app)
    install_database_error_handlers(app)
    app.include_router(recipient.router, prefix='/curation')
    app.include_router(link.router, prefix='/curation')
    app.include_router(ingest.router)
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def person_client(
    real_store: Shared, api_async_engine: None, monkeypatch: pytest.MonkeyPatch
) -> TestClient:
    return _app(monkeypatch, real_authenticate=False)


@pytest.fixture
def guest_client(
    real_store: Shared, api_async_engine: None, monkeypatch: pytest.MonkeyPatch
) -> TestClient:
    return _app(monkeypatch, real_authenticate=True)


def _album(s: Shared) -> str:
    return f'/curation/shared/albums/{s.share_id}'


def test_a_contributor_with_no_library_bound_lists_reads_and_uploads(
    person_client: TestClient, real_store: Shared, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = real_store
    served: list[int] = []

    async def target(scope: Any, *, declared_bytes: int | None) -> ShareTargetAnswer:
        served.append(current_project_key())
        return ShareTargetAnswer(
            project_key=current_project_key(), files_left=None, bytes_left=None
        )

    async def start(scope: Any, share_id: str, who: int, body: Any) -> JobRefWire:
        served.append(current_project_key())
        return JobRefWire(kind='share_copy', kind_label='Copy', id=str(uuid.uuid4()), label='Copy')

    monkeypatch.setattr(uploads, 'target', target)
    monkeypatch.setattr(copy, 'start', start)
    headers = as_person(s.alice)

    listed = person_client.get('/curation/shared', headers=headers)
    assert listed.status_code == 200, listed.text
    assert [a['title'] for a in listed.json()['albums']] == ['Trip']
    photos = person_client.get(f'{_album(s)}/photos', params={'limit': 3}, headers=headers)
    assert photos.status_code == 200, photos.text
    assert [p['image_id'] for p in photos.json()['photos']] == s.ids([0, 1, 2])
    upload = person_client.post(
        f'{PREFIX}/albums/{s.share_id}/share_target', json={'declared_bytes': 10}, headers=headers
    )
    assert upload.status_code == 200, upload.text
    copied = person_client.post(
        f'{_album(s)}/copy',
        json={'from_project': 'mine', 'image_ids': [str(uuid.uuid4())]},
        headers=headers,
    )
    assert copied.status_code == 202, copied.text
    assert len(set(served)) == 1, 'the guard bound the shared library for both routes'


def test_a_person_with_no_share_still_gets_the_one_404_and_an_empty_list(
    person_client: TestClient, real_store: Shared
) -> None:
    stranger = as_person(person(real_store.conn))
    assert person_client.get('/curation/shared', headers=stranger).json()['albums'] == []
    refused = person_client.get(f'{_album(real_store)}/photos', headers=stranger)
    assert refused.status_code == 404
    assert refused.json()['detail']['error'] == 'share_not_found'


def _guest_cookie(s: Shared, *, uploads_on: bool = True) -> tuple[uuid.UUID, dict[str, str]]:
    """An open session of an album link that takes uploads: the link's public id and the cookie header."""
    token = 'guest-token-' + uuid.uuid4().hex
    link_id, link_key = s.conn.execute(
        'INSERT INTO share_links (project_id, share_key, target, key_hash, expires_at, details, '
        'allow_download, allow_upload, upload_max_files, upload_max_bytes) '
        "VALUES (%s, %s, 'album', sha256(convert_to(gen_random_uuid()::text, 'UTF8')), "
        "now() + interval '7 days', 'keep', true, %s, 5, 1000000) RETURNING link_id, link_key",
        (s.lib.project, s.lib.share, uploads_on),
    ).fetchone()
    s.conn.execute(
        'INSERT INTO share_link_sessions (project_id, link_key, token_hash, state, expires_at) '
        "VALUES (%s, %s, %s, 'open', now() + interval '1 hour')",
        (s.lib.project, link_key, sessions.token_digest(token)),
    )
    return link_id, {
        'cookie': f'{link_cookie_name(str(link_id))}={token}',
        'sec-fetch-site': 'same-origin',
    }


def test_a_guest_with_a_link_cookie_and_no_session_calls_share_target_and_uploaded(
    guest_client: TestClient, real_store: Shared, monkeypatch: pytest.MonkeyPatch
) -> None:
    link_id, headers = _guest_cookie(real_store)
    committed: list[int] = []

    async def commit(scope: Any, who: Any, body: Any, *, registry: Any) -> list[bool]:
        committed.append(current_project_key())
        return [True for _ in body.photos]

    monkeypatch.setattr(uploads, 'commit', commit)
    target = guest_client.post(
        f'{PREFIX}/links/{link_id}/share_target', json={'declared_bytes': 100}, headers=headers
    )
    assert target.status_code == 200, target.text
    body = target.json()
    assert (body['files_left'], body['bytes_left']) == (5, 1_000_000)
    key = body['project_key']
    photo = {
        'index': 0,
        'key': f'landing/{key}/{"a" * 64}.u.0',
        'identifier': 'IMG_1.jpg',
        'extension': '.jpg',
        'size': 100,
        'imohash': 'b' * 32,
        'sha256': 'a' * 64,
    }
    kept = guest_client.post(
        f'{PREFIX}/links/{link_id}/uploaded',
        json={'project_key': key, 'photos': [photo]},
        headers=headers,
    )
    assert kept.status_code == 200, kept.text
    assert kept.json()['summary']['successful'] == 1
    assert committed == [key]


def test_a_guest_with_a_link_cookie_reads_the_links_page_and_photos(
    guest_client: TestClient, real_store: Shared
) -> None:
    link_id, headers = _guest_cookie(real_store)
    page = guest_client.get(f'/curation/s/{link_id}', headers=headers)
    assert page.status_code == 200, page.text
    photos = guest_client.get(f'/curation/s/{link_id}/photos', params={'limit': 3}, headers=headers)
    assert photos.status_code == 200, photos.text
    assert [p['image_id'] for p in photos.json()['photos']] == real_store.ids([0, 1, 2])


def test_a_guest_of_a_link_that_takes_no_uploads_gets_the_one_404_not_a_500(
    guest_client: TestClient, real_store: Shared
) -> None:
    link_id, headers = _guest_cookie(real_store, uploads_on=False)
    refused = guest_client.post(
        f'{PREFIX}/links/{link_id}/share_target', json={'declared_bytes': 1}, headers=headers
    )
    assert refused.status_code == 404
    assert refused.json()['detail']['error'] == 'share_not_found'
