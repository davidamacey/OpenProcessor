"""The front's two calls before and after an upload's body are authenticated like any request.

The Rust front forwards the person's ``Cookie``, ``Authorization``, ``Origin`` and ``Sec-Fetch-Site`` on
``POST /internal/ingest/v1/projects/{project}/upload_check`` and on ``POST /internal/ingest/v1/uploaded``;
Python reads them as the request's own (chapter 13 INTERFACE sections 3 fact 4 and 6, finding D11). The real
app and the real ``authenticate`` run on the in-memory world of this folder; the project registry and the
membership read are frozen snapshots.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

import pytest
from _client import HEADERS, cookie_header, set_cookies
from _world import NOW, PASSWORD, World
from fastapi import FastAPI

from src.config.curation_accessors import base_curation_config
from src.config.projects import ProjectRecord, resources_for_new
from src.core.disk_space import require_disk_space
from src.domain.access import SESSION_COOKIE
from src.domain.account_records import KeyRecord
from src.domain.api_key_secrets import secret_digest
from src.routers.curation import _common
from src.routers.internal import ingest as ingest_router
from src.services.accounts import source_roots
from src.services.curation.ingest_models import BatchIngestResult
from src.services.projects import membership
from src.services.projects.registry import ProjectRegistry, set_project_registry


if TYPE_CHECKING:
    from fastapi.testclient import TestClient

pytestmark = pytest.mark.real_auth

CHECK = '/internal/ingest/v1/projects/{}/upload_check'
UPLOADED = '/internal/ingest/v1/uploaded'
MINE, THEIRS = 'mine', 'theirs'
KEYS = {MINE: 12, THEIRS: 13}
IDS = {slug: uuid.uuid4() for slug in KEYS}
FOREIGN = {'origin': 'https://evil.example.test'}
LEFT: dict[str, int | None] = {MINE: None, THEIRS: None}
"""What ``project_bytes_left`` answers for each project: its owner's bytes left."""


@pytest.fixture
def stack(world: World, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Two projects: ``mine`` belongs to the person who signs in, ``theirs`` to another."""
    me, other = world.add_user(), world.add_user()
    owners = {MINE: me.user_key, THEIRS: other.user_key}
    now = dt.datetime.now(dt.UTC).isoformat()

    def record(slug: str) -> ProjectRecord:
        return ProjectRecord(
            slug=slug,
            display_name=slug,
            description='',
            status='active',
            revision=1,
            created_at=now,
            updated_at=now,
            origin=None,
            resources=resources_for_new(slug, base_curation_config()),
            id=IDS[slug],
            lock_key=KEYS[slug],
        )

    class _NoDatabase:
        def read_revision(self) -> int:
            raise ConnectionError('offline')

        def read_all(self) -> Any:
            raise ConnectionError('offline')

        def read_one(self, _slug: str) -> Any:
            raise ConnectionError('offline')

    registry = ProjectRegistry(_NoDatabase())
    registry._by_slug = {slug: record(slug) for slug in KEYS}

    async def fresh(_self: object) -> None:
        return None

    monkeypatch.setattr(registry, 'ensure_fresh', fresh.__get__(registry))
    registry._refreshed = True
    set_project_registry(registry)

    async def member_role(project_id: uuid.UUID, user_key: int) -> str | None:
        slug = next(s for s, i in IDS.items() if i == project_id)
        return 'owner' if owners[slug] == user_key else None

    async def slug_for_key(key: int) -> str | None:
        return next((s for s, k in KEYS.items() if k == key), None)

    async def no_limit(_user_key: int | None, *, admin: bool) -> None:
        return None

    class Store:
        async def ensure_fresh(self) -> None:
            return None

    kept: list[int] = []

    async def ingest_uploaded(body: Any, **_kw: Any) -> BatchIngestResult:
        kept.append(body.project_key)
        return BatchIngestResult()

    async def project_bytes_left(project_id: uuid.UUID) -> int | None:
        return LEFT.get(next(s for s, i in IDS.items() if i == project_id))

    monkeypatch.setattr(ingest_router.quota, 'project_bytes_left', project_bytes_left)
    monkeypatch.setattr(membership, 'member_role', member_role)
    monkeypatch.setattr(ingest_router, 'slug_for_key', slug_for_key)
    monkeypatch.setattr(ingest_router, 'ingest_uploaded', ingest_uploaded)
    monkeypatch.setattr(source_roots, 'limit_for', no_limit)
    monkeypatch.setattr('src.services.config_store.get_config_store', Store)
    assert isinstance(client.app, FastAPI)
    client.app.dependency_overrides[require_disk_space] = lambda: None
    client.app.dependency_overrides[_common._registry_dep] = lambda: object()
    return {'me': me, 'other': other, 'kept': kept}


def _cookie(client: TestClient, email: str) -> dict[str, str]:
    answer = client.post(
        '/curation/auth/login', json={'email': email, 'password': PASSWORD}, headers=HEADERS
    )
    assert answer.status_code == 200, answer.text
    token = answer.cookies.get(SESSION_COOKIE) or set_cookies(answer)[0].split(';')[0].split('=')[1]
    return cookie_header(token)


def _key(world: World, user_key: int, scopes: list[str]) -> dict[str, str]:
    user = world.users[user_key]
    secret = f'{len(world.keys):064x}'
    world.keys[secret_digest(secret)] = KeyRecord(
        key_key=len(world.keys) + 1,
        id=uuid.uuid4(),
        kind='person',
        service_name=None,
        project_id=None,
        scopes=scopes,
        last_used_at=NOW,
        expires_at=None,
        revoked_at=None,
        user_key=user_key,
        user_id=user.id,
        role=user.role,
        is_owner=user.is_owner,
        state=user.state,
    )
    return {'authorization': f'Bearer op_abcd1234_{secret}'}


def _photo() -> dict[str, Any]:
    sha = 'a' * 64
    return {
        'index': 0,
        'key': f'landing/{KEYS[MINE]}/{sha}.u1.0',
        'identifier': 'IMG_0.jpg',
        'extension': '.jpg',
        'size': 10,
        'imohash': 'a' * 32,
        'sha256': sha,
    }


def _uploaded_body(slug: str = MINE) -> dict[str, Any]:
    key = KEYS[slug]
    photo = {**_photo(), 'key': f'landing/{key}/{"a" * 64}.u1.0'}
    return {'project_key': key, 'source': 'upload', 'run_id': None, 'photos': [photo]}


def _check(client: TestClient, slug: str, headers: dict[str, str]) -> Any:
    return client.post(CHECK.format(slug), headers=headers)


def _uploaded(client: TestClient, headers: dict[str, str], slug: str = MINE) -> Any:
    return client.post(UPLOADED, json=_uploaded_body(slug), headers=headers)


def _error(answer: Any) -> str:
    return str(answer.json()['detail']['error'])


# --- upload_check ----------------------------------------------------------------------------------


def test_upload_check_answers_the_project_key_and_no_limit_to_a_member(
    client: TestClient, world: World, stack: dict[str, Any]
) -> None:
    headers = {**_cookie(client, stack['me'].email), **HEADERS}
    answer = _check(client, MINE, headers)
    body = answer.json()
    assert (answer.status_code, body['project_key'], body['bytes_left']) == (200, 12, None)


def test_upload_check_names_the_bytes_left_of_the_owner(
    client: TestClient, world: World, stack: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(LEFT, MINE, 4096)
    headers = {**_cookie(client, stack['me'].email), **HEADERS}
    body = _check(client, MINE, headers).json()
    assert (body['project_key'], body['bytes_left']) == (12, 4096)


def test_the_get_the_front_used_to_call_is_gone(
    client: TestClient, world: World, stack: dict[str, Any]
) -> None:
    headers = {**_cookie(client, stack['me'].email), **HEADERS}
    assert client.get('/internal/ingest/v1/projects/mine', headers=headers).status_code in (
        404,
        405,
    )


def test_upload_check_with_no_credential_is_401(client: TestClient, stack: dict[str, Any]) -> None:
    answer = _check(client, MINE, {})
    assert (answer.status_code, _error(answer)) == (401, 'not_signed_in')


def test_upload_check_with_a_cookie_and_a_foreign_origin_is_the_csrf_403(
    client: TestClient, stack: dict[str, Any]
) -> None:
    answer = _check(client, MINE, {**_cookie(client, stack['me'].email), **FOREIGN})
    assert (answer.status_code, _error(answer)) == (403, 'csrf_origin_mismatch')


def test_upload_check_with_a_cookie_and_no_origin_header_at_all_is_refused(
    client: TestClient, stack: dict[str, Any]
) -> None:
    answer = _check(client, MINE, _cookie(client, stack['me'].email))
    assert (answer.status_code, _error(answer)) == (403, 'csrf_origin_mismatch')


def test_upload_check_with_a_key_lacking_the_upload_scope_is_403(
    client: TestClient, world: World, stack: dict[str, Any]
) -> None:
    key = _key(world, stack['me'].user_key, ['library.read'])
    answer = _check(client, MINE, key)
    assert (answer.status_code, _error(answer)) == (403, 'scope_missing')


def test_upload_check_with_a_key_holding_upload_is_answered(
    client: TestClient, world: World, stack: dict[str, Any]
) -> None:
    key = _key(world, stack['me'].user_key, ['upload'])
    answer = _check(client, MINE, key)
    assert (answer.status_code, answer.json()['project_key']) == (200, 12)


def test_upload_check_for_a_project_that_is_not_the_persons_is_the_404_of_a_missing_one(
    client: TestClient, stack: dict[str, Any]
) -> None:
    headers = {**_cookie(client, stack['me'].email), **HEADERS}
    other = _check(client, THEIRS, headers)
    missing = _check(client, 'nothing_here', headers)
    assert (other.status_code, _error(other)) == (404, 'project_not_found')
    assert (missing.status_code, _error(missing)) == (404, 'project_not_found')


def test_upload_check_is_a_post_only_route(client: TestClient, stack: dict[str, Any]) -> None:
    headers = {**_cookie(client, stack['me'].email), **HEADERS}
    assert client.get(CHECK.format(MINE), headers=headers).status_code == 405


# --- uploaded --------------------------------------------------------------------------------------


def test_uploaded_keeps_for_a_member_with_a_cookie_and_an_allowed_origin(
    client: TestClient, stack: dict[str, Any]
) -> None:
    headers = {**_cookie(client, stack['me'].email), **HEADERS}
    assert _uploaded(client, headers).status_code == 200
    assert stack['kept'] == [12]


def test_uploaded_with_no_credential_keeps_nothing(
    client: TestClient, stack: dict[str, Any]
) -> None:
    answer = _uploaded(client, {})
    assert (answer.status_code, _error(answer)) == (401, 'not_signed_in')
    assert stack['kept'] == []


def test_uploaded_with_a_cookie_and_a_foreign_origin_keeps_nothing(
    client: TestClient, stack: dict[str, Any]
) -> None:
    answer = _uploaded(client, {**_cookie(client, stack['me'].email), **FOREIGN})
    assert (answer.status_code, _error(answer)) == (403, 'csrf_origin_mismatch')
    assert stack['kept'] == []


def test_uploaded_with_a_key_lacking_the_upload_scope_keeps_nothing(
    client: TestClient, world: World, stack: dict[str, Any]
) -> None:
    answer = _uploaded(client, _key(world, stack['me'].user_key, ['curation.write']))
    assert (answer.status_code, _error(answer)) == (403, 'scope_missing')
    assert stack['kept'] == []


def test_uploaded_for_a_project_that_is_not_the_persons_keeps_nothing(
    client: TestClient, stack: dict[str, Any]
) -> None:
    headers = {**_cookie(client, stack['me'].email), **HEADERS}
    answer = _uploaded(client, headers, THEIRS)
    assert (answer.status_code, _error(answer)) == (404, 'project_not_found')
    assert stack['kept'] == []


def test_uploaded_after_the_session_was_revoked_during_the_upload_is_401_and_keeps_nothing(
    client: TestClient, world: World, stack: dict[str, Any]
) -> None:
    headers = {**_cookie(client, stack['me'].email), **HEADERS}
    assert _check(client, MINE, headers).status_code == 200
    for row in world.sessions.values():
        row['revoked_at'] = dt.datetime.now(dt.UTC)
    answer = _uploaded(client, headers)
    assert (answer.status_code, _error(answer)) == (401, 'session_expired')
    assert stack['kept'] == []


def test_the_internal_routes_are_class_internal_and_ask_the_upload_scope() -> None:
    from src.routers._access import required_scope, route_class

    for method, path in (('POST', CHECK.replace('{}', '{project}')), ('POST', UPLOADED)):
        klass = route_class(method, path)
        assert klass == 'internal'
        assert required_scope(klass, method, path) == 'upload'


def test_the_front_serves_the_quota_sentence_of_the_accounts_words() -> None:
    """The Rust front cannot import ``account_words``; its copy of the sentence is held equal here."""
    from pathlib import Path

    from src.domain.account_words import ACCOUNT_REFUSALS

    refusal = Path(__file__).resolve().parents[2] / 'engine/crates/op_ingest/src/upload/refusal.rs'
    source = refusal.read_text(encoding='utf-8')
    assert f'"{ACCOUNT_REFUSALS["quota_exceeded"]}"' in source
    assert 'QUOTA_EXCEEDED_CODE: &str = "quota_exceeded"' in source
