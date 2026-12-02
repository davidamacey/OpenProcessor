"""The source folders a person may read are the ones an admin granted (chapter 13, lane L-MEM).

Offline: the grants are read and written through a fake of the repository. No ``from __future__ import
annotations``: FastAPI reads the annotations of the probe routes.
"""

import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient

from src.app import factory
from src.config import storage
from src.core.auth import Principal
from src.core.db_session import get_db
from src.db.session import bind_user_actor
from src.domain.access import SCOPES
from src.routers.curation._project_deps import bind_path_project
from src.services.accounts import source_roots


CONFIG = SimpleNamespace(
    source_root=Path('/srv/photos'),
    upload_root=Path('/srv/upload'),
    source_path_aliases={'family': Path('/srv/family'), 'work': Path('/srv/work')},
)


@pytest.fixture(autouse=True)
def _config(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(storage, 'get_curation_config', lambda: CONFIG)
    monkeypatch.setattr(source_roots, 'get_curation_config', lambda: CONFIG)
    storage.limit_source_roots(None)
    yield
    storage.limit_source_roots(None)


class FakeRepo:
    def __init__(self) -> None:
        self.grants: dict[int, set[str]] = {7: {'family'}}
        self.people = {uuid.UUID(int=7): 7}
        self.replaced: list[tuple[int, list[str], int | None]] = []

    async def granted_names(self, _session: Any, user_key: int) -> frozenset[str]:
        return frozenset(self.grants.get(user_key, ()))

    async def grant_counts(self, _session: Any) -> dict[str, int]:
        counts: dict[str, int] = {}
        for names in self.grants.values():
            for name in names:
                counts[name] = counts.get(name, 0) + 1
        return counts

    async def replace_grants(
        self, _session: Any, user_key: int, names: list[str], granted_by: int | None
    ) -> tuple[list[str], list[str]]:
        before = self.grants.get(user_key, set())
        self.grants[user_key] = set(names)
        self.replaced.append((user_key, list(names), granted_by))
        return sorted(set(names) - before), sorted(before - set(names))


@pytest.fixture
def repo(monkeypatch: pytest.MonkeyPatch) -> FakeRepo:
    fake = FakeRepo()

    @asynccontextmanager
    async def session() -> AsyncIterator[None]:
        yield None

    @asynccontextmanager
    async def transaction(_session: Any, _reason: str) -> AsyncIterator[None]:
        yield None

    audited: list[dict[str, Any]] = []

    async def record_in(_session: Any, kind: str, outcome: str, _ctx: Any, **kw: Any) -> None:
        audited.append({'kind': kind, 'outcome': outcome, **kw})

    async def user_key_of(_session: Any, user_id: uuid.UUID) -> int | None:
        return fake.people.get(user_id)

    monkeypatch.setattr(source_roots, 'repo', fake)
    monkeypatch.setattr(source_roots.accounts, 'user_key_of', user_key_of)
    monkeypatch.setattr(source_roots, 'async_session_factory', lambda: session)
    monkeypatch.setattr(source_roots, 'deployment_tx', transaction)
    monkeypatch.setattr(source_roots.audit, 'record_in', record_in)
    fake.audited = audited  # type: ignore[attr-defined]
    return fake


def test_an_unlimited_request_reads_every_configured_root() -> None:
    assert storage.allowed_source_roots() == (
        Path('/srv/photos'),
        Path('/srv/upload'),
        Path('/srv/family'),
        Path('/srv/work'),
    )


def test_a_person_reads_their_upload_root_and_the_roots_granted_to_them() -> None:
    storage.limit_source_roots({'family'})
    assert storage.allowed_source_roots() == (Path('/srv/upload'), Path('/srv/family'))


def test_a_person_with_no_grant_reads_only_their_upload_root() -> None:
    storage.limit_source_roots(set())
    assert storage.allowed_source_roots() == (Path('/srv/upload'),)


def test_a_granted_name_the_install_no_longer_offers_grants_nothing() -> None:
    storage.limit_source_roots({'retired', 'source_root'})
    assert storage.allowed_source_roots() == (Path('/srv/upload'), Path('/srv/photos'))


@pytest.mark.asyncio
async def test_the_binding_limits_a_person_and_never_an_admin_or_a_service(repo: FakeRepo) -> None:
    await source_roots.limit_for(7, admin=False)
    assert storage.allowed_source_roots() == (Path('/srv/upload'), Path('/srv/family'))
    await source_roots.limit_for(8, admin=False)
    assert storage.allowed_source_roots() == (Path('/srv/upload'),)
    await source_roots.limit_for(7, admin=True)
    assert len(storage.allowed_source_roots()) == 4
    await source_roots.limit_for(8, admin=False)
    await source_roots.limit_for(None, admin=False)
    assert len(storage.allowed_source_roots()) == 4


def _probe_app(principal: Principal) -> FastAPI:
    """A project route that reports the roots its request may read, behind the real path binding."""
    app = FastAPI()

    async def sign_in(request: Request) -> AsyncIterator[None]:
        request.state.principal = principal
        assert principal.user_key is not None
        with bind_user_actor(principal.user_key):
            yield

    @app.get('/p/{project}/roots', dependencies=[Depends(bind_path_project), Depends(sign_in)])
    async def roots() -> list[str]:
        return [str(r) for r in storage.allowed_source_roots()]

    return app


def test_a_project_route_of_a_person_serves_only_their_roots(
    repo: FakeRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.routers.curation import _project_deps

    record = SimpleNamespace(status='active', id=uuid.uuid4(), slug='mine')

    async def bind(_slug: str, **_scope: Any) -> Any:
        return record

    async def fresh() -> None:
        return None

    monkeypatch.setattr(_project_deps, '_resolve_and_bind', bind)
    monkeypatch.setattr(
        'src.services.config_store.get_config_store', lambda: SimpleNamespace(ensure_fresh=fresh)
    )
    person = Principal(
        kind='user', scopes=frozenset(SCOPES), user_key=7, role='user', session_key=1
    )
    admin = Principal(
        kind='user', scopes=frozenset(SCOPES), user_key=9, role='admin', session_key=2
    )
    # The principal must be on the request before the binding reads it: a dependency list runs in order.
    for principal, expected in ((person, 2), (admin, 4)):
        app = _probe_app(principal)
        app.router.routes[-1].dependant.dependencies.reverse()  # type: ignore[attr-defined]
        got = TestClient(app).get('/p/mine/roots')
        assert got.status_code == 200, got.text
        assert len(got.json()) == expected


def _admin_client(monkeypatch: pytest.MonkeyPatch, principal: Principal) -> TestClient:
    async def authenticate(request: Request) -> AsyncIterator[None]:
        request.state.principal = principal
        request.state.session_record = None
        assert principal.user_key is not None
        with bind_user_actor(principal.user_key):
            yield

    monkeypatch.setattr(factory, 'authenticate', authenticate)
    app = factory.create_app()

    async def no_session() -> AsyncIterator[None]:
        yield None

    app.dependency_overrides[get_db] = no_session
    return TestClient(app, raise_server_exceptions=False)


def _admin(*, fresh: bool = True, role: str = 'admin') -> Principal:
    return Principal(
        kind='user',
        scopes=frozenset(SCOPES),
        user_key=9,
        role=role,  # type: ignore[arg-type]
        session_key=2,
        reauth_fresh=fresh,
    )


PERSON_ID = uuid.UUID(int=7)


def test_the_admin_lists_every_root_the_install_offers_with_how_many_hold_it(
    repo: FakeRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    got = _admin_client(monkeypatch, _admin()).get('/curation/admin/source_roots')
    assert got.status_code == 200, got.text
    assert got.json()['roots'] == [
        {'root_name': 'family', 'label': 'family', 'granted_count': 1},
        {'root_name': 'source_root', 'label': 'source_root', 'granted_count': 0},
        {'root_name': 'work', 'label': 'work', 'granted_count': 0},
    ]


def test_a_person_who_is_not_an_admin_cannot_list_or_grant(
    repo: FakeRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _admin_client(monkeypatch, _admin(role='user'))
    assert client.get('/curation/admin/source_roots').status_code == 403
    put = client.put(
        f'/curation/admin/users/{PERSON_ID}/source_roots', json={'root_names': ['work']}
    )
    assert put.status_code == 403
    assert repo.replaced == []


def test_a_grant_needs_a_fresh_confirmation(
    repo: FakeRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _admin_client(monkeypatch, _admin(fresh=False))
    put = client.put(
        f'/curation/admin/users/{PERSON_ID}/source_roots', json={'root_names': ['work']}
    )
    assert put.status_code == 403
    assert put.json()['detail']['error'] == 'reauth_required'
    assert repo.replaced == []


def test_a_grant_replaces_the_list_and_writes_one_audit_row(
    repo: FakeRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _admin_client(monkeypatch, _admin())
    put = client.put(
        f'/curation/admin/users/{PERSON_ID}/source_roots', json={'root_names': ['work']}
    )
    assert put.status_code == 204, put.text
    assert repo.replaced == [(7, ['work'], 9)]
    [row] = repo.audited  # type: ignore[attr-defined]
    assert (row['kind'], row['outcome'], row['subject_user_key']) == (
        'source_roots_changed',
        'ok',
        7,
    )
    assert row['detail'] == {'added': ['work'], 'removed': ['family'], 'count': 1}


def test_a_name_the_install_does_not_offer_is_refused_and_nothing_is_written(
    repo: FakeRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _admin_client(monkeypatch, _admin())
    put = client.put(
        f'/curation/admin/users/{PERSON_ID}/source_roots', json={'root_names': ['elsewhere']}
    )
    assert put.status_code == 422
    assert repo.replaced == []


def test_a_person_who_does_not_exist_is_404(
    repo: FakeRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _admin_client(monkeypatch, _admin())
    put = client.put(
        f'/curation/admin/users/{uuid.UUID(int=99)}/source_roots', json={'root_names': ['work']}
    )
    assert put.status_code == 404
    assert put.json()['detail']['error'] == 'user_not_found'
    assert repo.replaced == []


def test_the_key_of_a_person_by_public_id_has_one_statement_in_the_accounts_repository() -> None:
    from src.db.repos import accounts, user_source_roots

    assert callable(accounts.user_key_of)
    assert not hasattr(user_source_roots, 'user_key_of')
