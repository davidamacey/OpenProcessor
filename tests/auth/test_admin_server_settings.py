"""``GET`` and ``PATCH /curation/admin/settings``: the access class, step-up, the stale revision, the bounds, the
audit line that names sections and never a value. The repository statements are replaced by an in-memory row; that
they are right on PostgreSQL is ``tests/db/test_server_settings_plan.py`` (``-m db``, pending the wave run)."""

from __future__ import annotations

import datetime as dt
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from _admin_fakes import AdminWorld, install_admin
from _client import HEADERS, cookie_header, set_cookies
from _world import PASSWORD, World

from src.config.env import EnvError
from src.db.repos import server_settings as repo
from src.db.repos.config_base import RevisionConflictError
from src.services.models import model_switch
from src.services.server_settings import service, sign_in_guard


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fastapi.testclient import TestClient

URL = '/curation/admin/settings'
SECRET_HOST = 'mail.secret-host.example'


class Row:
    def __init__(self) -> None:
        self.stored: repo.Stored | None = None
        self.audit: list[tuple[str, str, dict[str, Any]]] = []
        self.contexts: list[Any] = []
        self.locked: list[bool] = []
        """Each lock of the model choice taken, and whether it was the shared one."""


@pytest.fixture
def row(monkeypatch: pytest.MonkeyPatch) -> Row:
    state = Row()

    @asynccontextmanager
    async def tx(_reason: str) -> AsyncIterator[None]:
        yield None

    async def read(_session: Any) -> repo.Stored | None:
        return state.stored

    async def write(
        _session: Any, value: dict[str, Any], *, expected_revision: int, by: str | None = None
    ) -> int:
        current = state.stored.revision if state.stored else 0
        if expected_revision != current:
            raise RevisionConflictError(current)
        state.stored = repo.Stored(value, current + 1)
        return current + 1

    async def record(
        _session: Any, kind: str, outcome: str, context: Any, *, detail: dict[str, Any]
    ) -> None:
        state.audit.append((kind, outcome, detail))
        state.contexts.append(context)

    async def current_loaded() -> Any:
        from src.services.server_settings import store

        return store._loaded(state.stored)

    monkeypatch.setattr(service, 'credential_tx', tx)
    monkeypatch.setattr(sign_in_guard, 'credential_tx', tx)
    monkeypatch.setattr(service.repo, 'read', read)
    monkeypatch.setattr(service.repo, 'write', write)

    async def lock(_session: Any, *, shared: bool = False) -> None:
        state.locked.append(shared)

    monkeypatch.setattr(service.repo, 'lock_model_choice', lock)
    monkeypatch.setattr(service, 'audit', SimpleNamespace(record_in=record))
    from src.routers.curation import admin_settings

    monkeypatch.setattr(admin_settings.store, 'current_loaded', current_loaded)
    return state


@pytest.fixture
def rworld(world: World, monkeypatch: pytest.MonkeyPatch) -> AdminWorld:
    return install_admin(world, monkeypatch)


def _sign_in(client: TestClient, email: str | None) -> dict[str, str]:
    answer = client.post(
        '/curation/auth/login', json={'email': email, 'password': PASSWORD}, headers=HEADERS
    )
    assert answer.status_code == 200, answer.text
    return {**HEADERS, **cookie_header(set_cookies(answer)[0].split(';')[0].split('=', 1)[1])}


def _admin(client: TestClient, world: World) -> dict[str, str]:
    return _sign_in(client, world.add_user(role='admin').email)


@pytest.mark.real_auth
def test_a_member_is_refused_and_a_stranger_is_not_signed_in(
    client: TestClient, world: World, rworld: AdminWorld, row: Row
) -> None:
    member = _sign_in(client, world.add_user().email)
    body = {'expected_revision': 0, 'phones': {}}
    for method, kwargs in (('get', {}), ('patch', {'json': body})):
        assert getattr(client, method)(URL, headers=member, **kwargs).status_code == 403
        assert getattr(client, method)(URL, headers=HEADERS, **kwargs).status_code == 401
    assert row.stored is None
    assert row.audit == []


@pytest.mark.real_auth
def test_get_serves_every_section_with_its_defaults_the_words_and_the_options(
    client: TestClient, world: World, rworld: AdminWorld, row: Row
) -> None:
    answer = client.get(URL, headers=_admin(client, world))
    assert answer.status_code == 200, answer.text
    served = answer.json()
    assert served['revision'] == 0
    assert served['sign_in']['password_min_length'] == 8
    assert served['email'] == {
        'host': None,
        'port': None,
        'security': 'starttls',
        'username': None,
        'sender': None,
    }
    assert served['videos'] == {'transcode': 'nvenc'}
    assert served['exports'] == {'keep_last': 5}
    assert served['models'] == {'turned_off': ['plate_detector', 'plate_reader']}
    assert [s['key'] for s in served['sections']] == [
        'sign_in',
        'email',
        'phones',
        'videos',
        'exports',
    ]
    options = served['options']
    assert [c['value'] for c in options['smtp_security']] == ['starttls', 'tls', 'none']
    assert [c['value'] for c in options['media_transcode']] == ['nvenc', 'off']
    assert options['password_min_length'] == {'minimum': 8, 'maximum': 64, 'default': 8}
    assert options['smtp_port'] == {'minimum': 1, 'maximum': 65535, 'default': None}
    assert options['export_keep_last'] == {'minimum': 0, 'maximum': None, 'default': 5}
    assert options['smtp_default_ports'] == {'starttls': 587, 'tls': 465, 'none': 25}


@pytest.mark.real_auth
def test_patch_replaces_the_named_sections_and_audits_names_not_values(
    client: TestClient, world: World, rworld: AdminWorld, row: Row
) -> None:
    headers = _admin(client, world)
    body = {
        'expected_revision': 0,
        'email': {'host': SECRET_HOST, 'sender': 'photos@example.test', 'security': 'tls'},
        'exports': {'keep_last': 1},
    }
    answer = client.patch(URL, json=body, headers=headers)
    assert answer.status_code == 200, answer.text
    assert answer.json()['revision'] == 1
    assert answer.json()['email']['host'] == SECRET_HOST
    assert row.stored is not None
    assert set(row.stored.value) == {'email', 'exports'}
    assert row.audit == [('server_settings_changed', 'ok', {'sections': ['email', 'exports']})]
    assert SECRET_HOST not in str(row.audit)
    assert client.get(URL, headers=headers).json()['exports'] == {'keep_last': 1}
    again = client.patch(
        URL, json={'expected_revision': 1, 'phones': {'hints': False}}, headers=headers
    )
    assert (again.json()['revision'], again.json()['phones']['hints']) == (2, False)
    assert again.json()['email']['host'] == SECRET_HOST, 'a section the request leaves out stays'


@pytest.mark.real_auth
def test_a_save_audits_the_person_who_made_it(
    client: TestClient, world: World, rworld: AdminWorld, row: Row
) -> None:
    admin = world.add_user(role='admin')
    other = world.add_user(role='admin')
    headers = _sign_in(client, admin.email)
    answer = client.patch(URL, json={'expected_revision': 0, 'phones': {}}, headers=headers)
    assert answer.status_code == 200, answer.text
    assert [c.actor_user_key for c in row.contexts] == [admin.user_key]
    assert other.user_key not in {c.actor_user_key for c in row.contexts}
    assert row.contexts[0].session_id is not None, 'the session that signed the change is named too'


@pytest.mark.real_auth
def test_patch_keeps_the_stored_value_of_a_field_it_leaves_out(
    client: TestClient, world: World, rworld: AdminWorld, row: Row
) -> None:
    headers = _admin(client, world)
    row.stored = repo.Stored(
        {
            'sign_in': {'password_min_length': 12, 'oidc_button_text': 'Company login'},
            'email': {'host': SECRET_HOST, 'sender': 'photos@example.test', 'security': 'tls'},
        },
        1,
    )
    answer = client.patch(
        URL,
        json={
            'expected_revision': 1,
            'sign_in': {'oidc_admin_group': 'photo-admins'},
            'email': {'port': 2525},
        },
        headers=headers,
    )
    assert answer.status_code == 200, answer.text
    served = answer.json()
    assert served['sign_in']['oidc_admin_group'] == 'photo-admins'
    assert served['sign_in']['password_min_length'] == 12
    assert served['sign_in']['oidc_button_text'] == 'Company login'
    assert served['email'] == {
        'host': SECRET_HOST,
        'port': 2525,
        'security': 'tls',
        'username': None,
        'sender': 'photos@example.test',
    }
    assert row.stored is not None
    assert row.stored.value['sign_in']['password_min_length'] == 12


@pytest.mark.real_auth
def test_an_explicit_null_clears_a_field_and_the_merged_account_must_still_be_whole(
    client: TestClient, world: World, rworld: AdminWorld, row: Row
) -> None:
    headers = _admin(client, world)
    row.stored = repo.Stored(
        {'email': {'host': SECRET_HOST, 'sender': 'photos@example.test', 'username': 'u'}}, 1
    )
    cleared = client.patch(
        URL, json={'expected_revision': 1, 'email': {'username': None}}, headers=headers
    )
    assert cleared.status_code == 200, cleared.text
    assert cleared.json()['email']['username'] is None
    half = client.patch(
        URL, json={'expected_revision': 2, 'email': {'sender': None}}, headers=headers
    )
    assert half.status_code == 422
    assert 'sender: must be set when a host is' in half.text
    assert [e['loc'][1:] for e in half.json()['detail']] == [['email']]


@pytest.mark.real_auth
def test_an_unreadable_stored_document_is_a_coded_error_and_a_patch_repairs_it(
    client: TestClient, world: World, rworld: AdminWorld, row: Row
) -> None:
    headers = _admin(client, world)
    row.stored = repo.Stored(
        {
            'sign_in': {'password_min_length': 2, 'oidc_button_text': 'kept?'},
            'exports': {'keep_last': 3},
        },
        3,
    )
    seen = client.get(URL, headers=headers)
    assert seen.status_code == 500
    detail = seen.json()['detail']
    assert (detail['error'], detail['current_revision']) == ('server_settings_unreadable', 3)
    assert 'sign_in.password_min_length' in detail['message']
    still = client.patch(
        URL, json={'expected_revision': 3, 'exports': {'keep_last': 1}}, headers=headers
    )
    assert still.status_code == 500
    assert still.json()['detail']['error'] == 'server_settings_unreadable'
    assert row.stored.revision == 3
    fixed = client.patch(
        URL,
        json={'expected_revision': 3, 'sign_in': {'password_min_length': 10}},
        headers=headers,
    )
    assert fixed.status_code == 200, fixed.text
    assert fixed.json()['sign_in']['password_min_length'] == 10
    assert fixed.json()['exports'] == {'keep_last': 3}
    assert client.get(URL, headers=headers).status_code == 200


@pytest.mark.real_auth
def test_a_stale_revision_is_409_with_the_current_one_and_nothing_is_written(
    client: TestClient, world: World, rworld: AdminWorld, row: Row
) -> None:
    headers = _admin(client, world)
    row.stored = repo.Stored({'exports': {'keep_last': 3}}, 4)
    answer = client.patch(
        URL, json={'expected_revision': 3, 'exports': {'keep_last': 9}}, headers=headers
    )
    assert answer.status_code == 409
    detail = answer.json()['detail']
    assert (detail['error'], detail['current_revision']) == ('revision_conflict', 4)
    assert row.stored == repo.Stored({'exports': {'keep_last': 3}}, 4)
    assert row.audit == []
    create_again = client.patch(URL, json={'expected_revision': 0, 'exports': {}}, headers=headers)
    assert create_again.status_code == 409


@pytest.mark.real_auth
@pytest.mark.parametrize(
    ('section', 'values', 'field'),
    [
        ('sign_in', {'password_min_length': 7}, 'password_min_length'),
        ('sign_in', {'password_min_length': 65}, 'password_min_length'),
        ('email', {'host': 'm.test', 'sender': 'a@b.test', 'port': 70000}, 'port'),
        ('email', {'host': 'm.test', 'sender': 'a@b.test', 'security': 'ssl'}, 'security'),
        ('videos', {'transcode': 'cpu'}, 'transcode'),
        ('exports', {'keep_last': -1}, 'keep_last'),
    ],
)
def test_a_value_outside_its_bounds_is_422_naming_the_field(
    client: TestClient,
    world: World,
    rworld: AdminWorld,
    row: Row,
    section: str,
    values: dict[str, Any],
    field: str,
) -> None:
    answer = client.patch(
        URL, json={'expected_revision': 0, section: values}, headers=_admin(client, world)
    )
    assert answer.status_code == 422
    assert [section, field] in [e['loc'][1:] for e in answer.json()['detail']]
    assert row.stored is None


@pytest.mark.real_auth
def test_a_patch_that_names_no_section_and_a_half_set_account_are_422(
    client: TestClient, world: World, rworld: AdminWorld, row: Row
) -> None:
    headers = _admin(client, world)
    assert client.patch(URL, json={'expected_revision': 0}, headers=headers).status_code == 422
    half = client.patch(URL, json={'expected_revision': 0, 'email': {'port': 25}}, headers=headers)
    assert half.status_code == 422
    assert 'host: must be set' in half.text
    assert row.stored is None


@pytest.mark.real_auth
def test_a_write_needs_a_recent_confirmation_of_identity(
    client: TestClient, world: World, rworld: AdminWorld, row: Row
) -> None:
    headers = _admin(client, world)
    for session in world.sessions.values():
        session['reauth_at'] = dt.datetime.now(dt.UTC) - dt.timedelta(hours=1)
    answer = client.patch(URL, json={'expected_revision': 0, 'phones': {}}, headers=headers)
    assert answer.status_code == 403
    assert answer.json()['detail']['error'] == 'reauth_required'
    assert row.stored is None
    assert client.get(URL, headers=headers).status_code == 200


@pytest.mark.real_auth
def test_turning_password_sign_in_off_with_no_provider_is_a_422_naming_the_field_and_writes_nothing(
    client: TestClient, world: World, rworld: AdminWorld, row: Row
) -> None:
    answer = client.patch(
        URL,
        json={'expected_revision': 0, 'sign_in': {'password_sign_in': False}},
        headers=_admin(client, world),
    )
    assert answer.status_code == 422, answer.text
    assert answer.json()['detail'][0]['loc'] == ['body', 'sign_in', 'password_sign_in']
    assert row.stored is None
    assert row.audit == []


class _SecretInPlace:
    @staticmethod
    def oidc_client_secret() -> str:
        return 'secret'


@pytest.mark.real_auth
def test_password_sign_in_turned_off_together_with_a_provider_that_answers_is_saved(
    client: TestClient,
    world: World,
    rworld: AdminWorld,
    row: Row,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def answers(_config: Any) -> None:
        return None

    monkeypatch.setattr(sign_in_guard, 'verify_discovery', answers)
    monkeypatch.setattr(sign_in_guard, 'account_settings', lambda: _SecretInPlace())
    answer = client.patch(
        URL,
        json={
            'expected_revision': 0,
            'sign_in': {
                'password_sign_in': False,
                'oidc_issuer': 'https://idp.example.test',
                'oidc_client_id': 'op-client',
            },
        },
        headers=_admin(client, world),
    )
    assert answer.status_code == 200, answer.text
    assert answer.json()['sign_in']['password_sign_in'] is False
    assert row.audit == [('server_settings_changed', 'ok', {'sections': ['sign_in']})]


@pytest.mark.real_auth
def test_password_sign_in_is_not_turned_off_while_the_provider_secret_file_is_missing(
    client: TestClient,
    world: World,
    rworld: AdminWorld,
    row: Row,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review finding 2: the provider would answer 503 at every start and nobody could sign in."""

    class NoSecret:
        @staticmethod
        def oidc_client_secret() -> str:
            raise EnvError('OP_OIDC_CLIENT_SECRET_FILE', '/x', 'unreadable: No such file')

    async def answers(_config: Any) -> None:
        raise AssertionError('no fetch is made for a provider that could not be used')

    monkeypatch.setattr(sign_in_guard, 'verify_discovery', answers)
    monkeypatch.setattr(sign_in_guard, 'account_settings', lambda: NoSecret())
    answer = client.patch(
        URL,
        json={
            'expected_revision': 0,
            'sign_in': {
                'password_sign_in': False,
                'oidc_issuer': 'https://idp.example.test',
                'oidc_client_id': 'op-client',
            },
        },
        headers=_admin(client, world),
    )
    assert answer.status_code == 422, answer.text
    assert 'client secret' in answer.json()['detail'][0]['msg']
    assert row.stored is None


@pytest.fixture
def unloaded(monkeypatch: pytest.MonkeyPatch, row: Row) -> list[list[str]]:
    """The model checks of a ``models`` change, answered without the catalog; the names handed to the unload."""
    seen: list[list[str]] = []

    async def check(turned_off: Any, *, stored: Any) -> None:
        assert (list(stored), row.locked) == (['plate_detector', 'plate_reader'], [False])
        if 'no_such_model' in turned_off:
            raise model_switch.UnknownModelError(['no_such_model'])
        if 'locked_model' in turned_off:
            raise model_switch.ModelKeptOnError('locked_model', 'A profile runs it.')

    async def unload(names: Any) -> None:
        seen.append(list(names))

    monkeypatch.setattr(model_switch, 'check_turn_off', check)
    monkeypatch.setattr(model_switch, 'unload', unload)
    return seen


@pytest.mark.real_auth
@pytest.mark.parametrize(
    ('name', 'status'), [('no_such_model', 422), ('locked_model', 409), ('my_parts', 200)]
)
def test_patch_of_the_models_that_are_off(
    client: TestClient,
    world: World,
    rworld: AdminWorld,
    row: Row,
    unloaded: list[list[str]],
    name: str,
    status: int,
) -> None:
    body = {'expected_revision': 0, 'models': {'turned_off': [name]}}
    answer = client.patch(URL, json=body, headers=_admin(client, world))
    assert answer.status_code == status, answer.text
    if status == 200:
        assert answer.json()['models'] == {'turned_off': ['my_parts']}
        assert unloaded == [['my_parts']]
        return
    assert row.stored is None, 'a refused change stores nothing'
    assert unloaded == []
    if status == 422:
        (error,) = answer.json()['detail']
        assert error['loc'] == ['body', 'models', 'turned_off']
    else:
        detail = answer.json()['detail']
        assert (detail['error'], detail['model']) == ('in_use', 'locked_model')
