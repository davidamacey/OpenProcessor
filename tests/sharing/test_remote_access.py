"""The remote-access check of the admin: six checks, each with a state and a sentence, from the settings.

Nothing here resolves a name: a host that must look public is the address 8.8.8.8 (a literal is judged
on its own), a name goes through a patched resolver.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.routers.curation._mounting import mount_sharing
from src.services.sharing import remote_access
from src.services.sharing.remote_access import Facts, checks_of, host_of
from tests._server_settings_fake import serve_mail, serve_server_settings


if TYPE_CHECKING:
    from src.schemas.curation.sharing import RemoteCheckId

PUBLIC = 'https://8.8.8.8:5184'
ALL_CHECKS: tuple[RemoteCheckId, ...] = (
    'api_port_loopback',
    'public_url',
    'public_url_scheme',
    'https',
    'mail_account',
    'links_beyond_home',
)


def facts(**over: object) -> Facts:
    base: dict[str, Any] = {
        'bind_address': '127.0.0.1',
        'public_url': PUBLIC,
        'public_locality': 'external',
        'request_https': True,
        'mail_off': None,
    }
    return Facts(**{**base, **over})


def states(answer) -> dict[str, str]:
    return {c.check: c.state for c in answer.checks}


def test_a_public_https_setup_is_ready_and_every_check_is_ok() -> None:
    answer = checks_of(facts())
    assert [c.check for c in answer.checks] == list(ALL_CHECKS)
    assert set(states(answer).values()) == {'ok'}
    assert answer.links_ready is True
    assert all(c.guide_url is None for c in answer.checks)


@pytest.mark.parametrize(
    ('over', 'check', 'state'),
    [
        ({'bind_address': '0.0.0.0'}, 'api_port_loopback', 'warning'),
        ({'bind_address': '192.168.1.5'}, 'api_port_loopback', 'warning'),
        ({'bind_address': 'localhost'}, 'api_port_loopback', 'ok'),
        ({'bind_address': '::1'}, 'api_port_loopback', 'ok'),
        ({'bind_address': ''}, 'api_port_loopback', 'unknown'),
        ({'public_url': None, 'public_locality': None}, 'public_url', 'warning'),
        ({'public_url': None, 'public_locality': None}, 'public_url_scheme', 'unknown'),
        ({'public_url': 'photos.example', 'public_locality': None}, 'public_url', 'problem'),
        ({'public_url': 'http://8.8.8.8'}, 'public_url_scheme', 'problem'),
        (
            {'public_url': 'http://localhost:5184', 'public_locality': 'host'},
            'public_url_scheme',
            'warning',
        ),
        ({'request_https': False}, 'https', 'warning'),
        ({'mail_off': 'not_set'}, 'mail_account', 'warning'),
        ({'mail_off': 'password_file'}, 'mail_account', 'warning'),
    ],
)
def test_each_check_reads_its_own_setting(over: dict[str, object], check: str, state: str) -> None:
    assert states(checks_of(facts(**over)))[check] == state


@pytest.mark.parametrize(
    ('over', 'state', 'ready'),
    [
        ({}, 'ok', True),
        ({'public_locality': 'private'}, 'warning', False),
        ({'public_locality': 'host'}, 'warning', False),
        ({'public_locality': 'unknown'}, 'unknown', False),
        ({'public_url': 'http://8.8.8.8'}, 'warning', False),
        ({'public_url': None, 'public_locality': None}, 'warning', False),
    ],
)
def test_links_reach_beyond_home_only_for_an_https_public_host(
    over: dict[str, object], state: str, ready: bool
) -> None:
    answer = checks_of(facts(**over))
    assert states(answer)['links_beyond_home'] == state
    assert answer.links_ready is ready
    assert answer.sentence == (
        remote_access.LINKS_READY_SENTENCE if ready else remote_access.LINKS_HOME_ONLY_SENTENCE
    )


def test_a_check_that_is_not_ok_points_to_the_guide() -> None:
    answer = checks_of(facts(request_https=False))
    bad = [c for c in answer.checks if c.state != 'ok']
    assert [c.check for c in bad] == ['https']
    assert bad[0].guide_url == remote_access.GUIDE_URL


def test_the_sentences_name_no_address_the_visitor_could_not_see() -> None:
    for answer in (checks_of(facts()), checks_of(facts(bind_address='10.1.2.3', public_url=None))):
        assert all(c.sentence and c.label for c in answer.checks)


@pytest.mark.parametrize(
    ('address', 'where'),
    [
        ('127.0.0.1', 'loopback'),
        ('127.5.5.5', 'loopback'),
        ('[::1]', 'loopback'),
        ('localhost', 'loopback'),
        ('0.0.0.0', 'other'),
        ('10.0.0.1', 'other'),
        ('photos.example', 'other'),
        ('', None),
    ],
)
def test_host_of(address: str, where: str | None) -> None:
    assert host_of(address) == where


def client(scheme: str = 'https') -> TestClient:
    app = FastAPI()
    mount_sharing(app, '/curation')
    return TestClient(app, base_url=f'{scheme}://testserver')


def test_the_route_reads_the_environment_and_the_request_scheme(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_BIND_ADDRESS', '127.0.0.1')
    monkeypatch.setenv('OP_PUBLIC_URL', PUBLIC)
    serve_mail(monkeypatch)
    body = client().get('/curation/server/remote_access').json()
    assert {c['check']: c['state'] for c in body['checks']} == dict.fromkeys(ALL_CHECKS, 'ok')
    assert body['links_ready'] is True
    assert set(body['checks'][0]) == {'check', 'state', 'label', 'sentence', 'guide_url'}


def test_the_route_says_what_is_missing_on_a_bare_install(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ('OP_BIND_ADDRESS', 'OP_PUBLIC_URL'):
        monkeypatch.delenv(var, raising=False)
    serve_server_settings(monkeypatch)
    body = client('http').get('/curation/server/remote_access').json()
    got = {c['check']: c['state'] for c in body['checks']}
    assert got == {
        'api_port_loopback': 'ok',
        'public_url': 'warning',
        'public_url_scheme': 'unknown',
        'https': 'warning',
        'mail_account': 'warning',
        'links_beyond_home': 'warning',
    }
    assert body['links_ready'] is False


def test_a_public_name_is_judged_by_what_it_resolves_to(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_PUBLIC_URL', 'https://photos.example.test')
    serve_server_settings(monkeypatch)
    monkeypatch.setattr(
        'src.services.labeling.vlm_url_policy._resolve', lambda host: ['100.64.1.2']
    )
    got = {
        c['check']: c['state']
        for c in client().get('/curation/server/remote_access').json()['checks']
    }
    assert got['links_beyond_home'] == 'warning'
    monkeypatch.setattr('src.services.labeling.vlm_url_policy._resolve', lambda host: ['8.8.8.8'])
    got = {
        c['check']: c['state']
        for c in client().get('/curation/server/remote_access').json()['checks']
    }
    assert got['links_beyond_home'] == 'ok'
    monkeypatch.setattr('src.services.labeling.vlm_url_policy._resolve', lambda host: [])
    got = {
        c['check']: c['state']
        for c in client().get('/curation/server/remote_access').json()['checks']
    }
    assert got['links_beyond_home'] == 'unknown'
