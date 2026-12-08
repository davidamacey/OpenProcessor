"""Accounts settings: the origin rule, the start refusal, the secret from its file."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from src.config.accounts import AccountSettings, account_settings
from src.config.env import EnvError


if TYPE_CHECKING:
    from pathlib import Path


VARS = (
    'OP_PUBLIC_URL',
    'OP_BIND_ADDRESS',
    'OP_PASSWORD_SIGN_IN',
    'OP_PASSWORD_MIN_LENGTH',
    'OP_OIDC_ISSUER',
    'OP_OIDC_CLIENT_ID',
    'OP_OIDC_CLIENT_SECRET',
    'OP_OIDC_CLIENT_SECRET_FILE',
    'OP_OIDC_SCOPES',
    'OP_OIDC_ROLE_CLAIM',
    'OP_OIDC_QUOTA_CLAIM',
    'OP_OIDC_AUTO_CREATE',
    'OP_OIDC_BUTTON_TEXT',
    'OP_OIDC_ADMIN_GROUP',
    'OP_OIDC_ALLOW_HTTP',
    'OP_LOOPBACK_PORTS',
    'OP_EXTRA_ORIGINS',
    'OP_TRUSTED_PROXIES',
)
LOOPBACK_4603_5184 = {
    f'http://{host}:{port}' for port in (4603, 5184) for host in ('localhost', '127.0.0.1', '[::1]')
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in VARS:
        monkeypatch.delenv(name, raising=False)
    account_settings.cache_clear()


def test_the_defaults() -> None:
    s = AccountSettings.from_env()
    assert s.public_origin is None
    assert s.password_sign_in is True
    assert s.password_min_length == 8
    assert not s.oidc_enabled
    assert s.oidc_scopes == ('openid', 'email', 'profile')
    assert s.oidc_auto_create is True
    assert s.oidc_button_text == 'Sign in with single sign-on'
    assert s.oidc_admin_group == 'openprocessor-admin'
    assert s.oidc_allow_http is False
    assert s.loopback_ports == (4603, 5184)
    assert s.extra_origins == ()
    assert s.trusted_proxies == ()
    assert str(s.oidc_client_secret_file) == '/run/secrets/oidc/client_secret'


def test_an_empty_public_url_allows_only_the_loopback_names_on_the_product_ports() -> None:
    assert set(AccountSettings.from_env().allowed_origins()) == LOOPBACK_4603_5184


def test_an_https_public_url_adds_its_origin_and_drops_the_default_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_PUBLIC_URL', 'https://Photos.Example.Test:443/')
    origins = AccountSettings.from_env().allowed_origins()
    assert origins[0] == 'https://photos.example.test'
    assert set(origins[1:]) == LOOPBACK_4603_5184


def test_an_http_public_url_keeps_its_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_PUBLIC_URL', 'http://nas.local:5184')
    assert AccountSettings.from_env().allowed_origins()[0] == 'http://nas.local:5184'


@pytest.mark.parametrize('port', ['9999', '80', '4604'])
def test_a_loopback_port_the_product_does_not_publish_is_not_allowed(
    monkeypatch: pytest.MonkeyPatch, port: str
) -> None:
    monkeypatch.setenv('OP_PUBLIC_URL', 'https://photos.example.test:5184')
    origins = AccountSettings.from_env().allowed_origins()
    assert f'http://localhost:{port}' not in origins
    assert f'http://127.0.0.1:{port}' not in origins
    assert f'http://[::1]:{port}' not in origins


def test_the_loopback_ports_and_extra_origins_are_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_LOOPBACK_PORTS', '8080, 8080')
    monkeypatch.setenv('OP_EXTRA_ORIGINS', 'http://localhost:5173, https://dev.example.test')
    s = AccountSettings.from_env()
    assert s.loopback_ports == (8080,)
    origins = set(s.allowed_origins())
    assert {'http://localhost:8080', 'http://localhost:5173', 'https://dev.example.test'} <= origins
    assert 'http://localhost:4603' not in origins


@pytest.mark.parametrize(
    ('name', 'value'),
    [
        ('OP_PUBLIC_URL', 'photos.example.test'),
        ('OP_PUBLIC_URL', 'https://photos.example.test/app'),
        ('OP_PUBLIC_URL', 'ftp://photos.example.test'),
        ('OP_PUBLIC_URL', 'https://user@photos.example.test'),
        ('OP_EXTRA_ORIGINS', 'http://localhost:5173/x'),
        ('OP_LOOPBACK_PORTS', '0'),
        ('OP_LOOPBACK_PORTS', '70000'),
        ('OP_LOOPBACK_PORTS', 'abc'),
        ('OP_TRUSTED_PROXIES', 'not a name!'),
        ('OP_OIDC_SCOPES', 'email profile'),
        ('OP_PASSWORD_SIGN_IN', 'maybe'),
    ],
)
def test_a_malformed_setting_refuses_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(EnvError, match=name):
        AccountSettings.from_env()


def test_trusted_proxies_take_cidrs_and_service_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_TRUSTED_PROXIES', 'cropwright, 172.18.0.0/16, fd00::/8')
    assert AccountSettings.from_env().trusted_proxies == ('cropwright', '172.18.0.0/16', 'fd00::/8')


@pytest.mark.parametrize('bind', ['0.0.0.0', '192.168.1.20', '::'])
def test_a_public_bind_without_a_public_url_refuses_to_start(
    monkeypatch: pytest.MonkeyPatch, bind: str
) -> None:
    monkeypatch.setenv('OP_BIND_ADDRESS', bind)
    with pytest.raises(EnvError, match='OP_PUBLIC_URL'):
        AccountSettings.from_env()
    with pytest.raises(EnvError, match='OP_PUBLIC_URL'):
        account_settings()


@pytest.mark.parametrize('bind', ['', '127.0.0.1', 'localhost', '[::1]', '::1', '127.0.0.2'])
def test_a_loopback_bind_needs_no_public_url(monkeypatch: pytest.MonkeyPatch, bind: str) -> None:
    monkeypatch.setenv('OP_BIND_ADDRESS', bind)
    assert AccountSettings.from_env().public_origin is None


def test_a_public_bind_with_a_public_url_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_BIND_ADDRESS', '0.0.0.0')
    monkeypatch.setenv('OP_PUBLIC_URL', 'https://photos.example.test:5184')
    assert AccountSettings.from_env().public_origin == 'https://photos.example.test:5184'


def test_a_bind_address_that_is_not_an_address_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_BIND_ADDRESS', 'my-nas')
    with pytest.raises(EnvError, match='OP_BIND_ADDRESS'):
        AccountSettings.from_env()


def test_single_sign_on_is_on_only_when_issuer_and_client_are_both_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_OIDC_ISSUER', 'https://idp.example.test')
    assert not AccountSettings.from_env().oidc_enabled
    monkeypatch.setenv('OP_OIDC_CLIENT_ID', 'op')
    assert AccountSettings.from_env().oidc_enabled


def test_the_client_secret_comes_from_its_file_never_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('OP_OIDC_CLIENT_SECRET', 'from-the-environment')
    secret_file = tmp_path / 'client_secret'
    secret_file.write_text('from-the-file\n', encoding='utf-8')
    monkeypatch.setenv('OP_OIDC_CLIENT_SECRET_FILE', str(secret_file))
    assert AccountSettings.from_env().oidc_client_secret() == 'from-the-file'


def test_a_missing_or_empty_secret_file_refuses_without_printing_a_value(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('OP_OIDC_CLIENT_SECRET_FILE', str(tmp_path / 'absent'))
    with pytest.raises(EnvError, match='OP_OIDC_CLIENT_SECRET_FILE'):
        AccountSettings.from_env().oidc_client_secret()
    empty = tmp_path / 'empty'
    empty.write_text('\n', encoding='utf-8')
    monkeypatch.setenv('OP_OIDC_CLIENT_SECRET_FILE', str(empty))
    with pytest.raises(EnvError, match='empty'):
        AccountSettings.from_env().oidc_client_secret()


def test_the_admin_group_and_plain_http_to_the_provider_are_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_OIDC_ADMIN_GROUP', 'photo-admins')
    monkeypatch.setenv('OP_OIDC_ALLOW_HTTP', 'true')
    s = AccountSettings.from_env()
    assert (s.oidc_admin_group, s.oidc_allow_http) == ('photo-admins', True)


@pytest.mark.parametrize('value', ['8', '15', '64'])
def test_the_shortest_password_is_a_setting_from_eight_to_sixty_four(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv('OP_PASSWORD_MIN_LENGTH', value)
    assert AccountSettings.from_env().password_min_length == int(value)


@pytest.mark.parametrize('value', ['7', '65', '0', '-1', 'eight'])
def test_a_shortest_password_out_of_range_refuses_the_start(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv('OP_PASSWORD_MIN_LENGTH', value)
    with pytest.raises(EnvError, match='OP_PASSWORD_MIN_LENGTH'):
        AccountSettings.from_env()
