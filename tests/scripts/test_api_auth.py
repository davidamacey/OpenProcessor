"""The scripts' one API-key helper: flag beats environment, both names in the error, no leak, no LAN http."""

from __future__ import annotations

import argparse
import logging

import pytest

from scripts.lib import api_auth


KEY = 'op_abcdefgh_' + 'a1' * 32


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    api_auth.add_api_key_argument(p)
    return p


def test_flag_beats_environment() -> None:
    args = _parser().parse_args(['--api-key', KEY])
    assert api_auth.api_key(args, {'OP_API_KEY': 'op_other'}).reveal() == KEY


def test_environment_used_without_flag() -> None:
    args = _parser().parse_args([])
    assert api_auth.api_key(args, {'OP_API_KEY': KEY}).reveal() == KEY


def test_missing_key_names_flag_and_variable() -> None:
    with pytest.raises(api_auth.ApiKeyError) as err:
        api_auth.api_key(_parser().parse_args([]), {})
    assert '--api-key' in str(err.value)
    assert 'OP_API_KEY' in str(err.value)
    assert err.value.code == api_auth.EXIT_USAGE


def test_key_absent_from_repr_str_and_log(caplog: pytest.LogCaptureFixture) -> None:
    key = api_auth.api_key(None, {'OP_API_KEY': KEY})
    with caplog.at_level(logging.DEBUG):
        logging.getLogger('t').info('using %s and %r', key, key)
    assert KEY not in repr(key)
    assert KEY not in str(key)
    assert KEY not in caplog.text


@pytest.mark.parametrize(
    'url', ['http://localhost:4603', 'http://127.0.0.1:4603', 'http://[::1]:4603']
)
def test_loopback_http_gets_the_header(url: str) -> None:
    key = api_auth.ApiKey(KEY)
    assert api_auth.auth_headers(key, url) == {'Authorization': f'Bearer {KEY}'}


def test_lan_http_refused() -> None:
    with pytest.raises(api_auth.ApiKeyError) as err:
        api_auth.auth_headers(api_auth.ApiKey(KEY), 'http://192.168.1.20:4603')
    assert KEY not in str(err.value)


def test_lan_https_allowed() -> None:
    headers = api_auth.auth_headers(api_auth.ApiKey(KEY), 'https://photos.lan')
    assert headers['Authorization'] == f'Bearer {KEY}'


def test_lan_http_allowed_with_flag() -> None:
    args = _parser().parse_args(['--allow-insecure-http'])
    headers = api_auth.headers_for('http://192.168.1.20:4603', args, {'OP_API_KEY': KEY})
    assert headers['Authorization'] == f'Bearer {KEY}'


def test_a_refused_key_says_why_on_stderr_and_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    """``SystemExit`` prints its argument only when ``code`` is that argument; the class sets ``code`` to 2,
    so the message was lost and ``backup now`` exited 2 with nothing on the screen."""
    with pytest.raises(api_auth.ApiKeyError) as err:
        api_auth.api_key(_parser().parse_args([]), {})
    assert err.value.code == api_auth.EXIT_USAGE
    assert 'OP_API_KEY' in capsys.readouterr().err
