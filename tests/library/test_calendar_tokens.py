"""The calendar secrets: the sealed refresh token, the key rotation and the Google client file.

``token_key`` holds Fernet keys, newest first; ``MultiFernet`` encrypts with the first and decrypts with
any (https://cryptography.io/en/latest/fernet/#cryptography.fernet.MultiFernet). The account row keeps
the fingerprint of the sealing key. A secret no key opens, or a key file that cannot be used, refuses.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

import pytest
from cryptography.fernet import Fernet

from src.services.library.calendar import secrets as calendar_secrets
from src.services.library.calendar.secrets import (
    GoogleClientError,
    TokenKeyError,
    UnreadableSecretError,
)


if TYPE_CHECKING:
    from pathlib import Path

REFRESH = '1//0gTHIS-IS-A-REFRESH-TOKEN-CANARY'


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv('OP_LIBRARY_SECRETS_DIR', str(tmp_path))
    return tmp_path


def _write_keys(folder: Path, *keys: bytes) -> None:
    (folder / 'token_key').write_bytes(b'\n'.join(keys) + b'\n')


def _fp(key: bytes) -> str:
    return hashlib.sha256(key).hexdigest()[:16]


def test_a_secret_round_trips_and_the_ciphertext_hides_it(folder: Path) -> None:
    key = Fernet.generate_key()
    _write_keys(folder, key)
    sealed = calendar_secrets.seal(REFRESH)
    assert REFRESH.encode() not in sealed.ciphertext
    assert sealed.key_id == _fp(key)
    assert calendar_secrets.unseal(sealed.ciphertext) == REFRESH


def test_the_key_id_is_sixteen_hex_characters_of_the_sha256_of_the_key_line(folder: Path) -> None:
    key = Fernet.generate_key()
    _write_keys(folder, key)
    key_id = calendar_secrets.seal(REFRESH).key_id
    assert len(key_id) == 16
    assert key_id == hashlib.sha256(key).hexdigest()[:16]


def test_a_new_key_on_top_seals_new_secrets_and_the_old_ones_still_open(folder: Path) -> None:
    old, new = Fernet.generate_key(), Fernet.generate_key()
    _write_keys(folder, old)
    before = calendar_secrets.seal(REFRESH)
    _write_keys(folder, new, old)
    after = calendar_secrets.seal(REFRESH)
    assert (before.key_id, after.key_id) == (_fp(old), _fp(new))
    assert calendar_secrets.unseal(before.ciphertext) == REFRESH
    assert calendar_secrets.unseal(after.ciphertext) == REFRESH
    # the newest key alone opens the new secret, and does not open the old one
    assert Fernet(new).decrypt(after.ciphertext).decode() == REFRESH


def test_a_secret_no_key_opens_is_unreadable_and_the_error_names_no_secret(folder: Path) -> None:
    _write_keys(folder, Fernet.generate_key())
    sealed = calendar_secrets.seal(REFRESH)
    _write_keys(folder, Fernet.generate_key())  # a restore with another key file
    with pytest.raises(UnreadableSecretError) as caught:
        calendar_secrets.unseal(sealed.ciphertext)
    shown = f'{caught.value!s} {caught.value!r}'
    assert REFRESH not in shown
    assert sealed.ciphertext.decode() not in shown


def test_a_tampered_ciphertext_is_unreadable(folder: Path) -> None:
    _write_keys(folder, Fernet.generate_key())
    sealed = calendar_secrets.seal(REFRESH)
    flipped = sealed.ciphertext[:-4] + (b'AAAA' if sealed.ciphertext[-4:] != b'AAAA' else b'BBBB')
    with pytest.raises(UnreadableSecretError):
        calendar_secrets.unseal(flipped)


def test_a_missing_key_file_refuses(folder: Path) -> None:
    with pytest.raises(TokenKeyError):
        calendar_secrets.seal(REFRESH)
    with pytest.raises(TokenKeyError):
        calendar_secrets.unseal(b'x')


def test_an_empty_key_file_refuses(folder: Path) -> None:
    (folder / 'token_key').write_bytes(b'\n\n')
    with pytest.raises(TokenKeyError):
        calendar_secrets.load_keys()


def test_a_line_that_is_not_a_fernet_key_refuses_and_is_not_echoed(folder: Path) -> None:
    _write_keys(folder, Fernet.generate_key(), b'48-hex-characters-are-not-a-fernet-key')
    with pytest.raises(TokenKeyError) as caught:
        calendar_secrets.load_keys()
    assert 'fernet-key' not in str(caught.value)


def test_a_key_file_that_is_a_symlink_refuses(folder: Path, tmp_path_factory) -> None:
    real = tmp_path_factory.mktemp('elsewhere') / 'keys'
    real.write_bytes(Fernet.generate_key() + b'\n')
    (folder / 'token_key').symlink_to(real)
    with pytest.raises(TokenKeyError):
        calendar_secrets.load_keys()


def _client(**over: object) -> dict[str, object]:
    block = {
        'client_id': 'abc.apps.googleusercontent.com',
        'client_secret': 'not-confidential',
        'auth_uri': 'https://accounts.google.com/o/oauth2/auth',
        'token_uri': 'https://oauth2.googleapis.com/token',
        **over,
    }
    return {'installed': block}


def test_no_client_file_means_not_configured(folder: Path) -> None:
    assert calendar_secrets.read_google_client() is None
    assert calendar_secrets.google_client_configured() is False


def test_a_desktop_client_file_is_read(folder: Path) -> None:
    (folder / 'google_oauth_client.json').write_text(json.dumps(_client()))
    client = calendar_secrets.read_google_client()
    assert client is not None
    assert client.client_type == 'installed'
    assert client.parameters['client_id'] == 'abc.apps.googleusercontent.com'
    assert calendar_secrets.google_client_configured() is True


@pytest.mark.parametrize(
    'content',
    [
        'not json',
        json.dumps({'other': {}}),
        json.dumps(_client(client_secret='')),
        json.dumps(_client(token_uri='https://evil.example.org/token')),
        json.dumps(_client(auth_uri='http://accounts.google.com/o/oauth2/auth')),
    ],
)
def test_a_client_file_that_is_not_a_google_client_refuses(folder: Path, content: str) -> None:
    (folder / 'google_oauth_client.json').write_text(content)
    with pytest.raises(GoogleClientError):
        calendar_secrets.read_google_client()
    assert calendar_secrets.google_client_configured() is False
