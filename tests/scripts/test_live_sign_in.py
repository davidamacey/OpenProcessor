"""The live harness and the frontend's live tools sign in through one reader.

``tests/live/conftest.py`` takes its headers from ``frontend/e2e/fixtures/live_auth.py`` (loaded by path), so a
key, a session file or an owner login means the same thing in both, and neither knows the retired basic-auth
login.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.live import conftest as live


REPO = Path(__file__).resolve().parents[2]
ENV = (
    'OP_API_KEY',
    'OP_LIVE_SESSION_FILE',
    'OP_LIVE_OWNER_EMAIL',
    'OP_LIVE_OWNER_PASSWORD_FILE',
    'OP_LIVE_ORIGIN',
)


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    live.live_sign_in_headers.cache_clear()
    live._live_auth()._SESSIONS.clear()


def test_a_key_is_a_bearer_header(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_API_KEY', 'op_abcdefgh_' + 'a1' * 32)
    assert live.live_sign_in_headers() == {'Authorization': 'Bearer op_abcdefgh_' + 'a1' * 32}


def test_a_session_file_is_a_cookie_header_with_the_origin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    session = tmp_path / 'session'
    session.write_text('tok\n')
    monkeypatch.setenv('OP_LIVE_SESSION_FILE', str(session))
    monkeypatch.setenv('OP_LIVE_ORIGIN', 'https://front.example')
    assert live.live_sign_in_headers() == {
        'Cookie': '__Host-op_session=tok',
        'Origin': 'https://front.example',
    }


def test_no_login_at_all_stops_the_run() -> None:
    with pytest.raises(pytest.exit.Exception) as stopped:
        live.live_sign_in_headers()
    assert stopped.value.returncode == 3


def test_an_unreadable_session_file_stops_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('OP_LIVE_SESSION_FILE', str(tmp_path / 'missing'))
    with pytest.raises(pytest.exit.Exception) as stopped:
        live.live_sign_in_headers()
    assert stopped.value.returncode == 3


def test_the_basic_auth_login_is_gone_from_the_shared_reader() -> None:
    text = (REPO / 'frontend' / 'e2e' / 'fixtures' / 'live_auth.py').read_text(encoding='utf-8')
    for retired in ('OP_CROPWRIGHT_LIVE_USER', 'OP_CROPWRIGHT_LIVE_PASSWORD_FILE', 'Basic'):
        assert retired not in text
