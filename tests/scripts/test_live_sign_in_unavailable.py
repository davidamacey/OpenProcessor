"""The live tools' one sign-in waits out a 503: the API refuses a sign-in while its rate limiter does not
answer and says to try again (``rate_limiter_unavailable`` with ``Retry-After``)."""

from __future__ import annotations

import importlib.util
import io
import urllib.error
from email.message import Message
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest


if TYPE_CHECKING:
    from types import ModuleType

_READER = Path(__file__).resolve().parents[2] / 'frontend' / 'e2e' / 'fixtures' / 'live_auth.py'


def _reader() -> ModuleType:
    spec = importlib.util.spec_from_file_location('live_auth_under_test', _READER)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Reply:
    headers = {'set-cookie': '__Host-op_session=signed; Path=/'}

    def __enter__(self) -> _Reply:
        return self

    def __exit__(self, *_: object) -> None:
        return None


def _refusal(code: int) -> urllib.error.HTTPError:
    headers = Message()
    headers['Retry-After'] = '2'
    return urllib.error.HTTPError('https://h/x', code, 'refused', headers, io.BytesIO(b'{}'))


def _sign_in(tmp_path: Path, answers: list[Any]) -> tuple[ModuleType, list[float], Any]:
    module = _reader()
    password = tmp_path / 'password'
    password.write_text('p')
    waits: list[float] = []
    asked: list[int] = []

    def urlopen(*_: object, **__: object) -> _Reply:
        answer = answers[min(len(asked), len(answers) - 1)]
        asked.append(1)
        if isinstance(answer, Exception):
            raise answer
        return _Reply()

    module.urllib.request.urlopen, module.time.sleep = urlopen, waits.append
    env = {'OP_LIVE_OWNER_EMAIL': 'o@example.com', 'OP_LIVE_OWNER_PASSWORD_FILE': str(password)}
    return module, waits, lambda: module.session_cookie('https://h', env)


@pytest.fixture(autouse=True)
def _restore(monkeypatch: pytest.MonkeyPatch) -> None:
    import time
    import urllib.request

    monkeypatch.setattr(urllib.request, 'urlopen', urllib.request.urlopen)
    monkeypatch.setattr(time, 'sleep', time.sleep)


def test_a_503_is_asked_again_after_the_servers_wait(tmp_path: Path) -> None:
    _, waits, sign_in = _sign_in(tmp_path, [_refusal(503), _refusal(503), 'ok'])
    assert sign_in() == 'signed'
    assert waits == [2.0, 2.0]


def test_a_server_that_stays_unavailable_still_fails_the_run(tmp_path: Path) -> None:
    module, waits, sign_in = _sign_in(tmp_path, [_refusal(503)])
    with pytest.raises(module.LiveAuthError, match='could not sign in'):
        sign_in()
    assert len(waits) == module.SIGN_IN_ASKS - 1


def test_a_wrong_password_is_not_asked_twice(tmp_path: Path) -> None:
    module, waits, sign_in = _sign_in(tmp_path, [_refusal(401)])
    with pytest.raises(module.LiveAuthError):
        sign_in()
    assert waits == []
