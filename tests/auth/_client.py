"""Helpers of the sign-in tests that go with ``conftest.py``: the allowed origin and cookie readers."""

from __future__ import annotations

from typing import Any

from src.domain.access import SESSION_COOKIE


ORIGIN = 'http://localhost:5184'
HEADERS = {'origin': ORIGIN}


def cookie_header(token: str) -> dict[str, str]:
    return {'cookie': f'{SESSION_COOKIE}={token}'}


def set_cookies(response: Any) -> list[str]:
    return list(response.headers.get_list('set-cookie'))
