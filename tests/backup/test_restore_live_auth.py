"""The restore live test reaches the stack as the owner, through the live suite's session client (offline: no
stack is called)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests.live import conftest as live


if TYPE_CHECKING:
    import pytest


def test_the_restore_live_client_sends_the_owners_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(live, 'live_sign_in_headers', lambda: {'Authorization': 'Bearer op_x_1'})
    with live.signed_in_client() as client:
        assert client.headers['Authorization'] == 'Bearer op_x_1'
