"""What the sign-in limiter counts (chapter 13 finding P13-6).

The OWASP Authentication Cheat Sheet keeps the lockout counter on the account and counts failed
attempts, and the Credential Stuffing Prevention Cheat Sheet says an address block is never the main
defence and must be temporary (https://cheatsheetseries.owasp.org/cheatsheets/Authentication_Cheat_Sheet.html,
https://cheatsheetseries.owasp.org/cheatsheets/Credential_Stuffing_Prevention_Cheat_Sheet.html). So a
correct sign-in uses none of the failure budget of its account or its address; one generous cap on all
requests of an address stops a flood.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _client import HEADERS
from _world import PASSWORD, World

from src.domain import access


if TYPE_CHECKING:
    from fastapi.testclient import TestClient

pytestmark = pytest.mark.real_auth
LOGIN = '/curation/auth/login'
WRONG = 'a wrong long phrase here'


def _login(client: TestClient, email: str, password: str = PASSWORD) -> Any:
    return client.post(LOGIN, json={'email': email, 'password': password}, headers=HEADERS)


def _failures_from_the_address(client: TestClient, count: int) -> list[int]:
    """Failed sign-ins of different (unknown) accounts, so only the address budget is spent."""
    return [_login(client, f'nobody{n}@example.test', WRONG).status_code for n in range(count)]


def test_a_hundred_correct_sign_ins_from_one_address_are_all_accepted(
    client: TestClient, world: World
) -> None:
    person = world.add_user()
    statuses = [_login(client, person.email).status_code for _ in range(100)]
    assert statuses == [200] * 100


def test_the_failures_of_an_address_are_limited_and_then_every_request_of_it_is_refused(
    client: TestClient, world: World
) -> None:
    person = world.add_user()
    budget = int(access.SIGN_IN_FAILED_PER_ADDRESS.split('/')[0])
    assert _failures_from_the_address(client, budget) == [401] * budget
    refused = _login(client, person.email)
    assert (refused.status_code, refused.json()['detail']['error']) == (429, 'too_many_attempts')
    assert int(refused.headers['retry-after']) >= 1


def test_correct_sign_ins_do_not_use_up_the_failure_budget_of_the_address(
    client: TestClient, world: World
) -> None:
    person = world.add_user()
    budget = int(access.SIGN_IN_FAILED_PER_ADDRESS.split('/')[0])
    assert _failures_from_the_address(client, budget - 1) == [401] * (budget - 1)
    assert [_login(client, person.email).status_code for _ in range(10)] == [200] * 10
    assert _login(client, 'nobody-last@example.test', WRONG).status_code == 401


def test_the_cap_on_all_requests_of_an_address_stops_a_flood_of_correct_sign_ins(
    client: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(access.RATE_LIMITS, 'sign_in_requests', '5/minute')
    person = world.add_user()
    statuses = [_login(client, person.email).status_code for _ in range(6)]
    assert statuses == [200] * 5 + [429]
