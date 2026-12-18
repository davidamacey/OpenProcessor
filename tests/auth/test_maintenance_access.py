"""The chapter 11 routes under chapter 13's access table (the ch11/ch13 join).

``GET /curation/maintenance`` is what the maintenance screen polls while a restore swaps the database and
ends every session: it is public and answered with no lookup of the cookie or key a browser sends (the
sessions table is being replaced under it). The backup routes are administrator routes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi.testclient import TestClient

from src.core import auth
from src.domain.access import CREDENTIAL_FREE_ROUTES, MAINTENANCE_ROUTE, PUBLIC_ROUTES
from src.routers._access import route_class


if TYPE_CHECKING:
    from _world import World


pytestmark = pytest.mark.real_auth

BACKUP = '/curation/backup'
BACKUP_ROUTES = [
    ('GET', BACKUP),
    ('PATCH', f'{BACKUP}/targets/{{target_id}}'),
    ('GET', f'{BACKUP}/targets/{{target_id}}/runs'),
    ('GET', f'{BACKUP}/targets/{{target_id}}/restore_points'),
    ('POST', f'{BACKUP}/targets/{{target_id}}/run'),
    ('POST', f'{BACKUP}/targets/{{target_id}}/verify'),
    ('POST', f'{BACKUP}/restore'),
    ('POST', f'{BACKUP}/restore/undo'),
    ('POST', f'{BACKUP}/restore/discard_previous'),
]


def test_the_maintenance_route_is_public_and_database_free() -> None:
    assert MAINTENANCE_ROUTE in PUBLIC_ROUTES
    assert MAINTENANCE_ROUTE in CREDENTIAL_FREE_ROUTES
    assert route_class(*MAINTENANCE_ROUTE) == 'public'


@pytest.mark.parametrize(('method', 'path'), BACKUP_ROUTES)
def test_a_backup_route_is_an_administrator_route(method: str, path: str) -> None:
    assert route_class(method, path) == 'admin'


@pytest.mark.parametrize(('method', 'path'), BACKUP_ROUTES)
def test_a_backup_route_needs_a_credential(client: TestClient, method: str, path: str) -> None:
    concrete = path.replace('{target_id}', 'x')
    assert client.request(method, concrete).status_code == 401


def test_the_maintenance_state_is_served_with_no_credential(client: TestClient) -> None:
    answer = client.get('/curation/maintenance')
    assert answer.status_code == 200


def test_the_maintenance_state_is_served_to_a_browser_whose_session_cannot_be_read(
    client: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _database_is_being_swapped(*_args: object) -> object:
        raise RuntimeError('the sessions table is gone')

    monkeypatch.setattr(auth, '_resolve_cookie', _database_is_being_swapped)
    monkeypatch.setattr(auth, '_resolve_key', _database_is_being_swapped)
    client.cookies.set(auth.SESSION_COOKIE, 'a-cookie-of-before-the-restore')
    assert client.get('/curation/maintenance').status_code == 200
