"""``GET {P}/identity_text/groups`` over a scripted service: the route's own work (paging query,
the cursor refusal, the wire model)."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from curation.crops_route_fakes import crops_client
from src.core.db_session import get_db
from src.routers.curation import identity_text as route
from src.schemas.curation.library_identity_text import IdentityTextGroups
from src.services.curation.list_cursor import CursorError


BASE = '/curation/projects/default/identity_text'


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Any:
    seen: list[tuple[str | None, int]] = []

    async def list_groups(_s: Any, _p: Any, cursor: str | None, limit: int) -> IdentityTextGroups:
        seen.append((cursor, limit))
        if cursor == 'bad':
            raise CursorError('cursor is not one this route served')
        return IdentityTextGroups(next_cursor=None, total=0, effective_mode='off', groups=[])

    monkeypatch.setattr(route.identity_text_groups, 'list_groups', list_groups)
    monkeypatch.setattr(route, 'current_project_id', lambda: uuid.UUID(int=77))
    api = crops_client()

    async def no_session() -> Any:
        yield object()

    api.app.dependency_overrides[get_db] = no_session
    api.seen = seen
    return api


def test_the_groups_route_serves_the_wire_model_with_the_paging_query(client: Any) -> None:
    res = client.get(f'{BASE}/groups', params={'cursor': 'c1', 'limit': 25})

    assert res.status_code == 200
    assert res.json() == {
        'next_cursor': None,
        'total': 0,
        'total_capped': False,
        'total_unknown': False,
        'effective_mode': 'off',
        'groups': [],
    }
    assert client.seen == [('c1', 25)]


def test_a_cursor_the_route_did_not_serve_is_a_400_with_its_code(client: Any) -> None:
    res = client.get(f'{BASE}/groups', params={'cursor': 'bad'})

    assert res.status_code == 400
    assert res.json()['detail']['error'] == 'cursor_invalid'
