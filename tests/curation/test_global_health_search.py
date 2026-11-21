"""The deployment health asks the core search client, not the per-project guarded one."""

from __future__ import annotations

from typing import Any

import pytest

from src.routers.curation import global_status


class _Search:
    def __init__(self, answer: bool) -> None:
        self.answer = answer

    async def ping(self) -> bool:
        return self.answer


@pytest.mark.asyncio
@pytest.mark.parametrize(('answer', 'reachable'), [(True, True), (False, False)])
async def test_the_health_reports_what_the_core_client_pings(
    monkeypatch: pytest.MonkeyPatch, answer: bool, reachable: bool
) -> None:
    async def core_client() -> Any:
        return _Search(answer)

    monkeypatch.setattr(global_status, 'get_opensearch', core_client)

    assert await global_status._opensearch_reachable() == {'reachable': reachable}


@pytest.mark.asyncio
async def test_a_search_service_that_cannot_be_reached_is_reported_down_with_the_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def refused() -> Any:
        raise ConnectionError('connection refused')

    monkeypatch.setattr(global_status, 'get_opensearch', refused)

    assert await global_status._opensearch_reachable() == {
        'reachable': False,
        'detail': 'connection refused',
    }
