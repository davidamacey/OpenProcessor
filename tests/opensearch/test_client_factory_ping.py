"""The shared search client is not cached when its ping fails, so the next caller pings again."""

from __future__ import annotations

from typing import Any

import pytest
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError


class _UnpingableClient:
    """What ``OpenSearchClient`` is when the cluster cannot be reached at creation."""

    instances: list[_UnpingableClient] = []

    def __init__(self, **_: Any) -> None:
        self.client = object()
        self.closed = False
        self.instances.append(self)

    async def ping(self) -> bool:
        return False

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_a_failed_ping_is_not_cached_so_the_next_call_pings_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core import dependencies

    monkeypatch.setattr(dependencies.app_state, '_opensearch_client', None)
    monkeypatch.setattr(dependencies, 'OpenSearchClient', _UnpingableClient)
    _UnpingableClient.instances.clear()

    for _ in range(2):
        with pytest.raises(OpenSearchConnectionError):
            await dependencies.OpenSearchClientFactory.get_client()

    assert dependencies.app_state._opensearch_client is None
    assert len(_UnpingableClient.instances) == 2
    assert all(c.closed for c in _UnpingableClient.instances)
