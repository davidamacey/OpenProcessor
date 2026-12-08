"""A project route refreshes the config snapshot once, in the path binder.

The curation search dependency used to do this as well; the binder alone must, so a project route
sees an activation made through another API worker within a second.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.routers.curation import _project_deps


if TYPE_CHECKING:
    from fastapi import Request


class _CountingStore:
    def __init__(self) -> None:
        self.calls = 0

    async def ensure_fresh(self, max_age_s: float = 1.0) -> None:
        self.calls += 1


@pytest.mark.asyncio
@pytest.mark.unbound
async def test_bind_path_project_refreshes_the_config_snapshot_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _CountingStore()
    record: Any = SimpleNamespace(status='active')

    async def _bind(_slug: str, **_scope: Any) -> Any:
        return record

    monkeypatch.setattr(_project_deps, '_resolve_and_bind', _bind)
    monkeypatch.setattr('src.services.config_store.get_config_store', lambda: store)

    result = await _project_deps.bind_path_project(
        cast('Request', SimpleNamespace(method='GET')), 'cars'
    )

    assert result is record
    assert store.calls == 1
