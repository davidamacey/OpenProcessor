"""Shared fixtures for the auto-label route and job tests.

Registered as a plugin in ``tests/conftest.py`` (pytest ``pytest_plugins``,
https://docs.pytest.org/en/stable/how-to/writing_plugins.html) so test modules
use them without importing fixtures from each other.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from curation.test_pipeline import install_registry
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK


def store_packs(default: str, *extra: str) -> None:
    """Stored pack documents named ``default`` and ``extra`` in the bound project's config-store snapshot, the
    first one the active pack (packs are documents, plan 25 card E9a; each holds the generic pack's body)."""
    from src.services.config_store import get_config_store
    from src.services.config_store.snapshot import StoredConfig

    store = get_config_store()
    body = GENERIC_ITEM_PACK.to_dict()
    body.pop('name')
    for name in (default, *extra):
        store.apply_local(pack=StoredConfig(kind='prompt_pack', name=name, revision=1, body=body))
    store.apply_local(active_pack=(default, 1))


@pytest.fixture
def packs() -> None:
    """Active pack ``pallet_v1`` + extra selectable pack ``food_v2``."""
    store_packs('pallet_v1', 'food_v2')


@pytest.fixture
def job_dir(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The start route's job service replaced by a recorder (these tests check what the route
    resolves and passes, not the database); the recorded list is the params of each start."""
    from src.services.curation.autolabel import service

    started: list[dict[str, Any]] = []

    async def start(_session: Any, params: Any, *, idempotency_key: str | None = None) -> Any:
        started.append(dict(params))
        return {'job_id': 'job-1', 'status': 'queued', 'args': dict(params)}

    monkeypatch.setattr(service, 'start', start)
    return started


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from src.routers.curation import router as curation_router

    fake_os = AsyncMock()
    # No settings doc -> every axis resolves to its process default.
    fake_os.get = AsyncMock(side_effect=RuntimeError('no settings index'))
    from _curation_app import shared_curation_app

    app = shared_curation_app(curation_router)
    from src.core.db_session import get_db

    app.dependency_overrides[get_db] = lambda: None
    return TestClient(app)


@pytest.fixture
def labeler_spy(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Record every labeler the pipeline obtains (real instances)."""
    from src.routers.curation import vlm
    from src.services.curation.autolabel import vlm_stage

    got: list[Any] = []

    def _spy(pack_name: str | None = None, revision: int | None = None, **kw: Any) -> Any:
        inst = vlm.get_vlm_labeler(pack_name, revision, **kw)
        got.append(inst)
        return inst

    monkeypatch.setattr(vlm_stage, 'get_vlm_labeler', _spy)
    install_registry((3, 'wooden_pallet'))
    return got
