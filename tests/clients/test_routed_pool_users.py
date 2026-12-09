"""The callers that opened their own fixed-URL pool now follow the serving-profile router."""

from __future__ import annotations

from typing import Any

import pytest

from src.clients.model_router import ModelRouter
from src.services import serving_router


@pytest.fixture
def routed(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every pool a caller asks the serving router for (the pool itself is a stub)."""
    asked: list[dict[str, Any]] = []

    class _Pool:
        router = ModelRouter.single('x:8001')

        async def close(self) -> None:
            return None

    async def open_routed_pool(**kwargs: Any) -> _Pool:
        asked.append(kwargs)
        return _Pool()

    monkeypatch.setattr(serving_router, 'open_routed_pool', open_routed_pool)
    return asked


@pytest.mark.asyncio
async def test_the_import_job_opens_a_routed_pool(routed: list[dict[str, Any]]) -> None:
    from src.services.curation.dataset_import.job import open_ingest_runtime

    runtime = await open_ingest_runtime()
    assert routed == [{'pool_size': 2, 'max_concurrent': 16}]
    assert runtime.pe_encoder.triton_pool is runtime.pool


@pytest.fixture
def engine_pools(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every pool a caller opens on the frame engine (the pool itself is a stub)."""
    from src.clients import frame_engine

    asked: list[dict[str, Any]] = []

    async def open_pool(**kwargs: Any) -> object:
        asked.append(kwargs)
        return object()

    monkeypatch.setattr(frame_engine, 'open_pool', open_pool)
    return asked


@pytest.mark.asyncio
async def test_the_reindex_encoder_opens_an_engine_pool(
    engine_pools: list[dict[str, Any]],
) -> None:
    from src.tasks import embedding_reindex

    await embedding_reindex._encoder()
    assert engine_pools == [{'pool_size': 4, 'max_concurrent': 64}]


@pytest.mark.asyncio
async def test_the_embed_missing_stage_opens_an_engine_pool(
    engine_pools: list[dict[str, Any]],
) -> None:
    from src.services.curation.autolabel.embed_stage import _owned_engine

    pool, route = await _owned_engine()
    assert engine_pools == [{'pool_size': 1, 'max_concurrent': 8}]
    assert route.frame_engine is pool
