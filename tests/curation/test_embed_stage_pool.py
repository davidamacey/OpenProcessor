"""The auto-label embed stage opens the frame-engine pool it owns, closes it, and surfaces total failure."""

from __future__ import annotations

from typing import Any, cast

import pytest

from src.services.curation.autolabel import embed_stage


class _Plan:
    image_ids = ['a', 'b']
    embed = object()


class _EnginePool:
    """Stands in for the frame-engine pool a run opens (it is open when handed out)."""

    instances: list[_EnginePool] = []

    def __init__(self) -> None:
        self.closed = False
        _EnginePool.instances.append(self)

    async def close(self) -> None:
        self.closed = True


async def _plan(*_a: Any, **_k: Any) -> _Plan:
    return _Plan()


async def _docs(*_a: Any, **_k: Any) -> list[dict[str, Any]]:
    return [{}]


@pytest.fixture
def patched(monkeypatch: pytest.MonkeyPatch) -> None:
    _EnginePool.instances.clear()

    async def _open(**_kw: Any) -> _EnginePool:
        return _EnginePool()

    monkeypatch.setattr(embed_stage.frame_engine, 'open_pool', _open)
    monkeypatch.setattr(embed_stage, 'plan_reprocess', _plan)
    monkeypatch.setattr(embed_stage, 'existing_images', _docs)
    monkeypatch.setattr(embed_stage, '_images_index', lambda: 'images')


@pytest.mark.asyncio
async def test_the_owned_engine_pool_is_what_the_chunks_embed_through_and_is_closed(
    patched: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _embed(_os: Any, route: Any, _docs: Any, _opts: Any, result: Any) -> None:
        assert route.frame_engine is _EnginePool.instances[0]
        result.queued += 1

    monkeypatch.setattr(embed_stage, 'embed_image_chunk', _embed)
    out = await embed_stage.run_embed_missing_stage(
        cast('Any', None), class_id=None, cluster_uid=None, item_filter=None
    )
    assert out['images'] == 1
    assert 'status' not in out
    assert _EnginePool.instances[0].closed


@pytest.mark.asyncio
async def test_every_image_failing_is_an_error_stage(
    patched: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _embed(_os: Any, _enc: Any, _docs: Any, _opts: Any, result: Any) -> None:
        result.failed += 2

    monkeypatch.setattr(embed_stage, 'embed_image_chunk', _embed)
    out = await embed_stage.run_embed_missing_stage(
        cast('Any', None), class_id=None, cluster_uid=None, item_filter=None
    )
    assert out['status'] == 'error'
    assert out['images_failed'] == 2
