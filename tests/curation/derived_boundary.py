"""The region worker's edge to derived files and the engine, replaced for worker-level tests."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock


if TYPE_CHECKING:
    import pytest


def patch_derived_boundary(monkeypatch: pytest.MonkeyPatch, jpeg: bytes) -> list[int]:
    """Every picture the worker reads is ``jpeg``: the item crop and each cut of a region. The
    photo is known to the front, the engine pool opens and closes. Returns the number of cuts
    asked per ``crop_store_keys`` call (one entry per call)."""
    from scripts.curation.worker import runner as runner_mod, stage_a as stage_a_mod
    from src.services.curation import item_cuts

    asked: list[int] = []

    async def item_crop(_task: Any) -> bytes:
        return jpeg

    async def keys(_photo: Any, cuts: Any) -> list[str]:
        asked.append(len(cuts))
        return [f'store/projects/12/derived/crops/{"ab" * 16}/{i}.jpg' for i in range(len(cuts))]

    monkeypatch.setattr(stage_a_mod, '_crop_jpeg_for_task', item_crop)
    monkeypatch.setattr(stage_a_mod, 'photo_file_for_key', AsyncMock(return_value=object()))
    monkeypatch.setattr(item_cuts, 'crop_store_keys', keys)
    monkeypatch.setattr(item_cuts, 'derived_bytes', lambda _key: jpeg)
    monkeypatch.setattr(
        runner_mod, 'open_engine_pool', AsyncMock(return_value=MagicMock(close=AsyncMock()))
    )
    return asked
