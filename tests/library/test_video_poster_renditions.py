"""A re-analysed video gets its new poster: the photo engine leaves a rendition already in the store alone, so
the video's old renditions are forgotten (through the front) before the poster is sent (w29: 399 of 399
re-analysed videos still showed the poster of their first analysis)."""

from __future__ import annotations

import json
import uuid
from typing import Any
from unittest.mock import Mock

import pytest

from src.services.core_encoder import install_encoder
from src.services.curation.ingest_gpu_decode import EngineFailure
from src.services.library.video import analyse_stills


IMAGE_ID = uuid.UUID(int=0xABC)
PROJECT_KEY = 12


class _Front:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.forgotten: list[tuple[int, list[str]]] = []

    async def forget_derived(self, project_key: int, image_ids: list[str]) -> int:
        self.events.append('forget')
        self.forgotten.append((project_key, image_ids))
        return 3


@pytest.mark.asyncio
async def test_the_old_renditions_are_forgotten_before_the_engine_writes_the_new_poster(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    front = _Front(events)

    async def call_engine(*args: Any, **kwargs: Any) -> EngineFailure:
        events.append('engine')
        return EngineFailure('call_failed', 'down')

    monkeypatch.setattr(analyse_stills, 'get_photo_path_client', lambda: front)
    monkeypatch.setattr(analyse_stills, 'call_engine', call_engine)

    result = await analyse_stills.poster(
        b'jpeg',
        pool=Mock(),
        project_key=PROJECT_KEY,
        encoder=install_encoder(),
        image_id=IMAGE_ID,
        embed=True,
    )

    assert result is None
    assert events == ['forget', 'engine']
    assert front.forgotten == [(PROJECT_KEY, [IMAGE_ID.hex])]


@pytest.mark.asyncio
async def test_the_poster_call_asks_for_the_poster_jpeg_class_on_every_rendition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[dict[str, Any]] = []

    async def call_engine(*args: Any, **kwargs: Any) -> EngineFailure:
        sent.append(json.loads(kwargs['derived'].to_json()))
        return EngineFailure('call_failed', 'down')

    monkeypatch.setattr(analyse_stills, 'get_photo_path_client', lambda: _Front([]))
    monkeypatch.setattr(analyse_stills, 'call_engine', call_engine)

    await analyse_stills.poster(
        b'jpeg',
        pool=Mock(),
        project_key=PROJECT_KEY,
        image_id=IMAGE_ID,
        encoder=install_encoder(),
        embed=True,
    )

    [derived] = sent
    assert derived['jpeg_class'] == 'poster'
    assert derived['renditions'] == ['grid_360', 'mid_720', 'preview_1600']
