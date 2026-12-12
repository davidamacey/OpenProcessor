"""What the Processing page asks of the video engines when there is no client to ask (plan 13, card VC6)."""

from __future__ import annotations

import pytest

from src.app.resources import AppResources
from src.services.curation import processing_video


@pytest.mark.asyncio
async def test_with_no_client_there_are_no_statuses_to_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(AppResources, 'video_engine', None)
    assert await processing_video.engine_statuses() is None
