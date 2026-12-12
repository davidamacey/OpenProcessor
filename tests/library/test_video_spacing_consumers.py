"""A video's spans follow the step it was sampled at (plan 13, VC6) in the people read, and the API process holds a
client of the video engines that the lifespan creates and closes."""

from __future__ import annotations

import uuid

import pytest

from src.app.resources import AppResources, get_video_engine
from src.clients.video_engine import VideoEngineClient
from src.db.repos import video_people_reads
from src.services.library.video import people


def _track(step: float) -> video_people_reads.TrackSpan:
    return video_people_reads.TrackSpan(1, 30.0, 30.0, uuid.UUID(int=1), 0.5, step)


def test_a_face_seen_in_one_sample_of_a_ten_second_video_is_shown_for_ten_seconds() -> None:
    spans = people._span(_track(10.0))
    assert (spans.start_s, spans.end_s) == (30.0, 40.0)


def test_a_face_seen_in_one_sample_of_a_two_second_video_is_shown_for_two_seconds() -> None:
    spans = people._span(_track(2.0))
    assert (spans.start_s, spans.end_s) == (30.0, 32.0)


def test_the_video_engine_client_is_not_there_before_the_lifespan() -> None:
    assert AppResources.video_engine is None
    with pytest.raises(RuntimeError, match='video engine client not initialized'):
        get_video_engine()


@pytest.mark.asyncio
async def test_the_client_the_lifespan_holds_is_the_one_the_accessor_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = VideoEngineClient(('video-engine-0:50051',))
    monkeypatch.setattr(AppResources, 'video_engine', client)
    assert get_video_engine() is client
    await client.close()
