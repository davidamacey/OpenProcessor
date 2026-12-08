"""The ``image_id`` a video list serves names that video in a selection (the re-analyse act, every bulk act).

A selection takes 32-hex wire ids and ignores any other text, so a list that served the UUID's hyphenated form
left a person's own pick out of ``POST {L}/videos/analyse`` (422 ``no_video_to_analyse``). The reads are fakes.
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest
from _video_fakes import track_row

from src.db.repos import library_video_reads as reads
from src.domain.list_totals import Total
from src.schemas.curation.library_organise import LibrarySelection, PageQuery
from src.schemas.curation.library_video import TrackVideosQuery
from src.services.library import query
from src.services.library.exclusion_filters import ViewFilter
from src.services.library.metadata import tracks as tracks_service
from src.services.library.video import track as video_track


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.uuid4()
VIDEO = uuid.UUID(int=0xABC)
START = dt.datetime(2023, 10, 10, 12, 0, tzinfo=dt.UTC)
pytestmark = pytest.mark.asyncio


async def _named(monkeypatch: pytest.MonkeyPatch, image_id: str) -> list[str]:
    """The ids ``_named_keys`` looks up for a selection naming only ``image_id``."""
    asked: list[str] = []

    async def photo_keys_by_image_id(_s: Any, _p: Any, ids: list[str], **_k: Any) -> dict[str, int]:
        asked.extend(ids)
        return dict.fromkeys(ids, 1)

    monkeypatch.setattr(query, 'photo_keys_by_image_id', photo_keys_by_image_id)
    selection = LibrarySelection(image_ids=[image_id])
    await query._named_keys(None, PROJECT, selection.image_ids)  # type: ignore[arg-type]
    return asked


async def test_a_video_of_the_scan_list_can_be_named_in_a_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @asynccontextmanager
    async def project_tx(*_a: Any) -> AsyncIterator[None]:
        yield

    async def view_filter(*_a: Any) -> ViewFilter:
        return ViewFilter()

    async def video_total(*_a: Any, **_k: Any) -> Total:
        return Total(1)

    async def videos_page(*_a: Any, **_k: Any) -> list[dict[str, Any]]:
        return [
            {
                'image_id': VIDEO,
                'path': 'v/a.mp4',
                'taken_local': None,
                'duration_s': 3.0,
                'codec': 'h264',
                'has_track': False,
                'k0': START,
                'k1': 1,
            }
        ]

    monkeypatch.setattr(tracks_service, 'project_tx', project_tx)
    monkeypatch.setattr(tracks_service, 'view_filter', view_filter)
    monkeypatch.setattr(tracks_service, 'video_total', video_total)
    monkeypatch.setattr(tracks_service, 'videos_page', videos_page)
    listed = await tracks_service.list_videos(None, PROJECT, PageQuery())  # type: ignore[arg-type]
    served = listed.videos[0].image_id
    assert await _named(monkeypatch, served) == [served]


async def test_a_video_along_a_track_can_be_named_in_a_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def track_by_id(*_a: Any) -> dict[str, Any]:
        return track_row(30, kind='gpx_file', seconds=7200)

    async def videos_along(*_a: Any, **_k: Any) -> list[dict[str, Any]]:
        return [
            {
                'image_id': VIDEO,
                'source_identifier': None,
                'path': 'v/a.mp4',
                'start_utc': START,
                'duration_s': 3.0,
                'k0': START,
                'k1': 1,
            }
        ]

    async def videos_along_total(*_a: Any, **_k: Any) -> Total:
        return Total(1)

    async def no_rule(*_a: Any) -> ViewFilter:
        return ViewFilter()

    monkeypatch.setattr(video_track, 'track_by_id', track_by_id)
    monkeypatch.setattr(video_track, 'view_filter', no_rule)
    monkeypatch.setattr(reads, 'videos_along', videos_along)
    monkeypatch.setattr(reads, 'videos_along_total', videos_along_total)
    along = await video_track.read_track_videos(
        None,  # type: ignore[arg-type]
        PROJECT,
        uuid.UUID(int=30),
        TrackVideosQuery(),
    )
    assert along is not None
    served = along.videos[0].image_id
    assert await _named(monkeypatch, served) == [served]
