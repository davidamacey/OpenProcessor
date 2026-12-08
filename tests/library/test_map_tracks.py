"""The library map's gate counts the GPS tracks of videos and GPX files, not only located photos.

A library of GoPro clips holds no located photo; its map is still there, bounded by the routes.
"""

from __future__ import annotations

import uuid
from typing import Any, cast

import pytest

from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import library_map_reads, library_track_reads
from src.services.library import map as library_map


PROJECT = uuid.uuid4()
ROUTES = (8.1, 46.0, 8.9, 46.8)


class _NoTx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *exc: object) -> None:
        return None


def _world(
    monkeypatch: pytest.MonkeyPatch,
    *,
    policy: str,
    photos: tuple[int, int, tuple[float, float, float, float] | None],
    tracks: tuple[int, tuple[float, float, float, float] | None],
) -> list[str]:
    reads: list[str] = []

    async def scope(*_a: Any) -> LibraryScope:
        return LibraryScope(project_id=PROJECT, location_policy=policy)

    async def counts(*_a: Any) -> Any:
        reads.append('photos')
        return photos

    async def located_tracks(*_a: Any) -> Any:
        reads.append('tracks')
        return tracks

    monkeypatch.setattr(library_map, 'project_tx', lambda *_a: _NoTx())
    monkeypatch.setattr(library_map.query, 'library_scope', scope)
    monkeypatch.setattr(library_map_reads, 'counts_and_extent', counts)
    monkeypatch.setattr(library_track_reads, 'located_tracks', located_tracks, raising=False)
    return reads


async def _meta() -> Any:
    return await library_map.library_map_meta(
        cast('Any', None), PROJECT, tile_url='t', tile_attribution='a'
    )


@pytest.mark.asyncio
async def test_a_library_of_only_tracked_videos_has_a_map_bounded_by_its_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _world(monkeypatch, policy='store', photos=(0, 0, None), tracks=(10, ROUTES))
    meta = await _meta()
    assert meta.available is True
    assert meta.n_located == 0  # the photo counts stay the photos'
    assert meta.n_tracks == 10
    assert meta.bounds is not None
    assert (meta.bounds.west, meta.bounds.south, meta.bounds.east, meta.bounds.north) == ROUTES


@pytest.mark.asyncio
async def test_the_bounds_cover_the_photos_and_the_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    _world(monkeypatch, policy='store', photos=(3, 1, (2.0, 48.0, 3.0, 49.0)), tracks=(1, ROUTES))
    meta = await _meta()
    assert meta.n_located == 3
    assert meta.n_without_location == 1
    assert meta.bounds is not None
    assert (meta.bounds.west, meta.bounds.south, meta.bounds.east, meta.bounds.north) == (
        2.0,
        46.0,
        8.9,
        49.0,
    )


@pytest.mark.asyncio
async def test_a_library_with_no_position_anywhere_has_no_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _world(monkeypatch, policy='store', photos=(0, 4, None), tracks=(0, None))
    meta = await _meta()
    assert meta.available is False
    assert meta.bounds is None


@pytest.mark.asyncio
async def test_under_drop_nothing_is_served_and_the_tracks_are_not_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _world(monkeypatch, policy='drop', photos=(0, 4, None), tracks=(10, ROUTES))
    meta = await _meta()
    assert meta.available is False
    assert meta.bounds is None
    assert 'tracks' not in reads


def test_the_track_read_skips_trashed_tracks_and_tracks_of_trashed_videos() -> None:
    sql = library_track_reads.LOCATED_TRACKS
    assert 't.project_id = :project' in sql
    assert 't.trashed_at IS NULL' in sql
    # the trashed photos probe their video's facts by a lateral LIMIT 1 (abe64da6d)
    assert 'FROM photo_state s JOIN LATERAL (SELECT v.video_key FROM library_videos v' in sql
    assert 'WHERE v.photo_key = s.photo_key LIMIT 1) v ON true' in sql
    assert 's.trashed_at IS NOT NULL' in sql
    assert 'v.trashed_at' not in sql
    assert 'min(t.min_lon)' in sql
    assert 'max(t.max_lat)' in sql
