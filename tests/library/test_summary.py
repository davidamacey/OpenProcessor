"""``library_summary``: each field reads its named source; ``skipped`` is done; only listed kinds are served."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.db.queries.item_filter.scope import FilterScope
from src.db.repos import library_photo_reads as reads, library_places as places_repo
from src.services.library import summary as summary_module
from src.services.library.summary import COVERAGE_KINDS, count_favourites, library_summary


SCOPE = FilterScope(project_id=uuid.uuid4())


@pytest.fixture
def fake_reads(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    calls: dict[str, Any] = {'asked_kinds': None, 'data_set': 'geonames-2026-11-24'}

    async def shown(session: Any, project: Any) -> reads.ShownPhotoCounts:
        return reads.ShownPhotoCounts(total=90, undated=4)

    async def stored(session: Any, project: Any) -> int:
        return 100

    async def vt(session: Any, project: Any) -> tuple[int, int]:
        return 7, 2

    async def fav(session: Any, project: Any) -> int:
        return 11

    async def albums(session: Any, project: Any) -> int:
        return 3

    async def places(session: Any, project: Any) -> int:
        return 5

    async def ledger(session: Any, project: Any, kinds: Any) -> dict[tuple[str, str], int]:
        calls['asked_kinds'] = list(kinds)
        return {('face_detector', 'pending'): 6, ('face_detector', 'failed'): 1}

    async def data_set(session: Any) -> str | None:
        return calls['data_set']

    monkeypatch.setattr(places_repo, 'dataset_version', data_set)
    for name, fn in {
        'shown_photo_counts': shown,
        'stored_photo_total': stored,
        'count_videos_and_tracks': vt,
        'favourites_count': fav,
        'album_count': albums,
        'place_count': places,
        'open_ledger_counts': ledger,
    }.items():
        monkeypatch.setattr(reads, name, fn)
    return calls


@pytest.mark.asyncio
async def test_each_field_reads_its_source(fake_reads: dict[str, Any]) -> None:
    out = await library_summary(None, SCOPE)  # type: ignore[arg-type]
    assert (out.photos_total, out.photos_undated) == (90, 4)
    assert (out.videos_total, out.tracks_total) == (7, 2)
    assert (out.favourites, out.albums, out.places_total) == (11, 3, 5)


@pytest.mark.asyncio
async def test_the_place_data_set_is_served_so_an_empty_places_list_can_be_explained(
    fake_reads: dict[str, Any],
) -> None:
    out = await library_summary(None, SCOPE)  # type: ignore[arg-type]
    assert out.places_data_set == 'geonames-2026-11-24'
    fake_reads['data_set'] = None
    out = await library_summary(None, SCOPE)  # type: ignore[arg-type]
    assert out.places_data_set is None


@pytest.mark.asyncio
async def test_coverage_is_stored_minus_open_rows_and_skipped_counts_as_done(
    fake_reads: dict[str, Any],
) -> None:
    out = await library_summary(None, SCOPE)  # type: ignore[arg-type]
    faces = out.coverage['faces']
    assert (faces.pending, faces.failed, faces.done) == (6, 1, 93)
    assert out.coverage['people'].done == 100
    assert fake_reads['asked_kinds'] == sorted(COVERAGE_KINDS.values())


@pytest.mark.asyncio
async def test_a_kind_outside_the_table_is_not_served(fake_reads: dict[str, Any]) -> None:
    out = await library_summary(None, SCOPE)  # type: ignore[arg-type]
    assert set(out.coverage) == set(COVERAGE_KINDS) == {'faces', 'people'}


@pytest.mark.asyncio
async def test_favourites_is_the_function_the_album_calls(fake_reads: dict[str, Any]) -> None:
    assert await count_favourites(None, SCOPE) == 11  # type: ignore[arg-type]
    assert summary_module.count_favourites is count_favourites


@pytest.mark.asyncio
async def test_a_scope_without_a_project_is_refused() -> None:
    with pytest.raises(ValueError, match='bound to a project'):
        await count_favourites(None, FilterScope())  # type: ignore[arg-type]
