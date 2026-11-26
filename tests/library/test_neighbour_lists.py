"""The neighbours of a photo in the lists no filter alone describes (a search, a track) and the order
of the lists a filter describes. The statements are the search's and the track page's own, so these
tests stub the reads and check what is made of them; the database tests are in ``test_timeline.py``."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.domain.library_filter import LibraryFilterSpec
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_organise import NeighboursQuery
from src.services.library import neighbours, search, timeline


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


PROJECT = uuid.uuid4()
SESSION = cast('Any', None)
ENCODER = search.TextEncoder(lambda: None, None)
UUIDS = {key: uuid.UUID(int=key) for key in (10, 20, 30, 40)}
WIRE = {key: to_wire(u) for key, u in UUIDS.items()}


@asynccontextmanager
async def _tx(_session: Any, _project: Any) -> AsyncIterator[None]:
    yield


def test_the_order_of_the_list_reaches_the_spec_of_a_filter_context() -> None:
    f = LibraryFilterSpec()
    assert timeline.context_spec('timeline', f).order == 'taken'
    assert timeline.context_spec('timeline', f, 'added').order == 'added'
    album = str(uuid.uuid4())
    assert timeline.context_spec(f'smart_album:{album}', f, 'added').order == 'added'


def test_the_neighbour_query_takes_the_order_and_the_search_terms() -> None:
    q = NeighboursQuery(context='search', q='beach', order='added', favourite=True)
    assert (q.context, q.q, q.order, q.example_image_id) == ('search', 'beach', 'added', None)
    with pytest.raises(ValueError, match='order'):
        NeighboursQuery(order='alphabetical')


def _ranked(monkeypatch: pytest.MonkeyPatch, keys: list[int], *, bounded: bool = False) -> None:
    async def prepared(_terms: Any, _encoder: Any) -> Any:
        return search._Prepared('beach', cast('Any', object()), None, None)

    async def ranked_in(*_a: Any, **_k: Any) -> Any:
        return search.Ranked(keys, {}, bounded), 'beach'

    async def scope_for(*_a: Any) -> Any:
        return None

    async def photo_key(_s: Any, _p: Any, image_id: str) -> int:
        return next(k for k, w in WIRE.items() if w == image_id)

    async def pin_image_ids(_s: Any, photo_keys: list[int]) -> dict[int, str]:
        return {k: WIRE[k] for k in photo_keys}

    monkeypatch.setattr(search, '_prepare', prepared)
    monkeypatch.setattr(search, '_ranked_in', ranked_in)
    monkeypatch.setattr(search, 'project_tx', _tx)
    monkeypatch.setattr(search.timeline, 'scope_for', scope_for)
    monkeypatch.setattr(search.timeline, 'photo_key', photo_key)
    monkeypatch.setattr(search, 'pin_image_ids', pin_image_ids)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('own', 'previous', 'following', 'position'),
    [(20, 10, 30, 1), (10, None, 20, 0), (30, 20, None, 2)],
)
async def test_a_search_steps_through_its_ranked_list(
    monkeypatch: pytest.MonkeyPatch,
    own: int,
    previous: int | None,
    following: int | None,
    position: int,
) -> None:
    _ranked(monkeypatch, [10, 20, 30])
    got = await search.search_neighbours(
        SESSION, PROJECT, WIRE[own], NeighboursQuery(context='search', q='beach'), ENCODER
    )
    assert got.previous_image_id == (None if previous is None else WIRE[previous])
    assert got.next_image_id == (None if following is None else WIRE[following])
    assert (got.position, got.total, got.total_capped) == (position, 3, False)


@pytest.mark.asyncio
async def test_a_photo_the_search_leaves_out_has_no_neighbours(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ranked(monkeypatch, [10, 20])
    got = await search.search_neighbours(
        SESSION, PROJECT, WIRE[40], NeighboursQuery(context='search', q='beach'), ENCODER
    )
    assert (got.previous_image_id, got.next_image_id, got.position, got.total) == (
        None,
        None,
        None,
        2,
    )


@pytest.mark.asyncio
async def test_a_search_cut_at_its_depth_says_its_total_is_a_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ranked(monkeypatch, [10, 20], bounded=True)
    got = await search.search_neighbours(
        SESSION, PROJECT, WIRE[10], NeighboursQuery(context='search', q='beach'), ENCODER
    )
    assert (got.total, got.total_capped) == (2, True)


@pytest.mark.asyncio
async def test_a_search_with_words_and_an_example_is_refused() -> None:
    q = NeighboursQuery(context='search', q='a', example_image_id=str(uuid.uuid4()))
    with pytest.raises(ValueError, match='not both'):
        await search.search_neighbours(SESSION, PROJECT, WIRE[10], q, ENCODER)


def _track(
    monkeypatch: pytest.MonkeyPatch, along: list[int], *, found: bool = True
) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    async def track_by_id(_s: Any, _p: Any, track_id: uuid.UUID) -> Any:
        seen['track'] = track_id
        if not found:
            return None
        return {
            'min_lon': 1.0,
            'min_lat': 2.0,
            'max_lon': 3.0,
            'max_lat': 4.0,
            'start_utc': 'start',
            'end_utc': 'end',
        }

    async def photos_along(_s: Any, _p: Any, **kw: Any) -> list[dict[str, Any]]:
        seen['along'] = kw
        return [{'image_id': UUIDS[k]} for k in along]

    monkeypatch.setattr(neighbours, 'track_by_id', track_by_id)
    monkeypatch.setattr(neighbours, 'photos_along', photos_along)
    monkeypatch.setattr(neighbours, 'project_tx', _tx)
    return seen


@pytest.mark.asyncio
async def test_a_track_steps_through_the_photos_taken_along_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _track(monkeypatch, [10, 20, 30])
    track = uuid.uuid4()
    got = await neighbours.track_neighbours(SESSION, PROJECT, WIRE[20], to_wire(track))
    assert (got.previous_image_id, got.next_image_id, got.position) == (WIRE[10], WIRE[30], 1)
    assert (got.total, got.total_capped) == (3, False)
    assert seen['track'] == track
    assert seen['along']['box'] == (1.0, 2.0, 3.0, 4.0)  # the box and span of the track's own page
    ends = await neighbours.track_neighbours(SESSION, PROJECT, WIRE[10], to_wire(track))
    assert (ends.previous_image_id, ends.position) == (None, 0)


@pytest.mark.asyncio
async def test_a_photo_taken_elsewhere_has_no_place_on_the_track(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _track(monkeypatch, [10, 20])
    got = await neighbours.track_neighbours(SESSION, PROJECT, WIRE[40], to_wire(uuid.uuid4()))
    assert (got.previous_image_id, got.next_image_id, got.position, got.total) == (
        None,
        None,
        None,
        2,
    )


@pytest.mark.asyncio
async def test_a_full_track_list_says_there_may_be_more(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(neighbours, 'PHOTOS_ALONG_MAX', 2)
    _track(monkeypatch, [10, 20])
    got = await neighbours.track_neighbours(SESSION, PROJECT, WIRE[10], to_wire(uuid.uuid4()))
    assert (got.total, got.total_capped) == (2, True)


@pytest.mark.asyncio
async def test_a_track_the_library_does_not_hold_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _track(monkeypatch, [], found=False)
    with pytest.raises(ValueError, match='not in this library'):
        await neighbours.track_neighbours(SESSION, PROJECT, WIRE[10], to_wire(uuid.uuid4()))
    with pytest.raises(ValueError, match='is not a track id'):
        await neighbours.track_neighbours(SESSION, PROJECT, WIRE[10], 'nope')
    with pytest.raises(timeline.PhotoNotInLibraryError):
        await neighbours.track_neighbours(SESSION, PROJECT, 'nope', to_wire(uuid.uuid4()))


@pytest.mark.asyncio
async def test_the_context_names_the_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    answer = SimpleNamespace()

    async def by_search(*_a: Any) -> Any:
        calls.append('search')
        return answer

    async def by_track(_s: Any, _p: Any, _i: str, track_id: str) -> Any:
        calls.append(f'track:{track_id}')
        return answer

    async def by_filter(*_a: Any) -> Any:
        calls.append('timeline')
        return answer

    monkeypatch.setattr(neighbours.search, 'search_neighbours', by_search)
    monkeypatch.setattr(neighbours, 'track_neighbours', by_track)
    monkeypatch.setattr(neighbours.timeline, 'neighbours', by_filter)
    for context in ('search', 'track:abc', 'timeline', 'smart_album:x'):
        await neighbours.neighbours(
            SESSION, PROJECT, 'i', NeighboursQuery(context=context), ENCODER
        )
    assert calls == ['search', 'track:abc', 'timeline', 'timeline']


def test_a_context_no_reader_knows_is_refused() -> None:
    f = LibraryFilterSpec()
    for context in ('search:token', 'album:7', 'track'):
        with pytest.raises(ValueError, match='is not one of'):
            timeline.context_spec(context, f)
