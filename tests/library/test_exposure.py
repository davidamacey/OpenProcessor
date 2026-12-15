"""What the library remembers about views, against a database (pending the wave run: needs the test database).

The two writers of ``photo_exposure`` that a person's actions reach: the featured picks of a day (shown) and
the viewer's beacon (opened). The eight photos of June 2019 of the exclusion world.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest
from _exclusion_worlds import _june_first, _sql
from _memories_world import bound, meanings_off
from pydantic import ValidationError

from src.db.repos import photo_exposure
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.library_today import PhotosViewedRequest
from src.services.library import exposure
from src.services.library.memories import featured
from src.services.rejections import RequestRejectedError
from tests._fake_args import present


pytestmark = [pytest.mark.db, pytest.mark.asyncio]

DAY = dt.date(2020, 6, 4)
T1 = dt.datetime(2026, 11, 1, 10, 0, tzinfo=dt.UTC)
T2 = T1 + dt.timedelta(days=2)


@pytest.fixture(autouse=True)
def _meanings_off(monkeypatch: pytest.MonkeyPatch) -> None:
    meanings_off(monkeypatch)


def _row(world: dict[str, Any], key: int) -> tuple[Any, ...] | None:
    rows = _sql(
        world['pg'],
        'SELECT shown_count, last_shown_at, opened_count, last_opened_at FROM photo_exposure '
        'WHERE photo_key = %s',
        key,
    )
    return rows[0] if rows else None


async def _view(world: dict[str, Any], keys: list[int]) -> int:
    async with bound(world), async_session_factory()() as session:
        return await exposure.photos_viewed(
            session, world['project'], [world['ids'][k] for k in keys]
        )


async def _mark(world: dict[str, Any], fn: Any, keys: list[int], now: dt.datetime) -> int:
    async with async_session_factory()() as session, project_tx(session, world['project']):
        return await fn(session, world['project'], keys, now)


async def test_a_first_view_inserts_a_second_adds_one_and_keeps_the_later_time(
    world: dict[str, Any],
) -> None:
    key = world['keys'][0]
    await _mark(world, photo_exposure.mark_opened, [key], T2)
    assert _row(world, key) == (0, None, 1, T2)
    await _mark(world, photo_exposure.mark_opened, [key], T1)
    assert _row(world, key) == (0, None, 2, T2)  # the earlier time did not move the later one back
    await _mark(world, photo_exposure.mark_shown, [key], T1)
    assert _row(world, key) == (1, T1, 2, T2)  # the two sides are kept apart


async def test_a_batch_with_a_repeated_id_counts_once(world: dict[str, Any]) -> None:
    key = world['keys'][1]
    async with bound(world), async_session_factory()() as session:
        done = await exposure.photos_viewed(
            session, world['project'], [world['ids'][key], world['ids'][key]]
        )
    assert done == 1
    assert present(_row(world, key))[2] == 1


async def test_more_than_200_ids_is_refused_by_the_wire_model() -> None:
    with pytest.raises(ValidationError):
        PhotosViewedRequest(image_ids=['0' * 32] * 201)
    assert len(PhotosViewedRequest(image_ids=['0' * 32] * 200).image_ids) == 200


async def test_a_bad_id_is_a_422(world: dict[str, Any]) -> None:
    async with bound(world), async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as raised:
            await exposure.photos_viewed(session, world['project'], ['not-an-id'])
    assert raised.value.status_code == 422


async def test_an_unknown_trashed_hidden_or_excluded_photo_writes_nothing(
    world: dict[str, Any],
) -> None:
    keys = world['keys']
    _sql(world['pg'], 'UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', keys[2])
    _sql(world['pg'], 'UPDATE photo_state SET hidden = true WHERE photo_key = %s', keys[3])
    async with bound(world):
        await _june_first(world)  # a hide rule over the first photo
    unknown = '0123456789abcdef0123456789abcdef'
    async with bound(world), async_session_factory()() as session:
        done = await exposure.photos_viewed(
            session,
            world['project'],
            [unknown, world['ids'][keys[0]], world['ids'][keys[2]], world['ids'][keys[3]]],
        )
    assert done == 0
    assert (
        _sql(
            world['pg'],
            'SELECT count(*) FROM photo_exposure WHERE project_id = %s',
            world['project'],
        )[0][0]
        == 0
    )
    assert await _view(world, [keys[4]]) == 1  # a shown photo beside them is recorded


async def test_the_featured_picks_are_marked_shown_once_even_if_the_job_runs_twice(
    world: dict[str, Any],
) -> None:
    async with bound(world):
        assert await featured.build_day(world['project'], DAY) == 6
        assert await featured.build_day(world['project'], DAY) == 0
    rows = _sql(
        world['pg'],
        'SELECT shown_count, opened_count FROM photo_exposure WHERE project_id = %s '
        'ORDER BY photo_key',
        world['project'],
    )
    assert rows == [(1, 0)] * 6


async def test_erasing_a_photo_removes_its_row(world: dict[str, Any]) -> None:
    key = world['keys'][5]
    await _view(world, [key])
    assert _row(world, key) is not None
    _sql(world['pg'], 'DELETE FROM photos WHERE photo_key = %s', key)
    assert _row(world, key) is None
