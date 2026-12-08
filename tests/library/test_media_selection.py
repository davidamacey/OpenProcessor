"""A media selection becomes photo keys through the library's resolver (database tier, wave run)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from _metadata_world import Shot, world

from src.db.session import async_session_factory, project_tx
from src.schemas.curation.library_metadata import MediaFilter, MediaSelection
from src.services.library.metadata import selection


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

SHOTS = [
    Shot(local='2019-06-14T10:00:00', serial='SN-004821', model='X-T3', lat=1.0, lon=2.0),
    Shot(local='2019-07-01T10:00:00', serial='4821-SN-9', model='X-T3'),
    Shot(local='2020-01-01T10:00:00', serial='SN-000007', model='Z6'),
]


async def _resolve(w: Any, media: MediaSelection) -> tuple[list[int], int, int]:
    target = selection.target_of(media)
    async with async_session_factory()() as session, project_tx(session, w.project):
        keys, missing = await selection.resolve_media(session, w.project, target)
        counted = await selection.count_media(session, w.project, target)
    return keys, missing, counted.n


def _filter(**terms: Any) -> MediaSelection:
    return MediaSelection(filter=MediaFilter(**terms))


def test_named_ids_resolve_and_an_unknown_or_video_id_is_counted_missing(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'selids', SHOTS)
        video = '3fa85f64-5717-4562-b3fc-2c963f66afa6'
        return w, await _resolve(w, MediaSelection(media_ids=[w.ids[2], w.ids[0], video]))

    w, (keys, missing, counted) = asyncio.run(scenario())
    assert keys == sorted([w.keys[0], w.keys[2]])
    assert missing == 1
    assert counted == 2


@pytest.mark.parametrize(
    ('terms', 'expect'),
    [
        ({'camera_model': 'X-T3'}, [0, 1]),
        ({'camera_model': 'Z6'}, [2]),
        ({'has_location': True}, [0]),
        ({'has_location': False}, [1, 2]),
        ({'taken_from': '2019-07-01', 'taken_to': '2019-12-31'}, [1]),
        ({'folder_prefix': 'p/1'}, [1]),
        ({'camera_model': 'X-T3', 'has_location': False}, [1]),
    ],
)
def test_each_media_filter_term_narrows(pg, terms: dict[str, Any], expect: list[int]) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'selflt', SHOTS)
        return w, await _resolve(w, _filter(**terms))

    w, (keys, missing, counted) = asyncio.run(scenario())
    assert keys == sorted(w.keys[i] for i in expect)
    assert missing == 0
    assert counted == len(expect)


def test_serial_suffix_matches_the_last_four_characters_only(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'selser', SHOTS)
        return w, await _resolve(w, _filter(serial_suffix='4821'))

    w, (keys, _missing, _n) = asyncio.run(scenario())
    # 'SN-004821' ends in 4821; '4821-SN-9' only starts with it
    assert keys == [w.keys[0]]


def test_a_selection_of_another_project_names_nothing(pg) -> None:
    async def scenario() -> Any:
        mine = await world(pg, 'selmine', SHOTS[:1])
        theirs = await world(pg, 'seltheirs', SHOTS[:1])
        return theirs, await _resolve(mine, MediaSelection(media_ids=theirs.ids))

    _theirs, (keys, missing, counted) = asyncio.run(scenario())
    assert (keys, missing, counted) == ([], 1, 0)
