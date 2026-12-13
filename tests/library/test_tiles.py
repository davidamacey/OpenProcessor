"""``tiles_for``: one statement per page, every badge, the alt text and the input order kept."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

import pytest

from src.db.queries.item_filter.scope import FilterScope
from src.db.repos.library_tiles import TILES_SQL
from src.services.library.tiles import tiles_for


def _row(key: int, **over: Any) -> dict[str, Any]:
    row = {
        'photo_key': key,
        'image_id': uuid.UUID(int=key),
        'content_sha256': bytes([key % 256]) * 32,
        'imohash': bytes([key % 256]) * 16,
        'taken_local': dt.datetime.fromisoformat('2019-06-14T18:22:05'),
        'favourite': False,
        'pick': 'none',
        'hidden': False,
        'archived': False,
        'trashed': False,
        'located': False,
        'aspect': 1.5,
        'thumbhash': None,
        'locality': None,
        'edited': False,
        'live': False,
        'raw': False,
        'stack_size': None,
        'projection': None,
        'media_kind': 'photo',
        'duration_s': None,
        'analysed': False,
        'analysis_started': False,
        'analysis_state': None,
        'preview_ready': False,
    }
    row.update(over)
    return row


class _Result:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def mappings(self) -> list[dict[str, Any]]:
        return self._rows


class _Session:
    """Counts the statements a call runs and answers the rows of the keys it is asked for."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = {r['photo_key']: r for r in rows}
        self.statements: list[str] = []

    async def execute(self, statement: Any, params: dict[str, Any]) -> _Result:
        self.statements.append(str(statement))
        return _Result([self.rows[k] for k in params['keys'] if k in self.rows])


SCOPE = FilterScope(project_id=uuid.uuid4(), location_policy='store')


@pytest.mark.asyncio
async def test_a_page_of_500_is_one_statement_in_input_order(bound_library) -> None:
    keys = list(range(500, 0, -1))
    session = _Session([_row(k) for k in keys])
    tiles = await tiles_for(session, SCOPE, keys)  # type: ignore[arg-type]
    assert session.statements == [TILES_SQL]
    assert [t.image_id for t in tiles] == [uuid.UUID(int=k).hex for k in keys]


@pytest.mark.asyncio
async def test_no_keys_reads_nothing(bound_library) -> None:
    session = _Session([])
    assert await tiles_for(session, SCOPE, []) == []  # type: ignore[arg-type]
    assert session.statements == []


@pytest.mark.asyncio
async def test_every_badge(bound_library) -> None:
    flags = dict.fromkeys(
        ('archived', 'hidden', 'trashed', 'located', 'edited', 'live', 'raw'), True
    )
    session = _Session([_row(1, **flags), _row(2)])
    every, none = await tiles_for(session, SCOPE, [1, 2])  # type: ignore[arg-type]
    assert every.badges == ['archived', 'hidden', 'trashed', 'location', 'edited', 'live', 'raw']
    assert none.badges == []


@pytest.mark.asyncio
async def test_a_drop_policy_serves_no_location_badge(bound_library) -> None:
    session = _Session([_row(1, located=True)])
    scope = FilterScope(project_id=SCOPE.project_id, location_policy='drop')
    (tile,) = await tiles_for(session, scope, [1])  # type: ignore[arg-type]
    assert 'location' not in tile.badges


@pytest.mark.asyncio
async def test_alt_url_thumbhash_and_time(bound_library) -> None:
    session = _Session(
        [_row(1, locality='Lisbon', thumbhash=b'\x01\x02'), _row(2, taken_local=None)]
    )
    placed, undated = await tiles_for(session, SCOPE, [1, 2])  # type: ignore[arg-type]
    assert placed.alt == 'Photo of June 14, 2019 at 6:22:05 PM in Lisbon'
    assert placed.thumbhash == 'AQI='
    assert placed.taken_local == '2019-06-14T18:22:05'
    assert placed.thumbnail_url == (
        f'/curation/projects/{bound_library.slug}/images/{uuid.UUID(int=1).hex}/thumbnail?c={"01" * 6}'
    )
    assert undated.alt == 'Photo with no date'
    assert undated.taken_local is None


@pytest.mark.asyncio
async def test_a_video_tile_has_its_kind_and_its_duration_in_seconds_and_words(
    bound_library,
) -> None:
    session = _Session([_row(1, media_kind='video', duration_s=62.4), _row(2)])
    video, photo = await tiles_for(session, SCOPE, [1, 2])  # type: ignore[arg-type]

    assert (video.media_kind, video.duration_s, video.duration_words) == ('video', 62.4, '1:02')
    assert (photo.media_kind, photo.duration_s, photo.duration_words) == ('photo', None, None)


@pytest.mark.asyncio
async def test_a_tile_carries_its_preview_url_only_once_the_preview_is_ready(bound_library) -> None:
    session = _Session(
        [_row(1, media_kind='video', preview_ready=True), _row(2, media_kind='video'), _row(3)]
    )
    ready, waiting, photo = await tiles_for(session, SCOPE, [1, 2, 3])  # type: ignore[arg-type]
    assert ready.preview_url == (
        f'/curation/projects/{bound_library.slug}/library/videos/{uuid.UUID(int=1).hex}/preview'
    )
    assert (waiting.preview_url, photo.preview_url) == (None, None)


def test_the_tile_statement_joins_the_preview_row_by_the_unique_key_of_its_mode() -> None:
    assert (
        'LEFT JOIN video_playables vp ON vp.project_id = s.project_id AND vp.photo_key = s.photo_key'
        in TILES_SQL
    )
    assert "vp.mode = 'preview' AND vp.state = 'ready'" in TILES_SQL
