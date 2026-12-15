"""The 360 kind and the clip's address on the tile and on the detail (rows A9, A10, A11)."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

import pytest

from src.config.project_context import project_api_base
from src.db.queries.item_filter.scope import FilterScope
from src.services.library.tiles import tiles_for
from tests._fake_args import fake_session


def _row(key: int, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        'photo_key': key, 'image_id': uuid.UUID(int=key),
        'taken_local': dt.datetime.fromisoformat('2019-06-14T18:22:05'), 'favourite': False,
        'pick': 'none', 'hidden': False, 'archived': False, 'trashed': False, 'located': False,
        'aspect': 2.0, 'thumbhash': None, 'locality': None, 'edited': False, 'live': False,
        'raw': False, 'stack_size': None, 'projection': None, 'media_kind': 'photo',
        'duration_s': None, 'preview_ready': False,
        'content_sha256': bytes(range(32)), 'imohash': bytes(range(16)),  # the widths the table checks
    }  # fmt: skip
    row.update(over)
    return row


class _Result:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def mappings(self) -> list[dict[str, Any]]:
        return self._rows


class _Session:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = {r['photo_key']: r for r in rows}

    async def execute(self, _statement: Any, params: dict[str, Any]) -> _Result:
        return _Result([self.rows[k] for k in params['keys'] if k in self.rows])


SCOPE = FilterScope(project_id=uuid.uuid4(), location_policy='store')


async def _tile(bound_library: Any, **over: Any) -> Any:
    (tile,) = await tiles_for(fake_session(_Session([_row(1, **over)])), SCOPE, [1])
    return tile


@pytest.mark.asyncio
async def test_a_360_photo_is_served_with_its_projection(bound_library) -> None:
    assert (await _tile(bound_library, projection='equirectangular')).panorama == 'equirectangular'
    assert (await _tile(bound_library)).panorama is None


@pytest.mark.asyncio
async def test_a_photo_with_a_motion_file_has_its_clip_address_and_one_without_has_none(
    bound_library,
) -> None:
    live = await _tile(bound_library, live=True)
    assert live.motion_url == f'{project_api_base()}/library/photos/{live.image_id}/files/motion'
    assert (await _tile(bound_library)).motion_url is None


@pytest.mark.asyncio
async def test_a_refused_motion_photo_is_served_with_its_sentence_and_others_with_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.domain.motion_photo import REFUSAL_NOTES
    from src.schemas.curation.library_photo_detail import PhotoMotion
    from src.services.library import photo_detail

    answers = {1: 'no_ftyp', 2: None, 3: 'not_motion', 4: 'made_up'}

    async def reason(_session: Any, key: int) -> str | None:
        return answers[key]

    monkeypatch.setattr(photo_detail.reads, 'motion_reason', reason)
    got = [await photo_detail.motion_of(fake_session(), k) for k in answers]
    assert got == [
        PhotoMotion(code='no_ftyp', note=REFUSAL_NOTES['no_ftyp']),
        None,
        None,
        None,
    ]


def test_the_read_asks_for_the_ledger_kind_the_job_writes() -> None:
    from src.db.repos import library_photo_reads
    from src.domain.motion_photo import LEDGER_KIND

    assert f"kind = '{LEDGER_KIND}'" in str(library_photo_reads.MOTION_REASON_SQL)
