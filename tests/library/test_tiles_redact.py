"""``keyed_tiles_for`` while an in-app display action is not ``show``: the boxes, the pending flag, no motion clip."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from src.db.queries.item_filter.scope import FilterScope
from src.schemas.curation.privacy_display import RedactBox
from src.services.library import tiles
from src.services.privacy.redact_boxes import PhotoRedaction
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from src.domain.redaction_track import Kind, Style

PROJECT = uuid.uuid4()
SCOPE = FilterScope(project_id=PROJECT, location_policy='store')


def _row(key: int, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        'photo_key': key,
        'image_id': uuid.UUID(int=key),
        'content_sha256': bytes([key]) * 32,
        'imohash': bytes([key]) * 16,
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
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = {r['photo_key']: r for r in rows}

    async def execute(self, _statement: Any, params: dict[str, Any]) -> _Result:
        return _Result([self.rows[k] for k in params['keys'] if k in self.rows])


class _Redactor:
    """Stands in for the privacy service: the styles of the surface and the boxes it would serve."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, styles: dict[Kind, Style]) -> None:
        self.styles = styles
        self.pending: set[int] = set()
        self.asked: list[list[int]] = []
        monkeypatch.setattr(tiles, 'surface_styles', self._styles)
        monkeypatch.setattr(tiles, 'redact_for_photos', self._redact)

    async def _styles(self, *_a: Any) -> dict[Kind, Style]:
        return self.styles

    async def _redact(
        self, _s: Any, _p: Any, keys: list[int], styles: dict[Kind, Style]
    ) -> dict[int, PhotoRedaction]:
        self.asked.append(sorted(keys))
        box = RedactBox(kind='face', style=styles['face'], box=[0.1, 0.1, 0.3, 0.3])
        return {k: PhotoRedaction((box,), k in self.pending) for k in keys}


@pytest.mark.asyncio
async def test_a_covered_page_carries_the_boxes_pending_flag_and_no_motion_clip(
    bound_library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    redactor = _Redactor(monkeypatch, {'face': 'blur'})
    redactor.pending = {2}
    session = _Session([_row(1, live=True), _row(2)])
    got = await tiles.tiles_for(fake_session(session), SCOPE, [2, 1])
    assert [t.image_id for t in got] == [uuid.UUID(int=2).hex, uuid.UUID(int=1).hex]
    assert [t.redact_pending for t in got] == [True, False]
    assert all(t.redact[0].style == 'blur' for t in got)
    assert got[1].motion_url is None
    assert redactor.asked == [[1, 2]]


@pytest.mark.asyncio
async def test_under_show_the_motion_clip_is_served_and_no_box(
    bound_library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    redactor = _Redactor(monkeypatch, {})
    (tile,) = await tiles.tiles_for(fake_session(_Session([_row(1, live=True)])), SCOPE, [1])
    assert tile.motion_url is not None
    assert (tile.redact, tile.redact_pending) == ([], False)
    assert redactor.asked == []


@pytest.mark.asyncio
async def test_a_scope_with_no_project_reads_nothing(
    bound_library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    redactor = _Redactor(monkeypatch, {'face': 'blur'})
    assert await tiles.tiles_for(fake_session(_Session([_row(1)])), FilterScope(), [1]) == []
    assert redactor.asked == []
