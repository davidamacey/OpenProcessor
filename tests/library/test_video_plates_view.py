"""The plates read in one video and its kept stills (plan 15 section 4.5): the rows become readings with a seek time and
a still url, the still is read only for a frame that has one, and both refuse while plate reading is off. Offline; the
statements are proved by ``tests/db/test_vehicle_analyst_plans.py`` (pending the wave run)."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from _plate_text_library import bound_library

from src.core.exceptions import RequestRejectedError
from src.schemas.curation.privacy_display import RedactBox
from src.services.library.video import plates_view
from src.services.privacy.redact_boxes import PhotoRedaction


PROJECT = uuid.UUID(int=9)
VIDEO = uuid.UUID(int=5)
SESSION: Any = None


def _row(track: int, text: str, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        'track_no': track,
        'class_name': 'car',
        'start_s': 3.5,
        'end_s': 11.0,
        'text': text,
        'text_tier': 'confident',
        'text_choice': 'readers_agree',
        'text_disagreement': False,
        'text_reader': 'line_reader',
        'box': [0.4, 0.5, 0.6, 0.6],
        'still_t_s': 4.0,
        'still_kept': True,
        'texts': None,
    }
    row.update(over)
    return row


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'video': {'photo_key': 7},
        'plates': [],
        'still': 'k/7/2',
        'asked': [],
        'by_frame': {},
        'frame_reads': [],
    }

    async def video_by_image_id(_s: Any, _p: Any, image_id: uuid.UUID) -> Any:
        return state['video']

    async def plates(_s: Any, _p: Any, photo_key: int) -> list[Any]:
        state['asked'].append(('plates', photo_key))
        return state['plates']

    async def still_key(_s: Any, _p: Any, photo_key: int, t_ms: int) -> str | None:
        state['asked'].append(('still', photo_key, t_ms))
        return state['still']

    async def by_frame(_s: Any, _p: Any, frames: Any) -> dict[Any, PhotoRedaction]:
        state['frame_reads'].append(sorted(frames))
        return {f: state['by_frame'].get(f, PhotoRedaction()) for f in frames}

    monkeypatch.setattr(plates_view, 'covers_by_frame', by_frame)
    monkeypatch.setattr(plates_view.videos, 'video_by_image_id', video_by_image_id)
    monkeypatch.setattr(plates_view.reads, 'plates_of_video', plates)
    monkeypatch.setattr(plates_view.reads, 'still_key_at', still_key)
    monkeypatch.setattr(plates_view, 'project_api_base', lambda: '/p')
    return state


@pytest.mark.asyncio
async def test_the_plates_of_a_video_are_readings_with_the_second_to_seek_and_the_still(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    served['plates'] = [
        _row(1, 'AB-123'),
        _row(
            2,
            'XY-9',
            text_disagreement=True,
            text_choice=None,
            texts={'ocr': 'XY-9', 'line_reader': 'XY-8'},
        ),
        _row(3, 'ZZ-1', still_kept=False, text_tier=None, text_choice=None),
    ]
    with bound_library(monkeypatch, PROJECT):
        got = await plates_view.plates_of_video(SESSION, PROJECT, VIDEO)
    assert got is not None
    first, second, third = got.tracks
    assert (first.track_no, first.start_s, first.end_s, first.class_name) == (1, 3.5, 11.0, 'car')
    assert first.reading.agreement == 'agree'
    assert first.reading.texts is None
    assert first.still_url == f'/p/library/videos/{VIDEO.hex}/still?t_ms=4000'
    assert second.reading.agreement == 'disagree'
    assert second.reading.texts == {'ocr': 'XY-9', 'line_reader': 'XY-8'}
    assert (third.still_url, third.reading.agreement, third.reading.tier) == (None, 'single', None)
    assert served['asked'] == [('plates', 7)]


@pytest.mark.asyncio
async def test_a_kept_still_carries_the_cover_of_its_own_frame_and_one_without_still_carries_none(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    plate = RedactBox(kind='plate', style='blur', box=[0.4, 0.5, 0.6, 0.6])
    served['plates'] = [
        _row(1, 'AB-123', still_t_s=4.0),
        _row(2, 'XY-9', still_t_s=8.0),
        _row(3, 'ZZ-1', still_kept=False, still_t_s=9.0),
    ]
    served['by_frame'] = {
        (7, 4.0): PhotoRedaction((plate,)),
        (7, 8.0): PhotoRedaction(pending=True),
    }
    with bound_library(monkeypatch, PROJECT):
        got = await plates_view.plates_of_video(SESSION, PROJECT, VIDEO)
    assert got is not None
    first, second, third = got.tracks
    assert (first.redact, first.redact_pending) == ([plate], False)
    assert (second.redact, second.redact_pending) == ([], True)
    assert (third.redact, third.redact_pending) == ([], False)
    assert served['frame_reads'] == [[(7, 4.0), (7, 8.0)]], 'one batched read of the kept stills'


@pytest.mark.asyncio
async def test_a_video_the_library_does_not_show_has_no_plates_and_no_still(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    served['video'] = None

    async def never(_key: str) -> bytes:
        raise AssertionError('no still is read for a video that is not shown')

    with bound_library(monkeypatch, PROJECT):
        assert await plates_view.plates_of_video(SESSION, PROJECT, VIDEO) is None
        assert await plates_view.kept_still(SESSION, PROJECT, VIDEO, 4000, never) is None
    assert served['asked'] == []


@pytest.mark.asyncio
async def test_the_kept_still_is_the_bytes_of_the_frames_key(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    keys: list[str] = []

    async def read(key: str) -> bytes:
        keys.append(key)
        return b'\xff\xd8jpeg'

    with bound_library(monkeypatch, PROJECT):
        assert await plates_view.kept_still(SESSION, PROJECT, VIDEO, 2000, read) == b'\xff\xd8jpeg'
        served['still'] = None
        assert await plates_view.kept_still(SESSION, PROJECT, VIDEO, 9000, read) is None
    assert keys == ['k/7/2']
    assert served['asked'] == [('still', 7, 2000), ('still', 7, 9000)]


@pytest.mark.asyncio
@pytest.mark.parametrize('how', ['row', 'ceiling'])
async def test_both_reads_are_400_plate_text_off_while_the_mode_is_off(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    async def read(_key: str) -> bytes:
        return b''

    with bound_library(monkeypatch, PROJECT) as library:
        if how == 'row':
            library['row'] = 'off'
        else:
            monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'off')
        for call in (
            plates_view.plates_of_video(SESSION, PROJECT, VIDEO),
            plates_view.kept_still(SESSION, PROJECT, VIDEO, 1000, read),
        ):
            with pytest.raises(RequestRejectedError) as caught:
                await call
            assert caught.value.detail['error'] == 'plate_text_off'
    assert served['asked'] == []
