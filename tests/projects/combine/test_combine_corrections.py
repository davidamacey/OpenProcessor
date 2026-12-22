"""What a person set on a library photo travels with it into a project: the corrected time and place, the title, the
caption and the camera clock are laid over the capture row the page reads (``photo_state``, the fold of those), and the
target's location policy then applies to the position as to a position read from a file.

Offline: the database reads are fakes at the repository seam, so the rule is tested without a database; the same rule
over real rows is in ``tests/library/test_send_carries_corrections.py`` (marker ``db``).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.db.repos import combine_reads
from src.services.projects.combine import source
from src.services.projects.combine.item_copy import capture_of
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import Sequence

PROJECT = uuid.UUID(int=3)
CAMERA_TIME = dt.datetime.fromisoformat('2024-03-05T14:22:11')
CAMERA_UTC = dt.datetime.fromisoformat('2024-03-05T13:22:11')


_COLUMNS = [
    'taken_local',
    'taken_utc',
    'offset_minutes',
    'time_precision',
    'camera_make',
    'camera_model',
    'lens_model',
    'focal_length_mm',
    'focal_length_35mm',
    'orientation',
    'lat',
    'lon',
    'altitude_m',
    'location_accuracy_m',
    'heading_deg',
    'location_precision',
    'camera_serial',
    'software',
    'title',
    'caption',
    'keywords_read',
    'gps_speed_mps',
    'gps_direction_ref',
    'gps_datum',
    'projection',
    'content_identifier',
]


def _capture(**over: Any) -> dict[str, Any]:
    row: dict[str, Any] = dict.fromkeys(_COLUMNS)
    row |= {
        'photo_key': 1,
        'analyser_id': 5,
        'taken_local': CAMERA_TIME,
        'taken_utc': CAMERA_UTC,
        'offset_minutes': 60,
        'time_source': 'exif_original',
        'offset_source': 'exif_offset',
        'time_precision': 'second',
        'exif_status': 'ok',
        'has_location': True,
        'lat': 48.0,
        'lon': 11.0,
        'altitude_m': 520.0,
        'location_precision': 'exact',
        'title': 'from the file',
    }
    return row | over


def _state(**over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        'photo_key': 1,
        'taken_local': CAMERA_TIME,
        'taken_utc': CAMERA_UTC,
        'time_source': 'exif_original',
        'lat': 48.0,
        'lon': 11.0,
        'location_source': 'exif',
        'title': 'from the file',
        'caption': None,
    }
    return row | over


CORRECTED = _state(
    taken_local=dt.datetime.fromisoformat('2019-07-01T09:00:00'),
    taken_utc=dt.datetime.fromisoformat('2019-07-01T07:00:00'),
    time_source='user',
    lat=43.123456,
    lon=5.654321,
    location_source='user',
    title='Harbour',
    caption='First morning',
)


def _read(
    monkeypatch: pytest.MonkeyPatch,
    captures: Sequence[dict[str, Any]],
    states: Sequence[dict[str, Any]],
) -> source.SourcePhoto:
    """One photo of a send's source as :func:`source.read_page`'s body reads it."""
    photo = SimpleNamespace(
        photo_key=1, image_id=uuid.UUID(int=1), imohash=b'i' * 16, content_sha256=b's' * 32,
        storage_key='source/x/1.jpg', size_bytes=1, width=10, height=10, frame=1, decode_route='gpu',
        source='upload', source_identifier=None, source_state='present', client_metadata=None,
    )  # fmt: skip

    async def photo_list(*_a: Any, **_k: Any) -> list[Any]:
        return [photo]

    async def no_items(*_a: Any) -> tuple[dict[int, Any], list[Any]]:
        return {}, []

    async def no_results(*_a: Any) -> dict[str, list[Any]]:
        return {t: [] for t in combine_reads.RESULT_TABLES}

    async def photo_rows(*_a: Any) -> dict[str, list[dict[str, Any]]]:
        return {
            'photo_capture': list(captures),
            'photo_derivatives': [],
            'analysis_ledger': [],
            'photo_state': list(states),
        }

    async def registry(*_a: Any) -> Any:
        return SimpleNamespace(classes=[])

    class Session:
        async def execute(self, *_a: Any) -> list[Any]:
            return []

    async def no_claims(_s: Any, _keys: Any) -> dict[int, list[Any]]:
        return {}

    monkeypatch.setattr(source.combine_reads, 'source_photo_rows', photo_list)
    monkeypatch.setattr(source.combine_reads, 'source_items', no_items)
    monkeypatch.setattr(source.combine_reads, 'result_rows', no_results)
    monkeypatch.setattr(source.combine_reads, 'photo_rows', photo_rows)
    monkeypatch.setattr(source, 'load_registry', registry)
    monkeypatch.setattr(source, 'load_photo_claims', no_claims)
    page = asyncio.run(
        source._read(fake_session(Session()), PROJECT, 'lib', (0, 10), 'all', False, None)
    )
    (only,) = page.photos
    return only


def _copied(photo: source.SourcePhoto, policy: str) -> dict[str, Any]:
    (row,) = photo.rows['photo_capture']
    return capture_of({**row, 'analyser_id': row['analyser_id'] or 77}, policy, photo_key=9)


def test_a_corrected_time_place_title_and_caption_are_the_targets_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    got = _copied(_read(monkeypatch, [_capture()], [CORRECTED]), 'store')

    assert (got['taken_local'], got['taken_utc'], got['offset_minutes']) == (
        dt.datetime.fromisoformat('2019-07-01T09:00:00'),
        dt.datetime.fromisoformat('2019-07-01T07:00:00'),
        120,
    )
    assert (got['time_source'], got['offset_source']) == ('user', 'user')
    assert (got['lat'], got['lon'], got['location_precision']) == (43.123456, 5.654321, 'exact')
    assert got['has_location'] is True
    assert got['altitude_m'] is None  # the file's altitude belonged to the file's position
    assert (got['title'], got['caption']) == ('Harbour', 'First morning')


@pytest.mark.parametrize(
    ('policy', 'place'), [('drop', (None, None)), ('store_coarse', (43.12, 5.65))]
)
def test_the_targets_location_policy_applies_to_a_corrected_position(
    monkeypatch: pytest.MonkeyPatch, policy: str, place: tuple[float | None, float | None]
) -> None:
    got = _copied(_read(monkeypatch, [_capture()], [CORRECTED]), policy)

    assert (got['lat'], got['lon']) == place
    assert got['title'] == 'Harbour'


def test_a_camera_clock_shift_travels_and_keeps_the_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    shift = dt.timedelta(minutes=3, seconds=12)
    moved = _state(
        taken_local=CAMERA_TIME + shift, taken_utc=CAMERA_UTC + shift, time_source='camera_clock'
    )

    got = _copied(_read(monkeypatch, [_capture()], [moved]), 'store')

    assert (got['taken_local'], got['taken_utc']) == (CAMERA_TIME + shift, CAMERA_UTC + shift)
    assert (got['offset_minutes'], got['offset_source'], got['time_source']) == (
        60,
        'exif_offset',
        'camera_clock',
    )
    assert (got['lat'], got['lon'], got['altitude_m']) == (48.0, 11.0, 520.0)


def test_a_title_the_person_cleared_stays_cleared(monkeypatch: pytest.MonkeyPatch) -> None:
    got = _copied(_read(monkeypatch, [_capture()], [_state(title=None)]), 'store')

    assert got['title'] is None


def test_a_photo_with_no_capture_row_gets_one_for_what_the_person_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = dict(CORRECTED, taken_utc=None)

    got = _copied(_read(monkeypatch, [], [state]), 'store')

    assert (got['analyser_id'], got['exif_status']) == (77, 'unknown')
    assert (got['taken_local'], got['offset_minutes'], got['offset_source']) == (
        dt.datetime.fromisoformat('2019-07-01T09:00:00'),
        None,
        'none',
    )
    assert (got['lat'], got['title']) == (43.123456, 'Harbour')


def test_a_photo_with_nothing_set_and_no_capture_row_gets_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty = _state(
        taken_local=None, taken_utc=None, time_source=None, lat=None, lon=None,
        location_source=None, title=None,
    )  # fmt: skip

    assert _read(monkeypatch, [], [empty]).rows['photo_capture'] == []


def test_a_project_source_has_no_photo_state_and_keeps_its_capture_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _read(monkeypatch, [_capture()], []).rows['photo_capture'] == [_capture()]
