"""Every ingest path carries `capture`, and no coordinate is stored beyond the project's policy (CM-2).

The location canary is a latitude/longitude pair no other test value contains; it may appear only
in the photo's ``photo_capture`` row under `store` (rounded under `store_coarse`, absent under
`drop`) and nowhere else: not on a detection, not in the ingest result, not in a log record.
"""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING, Any

import pytest
from _content_fake import offline_file, offline_files

from curation.ingest_fakes import _jpeg_bytes, _make_service
from src.domain.capture_metadata import CaptureLocation, CaptureMetadata


if TYPE_CHECKING:
    from _record_fake import Record


pytestmark = pytest.mark.usefixtures('offline_photos')

CANARY_LAT, CANARY_LON = 47.123456, 8.987654
META = CaptureMetadata(
    exif_status='ok',
    taken_local='2024-03-05T14:22:11',
    taken_utc='2024-03-05T13:22:11',
    offset_minutes=60,
    time_source='exif_original',
    offset_source='exif_offset',
    camera_make='Acme',
    location=CaptureLocation(CANARY_LAT, CANARY_LON, altitude_m=410.0),
    has_location=True,
)


class _EveryKey(dict):
    """The capture the front answers for every photo of the test."""

    def __init__(self, meta: CaptureMetadata) -> None:
        super().__init__()
        self.meta = meta

    def get(self, _key: Any, _default: Any = None) -> CaptureMetadata:
        return self.meta


def _wire(
    svc: Any, offline_photos: Any, policy: str = 'store', *, meta: CaptureMetadata = META
) -> list[str]:
    """The front answers ``meta`` for every photo; the service has a fixed policy. The returned
    list is the keys of the capture reads, in order."""
    offline_photos.captures = _EveryKey(meta)
    reads: list[str] = []
    real = offline_photos.capture

    async def capture(keys: Any) -> Any:
        reads.extend(keys)
        return await real(keys)

    offline_photos.capture = capture

    async def policy_source() -> str:
        return policy

    svc._location_policy = policy_source
    return reads


def _leaks(value: Any) -> bool:
    text = json.dumps(value, default=str)
    # the canary lat/lon at any precision, as a whole number: not the tail of an unrelated one
    return re.search(r'(?<![\d.])(47\.12|8\.98|8\.99)', text) is not None


@pytest.mark.parametrize(
    'value',
    [{'ms': 18.987}, {'score': 0.998}, {'t': 147.1234}, {'text': 'took 18.987 ms'}, {'n': 8}],
)
def test_the_leak_check_ignores_unrelated_numbers(value: Any) -> None:
    assert not _leaks(value)


@pytest.mark.parametrize(
    'value',
    [
        {'lat': 47.123456},
        {'a': {'b': [8.987654]}},
        {'lat': 47.12},
        {'lon': 8.99},
        {'text': '47.123456,8.987654'},
        {'text': 'at 47.12 / 8.99'},
        {'lat': '47.1235'},
    ],
)
def test_the_leak_check_catches_the_coordinates_in_any_field(value: Any) -> None:
    assert _leaks(value)


@pytest.mark.asyncio
async def test_an_upload_ingest_stores_capture_on_the_photo(
    offline_photos: Any, record_rows: Record
) -> None:
    svc, _os, _ = _make_service()
    _wire(svc, offline_photos)
    result = await svc.ingest_one(offline_file(_jpeg_bytes(seed=1)), '/tmp/a.jpg')
    assert result.status == 'success'

    [capture] = record_rows.captures
    assert (capture['lat'], capture['lon']) == (CANARY_LAT, CANARY_LON)
    assert capture['taken_local'].isoformat() == '2024-03-05T14:22:11'
    assert capture['taken_utc'].isoformat() == '2024-03-05T13:22:11'
    assert capture['camera_make'] == 'Acme'
    assert capture['has_location'] is True
    assert capture['photo_key'] == record_rows.photo_keys[result.image_id]
    assert not _leaks(record_rows.detections)
    assert not _leaks(result.model_dump())


@pytest.mark.asyncio
async def test_the_batch_path_used_by_directory_and_bulk_ingest_carries_capture(
    offline_photos: Any, record_rows: Record
) -> None:
    svc, _os, _ = _make_service()
    _wire(svc, offline_photos)
    images = [_jpeg_bytes(seed=10 + s) for s in range(3)]
    batch = await svc.ingest_batch(offline_files(images), [f'/tmp/b{s}.jpg' for s in range(3)])

    assert [r.status for r in batch.results] == ['success'] * 3
    assert len(record_rows.photos) == 3
    assert sorted(c['photo_key'] for c in record_rows.captures) == sorted(
        record_rows.photo_keys.values()
    )
    assert all(c['taken_utc'].isoformat() == '2024-03-05T13:22:11' for c in record_rows.captures)
    assert not _leaks(record_rows.detections)


@pytest.mark.asyncio
async def test_a_duplicate_is_not_read_again(offline_photos: Any, record_rows: Record) -> None:
    svc, _os, _ = _make_service()
    calls = _wire(svc, offline_photos)
    data = _jpeg_bytes(seed=30)
    await svc.ingest_one(offline_file(data), '/tmp/a.jpg')
    second = await svc.ingest_one(offline_file(data), '/tmp/b.jpg')
    assert second.status == 'duplicate'
    assert len(calls) == 1
    assert len(record_rows.photos) == 1
    assert len(record_rows.captures) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('policy', 'expected'),
    [
        ('store', (CANARY_LAT, CANARY_LON)),
        ('store_coarse', (47.12, 8.99)),
        ('drop', (None, None)),
    ],
)
async def test_the_policy_decides_what_reaches_the_photo_capture_row(
    policy: str,
    expected: tuple[float | None, float | None],
    offline_photos: Any,
    record_rows: Record,
) -> None:
    svc, _os, _ = _make_service()
    _wire(svc, offline_photos, policy)
    await svc.ingest_one(offline_file(_jpeg_bytes(seed=40)), '/tmp/a.jpg')

    [capture] = record_rows.captures
    assert (capture['lat'], capture['lon']) == expected
    assert capture['has_location'] is True
    if policy != 'store':
        assert capture['altitude_m'] is None
    assert not _leaks(record_rows.detections)


@pytest.mark.asyncio
async def test_without_a_policy_source_no_coordinate_is_stored(
    offline_photos: Any, record_rows: Record
) -> None:
    svc, _os, _ = _make_service()
    calls = _wire(svc, offline_photos)
    svc._location_policy = None
    await svc.ingest_one(offline_file(_jpeg_bytes(seed=50)), '/tmp/a.jpg')
    assert calls
    [capture] = record_rows.captures
    assert (capture['lat'], capture['lon'], capture['altitude_m']) == (None, None, None)


@pytest.mark.asyncio
async def test_without_a_reader_the_capture_is_unknown_and_unstamped(record_rows: Record) -> None:
    svc, _os, _ = _make_service()
    await svc.ingest_one(offline_file(_jpeg_bytes(seed=60)), '/tmp/a.jpg')
    assert record_rows.captures == []
    [entry] = [e for e in record_rows.ledger if e.kind == 'capture_parser']
    assert (entry.state, entry.reason) == ('failed', 'unavailable')


@pytest.mark.asyncio
async def test_no_log_record_carries_a_coordinate(
    caplog: pytest.LogCaptureFixture, offline_photos: Any
) -> None:
    caplog.set_level(logging.DEBUG)
    svc, _, _ = _make_service()
    _wire(svc, offline_photos)
    await svc.ingest_one(offline_file(_jpeg_bytes(seed=70)), '/tmp/a.jpg')
    assert not _leaks(caplog.text)
