"""The capture step of source_backfill for upgraded projects (CM-3)."""

from __future__ import annotations

from typing import Any, cast

import pytest

from curation.capture_backfill_fakes import BackfillCtx, FakeBackfillOpenSearch, bind_backfill
from src.clients.photo_path import PhotoPathError, file_key
from src.domain.capture_metadata import CaptureLocation, CaptureMetadata
from src.services.source_backfill import job
from src.services.source_backfill.capture import CaptureOutageError
from src.tasks.runtime.context import JobResult


def _doc(**fields: Any) -> CaptureMetadata:
    return CaptureMetadata(exif_status='absent', **fields)


def _gps_doc() -> CaptureMetadata:
    return CaptureMetadata(
        exif_status='ok',
        taken_local='2024-03-05T14:22:11',
        taken_utc='2024-03-05T13:22:11',
        offset_minutes=60,
        time_source='exif_original',
        offset_source='exif_offset',
        location=CaptureLocation(47.5, 8.25),
        has_location=True,
    )


def _image(front: Any, name: str) -> tuple[str, dict[str, Any]]:
    path = front.put(name, b'x')
    return file_key(path), {'image_id': name, 'image_path': path}


@pytest.mark.asyncio
async def test_an_upgraded_project_gets_capture_on_images_and_items_and_a_rerun_writes_nothing(
    photo_front: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    bind_backfill(monkeypatch, 'store')
    key_a, doc_a = _image(photo_front, 'a')
    key_b, doc_b = _image(photo_front, 'b')
    key_c, doc_c = _image(photo_front, 'c')
    photo_front.captures[key_a] = _gps_doc()
    photo_front.captures[key_b] = _doc()
    photo_front.captures[key_c] = PhotoPathError(key_c, 'not_found', 'no such file')
    images = {'a': doc_a, 'b': doc_b, 'c': doc_c}
    items: dict[str, dict[str, Any]] = {
        'ia': {'image_id': 'a'},
        'ib': {'image_id': 'b'},
        'ic': {'image_id': 'c'},
    }
    client = FakeBackfillOpenSearch(images, items)

    first = await job.run(BackfillCtx(client, ['capture']))

    assert isinstance(first, JobResult)
    assert first.result is not None
    assert first.result['capture_recorded'] == 2
    assert first.result['capture_missing'] == 1
    assert images['a']['capture']['location'] == {'lat': 47.5, 'lon': 8.25}
    assert images['a']['capture']['taken_utc'] == '2024-03-05T13:22:11'
    assert images['b']['capture']['exif_status'] == 'absent'
    assert 'capture' not in images['c']
    assert items['ia']['capture_taken_utc'] == '2024-03-05T13:22:11'
    assert 'capture_taken_utc' not in items['ib']

    bulks = client.bulk_calls
    second = await job.run(BackfillCtx(client, ['capture']))
    assert isinstance(second, JobResult)
    assert second.result is not None
    assert second.result['capture_recorded'] == 0
    assert second.result['capture_already'] == 2
    assert client.bulk_calls == bulks


@pytest.mark.asyncio
async def test_a_drop_project_backfills_capture_without_any_coordinate(
    photo_front: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    bind_backfill(monkeypatch, 'drop')
    key, doc = _image(photo_front, 'a')
    photo_front.captures[key] = CaptureMetadata(
        exif_status='ok',
        camera_make='Acme',
        location=CaptureLocation(47.5, 8.25),
        has_location=True,
    )
    images = {'a': doc}
    await job.run(BackfillCtx(FakeBackfillOpenSearch(images, {}), ['capture']))

    cap = images['a']['capture']
    assert cap['camera_make'] == 'Acme'
    assert cap['has_location'] is True
    assert 'location' not in cap


@pytest.mark.asyncio
async def test_an_image_whose_ingest_read_failed_is_read_again(
    photo_front: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    bind_backfill(monkeypatch, 'store')
    key, doc = _image(photo_front, 'a')
    photo_front.captures[key] = _doc(camera_make='Acme')
    images = {'a': {**doc, 'capture': {'exif_status': 'unknown'}}}
    await job.run(BackfillCtx(FakeBackfillOpenSearch(images, {}), ['capture']))
    assert images['a']['capture']['camera_make'] == 'Acme'
    assert images['a']['capture']['parser'] == 'capture@1'


@pytest.mark.asyncio
async def test_a_page_of_600_images_is_two_capture_calls_of_512_and_88_keys(
    photo_front: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    bind_backfill(monkeypatch, 'store')
    images: dict[str, dict[str, Any]] = {}
    for n in range(600):
        key, doc = _image(photo_front, f'i{n:03}')
        photo_front.captures[key] = _doc(camera_make='Acme')
        images[doc['image_id']] = doc
    # a page of 600: the fake search serves `size` hits, so ask the step for them in one page
    from src.services.source_backfill import capture

    counts = await capture.record_captures(
        FakeBackfillOpenSearch(images, {}),
        'store',
        [(i, d['image_path'], False) for i, d in images.items()],
    )

    assert [(call, len(keys)) for call, keys in photo_front.calls] == [
        ('capture', 512),
        ('capture', 88),
    ]
    assert counts.recorded == 600


@pytest.mark.asyncio
async def test_consecutive_outage_items_stop_the_step_instead_of_stamping_images_unknown(
    photo_front: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    bind_backfill(monkeypatch, 'store')
    images: dict[str, dict[str, Any]] = {}
    for n in range(5):
        key, doc = _image(photo_front, f'p{n}')
        photo_front.captures[key] = PhotoPathError(
            key, 'failed', 'unavailable' if n % 2 else 'busy'
        )
        images[doc['image_id']] = doc
    with pytest.raises(CaptureOutageError):
        await job.run(BackfillCtx(FakeBackfillOpenSearch(images, {}), ['capture']))
    assert all('capture' not in doc for doc in images.values())


@pytest.mark.asyncio
async def test_an_outage_item_between_good_ones_is_counted_and_does_not_stop_the_step(
    photo_front: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    bind_backfill(monkeypatch, 'store')
    images: dict[str, dict[str, Any]] = {}
    for n in range(4):
        key, doc = _image(photo_front, f'p{n}')
        photo_front.captures[key] = (
            PhotoPathError(key, 'failed', 'busy') if n % 2 else _doc(camera_make='Acme')
        )
        images[doc['image_id']] = doc
    result = await job.run(BackfillCtx(FakeBackfillOpenSearch(images, {}), ['capture']))
    assert isinstance(result, JobResult)
    assert result.result is not None
    assert (result.result['capture_recorded'], result.result['capture_unreadable']) == (2, 2)


@pytest.mark.asyncio
async def test_the_start_route_passes_the_chosen_steps_as_job_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uuid
    from types import SimpleNamespace

    from src.routers.curation import source_backfill as route
    from src.schemas.curation.source_backfill import SourceBackfillRequest

    seen: list[dict[str, Any]] = []

    async def start_job(
        _session: Any, _kind: str, _project: Any, *, params: dict[str, Any], **_kw: Any
    ) -> Any:
        seen.append(params)
        return SimpleNamespace(job=SimpleNamespace(id=uuid.uuid4()))

    monkeypatch.setattr(route, 'start_job', start_job)
    monkeypatch.setattr(route, 'current_project_id', uuid.uuid4)
    await route.start_source_backfill(cast('Any', None), None)
    await route.start_source_backfill(
        cast('Any', None), SourceBackfillRequest(steps=['location_purge'])
    )
    assert seen == [{}, {'steps': ['location_purge']}]
    with pytest.raises(ValueError, match='steps'):
        SourceBackfillRequest(steps=['frobnicate'])
