"""``/ingest/image`` and ``/ingest/batch`` take their photos by key: one ``fingerprint`` call of
the front over the servable paths, no photo bytes read in Python."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from fastapi import HTTPException

from curation.ingest_fakes import _jpeg_bytes, _make_service
from src.core.exceptions import EngineUnavailableError
from src.routers.curation import ingest as route


if TYPE_CHECKING:
    from _content_fake import PhotoFront


@pytest.fixture
def world(photo_front: PhotoFront, monkeypatch: pytest.MonkeyPatch) -> Any:
    svc, _ = _make_service()

    async def service(_registry: Any, *, stages: Any = None) -> Any:
        return svc

    monkeypatch.setattr(route, 'get_ingest_service', service)
    return SimpleNamespace(front=photo_front, registry=cast('Any', SimpleNamespace()))


def _fingerprint_calls(front: PhotoFront) -> list[list[str]]:
    return [keys for call, keys in front.calls if call == 'fingerprint']


@pytest.mark.asyncio
async def test_a_batch_of_a_good_a_foreign_and_a_missing_path_is_one_fingerprint_call(
    world: Any,
) -> None:
    good = world.front.put('good.jpg', _jpeg_bytes(seed=1))
    missing = str(world.front.root / 'missing.jpg')
    body = route.IngestBatchRequest(
        items=[
            route.IngestBatchItem(path=good),
            route.IngestBatchItem(path='/etc/hostname'),
            route.IngestBatchItem(path=missing),
        ]
    )
    answer = await route.curation_ingest_batch(body, world.registry)

    assert [(r.image_path, r.status) for r in answer.results] == [
        ('/etc/hostname', 'failed'),
        (missing, 'failed'),
        (good, 'success'),
    ]
    assert [r.error_kind for r in answer.results[:2]] == ['unservable_path', 'decode_failed']
    assert missing in cast('str', answer.results[1].error)
    assert len(_fingerprint_calls(world.front)) == 1
    assert len(_fingerprint_calls(world.front)[0]) == 2  # the foreign path never leaves Python
    assert (answer.summary.successful, answer.summary.failed) == (1, 2)


@pytest.mark.asyncio
async def test_a_file_erased_from_its_source_folder_stays_a_duplicate_and_is_not_ingested(
    world: Any, record_rows: Any
) -> None:
    from src.domain.content_ref import ContentRef

    data = _jpeg_bytes(seed=5)
    path = world.front.put('erased.jpg', data)
    record_rows.erased_shas.add(ContentRef.of_bytes(data).sha256)
    answer = await route.curation_ingest_batch(
        route.IngestBatchRequest(items=[route.IngestBatchItem(path=path)]), world.registry
    )
    [only] = answer.results
    assert (only.image_path, only.status) == (path, 'duplicate')
    assert record_rows.photos == {}


@pytest.mark.asyncio
async def test_a_single_image_that_cannot_be_read_is_a_404_naming_the_path(world: Any) -> None:
    missing = str(world.front.root / 'gone.jpg')
    with pytest.raises(HTTPException) as caught:
        await route.curation_ingest_image(route.IngestImageRequest(path=missing), world.registry)
    assert caught.value.status_code == 404
    assert caught.value.detail.startswith(f'cannot read {missing}: ')


@pytest.mark.asyncio
async def test_a_single_image_is_ingested_by_its_file(world: Any) -> None:
    path = world.front.put('one.jpg', _jpeg_bytes(seed=2))
    answer = await route.curation_ingest_image(route.IngestImageRequest(path=path), world.registry)
    assert answer.status == 'success'
    assert len(_fingerprint_calls(world.front)) == 1


@pytest.mark.asyncio
async def test_an_unreachable_front_is_a_retryable_503_not_a_failed_photo(
    world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.clients import photo_path_errors

    async def down(_keys: Any) -> Any:
        raise photo_path_errors.PhotoPathUnavailableError('connection refused')

    monkeypatch.setattr(world.front, 'fingerprint', down)
    path = world.front.put('x.jpg', _jpeg_bytes(seed=3))
    with pytest.raises(EngineUnavailableError):
        await route.curation_ingest_image(route.IngestImageRequest(path=path), world.registry)
