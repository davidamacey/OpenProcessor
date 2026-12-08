"""The flow behind ``POST /internal/ingest/v1/uploaded``: the request's rules, keep, ingest, merge."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.clients import photo_path_keys
from src.clients.photo_path import KeptFile
from src.clients.photo_path_errors import PhotoPathError, PhotoPathUnavailableError
from src.core.exceptions import EngineUnavailableError
from src.schemas.curation.internal_ingest import UploadedRequest
from src.services.curation import uploaded_ingest
from src.services.curation.ingest_models import BatchIngestResult, IngestResult, IngestSummary
from src.services.curation.uploaded_ingest import ingest_uploaded


REAL_KEY_PATH = photo_path_keys.key_path


def photo(index: int, sha: str, project: int = 12, ident: str | None = None) -> dict[str, Any]:
    return {
        'index': index,
        'key': f'landing/{project}/{sha * 64}.u1.{index}',
        'identifier': ident or f'IMG_{index}.jpg',
        'extension': '.jpg',
        'size': 10,
        'imohash': sha * 32,
        'sha256': sha * 64,
    }


def request(*photos: dict[str, Any], project: int = 12) -> UploadedRequest:
    return UploadedRequest.model_validate({'project_key': project, 'photos': list(photos)})


class TestRequestRules:
    def test_photos_must_come_in_index_order_from_zero(self) -> None:
        with pytest.raises(ValidationError, match='index order'):
            request(photo(1, 'a'))

    def test_a_landing_key_of_another_project_is_refused(self) -> None:
        with pytest.raises(ValidationError, match='landing key of project 12'):
            request(photo(0, 'a', project=13))

    @pytest.mark.parametrize('field', ['imohash', 'sha256'])
    def test_a_hash_that_is_not_lower_case_hex_of_its_length_is_refused(self, field: str) -> None:
        bad = photo(0, 'a')
        bad[field] = 'A' * len(bad[field])
        with pytest.raises(ValidationError):
            request(bad)

    def test_an_empty_request_and_an_oversized_one_are_refused(self) -> None:
        with pytest.raises(ValidationError):
            request()
        with pytest.raises(ValidationError):
            request(*[photo(i, 'a') for i in range(513)])


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {'keep_errors': set(), 'ingested': [], 'down': False}

    class Client:
        async def keep(self, _project: int, keys: list[str]) -> list[Any]:
            if state['down']:
                raise PhotoPathUnavailableError('down')
            return [
                PhotoPathError(k, 'conflict', 'size changed')
                if k in state['keep_errors']
                else KeptFile(f'store/projects/12/originals/{k[11:13]}/{k[11:75]}', 10, True)
                for k in keys
            ]

    async def ingest_landed(_service: Any, files: Any, **kw: Any) -> BatchIngestResult:
        """The flow's side: a file whose key it has already seen in this call is a duplicate. Each
        result names the identifier it was given, so the merge is what a test can check."""
        state['ingested'].append(list(files))
        seen: set[str] = set()
        results = []
        for file, path, identifier in zip(files, kw['image_paths'], kw['identifiers'], strict=True):
            results.append(
                IngestResult(
                    status='duplicate' if file.key in seen else 'success',
                    image_path=path,
                    source_identifier=identifier,
                )
            )
            seen.add(file.key)
        summary = IngestSummary(
            successful=sum(r.status == 'success' for r in results),
            duplicates=sum(r.status == 'duplicate' for r in results),
        )
        return BatchIngestResult(status='success', summary=summary, results=results)

    async def service(_r: Any, _recipe: Any = None) -> object:
        return object()

    async def reserve(_project: Any, _incoming: int) -> None:
        return None  # the quota is tests/auth/test_quota.py's

    monkeypatch.setattr(uploaded_ingest.quota, 'precheck_project', reserve)
    monkeypatch.setattr(uploaded_ingest, 'current_project_id', uuid.uuid4)
    monkeypatch.setattr(uploaded_ingest.photo_path, 'get_photo_path_client', Client)
    monkeypatch.setattr(uploaded_ingest.photo_path_keys, 'key_path', lambda k: Path('/s') / k)
    monkeypatch.setattr(uploaded_ingest, 'ingest_landed', ingest_landed)
    monkeypatch.setattr(uploaded_ingest, 'get_ingest_service', service)
    return state


@pytest.mark.asyncio
async def test_equal_photos_are_all_sent_to_the_flow_and_each_gets_its_own_result(
    fakes: dict[str, Any],
) -> None:
    """Three photos, the first not kept, the other two with the same bytes: the flow gets the two
    kept files (both with the one kept key), and each request photo gets the result of its own
    file, in request order, with the duplicate counted once."""
    photos = [
        photo(0, 'c', ident='lost.jpg'),
        photo(1, 'a', ident='one.jpg'),
        photo(2, 'a', ident='two.jpg'),
    ]
    fakes['keep_errors'] = {photos[0]['key']}
    result = await ingest_uploaded(request(*photos), registry=None)

    (files,) = fakes['ingested']
    assert len(files) == 2
    assert files[0].key == files[1].key
    assert [(r.source_identifier, r.status) for r in result.results] == [
        ('lost.jpg', 'failed'),
        ('one.jpg', 'success'),
        ('two.jpg', 'duplicate'),
    ]
    assert (result.summary.successful, result.summary.duplicates, result.summary.failed) == (
        1,
        1,
        1,
    )


@pytest.mark.asyncio
async def test_results_are_in_request_order_and_the_totals_count_the_unkept_photos(
    fakes: dict[str, Any],
) -> None:
    photos = [photo(0, 'a'), photo(1, 'b'), photo(2, 'c')]
    fakes['keep_errors'] = {photos[0]['key']}
    result = await ingest_uploaded(request(*photos), registry=None)

    assert [(r.source_identifier, r.status) for r in result.results] == [
        ('IMG_0.jpg', 'failed'),
        ('IMG_1.jpg', 'success'),
        ('IMG_2.jpg', 'success'),
    ]
    assert result.summary.failed == 1
    assert result.status == 'partial'


@pytest.mark.asyncio
async def test_an_unreachable_front_raises_the_retryable_error(fakes: dict[str, Any]) -> None:
    fakes['down'] = True
    with pytest.raises(EngineUnavailableError):
        await ingest_uploaded(request(photo(0, 'a')), registry=None)
    assert fakes['ingested'] == []


@pytest.mark.asyncio
async def test_a_given_service_factory_builds_the_service_and_the_apps_is_never_asked(
    fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker has no app, so ``get_ingest_service`` refuses there with 503 ("PE encoder not
    initialized"); a caller that runs in a worker hands its own factory."""

    async def apps_service(_r: Any, _recipe: Any = None) -> object:
        raise AssertionError('the app has no encoder in a worker')

    built = object()
    asked: list[object] = []

    async def own_service() -> Any:
        return built

    async def ingest_landed(service: Any, files: Any, **kw: Any) -> BatchIngestResult:
        asked.append(service)
        results = [IngestResult(status='success', image_path=p) for p in kw['image_paths']]
        return BatchIngestResult(
            status='success', summary=IngestSummary(successful=len(results)), results=results
        )

    monkeypatch.setattr(uploaded_ingest, 'get_ingest_service', apps_service)
    monkeypatch.setattr(uploaded_ingest, 'ingest_landed', ingest_landed)
    result = await ingest_uploaded(
        request(photo(0, 'a')), registry=None, service_factory=own_service
    )
    assert asked == [built]
    assert [r.status for r in result.results] == ['success']


@pytest.mark.asyncio
async def test_with_the_store_on_a_bucket_a_kept_photo_is_ingested_under_its_key(
    fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bucket store has no local path for a kept photo: the flow is handed the stored key as the
    photo's name instead of failing the whole upload (500) on the path lookup."""
    monkeypatch.setattr(uploaded_ingest.photo_path_keys, 'key_path', REAL_KEY_PATH)
    monkeypatch.setenv('OP_STORAGE_URL', 's3://op-store-test')
    result = await ingest_uploaded(request(photo(0, 'a')), registry=None)

    (files,) = fakes['ingested']
    assert [r.status for r in result.results] == ['success']
    assert result.results[0].image_path == files[0].key
    assert files[0].key.startswith('store/projects/12/originals/aa/')


@pytest.mark.asyncio
async def test_a_kept_video_is_registered_as_an_item_and_never_reaches_the_photo_flow(
    fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A photo, a video and a photo: the flow gets the two photos only, the video is registered, and each
    request photo gets its own result in request order with the totals counting all three."""
    registered: list[Any] = []

    async def register(videos: list[Any], *, source: str) -> list[IngestResult]:
        registered.extend(videos)
        return [
            IngestResult(status='success', image_id='f' * 32, source_identifier=v.identifier)
            for v in videos
        ]

    monkeypatch.setattr(uploaded_ingest, 'register_landed_videos', register)
    clip = {**photo(1, 'b', ident='clip.mov'), 'extension': '.mov'}

    got = await ingest_uploaded(
        request(photo(0, 'a', ident='one.jpg'), clip, photo(2, 'c', ident='two.jpg')), registry=None
    )

    assert [len(files) for files in fakes['ingested']] == [2], (
        'the video is not given to the photo flow'
    )
    assert [r.source_identifier for r in got.results] == ['one.jpg', 'clip.mov', 'two.jpg']
    assert [r.image_id for r in got.results][1] == 'f' * 32
    assert [v.identifier for v in registered] == ['clip.mov']
    assert got.summary.successful == 3
