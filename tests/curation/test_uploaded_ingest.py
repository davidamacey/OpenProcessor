"""The flow behind ``POST /internal/ingest/v1/uploaded``: the request's rules, keep, ingest, merge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.clients.photo_path import KeptFile, PhotoPathError, PhotoPathUnavailableError
from src.core.exceptions import EngineUnavailableError
from src.schemas.curation.internal_ingest import UploadedRequest
from src.services.curation import uploaded_ingest
from src.services.curation.ingest_models import BatchIngestResult, IngestResult, IngestSummary
from src.services.curation.uploaded_ingest import ingest_uploaded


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
        state['ingested'].append(list(files))
        results = [
            IngestResult(status='success' if i == 0 else 'duplicate', image_path=p)
            for i, p in enumerate(kw['image_paths'])
        ]
        summary = IngestSummary(successful=1, duplicates=len(results) - 1)
        return BatchIngestResult(status='success', summary=summary, results=results)

    async def service(_o: Any, _r: Any) -> object:
        return object()

    monkeypatch.setattr(uploaded_ingest.photo_path, 'get_photo_path_client', Client)
    monkeypatch.setattr(uploaded_ingest.photo_path, 'key_path', lambda k: Path('/s') / k)
    monkeypatch.setattr(uploaded_ingest, 'ingest_landed', ingest_landed)
    monkeypatch.setattr(uploaded_ingest, 'get_ingest_service', service)
    return state


@pytest.mark.asyncio
async def test_two_equal_photos_in_one_request_go_to_the_flow_as_one_kept_file(
    fakes: dict[str, Any],
) -> None:
    same = [photo(0, 'a', ident='one.jpg'), photo(1, 'a', ident='two.jpg')]
    result = await ingest_uploaded(request(*same), opensearch=None, registry=None)

    (files,) = fakes['ingested']
    assert files[0].key == files[1].key
    assert [r.status for r in result.results] == ['success', 'duplicate']
    assert (result.summary.successful, result.summary.duplicates) == (1, 1)


@pytest.mark.asyncio
async def test_results_are_in_request_order_and_the_totals_count_the_unkept_photos(
    fakes: dict[str, Any],
) -> None:
    photos = [photo(0, 'a'), photo(1, 'b'), photo(2, 'c')]
    fakes['keep_errors'] = {photos[0]['key']}
    result = await ingest_uploaded(request(*photos), opensearch=None, registry=None)

    assert [r.status for r in result.results] == ['failed', 'success', 'duplicate']
    assert result.results[0].source_identifier == 'IMG_0.jpg'
    assert result.summary.failed == 1
    assert result.status == 'partial'


@pytest.mark.asyncio
async def test_an_unreachable_front_raises_the_retryable_error(fakes: dict[str, Any]) -> None:
    fakes['down'] = True
    with pytest.raises(EngineUnavailableError):
        await ingest_uploaded(request(photo(0, 'a')), opensearch=None, registry=None)
    assert fakes['ingested'] == []
