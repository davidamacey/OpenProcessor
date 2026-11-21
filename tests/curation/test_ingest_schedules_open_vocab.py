"""The tails of ``ingest_one`` and ``ingest_batch`` hand the stored photos to the open-vocabulary pass."""

from __future__ import annotations

from typing import Any

import pytest

from src.services.curation import ingest
from src.services.curation.ingest import CurationIngestService
from src.services.curation.ingest_models import BatchIngestResult, IngestResult, IngestSummary


def _service() -> CurationIngestService:
    return object.__new__(CurationIngestService)


@pytest.fixture
def scheduled(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    calls: list[list[str]] = []

    async def schedule(image_ids: list[str]) -> bool:
        calls.append(list(image_ids))
        return True

    monkeypatch.setattr(ingest, 'schedule_open_vocab_after_ingest', schedule)
    return calls


@pytest.mark.asyncio
async def test_ingest_one_schedules_a_stored_photo(
    scheduled: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def photos(_self: Any, _jobs: Any) -> list[IngestResult]:
        return [IngestResult(status='success', image_id='a' * 32)]

    monkeypatch.setattr(CurationIngestService, 'ingest_photos', photos)
    await _service().ingest_one(object(), 'x.jpg')  # type: ignore[arg-type]
    assert scheduled == [['a' * 32]]


@pytest.mark.asyncio
async def test_ingest_one_schedules_nothing_for_a_duplicate(
    scheduled: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def photos(_self: Any, _jobs: Any) -> list[IngestResult]:
        return [IngestResult(status='duplicate', image_id='a' * 32)]

    monkeypatch.setattr(CurationIngestService, 'ingest_photos', photos)
    await _service().ingest_one(object(), 'x.jpg')  # type: ignore[arg-type]
    assert scheduled == []


@pytest.mark.asyncio
async def test_ingest_batch_schedules_each_stored_photo_once(
    scheduled: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    results = [
        IngestResult(status='success', image_id='b' * 32),
        IngestResult(status='success', image_id='a' * 32),
        IngestResult(status='duplicate', image_id='c' * 32),
        IngestResult(status='failed', image_id=''),
    ]

    async def batch(*_a: Any, **_k: Any) -> BatchIngestResult:
        return BatchIngestResult(status='partial', summary=IngestSummary(total=4), results=results)

    from src.services.curation import ingest_batch

    monkeypatch.setattr(ingest_batch, 'run_ingest_batch', batch)
    await _service().ingest_batch([], [])
    assert scheduled == [['a' * 32, 'b' * 32]]
