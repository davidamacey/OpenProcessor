"""``GET /export/status`` serves ``can_export`` / ``blocking_reasons`` from the
same count of the export's selection and the same message the export route's 422 uses."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.db_session import get_db
from src.domain.item_filter import ItemFilter
from src.domain.list_totals import Total
from src.services.curation import export_readiness
from src.services.curation.export_choice import ExportChoice
from src.services.curation.export_readiness import (
    DETECTORS_OFF_REASON,
    NO_VALIDATED_ITEMS_REASON,
    export_readiness_now,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from typing import Any


@asynccontextmanager
async def _no_tx(_session: Any, _project: Any) -> AsyncIterator[None]:
    yield


@pytest.fixture
def choice(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """The saved training-set choice: none switched off unless a test sets ``return_value``."""
    resolved = AsyncMock(return_value=ExportChoice((), ()))
    monkeypatch.setattr(export_readiness, 'resolve_export_choice', resolved)
    return resolved


@pytest.fixture
def count(monkeypatch: pytest.MonkeyPatch, choice: AsyncMock) -> AsyncMock:
    counted = AsyncMock(return_value=Total.exact(0))
    monkeypatch.setattr(export_readiness, 'count_exportable', counted)
    monkeypatch.setattr(export_readiness, 'project_tx', _no_tx)
    return counted


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, count: AsyncMock) -> TestClient:
    from _curation_app import mount_curation_routers

    from src.routers.curation import router as curation_router

    monkeypatch.setattr(
        'src.services.curation.index_bootstrap.ensure_indexes', AsyncMock(return_value=None)
    )
    monkeypatch.setattr('src.routers.curation.export.current_project_id', lambda: uuid.UUID(int=5))
    monkeypatch.setattr(
        'src.routers.curation.export._resolve_current_export_dir',
        lambda: (_ for _ in ()).throw(FileNotFoundError()),
    )
    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[get_db] = lambda: None  # the count is a fake; it reads no session
    return TestClient(app)


def test_status_blocks_with_the_422_reason_when_nothing_validated(client: TestClient) -> None:
    body = client.get('/curation/projects/default/export/status').json()
    assert body['status'] == 'idle'
    assert body['can_export'] is False
    assert body['blocking_reasons'] == [NO_VALIDATED_ITEMS_REASON]


def test_status_can_export_when_validated_items_exist(client: TestClient, count: AsyncMock) -> None:
    count.return_value = Total.exact(7)
    body = client.get('/curation/projects/default/export/status').json()
    assert body['can_export'] is True
    assert body['blocking_reasons'] == []
    assert (body['n_objects'], body['n_objects_capped']) == (7, False)


def test_status_serves_the_capped_object_count_not_the_last_exports_label_lines(
    client: TestClient, count: AsyncMock
) -> None:
    count.return_value = Total(10_000, capped=True)
    body = client.get('/curation/projects/default/export/status').json()
    assert (body['n_objects'], body['n_objects_capped']) == (10_000, True)
    assert body['object_count'] is None  # no export yet: that field is the last export's


@pytest.mark.asyncio
async def test_a_capped_count_is_exportable_and_the_filter_reaches_the_count(
    count: AsyncMock,
) -> None:
    count.return_value = Total(10_000, capped=True)
    project = uuid.uuid4()
    flt = ItemFilter(class_names=['car'])

    now = await export_readiness_now(AsyncMock(), project, flt)
    assert now.reasons == []
    assert now.objects == Total(10_000, capped=True)
    count.assert_awaited_once()
    assert count.await_args is not None
    assert count.await_args.args[1:] == (project, flt)
    assert count.await_args.kwargs == {'excluded_detector_ids': ()}


@pytest.mark.asyncio
async def test_the_count_uses_the_saved_choice(count: AsyncMock, choice: AsyncMock) -> None:
    choice.return_value = ExportChoice(('yolo11n@2',), (4, 5))
    count.return_value = Total.exact(3)
    now = await export_readiness_now(AsyncMock(), uuid.uuid4())
    assert now.reasons == []
    assert count.await_args is not None
    assert count.await_args.kwargs == {'excluded_detector_ids': (4, 5)}
    choice.assert_awaited_once()
    assert choice.await_args is not None
    assert choice.await_args.args[2] is None  # the saved choice, never a request override


@pytest.mark.asyncio
async def test_a_choice_that_empties_a_cohort_says_so_instead_of_validate_labels(
    count: AsyncMock, choice: AsyncMock
) -> None:
    choice.return_value = ExportChoice(('yolo11n@2',), (4,))
    count.side_effect = [Total.exact(0), Total.exact(1)]  # empty with the choice, not without it
    now = await export_readiness_now(AsyncMock(), uuid.uuid4())
    assert now.reasons == [DETECTORS_OFF_REASON]
    assert count.await_args is not None
    assert count.await_args.kwargs == {'cap': 1, 'excluded_detector_ids': ()}


@pytest.mark.asyncio
async def test_nothing_validated_keeps_the_old_reason_even_with_a_choice(
    count: AsyncMock, choice: AsyncMock
) -> None:
    choice.return_value = ExportChoice(('yolo11n@2',), (4,))
    count.side_effect = [Total.exact(0), Total.exact(0)]
    assert (await export_readiness_now(AsyncMock(), uuid.uuid4())).reasons == [
        NO_VALIDATED_ITEMS_REASON
    ]


@pytest.mark.asyncio
async def test_with_no_choice_an_empty_cohort_is_not_counted_twice(count: AsyncMock) -> None:
    assert (await export_readiness_now(AsyncMock(), uuid.uuid4())).reasons == [
        NO_VALIDATED_ITEMS_REASON
    ]
    count.assert_awaited_once()


@pytest.mark.asyncio
async def test_export_service_refuses_with_the_same_reason(count: AsyncMock) -> None:
    from _export_source_fake import FakeExportSource

    from src.services.curation.export import GenericYoloExportService
    from src.services.curation.export_readiness import NothingToExportError

    source = FakeExportSource()
    service = GenericYoloExportService.__new__(GenericYoloExportService)
    service.source = source
    service.config = type('C', (), {'items_index': 'idx'})()
    with pytest.raises(NothingToExportError) as exc:
        await service.export_dataset(copy_images=False)
    assert str(exc.value) == NO_VALIDATED_ITEMS_REASON
    assert source.filters == [None]
    assert (await export_readiness_now(AsyncMock(), uuid.uuid4())).reasons == [
        NO_VALIDATED_ITEMS_REASON
    ]
