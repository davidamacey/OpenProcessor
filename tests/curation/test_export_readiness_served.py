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
from src.services.curation.export_readiness import (
    NO_VALIDATED_ITEMS_REASON,
    export_blocking_reasons,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from typing import Any


@asynccontextmanager
async def _no_tx(_session: Any, _project: Any) -> AsyncIterator[None]:
    yield


@pytest.fixture
def count(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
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


@pytest.mark.asyncio
async def test_a_capped_count_is_exportable_and_the_filter_reaches_the_count(
    count: AsyncMock,
) -> None:
    count.return_value = Total(10_000, capped=True)
    project = uuid.uuid4()
    flt = ItemFilter(class_names=['car'])

    assert await export_blocking_reasons(AsyncMock(), project, flt) == []
    count.assert_awaited_once()
    assert count.await_args is not None
    assert count.await_args.args[1:] == (project, flt)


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
    assert await export_blocking_reasons(AsyncMock(), uuid.uuid4()) == [NO_VALIDATED_ITEMS_REASON]
