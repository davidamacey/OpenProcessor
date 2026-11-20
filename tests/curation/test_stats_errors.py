"""The stats routes map the services' typed failures: an unbuildable item filter is a 400."""

from __future__ import annotations

import contextlib
import uuid
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.db_session import get_db


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


@contextlib.asynccontextmanager
async def _no_tx(*_a: object) -> AsyncIterator[None]:
    yield None


async def _no_session() -> AsyncIterator[None]:
    yield None


pytest_plugins = ['_records_world']

BASE = '/curation/projects/default'


def _client() -> TestClient:
    from _curation_app import mount_curation_routers

    from src.routers.curation import router as curation_router

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[get_db] = _no_session
    return TestClient(app)


@pytest.mark.parametrize('path', ['/stats/classes', '/stats/dataset'])
def test_an_unbuildable_filter_is_a_400(path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('src.config.project_context.current_project_id', lambda: uuid.uuid4())
    monkeypatch.setattr('src.services.curation.stats_dataset.project_tx', _no_tx)
    monkeypatch.setattr('src.services.curation.stats_classes.project_tx', _no_tx)
    monkeypatch.setattr(
        'src.services.curation.stats_classes.current_project_id', lambda: uuid.uuid4()
    )
    r = _client().get(BASE + path, params={'min_area': 0.9, 'max_area': 0.1})
    assert r.status_code == 400, r.text


async def _no_repository() -> list[dict[str, Any]]:
    return []


@pytest.mark.asyncio
async def test_dataset_stats_unbuildable_filter_raises_value_error_before_any_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr('src.config.project_context.current_project_id', lambda: uuid.uuid4())
    monkeypatch.setattr('src.services.curation.stats_dataset.project_tx', _no_tx)
    monkeypatch.setattr('src.services.curation.stats_classes.project_tx', _no_tx)
    from src.domain.item_filter import ItemFilter
    from src.services.curation.stats_dataset import build_dataset_stats

    with pytest.raises(ValueError, match='min_area'):
        await build_dataset_stats(
            ItemFilter(min_area=0.9, max_area=0.1),
            cast('AsyncSession', None),
            repository_index=_no_repository,
        )
