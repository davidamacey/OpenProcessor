"""Fixtures for the curation train router tests: an app with fake run and item-count seams.

The database-backed run service (start, status, queue) and the broker probe are replaced by the
recording fakes of ``train_fake``; their real behaviour is tested against PostgreSQL in
``tests/training``."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
from _train_run_fakes import install_run_fakes
from fastapi import FastAPI
from fastapi.testclient import TestClient


if TYPE_CHECKING:
    from types import SimpleNamespace


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def train_fake(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The run service and the broker probe, replaced; ``started`` records every queued run."""
    return install_run_fakes(monkeypatch)


@pytest.fixture
def app_client(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    train_fake: SimpleNamespace,
):
    """Build a minimal FastAPI app with just the train router."""
    from curation._promote_start_fake import no_database

    no_database(monkeypatch)

    async def _no_promote(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr('src.routers.curation.train.runs.promote_job.latest_for_run', _no_promote)
    monkeypatch.setattr('src.routers.curation.train.runs.current_project_id', uuid.uuid4)

    # The preflight asks the database whether gpu-arbiter-worker is alive; these tests have none.
    # A test that cares overrides it.
    monkeypatch.setattr(
        'src.services.training.preflight_run.arbiter_consumer_live', AsyncMock(return_value=True)
    )

    from src.routers.curation.train import router as curation_train_router

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_train_router)

    from src.core.db_session import get_db

    async def no_session():
        yield None

    app.dependency_overrides[get_db] = no_session

    with TestClient(app) as client:
        yield client
