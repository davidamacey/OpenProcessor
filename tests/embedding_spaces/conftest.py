from __future__ import annotations

import pytest
from sqlalchemy.orm import Session

from src.services.embedding_spaces.catalog import sync_catalog
from src.services.models import model_control
from tests.embedding_spaces._seed import shipped_engines


@pytest.fixture
def catalog(pg):
    """The shipped catalog synced into the module's database (idempotent)."""
    with Session(pg.engine('app')) as session:
        sync_catalog(session)


@pytest.fixture(autouse=True)
def frame_engine_serves_every_shipped_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """The server answers READY for each shipped model: registering a space asks it first."""

    async def index(_self: object) -> list[dict[str, str]]:
        return [{'name': n, 'version': '1', 'state': 'READY'} for n in shipped_engines()]

    monkeypatch.setattr(model_control.ModelControlService, 'get_repository_index', index)


__all__ = ['catalog']
