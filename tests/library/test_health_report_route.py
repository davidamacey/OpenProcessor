"""The health report route reads `closed` and the page query together: "show all" must not be a 422."""

from __future__ import annotations

from typing import Any

import pytest
from _curation_app import mount_curation_routers
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.db_session import get_db
from src.routers.curation import library_running
from src.schemas.curation.library_organise import sample
from src.schemas.curation.library_running import HealthReport
from src.services.library import health_report
from src.services.library.scope import require_library


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    got: dict[str, Any] = {}

    async def read_report(_s: Any, _p: Any, **kw: Any) -> HealthReport:
        got.update(kw)
        return HealthReport.model_validate(sample(HealthReport))

    async def no_session() -> Any:
        yield None

    monkeypatch.setattr(health_report, 'read_report', read_report)
    monkeypatch.setattr(library_running, 'current_project_id', lambda: 1)
    got['_app'] = app = FastAPI()
    mount_curation_routers(app, library_running.router)
    app.dependency_overrides[get_db] = no_session
    app.dependency_overrides[require_library] = lambda: None
    return got


@pytest.mark.parametrize(
    ('query', 'everything'),
    [('', False), ('?closed=true&limit=50', True), ('?closed=false&limit=50', False)],
)
def test_closed_and_the_page_query_are_accepted_together(
    seen: dict[str, Any], query: str, everything: bool
) -> None:
    client = TestClient(seen['_app'])
    r = client.get(f'/curation/projects/default/library/health_report{query}')
    assert r.status_code == 200, r.text
    assert seen['everything'] is everything
