"""``GET /pipeline/auto_label/plan``: the count a person sees before starting a run is the server's,
taken from the selection and cap the run itself takes."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.services.curation.autolabel import selection


URL = '/curation/projects/default/pipeline/auto_label/plan'


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    from _curation_app import mount_curation_routers

    from src.routers.curation import router as curation_router

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    with TestClient(app) as c:
        yield c


def test_the_plan_is_served_from_the_run_selection(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[dict[str, Any]] = []

    async def plan(**kwargs: Any) -> selection.VlmPlan:
        asked.append(kwargs)
        return selection.VlmPlan(scope='all', selected=1513, cap=None, empty_reason=None)

    monkeypatch.setattr(selection, 'plan_vlm_stage', plan)
    body = client.get(URL, params={'max_vlm_crops': 100, 'class_id': 3}).json()
    assert body == {'scope': 'all', 'selected': 1513, 'cap': None, 'empty_reason': None}
    assert (asked[0]['max_vlm_crops'], asked[0]['class_id'], asked[0]['scope_override']) == (
        100,
        3,
        None,
    )


def test_an_empty_plan_says_why(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    async def plan(**_: Any) -> selection.VlmPlan:
        return selection.VlmPlan(
            scope='off', selected=0, cap=None, empty_reason="this run's VLM scope is 'off'"
        )

    monkeypatch.setattr(selection, 'plan_vlm_stage', plan)
    body = client.get(URL, params={'vlm_scope': 'off'}).json()
    assert (body['selected'], body['empty_reason']) == (0, "this run's VLM scope is 'off'")
