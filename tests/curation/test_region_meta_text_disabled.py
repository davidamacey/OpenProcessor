"""Text-free region profile: a per-box ``text`` edit is rejected (422
``region_text_disabled``) before anything is written; other region
metadata still patches.

``region_text`` moved off ``PATCH /crops/{id}/region_meta`` onto
the per-box routes -- this test now exercises
``PATCH /crops/{crop_id}/regions/{box_id}`` instead of the old item-level
``region_text`` key (``region_meta`` no longer accepts it at all;
``extra='forbid'`` 422s a stale client that still sends it)."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.routers.curation import regions_boxes_edit, regions_edit
from src.services.curation import region_writes


@pytest.fixture
def text_free(monkeypatch: pytest.MonkeyPatch) -> Any:
    from src.config import DetectionProfile
    from src.services.detection import profile_registry

    profile_registry._reset_registry_for_tests()
    profile_registry.register_profile(
        DetectionProfile(name='region', text_reader='none'), default=True
    )
    yield
    profile_registry._reset_registry_for_tests()


@pytest.fixture
def writes(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The region write seam both edit routers call: every write a route reaches is recorded."""
    calls: list[dict[str, Any]] = []

    async def write_one(crop_id: str, **kw: Any) -> region_writes.OneWrite:
        calls.append({'crop_id': crop_id, **kw})
        return region_writes.OneWrite({'crop_id': crop_id}, {'embedded': 0, 'pending': 0})

    for module in (regions_boxes_edit, regions_edit):
        monkeypatch.setattr(module, 'write_one', write_one)
    return calls


@pytest.fixture
def app_client(text_free: Any) -> Any:
    from _curation_app import shared_curation_app

    from src.routers.curation import router as curation_router

    app = shared_curation_app(curation_router)
    with TestClient(app) as client:
        yield client


def test_region_meta_rejects_the_removed_region_text_key(
    app_client: TestClient, writes: list[dict[str, Any]]
) -> None:
    """``region_text`` is removed from ``ItemRegionMetaRequest`` entirely
    (D decision) -- ``extra='forbid'`` 422s a stale client regardless of
    whether the profile reads text."""
    resp = app_client.patch(
        '/curation/projects/default/crops/crop-1/region_meta',
        json={
            'region_text': 'ABC1234',
            'region_status': 'detected',
            'region_label_source': 'human',
        },
    )
    assert resp.status_code == 422, resp.text
    assert writes == []


def test_per_box_text_edit_is_rejected_without_a_write(
    app_client: TestClient, writes: list[dict[str, Any]]
) -> None:
    resp = app_client.patch(
        '/curation/projects/default/crops/crop-1/regions/b1',
        json={'text': 'ABC1234', 'region_label_source': 'human'},
    )
    assert resp.status_code == 422, resp.text
    detail = resp.json()['detail']
    assert detail['error'] == 'region_text_disabled'
    assert detail['message']
    assert writes == []


def test_other_region_meta_still_patches(
    app_client: TestClient, writes: list[dict[str, Any]]
) -> None:
    resp = app_client.patch(
        '/curation/projects/default/crops/crop-1/region_meta',
        json={'region_status': 'verify_rejected', 'region_label_source': 'human'},
    )
    assert resp.status_code == 200, resp.text
    assert [(c['crop_id'], c['kind']) for c in writes] == [('crop-1', 'region_verdict')]
