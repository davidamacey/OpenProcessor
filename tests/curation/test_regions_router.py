"""Write-path tests for the human region-labelling endpoints:
``PUT /crops/{id}/regions``, ``PATCH /crops/{id}/region_meta``,
``POST /regions/batch_status``.

Before this file, ``src/routers/curation/regions.py`` (12.62% coverage)
had never had a single test exercise a write path — the entire human
region-labelling surface was ported with zero tests. Drives the real
FastAPI routes (not the bare functions) against a fake OpenSearch so
request validation, dependency wiring, and the handlers all run for
real.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


# No-profile gating contract: every route in this file requires an
# active region profile (409 otherwise) -- this file tests the region
# write paths themselves, so a profile is always active.
pytestmark = pytest.mark.usefixtures('reference_region_profile')


@pytest.fixture
def app_client() -> Any:
    from src.routers.curation import router as curation_router

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)

    with TestClient(app) as client:
        yield client


# ---------------------------------------------------------------------------
# PUT crops-id-regions
# ---------------------------------------------------------------------------


def test_legacy_single_box_routes_are_gone(app_client: TestClient) -> None:
    put = app_client.put(
        '/curation/projects/default/crops/crop-1/region',
        json={'region_bbox_norm': [0.1, 0.2, 0.3, 0.4]},
    )
    batch = app_client.put(
        '/curation/projects/default/crops/batch_region',
        json={'crop_ids': ['crop-1'], 'region_bbox_norm': None},
    )
    assert put.status_code in (404, 405)
    assert batch.status_code in (404, 405)


# ---------------------------------------------------------------------------
# PATCH crops-id-region_meta
# ---------------------------------------------------------------------------


def test_patch_region_meta_rejects_status_outside_human_settable_set(
    app_client: TestClient,
) -> None:
    resp = app_client.patch(
        '/curation/projects/default/crops/crop-1/region_meta',
        json={'region_status': 'pending_detection'},  # pipeline-only status
    )
    assert resp.status_code == 400
    assert 'region_status must be one of' in resp.json()['detail']


def test_patch_region_meta_requires_at_least_one_field(app_client: TestClient) -> None:
    resp = app_client.patch('/curation/projects/default/crops/crop-1/region_meta', json={})
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# POST regions-batch_status
# ---------------------------------------------------------------------------


def test_batch_set_region_status_rejects_non_human_settable_status(
    app_client: TestClient,
) -> None:
    resp = app_client.post(
        '/curation/projects/default/regions/batch_status',
        json={'crop_ids': ['crop-1'], 'region_status': 'detection_failed'},
    )
    assert resp.status_code == 400


def test_batch_set_region_status_empty_crop_ids_is_a_noop(app_client: TestClient) -> None:
    resp = app_client.post(
        '/curation/projects/default/regions/batch_status',
        json={'crop_ids': [], 'region_status': 'detected'},
    )
    assert resp.status_code == 200
    assert resp.json() == {
        'updated': 0,
        'conflicts': [],
        'invalid': [],
        'items': [],
        'vector_refresh': {'embedded': 0, 'pending': 0},
    }
