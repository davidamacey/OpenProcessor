"""``GET /regions/statuses`` serves the region-status vocabulary the writers' rules come from.

The invariants of the writers (``no_region_visible`` empties the box list, ``detected`` is refused
with no box, the verified flag follows the status, the item mirror of a reason) are the fold's and the
builders': ``tests/domain/test_fold_*`` and ``tests/curation/test_regions_boxes_edit.py``.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.config.region_state import RegionStatus
from src.routers.curation._crop_write_models import HUMAN_REGION_STATUS_VALUES


# No-profile gating contract: region routes require an active region profile (409 otherwise).
pytestmark = pytest.mark.usefixtures('reference_region_profile')


@pytest.fixture
def client() -> Any:
    from _curation_app import mount_curation_routers

    from src.routers.curation import router as curation_router

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    with TestClient(app) as c:
        yield c


# ------------------------------------------------------------- the vocabulary


def test_status_catalog_covers_every_status(client: TestClient) -> None:
    resp = client.get('/curation/projects/default/regions/statuses')
    assert resp.status_code == 200, resp.text
    body = resp.json()
    values = [s['value'] for s in body['statuses']]
    assert values == [s.value for s in RegionStatus]
    writable = {s['value'] for s in body['statuses'] if s['human_writable']}
    assert writable == {s.value for s in HUMAN_REGION_STATUS_VALUES}
    assert body['confirm_status'] == 'detected'
    assert body['reject_status'] == 'no_region_visible'
    assert body['false_positive_status'] == 'false_positive'
    by_value = {s['value']: s for s in body['statuses']}
    assert by_value['no_region_visible']['clears_box'] is True
    assert by_value['false_positive']['clears_box'] is False
    assert by_value['pending_detection']['role'] == 'pending'
    assert by_value['pending_detection']['terminal'] is False
    assert by_value['detected']['role'] == 'positive'
    assert {k for k, v in by_value.items() if v['wants_reason']} == {
        'verify_rejected',
        'no_region_visible',
    }
    for entry in body['statuses']:
        assert set(entry) == {
            'value',
            'label',
            'role',
            'terminal',
            'human_writable',
            'clears_box',
            'wants_reason',
        }
