"""``POST /selection/summary`` and the bulk selection of ``/crops/batch_exclude`` over a real record
(lane S2b). Same seeded items as ``tests/db/test_review_routes.py``. Run by the wave (needs PostgreSQL)."""

from __future__ import annotations

import pytest
from _curation_app import SCOPED
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.domain.wire_ids import to_wire
from tests.db._review_seed import seed_items
from tests.db.test_review_routes import _states


pytest_plugins = ['_records_world']
pytestmark = pytest.mark.db

SUMMARY = f'{SCOPED}/selection/summary'
EXCLUDE = f'{SCOPED}/crops/batch_exclude'
CHECK_MACHINE = {'filter': {'review_tab': 'check_machine'}}


@pytest.fixture
def client(world):
    from _curation_app import mount_curation_routers

    from src.routers.curation import router as curation_router

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    with TestClient(app) as c:
        c.crops = {k: to_wire(v) for k, v in seed_items(world, _states()).items()}  # type: ignore[attr-defined]
        yield c


def test_the_summary_of_explicit_ids_counts_locks_holdout_and_unlabeled(client) -> None:
    crops = client.crops
    body = client.post(
        SUMMARY, json={'crop_ids': [crops[n] for n in ('h1', 'i1', 't1', 'l1')]}
    ).json()
    assert body['detections'] == 4
    assert body['locked'] == 3  # a person's class, a validated import, the holdout
    assert body['in_holdout'] == 1
    assert {c['class_name']: c['count'] for c in body['by_class']}['unlabeled'] == 2
    assert 'join_truncated' not in body


def test_the_summary_of_a_filter_counts_the_tab_members(client) -> None:
    body = client.post(SUMMARY, json=CHECK_MACHINE).json()
    assert body['detections'] == 5  # c1 c2 c3 m1 m2
    assert body['locked'] == 0
    assert body['summary_text'] == '5 detections in 5 images'


def test_a_selection_above_the_bulk_limit_is_refused(client, monkeypatch) -> None:
    monkeypatch.setattr('src.services.curation.selection_summary.MAX_BULK_SELECTION', 2)
    response = client.post(SUMMARY, json=CHECK_MACHINE)
    assert response.status_code == 422
    assert 'limit' in response.text


def test_a_filter_selection_dry_run_counts_what_the_summary_counts(client) -> None:
    dry = client.post(EXCLUDE, json={'selection': CHECK_MACHINE, 'dry_run': True}).json()
    assert dry == {'dry_run': True, 'selected': 5}


def test_a_cap_takes_that_many_and_a_seeded_draw_repeats(client) -> None:
    def selected(sample: str, seed: int) -> int:
        selection = {'filter': CHECK_MACHINE['filter'], 'limit': 2, 'sample': sample, 'seed': seed}
        return client.post(EXCLUDE, json={'selection': selection, 'dry_run': True}).json()[
            'selected'
        ]

    assert selected('largest', 0) == 2
    assert selected('random', 7) == selected('random', 7) == 2
