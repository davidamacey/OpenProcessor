"""``GET /review/new_class_proposals`` over a real record: which items the queue holds.

The queue is every open item that asked for a class the registry lacks (a human flag or a VLM
proposal), with no resolved class and an answer from the VLM. Moved here from the OpenSearch
fakes of ``tests/curation/test_new_class_proposal_terms.py``. The summary's total equalling this
queue's total waits until the summary reads the record (it still reads OpenSearch).
Run by the wave (needs PostgreSQL).
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any
from unittest.mock import AsyncMock

import pytest
from _curation_app import SCOPED
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.db._review_seed import seed_items


pytest_plugins = ['_records_world']
pytestmark = pytest.mark.db

_PENDING = {'class_source': 'vlm_new_class_pending', 'needs_new_class': True}
SPECS: dict[str, dict[str, Any]] = {
    'pending1': dict(_PENDING),
    'pending2': dict(_PENDING),
    'flag_unmatched': {'class_source': 'vlm_unmatched', 'needs_new_class': True},
    'human_flag': {'class_source': 'vlm', 'needs_new_class': True},
    'dismissed': {**_PENDING, 'review_dismissed_at': dt.datetime(2026, 9, 24, tzinfo=dt.UTC)},
    'excluded': {**_PENDING, 'excluded': True},
    # The VLM gave no answer at all: it proposed nothing, so nothing needs a new class.
    'no_answer': {'needs_new_class': True, 'vlm_class_empty': True},
    # A stale flag on an item a later write already classed.
    'already_classed': {**_PENDING, 'class_id': 1},
    'plain': {},
}
MEMBERS = {'pending1', 'pending2', 'flag_unmatched', 'human_flag'}


@pytest.fixture
def served(world):
    from src.core.dependencies import get_opensearch
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    fake = AsyncMock()
    fake.search = AsyncMock(return_value={'hits': {'hits': [], 'total': {'value': 1}}})
    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[get_opensearch] = lambda: fake
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    with TestClient(app) as client:
        crops = seed_items(world, SPECS)
        names = {v.hex: k for k, v in crops.items()}
        body = client.get(f'{SCOPED}/review/new_class_proposals', params={'limit': 100}).json()
        yield body, {names[uuid.UUID(str(i['crop_id'])).hex] for i in body['items']}


def test_the_queue_holds_the_open_flagged_items(served) -> None:
    body, ids = served
    assert ids == MEMBERS
    assert body['total'] == len(MEMBERS)


def test_an_item_the_vlm_gave_no_answer_for_is_not_a_proposal(served) -> None:
    assert 'no_answer' not in served[1]


def test_an_item_that_already_has_a_class_is_not_a_proposal(served) -> None:
    assert 'already_classed' not in served[1]
