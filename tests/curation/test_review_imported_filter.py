"""The ``imported`` review_tab filter value: validated labels a dataset import wrote.

It is not a review queue (every queue excludes validated items), so it filters ``GET /crops`` as
``review_tab=imported`` for spot checks. The object list answers it from the record once lane S2b
moves the review tabs.
"""

from __future__ import annotations

from typing import Any

import pytest
from _msearch_fake import install_msearch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.crops_route_fakes import BASE
from curation.query_fakes import QueryFakeOpenSearch
from src.config.curation_accessors import base_curation_config


ITEMS = base_curation_config().items_index


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Any:
    from _curation_app import mount_curation_routers

    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    async def _noop(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr('src.services.curation.index_bootstrap.ensure_indexes', _noop)
    fake = install_msearch(QueryFakeOpenSearch({ITEMS: {}}))
    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    with TestClient(app) as c:
        yield c


def test_the_filter_value_is_built_from_the_record_state() -> None:
    # The rule is the tab table's: validated imported labels only, undismissed, not excluded.
    # Its rows are proved on the record by tests/db/test_review_routes.py (the tab queues) and
    # tests/domain/test_review_tabs_sql_python.py (the SQL form against the Python rule).
    from src.db.queries.item_filter import FilterScope, item_filter_sql
    from src.domain.item_filter import ItemFilter

    where = item_filter_sql(ItemFilter(review_tab='imported'), FilterScope()).where
    for part in ("'external_label'", 's.class_validated', 's.excluded', 's.review_dismissed_at'):
        assert part in where, where


def test_it_is_not_served_as_a_queue(client: TestClient) -> None:
    # The rail's ids come from the record; its db test is
    # tests/db/test_review_routes.py::test_the_imported_value_is_no_queue_but_filters_the_object_list.
    assert client.get(f'{BASE}/review/imported').status_code == 404
