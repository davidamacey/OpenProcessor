"""``GET /classes`` takes its counts from the items index, never from a stored field (02a section 3).

The route reads the record's per-class counts (``read_class_counts``, one grouped statement, proved
on PostgreSQL by ``tests/db/test_stats_routes.py::test_class_counts_come_from_the_summaries``) and
joins them onto the registry's classes; a class with no counts has zero.
"""

from __future__ import annotations

from typing import Any

import pytest
from _class_registry_fake import InMemoryRegistry, use_registry
from _curation_app import mount_curation_routers
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.clients.curation_opensearch import RegistryClassEntry
from src.services.curation.class_counts import ClassCounts


def test_a_registry_class_stores_no_counts() -> None:
    assert 'sample_count' not in RegistryClassEntry.model_fields
    assert 'validated_count' not in RegistryClassEntry.model_fields


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from _class_registry_fake import serve_class_counts

    from src.routers.curation import router

    use_registry(InMemoryRegistry(names=['sedan', 'suv', 'van']))
    counts = ClassCounts(
        count={0: 7, 1: 2},
        validated={0: 3, 1: 0},
        validated_test_holdout={0: 1},
        validated_excluded={0: 0},
    )
    app = FastAPI()
    mount_curation_routers(app, router)
    serve_class_counts(app, monkeypatch, lambda: (0, 0, 0), listing=lambda: counts)
    return TestClient(app)


def test_counts_come_from_the_record_and_missing_classes_are_zero(client: Any) -> None:
    body = client.get('/curation/projects/default/classes').json()
    by_name: dict[str, Any] = {c['class_name']: c for c in body['classes']}
    assert (by_name['sedan']['sample_count'], by_name['sedan']['validated_count']) == (7, 3)
    assert 'cluster_size' not in by_name['sedan']
    assert by_name['sedan']['trainable'] == 2
    assert (by_name['suv']['sample_count'], by_name['suv']['validated_count']) == (2, 0)
    assert (by_name['van']['sample_count'], by_name['van']['validated_count']) == (0, 0)
