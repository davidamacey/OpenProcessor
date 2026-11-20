"""Ingest -> record round trip through the real app.

Ingests two images through ``POST /curation/ingest/batch`` against the offline record
(``tests/_record_fake.py``) and a scripted detector/PE-encoder, then asserts the rows the commit
group wrote: the items, their detections with the quality fields (``blur_lap_var``,
``blur_lap_ratio``, ``bbox``) and the item vectors. ``GET /ingest/status`` and ``GET /crops``
read the record in PostgreSQL, which this offline world has none of: the status is read in
``tests/live/test_live_ingest.py`` and its plan in ``tests/db/test_ingest_reads_plans.py``.

Per this repo's house rule (don't add the repo's first live-stack
dependency), this fakes the OpenSearch/Triton I/O boundary
rather than standing up a live stack — see
``tests/integration/test_ingest_occ.py`` for the same convention.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from integration.ingest_fakes import (
    FakeOpenSearch,
    FakeTritonPool,
    curation_app,
    file_engine,
    jpeg_bytes as _jpeg_bytes,
)


if TYPE_CHECKING:
    from collections.abc import Iterator

    from _content_fake import PhotoFront
    from _record_fake import Record
    from curation.engine_fakes import Engine
    from fastapi.testclient import TestClient


pytestmark = pytest.mark.integration


@pytest.fixture
def fake_opensearch() -> FakeOpenSearch:
    return FakeOpenSearch()


@pytest.fixture
def fake_triton() -> FakeTritonPool:
    return FakeTritonPool()


@pytest.fixture
def engine() -> Engine:
    return file_engine()


@pytest.fixture
def client(
    fake_opensearch: FakeOpenSearch,
    fake_triton: FakeTritonPool,
    engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
    photo_front: PhotoFront,
) -> Iterator[TestClient]:
    with curation_app(fake_opensearch, fake_triton, monkeypatch, engine=engine) as c:
        yield c


def test_ingest_batch_then_indexed_docs_and_status(
    client: TestClient,
    fake_opensearch: FakeOpenSearch,
    fake_triton: FakeTritonPool,
    engine: Engine,
    photo_front: PhotoFront,
    record_rows: Record,
) -> None:
    # Real files under the configured source root, so the route can name and the front can read them.
    body = {
        'items': [
            {
                'path': photo_front.put('roundtrip_a.jpg', _jpeg_bytes(1)),
                'source': 'roundtrip_test',
            },
            {
                'path': photo_front.put('roundtrip_b.jpg', _jpeg_bytes(2)),
                'source': 'roundtrip_test',
            },
        ]
    }

    resp = client.post('/curation/projects/default/ingest/batch', json=body)
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload['summary']['successful'] == 2
    assert payload['summary']['crops_indexed'] == 2

    assert len(record_rows.items) == 2
    assert len(record_rows.detections) == 2
    for row in record_rows.detections:
        assert row['blur_lap_var'] is not None
        assert row['blur_lap_ratio'] is not None
        assert row['bbox'] is not None
    assert len(record_rows.vectors_of('item_space')) == 2

    # End to end through the router: two images are two engine requests (13a: the per-photo
    # flow), and the host sends no detector call of its own.
    assert len(engine.calls) == 2
    assert fake_triton.batch_sizes == []


def test_ingest_batch_rejects_the_removed_label_fields(
    client: TestClient, photo_front: PhotoFront
) -> None:
    """``label_txt_path``/``label_source``/``detect_mismatches`` are
    removed from ``/ingest/batch`` outright (no back-compat) -- ingesting
    an already-labeled dataset is ``POST /datasets/imports`` now. The old
    G12 companion-label roundtrip this replaces
    (``test_ingest_batch_imports_companion_labels``) lives on as
    ``tests/curation/dataset_import/test_job_import.py`` and
    ``tests/integration/test_class_identity_e2e.py``."""
    image_path = photo_front.put('roundtrip_labeled.jpg', _jpeg_bytes(7))

    resp = client.post(
        '/curation/projects/default/ingest/batch',
        json={
            'items': [{'path': image_path, 'source': 'roundtrip_test', 'label_txt_path': 'x'}],
        },
    )
    assert resp.status_code == 422, resp.text
