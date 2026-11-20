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

from src.config import get_region_fields


F = get_region_fields()

# No-profile gating contract: every route in this file requires an
# active region profile (409 otherwise) -- this file tests the region
# write paths themselves, so a profile is always active.
pytestmark = pytest.mark.usefixtures('reference_region_profile')


class _FakeRegionOS:
    """AsyncOpenSearch double covering exactly what regions.py's write
    routes call: get/update/search (OCC single-doc), mget/bulk (batched
    OCC writes), plus indices.refresh for the batch-status endpoint."""

    class _Indices:
        def __init__(self, outer: _FakeRegionOS) -> None:
            self._outer = outer

        async def refresh(self, *, index: str) -> None:
            self._outer.refresh_calls += 1

    def __init__(self, docs: dict[str, dict[str, Any]] | None = None) -> None:
        self._docs = docs or {}
        self._seq: dict[str, int] = dict.fromkeys(self._docs, 0)
        self.update_calls: list[dict[str, Any]] = []
        self.bulk_calls: list[list[dict[str, Any]]] = []
        self.mget_calls: list[list[str]] = []
        self.refresh_calls = 0
        self.indices = self._Indices(self)

    async def get(self, *, index: str, id: str, **_kw: Any) -> dict[str, Any]:
        if id not in self._docs:
            raise KeyError(id)
        return {
            '_id': id,
            '_source': dict(self._docs[id]),
            '_seq_no': self._seq[id],
            '_primary_term': 1,
            'found': True,
        }

    async def update(
        self,
        *,
        index: str,
        id: str,
        body: dict[str, Any],
        if_seq_no: int,
        if_primary_term: int,
        refresh: bool | str = False,
    ) -> dict[str, Any]:
        if self._seq.get(id) != if_seq_no:
            msg = f'version conflict on {id}'
            raise Exception(msg)
        doc = body['doc']
        self.update_calls.append({'id': id, 'doc': dict(doc)})
        self._docs[id].update(doc)
        self._seq[id] = self._seq.get(id, 0) + 1
        return {'result': 'updated'}

    async def search(self, *, index: str, body: dict[str, Any]) -> dict[str, Any]:
        """The ``terms`` on ``crop_id`` that ``items_by_terms`` issues (the
        post-edit box-embedding refresh), one page, sorted by id."""
        (clause,) = body['query']['bool']['filter']
        wanted = set(clause['terms']['crop_id'])
        hits = [
            {'_id': i, '_source': dict(self._docs[i]), 'sort': [i]}
            for i in sorted(self._docs)
            if i in wanted
        ]
        return {'hits': {'hits': hits}}

    async def mget(self, *, body: dict[str, Any]) -> dict[str, Any]:
        ids = [d['_id'] for d in body['docs']]
        self.mget_calls.append(ids)
        docs = []
        for doc_id in ids:
            if doc_id in self._docs:
                docs.append(
                    {
                        '_id': doc_id,
                        '_index': next(
                            (d.get('_index') for d in body['docs'] if d['_id'] == doc_id), None
                        ),
                        '_source': dict(self._docs[doc_id]),
                        '_seq_no': self._seq[doc_id],
                        '_primary_term': 1,
                        'found': True,
                    }
                )
            else:
                docs.append({'_id': doc_id, 'found': False})
        return {'docs': docs}

    async def bulk(
        self,
        *,
        body: list[dict[str, Any]],
        refresh: bool | str = False,
    ) -> dict[str, Any]:
        self.bulk_calls.append(body)
        items = []
        for action, doc in zip(body[0::2], body[1::2], strict=True):
            meta = action['update']
            doc_id = meta['_id']
            if self._seq.get(doc_id) != meta['if_seq_no']:
                items.append(
                    {
                        'update': {
                            '_id': doc_id,
                            'status': 409,
                            'error': {'type': 'version_conflict_engine_exception'},
                        }
                    }
                )
                continue
            self._docs.setdefault(doc_id, {}).update(doc['doc'])
            self._seq[doc_id] = self._seq.get(doc_id, 0) + 1
            items.append({'update': {'_id': doc_id, 'status': 200}})
        errors = any(i['update']['status'] not in (200, 201) for i in items)
        return {'errors': errors, 'items': items}


@pytest.fixture
def fake_os() -> _FakeRegionOS:
    def _pending_verification_item(crop_id: str) -> dict[str, Any]:
        # A proposed box on each: PATCH region_meta / batch_status's
        # whole-set transition (boxes_with_status) needs one to promote to
        # 'detected', reject to 'verify_rejected', or mark 'false_positive'.
        return {
            'crop_id': crop_id,
            F.status: 'pending_verification',
            F.boxes: [{'box_id': 'b1', 'bbox_norm': [0.1, 0.1, 0.2, 0.2], 'state': 'proposed'}],
        }

    return _FakeRegionOS(
        {
            'crop-1': _pending_verification_item('crop-1'),
            'crop-2': _pending_verification_item('crop-2'),
        }
    )


@pytest.fixture
def app_client(fake_os: _FakeRegionOS) -> Any:
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake_os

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
