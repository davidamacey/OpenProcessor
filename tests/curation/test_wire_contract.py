"""Item wire contract: every endpoint emits the same keys for the same doc.

One fixture document is served through ``GET /crops``, ``GET /crops/{id}``,
``GET /review/{tab}``, ``GET /regions``, ``GET /regions/training_candidates``,
semantic search and the ``crop.region_verified`` SSE event. Each must
produce exactly the shared item key set (plus its documented extras), and
an ``OP_REGION_FIELD_*`` storage override must not change a single wire key.
"""

from __future__ import annotations

from dataclasses import fields as dataclass_fields
from types import SimpleNamespace
from typing import Any

import pytest
from _embedding_registry_fake import DEFAULT_STATE_FIELDS, default_space
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opensearchpy.exceptions import NotFoundError

from src.config import region_fields as region_fields_mod
from src.config.project_context import project_api_base
from src.config.region_fields import RegionFields
from src.db.repos.vector_search import Hit
from src.domain.embedding_spaces import Target
from src.domain.region_boxes import RegionBox, boxes_write_fields
from src.routers.curation import _common
from src.routers.curation._item_models import ItemDoc
from src.schemas.curation.search_target import SearchTarget
from src.services.curation import index_bootstrap, semantic_search_run, wire
from src.services.curation.region_rows import INNER_HITS_NAME
from src.services.curation.wire import (
    ITEM_WIRE_KEYS,
    REGION_ROW_EXTRA_KEYS,
    REGION_WIRE_ATTRS,
    REGION_WIRE_KEYS,
    REVIEW_EXTRA_KEYS,
    SEARCH_EXTRA_KEYS,
    SERVER_PATH_KEYS,
    TRAINING_CANDIDATE_EXTRA_KEYS,
)
from tests.curation import search_fakes


# A deployment whose stored region fields use a different vocabulary.
_OVERRIDE_STORAGE = RegionFields(
    **{
        f.name: getattr(RegionFields(), f.name).replace('region', 'legacyroi', 1)
        for f in dataclass_fields(RegionFields)
    }
)


def _region_values() -> dict[str, Any]:
    """A distinct, JSON-safe value per region attribute."""
    values: dict[str, Any] = {}
    for attr in REGION_WIRE_ATTRS:
        if attr == 'detector_chain':
            values[attr] = ['det:miss', 'seg:hit', 'seg:vlm_verify_ok']
        else:
            values[attr] = f'v-{attr}'
    return values


def _stored_doc(storage: RegionFields) -> dict[str, Any]:
    doc: dict[str, Any] = {
        'crop_id': 'crop-1',
        'image_id': 'img-1',
        'image_path': '/data/img-1.jpg',
        'bbox_norm': [0.0, 0.0, 0.5, 0.5],
        'class_id': 3,
        'class_name': 'thing',
        'class_source': 'vlm',
        'confidence': 0.42,
        'label_source': 'vlm',
        'class_validated': False,
        'vlm_confidence': 'medium',
        'vlm_proposed_class': 'thing',
        'cluster_id': 7,
        'probe_pred_class': 'sedan',
        'probe_disagreement': True,
        'probe_pred_confidence': 0.9,
        'mistakenness_score': 0.9,
        'mistakenness_method': 'm',
        'updated_at': '2026-09-23T00:00:00+00:00',
        'pe_embedding': [0.0] * 4,
        storage.box_embeddings: [{'box_id': 'b1', 'embedding': [0.0] * 4}],
    }
    box = RegionBox(box_id='b1', bbox_norm=(0.1, 0.2, 0.3, 0.4), state='accepted')
    doc.update(boxes_write_fields([box], F=storage))
    # The item-level region values last: a distinct value per attribute,
    # whatever the box write derived.
    for attr, value in _region_values().items():
        doc[getattr(storage, attr)] = value
    return doc


class _FakeItemsOS:
    """Serves one document to every read path the item endpoints use."""

    def __init__(self, doc: dict[str, Any], boxes_key: str = 'region_boxes') -> None:
        self.doc = doc
        self.boxes_key = boxes_key

    def _hit(self) -> dict[str, Any]:
        # Every stored box "matches" a box-selecting query, the way the real
        # nested `inner_hits` would report it.
        matched = [
            {'_nested': {'offset': i}} for i, _ in enumerate(self.doc.get(self.boxes_key, []))
        ]
        return {
            '_id': self.doc['crop_id'],
            '_source': dict(self.doc),
            '_score': 0.77,
            'inner_hits': {INNER_HITS_NAME: {'hits': {'hits': matched}}},
        }

    async def search(self, *, index: str, body: dict[str, Any]) -> dict[str, Any]:
        return {'hits': {'total': {'value': 1}, 'hits': [self._hit()]}}

    async def get(self, *, index: str, id: str, **_kw: Any) -> dict[str, Any]:
        if id != self.doc['crop_id']:
            raise NotFoundError(404, 'not_found', {})
        return {**self._hit(), 'found': True}

    async def mget(self, *, body: dict[str, Any], **_: Any) -> dict[str, Any]:
        return {'docs': [{**self._hit(), 'found': True, '_seq_no': 1, '_primary_term': 1}]}

    async def bulk(self, *, body: list[dict[str, Any]], **_: Any) -> dict[str, Any]:
        items = [{'update': {'_id': a['update']['_id'], 'status': 200}} for a in body[0::2]]
        return {'errors': False, 'items': items}


def _client(monkeypatch: pytest.MonkeyPatch, storage: RegionFields) -> TestClient:
    monkeypatch.setattr(region_fields_mod, '_default_region_fields', storage)
    monkeypatch.setattr(index_bootstrap, '_INDEXES_BOOTSTRAPPED', {'default'})
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    fake = _FakeItemsOS(_stored_doc(storage), storage.boxes)
    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    return TestClient(app)


def _endpoint_items(client: TestClient) -> dict[str, dict[str, Any]]:
    prefix = f'{_common.config.api_prefix}/projects/default'
    out: dict[str, dict[str, Any]] = {}
    r = client.get(f'{prefix}/review/to_label')
    assert r.status_code == 200, r.text
    out['review'] = r.json()['items'][0]
    r = client.get(f'{prefix}/regions')
    assert r.status_code == 200, r.text
    out['regions'] = r.json()['items'][0]
    r = client.get(f'{prefix}/regions/training_candidates', params={'mode': 'human_corrected'})
    assert r.status_code == 200, r.text
    out['training_candidates'] = r.json()['items'][0]
    return out


_EXTRAS = {
    'review': REVIEW_EXTRA_KEYS,
    'regions': REGION_ROW_EXTRA_KEYS,
    'training_candidates': TRAINING_CANDIDATE_EXTRA_KEYS,
}


# The object list and GET /crops/{id} read the record (``serialize_record``, tests/curation/
# test_wire_record.py); the endpoints below still serve the document serializer, which keeps the
# two server-path keys (``SERVER_PATH_KEYS``) until lane S9a deletes it.
def test_item_doc_model_documents_exactly_the_serializer_keys() -> None:
    assert set(ItemDoc.model_fields) == ITEM_WIRE_KEYS


def test_region_wire_keys_are_the_stock_region_names() -> None:
    assert all(k.startswith('region_') for k in REGION_WIRE_KEYS)
    assert set(REGION_WIRE_KEYS) <= ITEM_WIRE_KEYS
    # A box's own data is an element of region_boxes, not an item key.
    retired = {
        'region_bbox_norm',
        'region_bbox_in_parent',
        'region_score',
        'region_detector',
        'region_text',
        'region_cluster_id',
        'region_thumbnail_url',
        'region_candidate_bbox_norm',
    }
    assert not retired & ITEM_WIRE_KEYS
    assert not any('plate' in k or 'gemma' in k for k in ITEM_WIRE_KEYS)


@pytest.mark.usefixtures('reference_region_profile')
def test_every_endpoint_emits_the_same_item_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(monkeypatch, RegionFields()) as client:
        items = _endpoint_items(client)
    for name, item in items.items():
        assert set(item) - SERVER_PATH_KEYS == ITEM_WIRE_KEYS | _EXTRAS[name], name
    # Same data -> same values across endpoints on every shared key.
    reference = items['review']
    for name, item in items.items():
        for key in ITEM_WIRE_KEYS:
            assert item[key] == reference[key], (name, key)


@pytest.mark.asyncio
@pytest.mark.usefixtures('reference_region_profile')
async def test_semantic_search_item_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    storage = RegionFields()

    async def records(_session: object, keys: list[int]) -> list[SimpleNamespace]:
        return [SimpleNamespace(item_key=k) for k in keys]

    def serialize(rows: list[SimpleNamespace]) -> list[dict[str, Any]]:
        return [
            wire.serialize_item(
                _stored_doc(storage),
                'crop-1',
                state_fields=DEFAULT_STATE_FIELDS,
                api_prefix=project_api_base(),
            )
            for _ in rows
        ]

    monkeypatch.setattr(semantic_search_run, 'load_item_records', records)
    monkeypatch.setattr(semantic_search_run, 'serialize_records', serialize)
    (item,) = await semantic_search_run._wire_items(
        search_fakes.NO_SESSION, [(Hit(1, 0.23), default_space(Target.ITEM))], SearchTarget.ITEM
    )
    # the search adds its score to the shared wire item and nothing else
    assert set(item) - SERVER_PATH_KEYS == ITEM_WIRE_KEYS | SEARCH_EXTRA_KEYS
    assert item['semantic_score'] == pytest.approx(0.77)
    with _client(monkeypatch, storage) as client:
        review = _endpoint_items(client)['review']
    assert {k: item[k] for k in ITEM_WIRE_KEYS} == {k: review[k] for k in ITEM_WIRE_KEYS}


@pytest.mark.usefixtures('reference_region_profile')
def test_region_values_reach_the_wire(monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(monkeypatch, RegionFields()) as client:
        crop = _endpoint_items(client)['review']
    for attr, value in _region_values().items():
        assert crop[wire.region_wire_key(attr)] == value, attr
    assert crop['vlm_confidence'] == 'medium'
    # classifier_raw_confidence is retired -- never written in
    # production, so it must no longer appear on the wire at all.
    assert 'classifier_raw_confidence' not in crop


def test_vlm_suggestion_keys_on_every_item() -> None:
    assert {'vlm_proposed_class_id', 'vlm_proposed_class_name'} <= ITEM_WIRE_KEYS
    empty = wire.serialize_item({}, 'x', state_fields=DEFAULT_STATE_FIELDS, api_prefix='')
    assert empty['vlm_proposed_class_id'] is None
    assert empty['vlm_proposed_class_name'] is None


@pytest.mark.usefixtures('reference_region_profile')
def test_vlm_suggestion_reaches_every_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(monkeypatch, RegionFields()) as client:
        items = _endpoint_items(client)
    for name, item in items.items():
        assert item['vlm_proposed_class_id'] == 3, name
        assert item['vlm_proposed_class_name'] == 'thing', name
    # Review's proposed_class_* agree with the suggestion when there is one.
    assert items['review']['proposed_class_id'] == 3
    assert items['review']['proposed_class_name'] == 'thing'


def _review_item(monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> dict[str, Any]:
    monkeypatch.setattr(index_bootstrap, '_INDEXES_BOOTSTRAPPED', {'default'})
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    fake = _FakeItemsOS({**_stored_doc(RegionFields()), **overrides})
    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    with TestClient(app) as client:
        r = client.get(f'{_common.config.api_prefix}/projects/default/review/to_label')
    assert r.status_code == 200, r.text
    return r.json()['items'][0]


def test_review_new_class_proposal_has_no_stale_class_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = _review_item(
        monkeypatch, class_source='vlm_new_class_pending', vlm_proposed_class='gizmo'
    )
    assert (item['vlm_proposed_class_id'], item['vlm_proposed_class_name']) == (None, 'gizmo')
    assert (item['proposed_class_id'], item['proposed_class_name']) == (None, 'gizmo')


def test_review_falls_back_to_current_class_without_a_suggestion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = _review_item(
        monkeypatch,
        class_source='vlm_unmatched',
        vlm_raw_class='mystery',
        vlm_proposed_class='stale',
    )
    assert (item['vlm_proposed_class_id'], item['vlm_proposed_class_name']) == (None, None)
    assert (item['proposed_class_id'], item['proposed_class_name']) == (3, 'mystery')


@pytest.mark.usefixtures('reference_region_profile')
def test_storage_override_does_not_change_wire_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """``OP_REGION_FIELD_*`` picks where values are READ from; the wire
    keys and values are identical to a stock deployment's."""
    with _client(monkeypatch, RegionFields()) as client:
        stock = _endpoint_items(client)
    with _client(monkeypatch, _OVERRIDE_STORAGE) as client:
        overridden = _endpoint_items(client)
    assert stock == overridden
    for item in overridden.values():
        assert not any(k.startswith('legacyroi') for k in item)


@pytest.mark.usefixtures('reference_region_profile')
def test_region_write_responses_use_wire_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """The PUT response echoes wire keys, not the overridden storage keys."""

    class _WritableOS(_FakeItemsOS):
        async def get(self, *, index: str, id: str, **kw: Any) -> dict[str, Any]:
            resp = await super().get(index=index, id=id, **kw)
            return {**resp, '_seq_no': 0, '_primary_term': 1}

        async def update(self, **kwargs: Any) -> dict[str, Any]:
            self.doc.update(kwargs['body']['doc'])
            return {'result': 'updated'}

    monkeypatch.setattr(region_fields_mod, '_default_region_fields', _OVERRIDE_STORAGE)
    monkeypatch.setattr(index_bootstrap, '_INDEXES_BOOTSTRAPPED', {'default'})
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    fake = _WritableOS(_stored_doc(_OVERRIDE_STORAGE), _OVERRIDE_STORAGE.boxes)
    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    with TestClient(app) as client:
        r = client.put(
            f'{_common.config.api_prefix}/projects/default/crops/crop-1/regions',
            json={'boxes': [{'box_id': None, 'bbox_norm': [0.1, 0.1, 0.2, 0.2]}]},
        )
    assert r.status_code == 200, r.text
    assert set(r.json()) == {'crop_id', 'item', 'vector_refresh'}
    # The post-write item is the shared wire item under the storage override.
    item = r.json()['item']
    assert set(item) - SERVER_PATH_KEYS == ITEM_WIRE_KEYS
    assert item['region_status'] == 'detected'
    assert [b['bbox_norm'] for b in item['region_boxes']] == [[0.1, 0.1, 0.2, 0.2]]
    assert [b['bbox_norm'] for b in fake.doc[_OVERRIDE_STORAGE.boxes]] == [[0.1, 0.1, 0.2, 0.2]]
    assert fake.doc[_OVERRIDE_STORAGE.count] == 1


@pytest.mark.parametrize(
    ('method', 'path', 'body'),
    [
        ('put', '/crops/crop-1/regions', {'bbox_norm': [0.1, 0.1, 0.2, 0.2]}),
        ('patch', '/crops/crop-1/region_meta', {'plate_status': 'detected'}),
        ('post', '/regions/batch_status', {'crop_ids': ['crop-1'], 'plate_status': 'detected'}),
        ('put', '/crops/batch_regions', {'crop_ids': ['crop-1'], 'bbox_norm': None}),
    ],
)
@pytest.mark.usefixtures('reference_region_profile')
def test_region_request_bodies_reject_old_key_names(
    monkeypatch: pytest.MonkeyPatch, method: str, path: str, body: dict[str, Any]
) -> None:
    with _client(monkeypatch, RegionFields()) as client:
        r = getattr(client, method)(
            f'{_common.config.api_prefix}/projects/default{path}', json=body
        )
    assert r.status_code == 422, r.text


def test_a_rejected_only_item_serves_its_boxes_with_per_box_urls_and_frames() -> None:
    """A verify_rejected item is only a list of rejected boxes: each serves
    its own source-frame box, the same box in the item-crop frame, and its
    own thumbnail URL -- there is no item-level region box or thumbnail."""
    f = RegionFields()
    src = {
        'crop_id': 'crop-rej',
        'bbox_norm': [0.2, 0.4, 0.6, 0.8],
        **boxes_write_fields(
            [RegionBox(box_id='b1', bbox_norm=(0.3, 0.6, 0.4, 0.7), state='rejected')],
            F=f,
        ),
        f.status: 'verify_rejected',
    }

    item = wire.serialize_item(
        src, 'crop-rej', state_fields=DEFAULT_STATE_FIELDS, api_prefix='/curation'
    )

    (box,) = item['region_boxes']
    assert box['bbox_norm'] == [0.3, 0.6, 0.4, 0.7]
    assert box['bbox_in_parent'] == pytest.approx([0.25, 0.5, 0.5, 0.75])
    assert box['thumbnail_url'] == '/curation/crops/crop-rej/region_thumbnail?box_id=b1'
    assert 'region_thumbnail_url' not in item
    assert 'region_bbox_norm' not in item


@pytest.mark.usefixtures('reference_region_profile')
def test_server_built_urls_follow_the_configured_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wire, '_api_prefix', lambda: '/custom-mount')
    with _client(monkeypatch, RegionFields()) as client:
        items = _endpoint_items(client)
    for name, item in items.items():
        assert item['thumbnail_url'] == '/custom-mount/crops/crop-1/thumbnail?v=0', name
        (box,) = item['region_boxes']
        assert box['thumbnail_url'] == '/custom-mount/crops/crop-1/region_thumbnail?box_id=b1', name


# ---------------------------------------------------------------------------
# crop.region_verified SSE event (audit S7)
# ---------------------------------------------------------------------------


def _event_data_keys(event: dict[str, Any]) -> set[str]:
    return set(event) - {'type', 'topic', 'ts', 'project'}


def test_publish_endpoint_carries_region_status(
    monkeypatch: pytest.MonkeyPatch, captured_events: list[dict[str, Any]]
) -> None:
    with _client(monkeypatch, _OVERRIDE_STORAGE) as client:
        r = client.post(
            f'{_common.config.api_prefix}/projects/default/events/publish',
            json=wire.region_event_payload('crop-1', region_status='detected', region_count=2),
        )
    assert r.status_code == 200, r.text
    (event,) = captured_events
    assert event['type'] == 'crop.region_verified'
    assert event['region_status'] == 'detected'
    assert event['region_count'] == 2
    assert _event_data_keys(event) <= ITEM_WIRE_KEYS


def test_publish_endpoint_rejects_unknown_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """The S7 bug: an unknown status key was silently dropped (200, empty event)."""
    with _client(monkeypatch, RegionFields()) as client:
        r = client.post(
            f'{_common.config.api_prefix}/projects/default/events/publish',
            json={'type': 'crop.region_verified', 'crop_id': 'c', 'plate_status': 'detected'},
        )
    assert r.status_code == 422


def test_region_event_payload_uses_wire_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(region_fields_mod, '_default_region_fields', _OVERRIDE_STORAGE)
    event = wire.region_event_payload('crop-1', region_status='detected')
    assert event['region_status'] == 'detected'
    assert _event_data_keys(event) <= ITEM_WIRE_KEYS


@pytest.mark.asyncio
async def test_worker_region_events_reach_subscribers_with_status(
    monkeypatch: pytest.MonkeyPatch, captured_events: list[dict[str, Any]]
) -> None:
    """End to end: the SAM worker reads the status under the storage name,
    POSTs it, and the published event still carries ``region_status``."""
    from scripts.curation.worker import bulk_writer
    from scripts.curation.worker.state import _ItemTask

    monkeypatch.setattr(region_fields_mod, '_default_region_fields', _OVERRIDE_STORAGE)
    monkeypatch.setattr(index_bootstrap, '_INDEXES_BOOTSTRAPPED', {'default'})
    from src.routers.curation import router as curation_router

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    api = TestClient(app)

    class _ForwardingClient:
        async def post(self, url: str, *, json: dict[str, Any], timeout: float) -> Any:
            return api.post(url.removeprefix('http://api'), json=json)

    monkeypatch.setattr(bulk_writer, '_EVENT_API_URL', 'http://api')
    monkeypatch.setattr(bulk_writer, '_EVENT_CLIENT', _ForwardingClient())
    task = _ItemTask.__new__(_ItemTask)
    task.crop_id = 'crop-1'
    task.update_doc = {_OVERRIDE_STORAGE.status: 'detected', _OVERRIDE_STORAGE.count: 2}
    await bulk_writer._publish_region_events([task])

    (event,) = captured_events
    assert event['type'] == 'crop.region_verified'
    assert event['region_status'] == 'detected'
    assert event['region_count'] == 2
