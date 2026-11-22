"""Tests for ``src/routers/curation/regions_fp.py`` over production-shaped
items (box lists + per-box vectors) in the query-evaluating fake.

Covers the region-cluster cards of the serving partition (``GET /regions/clusters``: the reads are
faked here and the SQL is ``tests/db/test_region_cluster_reads.py``'s), the "no centroids built yet" short-circuit and
the per-box rows of ``GET /regions/suspected_false_positives``.
"""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.config_test_stack import record_of
from curation.query_fakes import QueryFakeOpenSearch
from src.config import IndexRole, get_region_fields, index_name
from src.config.curation_accessors import base_curation_config
from src.db.repos import region_cluster_reads as reads
from src.domain.region_boxes import RegionBox, boxes_write_fields
from src.domain.wire_ids import to_wire
from src.services.clustering.region_fp import Match, Matches
from src.services.curation import region_fp_clusters
from src.services.curation.clustering.pool_snapshot import GOOD_BOX_STATES
from src.services.curation.region_box_embeddings import entry_for
from src.services.curation.region_rows import as_row
from src.services.curation.wire import serialize_record


# No-profile gating contract: this file exercises region routes, which
# require an active region profile (409 otherwise).
pytestmark = pytest.mark.usefixtures('reference_region_profile')


F = get_region_fields()
ITEMS = index_name(base_curation_config(), IndexRole.ITEMS)
PREFIX = '/curation/projects/default'
PART = uuid.UUID(int=500)


def _vec(*xyz: float) -> list[float]:
    v = np.asarray(xyz, dtype=np.float32)
    return (v / np.linalg.norm(v)).tolist()


A, B = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)


def _box(box_id: str, state: str = 'accepted', **over: Any) -> RegionBox:
    x = 0.1 * int(box_id[1:])
    return RegionBox(box_id=box_id, bbox_norm=(x, 0.1, x + 0.05, 0.3), state=state, **over)


def _item(
    crop_id: str,
    boxes: list[tuple[RegionBox, tuple[float, float, float] | None]],
    **extra: Any,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        'crop_id': crop_id,
        'image_path': f'/data/{crop_id}.jpg',
        **boxes_write_fields([b for b, _v in boxes], current_src={}),
        F.status: 'detected',
        **extra,
    }
    doc[F.box_embeddings] = [entry_for(b, _vec(*v)) for b, v in boxes if v is not None]
    return doc


_DOCS: dict[str, dict[str, Any]] = {}


def _wire_item(doc: dict[str, Any], crop_id: str) -> dict[str, Any]:
    """The wire item of a seeded document, served under its own (short) crop id."""
    base = {'image_id': uuid.UUID(int=1).hex, 'bbox_norm': [0.1, 0.1, 0.9, 0.9], **doc}
    item = serialize_record(record_of(base, 1))
    item.update(crop_id=crop_id, id=crop_id)
    return item


_ASKED: list[dict[str, Any]] = []
_PROJECT = uuid.UUID(int=77)


@pytest.fixture(autouse=True)
def _rows_from_the_docs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cards' and the matcher's rows come from the record (``rows_for_pairs``, read by
    ``tests/curation/test_region_pairs.py`` and ``tests/db/test_region_pair_rows.py``); here the
    clusters still come from the OpenSearch fake (lane S6c moves them), and the rows are built from
    the same docs. The matcher's candidates are the record's (``tests/curation/test_region_fp.py``)."""
    from src.routers.curation import regions_fp
    from src.services.curation import region_fp_clusters

    async def rows_for_pairs(
        _session: Any, project_id: Any, pairs: list[tuple[str, str | None, dict[str, Any]]]
    ) -> list[dict[str, Any]]:
        _ASKED.append({'project': project_id, 'pairs': pairs})
        return [
            as_row(_wire_item(_DOCS[crop_id], crop_id), box_id, **k)
            for crop_id, box_id, k in pairs
            if crop_id in _DOCS
        ]

    _ASKED.clear()
    monkeypatch.setattr(regions_fp, 'rows_for_pairs', rows_for_pairs)
    monkeypatch.setattr(region_fp_clusters, 'rows_for_pairs', rows_for_pairs)
    monkeypatch.setattr(regions_fp, 'current_project_id', lambda: _PROJECT)
    monkeypatch.setattr(region_fp_clusters, 'current_project_id', lambda: _PROJECT)


def _client(fake: Any) -> TestClient:
    from src.core.db_session import get_db
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    _DOCS.clear()
    _DOCS.update(fake.docs(ITEMS) if hasattr(fake, 'docs') else {})
    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake

    async def no_session() -> object:
        return object()

    app.dependency_overrides[get_db] = no_session
    return TestClient(app)


@pytest.fixture
def fp_store_dir(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv('OP_PROJECTS_DATA_ROOT', str(tmp_path))
    return tmp_path


def _save_centroid(vector: tuple[float, float, float], trained_at: str = 'T1') -> None:
    from src.services.detection.fp_store import FalsePositiveCentroidStore

    FalsePositiveCentroidStore().save(
        np.asarray([_vec(*vector)], dtype=np.float32),
        {'trained_at': trained_at, 'k': 1, 'n_boxes': 1, 'subids': ['a'], 'dim': 3},
    )


# ---------------------------------------------------------------------------
# cluster cards
# ---------------------------------------------------------------------------


def _serve_cards(
    monkeypatch: pytest.MonkeyPatch,
    cards: list[reads.RegionCard],
    reps: dict[uuid.UUID, list[tuple[uuid.UUID, str]]] | None = None,
    parts: list[uuid.UUID] | None = None,
) -> list[dict[str, Any]]:
    """The record answers ``cards`` and ``reps`` (the SQL is ``tests/db/test_region_cluster_reads.py``'s).
    Returns the arguments the reads were asked with."""
    from contextlib import asynccontextmanager

    asked: list[dict[str, Any]] = []

    @asynccontextmanager
    async def project_tx(_session: Any, _project: Any) -> Any:
        yield None

    async def serving(_session: Any, _project: Any) -> list[uuid.UUID]:
        return [PART] if parts is None else parts

    async def region_cards(_s: Any, _p: Any, partitions: Any, **kw: Any) -> list[reads.RegionCard]:
        asked.append({'parts': list(partitions), **kw})
        return cards if partitions else []

    async def region_representatives(
        _s: Any, _p: Any, _parts: Any, uids: Any, **kw: Any
    ) -> dict[uuid.UUID, list[tuple[uuid.UUID, str]]]:
        asked.append({'uids': list(uids), **kw})
        return reps or {}

    monkeypatch.setattr(region_fp_clusters, 'project_tx', project_tx)
    monkeypatch.setattr(reads, 'serving_partitions', serving)
    monkeypatch.setattr(reads, 'region_cards', region_cards)
    monkeypatch.setattr(reads, 'region_representatives', region_representatives)
    return asked


def _card(uid: uuid.UUID, **over: Any) -> reads.RegionCard:
    return reads.RegionCard(**{
        'cluster_uid': uid, 'size': 1, 'box_count': 1, 'validated': 0,
        'top_class': None, 'top_detector': None, **over,
    })  # fmt: skip


def _cards(client: TestClient, **params: Any) -> dict[str, dict[str, Any]]:
    body = client.get(f'{PREFIX}/regions/clusters', params=params).json()
    return {c['cluster_uid']: c for c in body['clusters']}


def test_cluster_cards_serve_the_display_name_the_item_clusters_do(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve_cards(
        monkeypatch,
        [
            _card(_crop(1), top_class='dog', top_detector='bus'),
            _card(_crop(2), top_detector='bus'),
            _card(_crop(3)),
        ],
    )
    cards = _cards(_client(QueryFakeOpenSearch({ITEMS: {}})))

    def named(n: int) -> tuple[str, str]:
        c = cards[str(_crop(n))]
        return c['display_name'], c['display_name_kind']

    assert named(1) == ('dog', 'class')
    assert named(2) == ('bus', 'detector')
    assert named(3) == ('', 'none')


def test_cluster_cards_keep_the_order_and_counts_of_the_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve_cards(
        monkeypatch,
        [
            _card(_crop(9), size=2, box_count=3, validated=1),
            _card(_crop(3), size=1, box_count=1),
        ],
    )
    body = _client(QueryFakeOpenSearch({ITEMS: {}})).get(f'{PREFIX}/regions/clusters').json()
    assert body['count'] == 2
    assert [c['cluster_uid'] for c in body['clusters']] == [str(_crop(9)), str(_crop(3))]
    nine = body['clusters'][0]
    assert (nine['size'], nine['box_count'], nine['validated_count']) == (2, 3, 1)


def test_cluster_cards_ask_for_the_good_boxes_and_pass_the_request_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _serve_cards(monkeypatch, [_card(_crop(1))])
    _cards(_client(QueryFakeOpenSearch({ITEMS: {}})), max_clusters=7, per_cluster=2, max_rank=3)
    cards_call, reps_call = asked
    assert cards_call['parts'] == [PART]
    assert (cards_call['states'], cards_call['max_rank'], cards_call['max_clusters']) == (
        GOOD_BOX_STATES,
        3,
        7,
    )
    assert reps_call['uids'] == [_crop(1)]
    assert (reps_call['states'], reps_call['max_rank'], reps_call['per_cluster']) == (
        GOOD_BOX_STATES,
        3,
        2,
    )


def test_a_project_with_no_served_region_partition_has_no_cards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve_cards(monkeypatch, [_card(_crop(1))], parts=[])
    client = _client(QueryFakeOpenSearch({ITEMS: {}}))
    assert client.get(f'{PREFIX}/regions/clusters').json() == {'clusters': [], 'count': 0}


def test_cluster_cards_serve_representative_rows_with_their_box_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    crop = to_wire(_crop(1))
    docs = {
        crop: _item(crop, [(_box('b1', cluster_uid='u9'), A), (_box('b2', cluster_uid='u4'), A)])
    }
    _serve_cards(monkeypatch, [_card(_crop(9))], {_crop(9): [(_crop(1), 'b1'), (_crop(2), 'b1')]})
    # The rows are built from these docs, keyed by the wire crop id the read's uuid becomes.
    client = _client(QueryFakeOpenSearch({ITEMS: docs}))
    _DOCS.clear()
    _DOCS.update(docs)

    nine = _cards(client)[str(_crop(9))]

    assert nine['representative_crop_ids'] == [to_wire(_crop(1)), to_wire(_crop(2))]
    assert nine['representative_box_ids'] == ['b1', 'b1']
    assert nine['representative_thumb_urls'][0].endswith(
        f'/crops/{to_wire(_crop(1))}/region_thumbnail?box_id=b1'
    )
    # A representative whose item no longer exists yields no row, never an error.
    (row,) = nine['representatives']
    assert (row['crop_id'], row['region_box_id']) == (to_wire(_crop(1)), 'b1')
    assert [b['box_id'] for b in row['region_boxes']] == ['b1', 'b2']


def test_the_cluster_cards_route_takes_no_search_service_dependency() -> None:
    import inspect

    from src.routers.curation import regions_fp

    assert 'opensearch' not in inspect.signature(regions_fp.list_region_clusters).parameters


# ---------------------------------------------------------------------------
# suspected false positives (one row per box)
# ---------------------------------------------------------------------------


def test_suspected_false_positives_short_circuits_when_no_centroids_built(
    fp_store_dir: Any,
) -> None:
    body = (
        _client(QueryFakeOpenSearch({ITEMS: {}}))
        .get(f'{PREFIX}/regions/suspected_false_positives')
        .json()
    )

    assert body['items'] == []
    assert body['total'] == body['total_rows'] == 0
    assert body['centroids_built'] is False


def _crop(n: int) -> uuid.UUID:
    return uuid.UUID(int=n)


def _suspected(
    monkeypatch: pytest.MonkeyPatch, hits: list[Match], docs: dict[str, dict[str, Any]]
) -> list[float]:
    """The matcher answers ``hits`` and the rows are built from ``docs`` (keyed by wire crop id).
    Returns the thresholds the matcher was asked with."""
    import contextlib

    from src.routers.curation import regions_fp

    asked: list[float] = []

    async def matches(_session: Any, _project: Any, _store: Any, threshold: float) -> Matches:
        asked.append(threshold)
        return Matches(scanned=len(hits), hits=hits)

    monkeypatch.setattr(regions_fp, 'match_candidates', matches)
    monkeypatch.setattr(regions_fp, 'project_tx', lambda *_a: contextlib.nullcontext())
    _DOCS.update(docs)
    return asked


def test_suspected_false_positives_are_boxes_not_items(
    fp_store_dir: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save_centroid(B)
    docs = {
        _crop(1).hex: _item(_crop(1).hex, [(_box('b1'), B), (_box('b2'), B)]),
        _crop(2).hex: _item(_crop(2).hex, [(_box('b1'), A), (_box('b2'), B)]),
    }
    hits = [
        Match(11, _crop(1), 'b2', 0.0, 0),
        Match(12, _crop(2), 'b2', 0.1, 0),
        Match(10, _crop(1), 'b1', 0.2, 0),
    ]
    client = _client(QueryFakeOpenSearch({ITEMS: {}}))
    _suspected(monkeypatch, hits, docs)

    resp = client.get(f'{PREFIX}/regions/suspected_false_positives')

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert [(r['crop_id'], r['region_box_id']) for r in body['items']] == [
        (_crop(1).hex, 'b2'),
        (_crop(2).hex, 'b2'),
        (_crop(1).hex, 'b1'),
    ]
    assert body['total'] == body['total_rows'] == 3
    assert all(r['nearest_fp_subid'] == 'a' for r in body['items'])
    assert body['items'][0]['suspected_fp_distance'] < body['items'][2]['suspected_fp_distance']
    assert body['centroids_built'] is True


def test_suspected_fp_rows_are_read_from_the_record_for_the_served_page_only(
    fp_store_dir: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save_centroid(B)
    docs = {_crop(i).hex: _item(_crop(i).hex, [(_box('b1'), B)]) for i in range(3)}
    hits = [Match(i, _crop(i), 'b1', 0.01 * i, 0) for i in range(3)]
    client = _client(QueryFakeOpenSearch({ITEMS: {}}))
    asked_thresholds = _suspected(monkeypatch, hits, docs)

    body = client.get(f'{PREFIX}/regions/suspected_false_positives?page_size=2').json()

    (asked,) = _ASKED
    assert asked['project'] == _PROJECT
    assert len(asked['pairs']) == 2 == len(body['items'])
    assert body['total'] == 3
    assert asked_thresholds == [0.35]
    assert all(
        set(keys) == {'suspected_fp_distance', 'nearest_fp_subid'} for *_p, keys in asked['pairs']
    )
    assert 'image_path' not in body['items'][0]


def test_suspected_fp_second_page_within_ttl_does_not_read_the_pool_again(
    fp_store_dir: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save_centroid(B)
    docs = {_crop(i).hex: _item(_crop(i).hex, [(_box('b1'), B)]) for i in range(3)}
    hits = [Match(i, _crop(i), 'b1', 0.01 * i, 0) for i in range(3)]
    client = _client(QueryFakeOpenSearch({ITEMS: {}}))
    asked = _suspected(monkeypatch, hits, docs)

    r1 = client.get(f'{PREFIX}/regions/suspected_false_positives?page=1&page_size=2')
    r2 = client.get(f'{PREFIX}/regions/suspected_false_positives?page=2&page_size=2')

    assert r1.status_code == r2.status_code == 200
    assert len(r1.json()['items']) == 2
    assert len(r2.json()['items']) == 1
    assert len(asked) == 1


def test_a_project_with_no_box_vectors_is_refused_not_served_as_empty(
    fp_store_dir: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib

    from src.routers.curation import regions_fp
    from src.services.clustering.run import RunRefused

    _save_centroid(B)

    async def refuse(*_a: Any) -> Matches:
        raise RunRefused('the project has no primary box embedding space')

    monkeypatch.setattr(regions_fp, 'match_candidates', refuse)
    monkeypatch.setattr(regions_fp, 'project_tx', lambda *_a: contextlib.nullcontext())

    resp = _client(QueryFakeOpenSearch({ITEMS: {}})).get(
        f'{PREFIX}/regions/suspected_false_positives'
    )

    assert resp.status_code == 409
    assert 'no primary box embedding space' in resp.json()['detail']


def test_the_suspected_route_takes_no_search_service_dependency() -> None:
    import inspect

    from src.routers.curation import regions_fp

    params = inspect.signature(regions_fp.suspected_false_positives).parameters
    assert 'opensearch' not in params
    assert 'fp_candidate_rows' not in inspect.getsource(regions_fp)


def test_building_centroids_queues_a_job(monkeypatch: pytest.MonkeyPatch) -> None:
    """The build is a job: 202 with its id, the threshold in its params."""
    from types import SimpleNamespace

    from src.core.db_session import get_db
    from src.routers.curation import regions_fp

    started: list[dict[str, Any]] = []

    async def fake_start(_session: Any, kind: str, project: Any, **kw: Any) -> Any:
        started.append({'kind': kind, **kw})
        return SimpleNamespace(job=SimpleNamespace(id='j-1'))

    monkeypatch.setattr(regions_fp, 'start_job', fake_start)
    monkeypatch.setattr(regions_fp, 'current_project_id', lambda: 'p')
    client = _client(QueryFakeOpenSearch({ITEMS: {}}))

    async def no_db() -> object:
        return object()

    client.app.dependency_overrides[get_db] = no_db  # type: ignore[attr-defined]

    resp = client.post(f'{PREFIX}/regions/fp_centroids/build', params={'auto_fp_threshold': 0.2})

    assert resp.status_code == 202, resp.text
    assert resp.json() == {'job_id': 'j-1', 'kind': 'region_fp_centroids'}
    assert started == [
        {
            'kind': 'region_fp_centroids',
            'params': {'auto_fp_threshold': 0.2},
            'requested_by': 'curation-api',
        }
    ]
