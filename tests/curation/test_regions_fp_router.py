"""Tests for ``src/routers/curation/regions_fp.py`` over production-shaped
items (box lists + per-box vectors) in the query-evaluating fake.

Covers the region-cluster cards of the serving partition (``GET /regions/clusters``:
``size`` counts items and ``box_count`` boxes), the "no centroids built yet" short-circuit and
the per-box rows of ``GET /regions/suspected_false_positives``.
"""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.query_fakes import QueryFakeOpenSearch
from src.config import IndexRole, get_region_fields, index_name
from src.config.curation_accessors import base_curation_config
from src.domain.region_boxes import RegionBox, boxes_write_fields
from src.services.clustering.region_fp import Match, Matches
from src.services.curation.region_box_embeddings import entry_for
from src.services.curation.region_rows import as_row
from src.services.curation.wire import serialize_item
from src.services.embedding_spaces.readers import item_state_fields


# No-profile gating contract: this file exercises region routes, which
# require an active region profile (409 otherwise).
pytestmark = pytest.mark.usefixtures('reference_region_profile')


F = get_region_fields()
ITEMS = index_name(base_curation_config(), IndexRole.ITEMS)
PREFIX = '/curation/projects/default'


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
        state_fields = await item_state_fields()
        return [
            as_row(serialize_item(_DOCS[crop_id], crop_id, state_fields=state_fields), box_id, **k)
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


def test_cluster_cards_serve_the_display_name_the_item_clusters_do() -> None:
    docs = {
        'a1': _item('a1', [(_box('b1', cluster_uid='named'), A)], class_name='dog'),
        'a2': _item('a2', [(_box('b1', cluster_uid='named'), A)], class_name='dog'),
        'd1': _item('d1', [(_box('b1', cluster_uid='guess'), B)], detector_class_name='bus'),
        'n1': _item('n1', [(_box('b1', cluster_uid='bare'), (0.0, 0.0, 1.0))]),
    }
    client = _client(QueryFakeOpenSearch({ITEMS: docs}))

    cards = {
        c['cluster_uid']: c for c in client.get(f'{PREFIX}/regions/clusters').json()['clusters']
    }

    assert (cards['named']['display_name'], cards['named']['display_name_kind']) == ('dog', 'class')
    assert (cards['guess']['display_name'], cards['guess']['display_name_kind']) == (
        'bus',
        'detector',
    )
    assert (cards['bare']['display_name'], cards['bare']['display_name_kind']) == ('', 'none')


def test_cluster_cards_are_the_serving_clusters_largest_first() -> None:
    docs = {
        **{f'g{i}': _item(f'g{i}', [(_box('b1', cluster_uid='big'), A)]) for i in range(5)},
        'small': _item('small', [(_box('b1', cluster_uid='small'), B)]),
    }
    client = _client(QueryFakeOpenSearch({ITEMS: docs}))

    resp = client.get(f'{PREFIX}/regions/clusters')

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body['count'] == 2
    assert [c['cluster_uid'] for c in body['clusters']] == ['big', 'small']


def test_a_false_positive_box_is_not_a_card() -> None:
    docs = {'fp': _item('fp', [(_box('b1', 'false_positive', cluster_uid='u1'), B)])}
    client = _client(QueryFakeOpenSearch({ITEMS: docs}))

    assert client.get(f'{PREFIX}/regions/clusters').json() == {'clusters': [], 'count': 0}


def test_cluster_cards_count_items_and_boxes_separately() -> None:
    docs = {
        # two boxes of ONE item in cluster u9: size 1, box_count 2
        'two': _item('two', [(_box('b1', cluster_uid='u9'), A), (_box('b2', cluster_uid='u9'), A)]),
        'one': _item('one', [(_box('b1', cluster_uid='u9'), A)], **{F.validated: True}),
        'elsewhere': _item('elsewhere', [(_box('b1', cluster_uid='u3'), A)]),
    }
    client = _client(QueryFakeOpenSearch({ITEMS: docs}))

    cards = {
        c['cluster_uid']: c for c in client.get(f'{PREFIX}/regions/clusters').json()['clusters']
    }

    assert cards['u9']['size'] == 2
    assert cards['u9']['box_count'] == 3
    assert cards['u9']['validated_count'] == 1
    assert cards['u3']['size'] == cards['u3']['box_count'] == 1


def test_cluster_cards_serve_representative_rows_with_their_box_ids() -> None:
    docs = {'x': _item('x', [(_box('b1', cluster_uid='u9'), A), (_box('b2', cluster_uid='u4'), A)])}
    client = _client(QueryFakeOpenSearch({ITEMS: docs}))

    cards = {
        c['cluster_uid']: c for c in client.get(f'{PREFIX}/regions/clusters').json()['clusters']
    }

    nine = cards['u9']
    assert nine['representative_crop_ids'] == ['x']
    assert nine['representative_box_ids'] == ['b1']
    assert nine['representative_thumb_urls'][0].endswith('/crops/x/region_thumbnail?box_id=b1')
    (row,) = nine['representatives']
    assert (row['crop_id'], row['region_box_id']) == ('x', 'b1')
    assert [b['box_id'] for b in row['region_boxes']] == ['b1', 'b2']
    assert cards['u4']['representative_box_ids'] == ['b2']


def test_cluster_representatives_are_the_boxes_nearest_the_centre() -> None:
    docs = {
        f'c{i}': _item(f'c{i}', [(_box('b1', cluster_uid='u9', cluster_score=sc), A)])
        for i, sc in enumerate([0.1, 0.9, 0.5, 0.7])
    }
    # An unscored box must sort after every scored one.
    docs['unscored'] = _item('unscored', [(_box('b1', cluster_uid='u9'), A)])
    client = _client(QueryFakeOpenSearch({ITEMS: docs}))

    card = client.get(f'{PREFIX}/regions/clusters', params={'per_cluster': 3}).json()['clusters'][0]

    assert card['representative_crop_ids'] == ['c1', 'c3', 'c2']


def test_cluster_cards_ignore_rejected_and_unclustered_boxes() -> None:
    docs = {
        'rej': _item('rej', [(_box('b1', 'rejected', cluster_uid='u5'), A)]),
        'plain': _item('plain', [(_box('b1'), A)]),
    }
    client = _client(QueryFakeOpenSearch({ITEMS: docs}))

    assert client.get(f'{PREFIX}/regions/clusters').json() == {'clusters': [], 'count': 0}


def test_cluster_cards_surface_an_opensearch_error_as_503() -> None:
    class _BoomOS:
        async def search(self, **_kw: Any) -> dict[str, Any]:
            raise RuntimeError('cluster down')

    resp = _client(_BoomOS()).get(f'{PREFIX}/regions/clusters')

    assert resp.status_code == 503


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
    assert body['items'][0]['image_path'].startswith('/data/')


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
