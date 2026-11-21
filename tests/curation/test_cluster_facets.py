"""``GET {P}/clusters/{cluster_uid}/facets``: the service shapes the counts the record returns, and
the route serves them (the SQL is read at size by ``tests/db/test_cluster_card_reads.py``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import TypeAdapter

from curation._cluster_cards_helpers import Record, curation_client, uid
from src.db.repos import cluster_card_reads as reads
from src.schemas.curation.clusters import ClusterFacets
from src.services.curation import cluster_cards, cluster_facets


if TYPE_CHECKING:
    import pytest


URL = '/curation/projects/default'


def _rows(**over: Any) -> reads.FacetRows:
    base: dict[str, Any] = {
        'total': 8,
        'validated': 2,
        'unvalidated': 6,
        'confidence_missing': 1,
        'confidence_bins': [1, 1, 0, 0, 0, 2, 0, 0, 0, 3],
        'review_tabs': {'outliers': 1, 'vlm_low_conf': 2, 'detector_disagreements': 0},
        'detector_classes': [('car', 5), ('bus', 2)],
        'class_sources': [('vlm', 6), ('human', 2)],
    }
    base.update(over)
    return reads.FacetRows(**base)


def test_the_facets_have_the_documented_shape_and_validate() -> None:
    got = cluster_facets.facets_from_rows(str(uid(1)), _rows())
    TypeAdapter(ClusterFacets).validate_python(got)
    assert got['total'] == 8
    assert got['validation'] == {'validated': 2, 'unvalidated': 6}
    assert got['detector_classes'] == [
        {'value': 'car', 'count': 5, 'label': None},
        {'value': 'bus', 'count': 2, 'label': None},
    ]
    assert got['detector_confidence_missing'] == 1


def test_confidence_bins_are_ten_fixed_bins_with_an_open_last_one() -> None:
    bins = cluster_facets.facets_from_rows(str(uid(1)), _rows())['detector_confidence']
    assert [b['min'] for b in bins] == [round(i / 10, 1) for i in range(10)]
    assert bins[0]['max'] == 0.1
    assert bins[-1]['max'] is None
    assert [b['count'] for b in bins] == [1, 1, 0, 0, 0, 2, 0, 0, 0, 3]


def test_review_tabs_follow_the_shown_order_with_a_label_and_leave_out_an_uncounted_tab() -> None:
    tabs = cluster_facets.facets_from_rows(str(uid(1)), _rows())['review_tabs']
    assert [t['value'] for t in tabs] == ['detector_disagreements', 'outliers', 'vlm_low_conf']
    assert all(t['label'] for t in tabs)
    assert 'all' not in {t['value'] for t in tabs}  # reads the probe results, not on the record


def test_an_empty_cluster_has_empty_facets() -> None:
    got = cluster_facets.facets_from_rows(str(uid(1)), reads.empty_facets())
    assert got['total'] == 0
    assert got['detector_classes'] == []
    assert [b['count'] for b in got['detector_confidence']] == [0] * 10


def test_the_confidence_edges_cover_every_value_once() -> None:
    edges = reads.confidence_edges()
    his = [hi for _lo, hi in edges[:-1]]
    assert his == [lo for lo, _hi in edges[1:]]
    assert edges[-1][1] is None


def test_the_route_serves_the_counts_of_the_cluster(monkeypatch: pytest.MonkeyPatch) -> None:
    async def facet_rows(*_a: Any, **_k: Any) -> reads.FacetRows:
        return _rows()

    client = curation_client(monkeypatch, Record([]))
    monkeypatch.setattr(cluster_facets.reads, 'facet_rows', facet_rows)
    monkeypatch.setattr(cluster_facets, 'project_tx', cluster_cards.project_tx)
    monkeypatch.setattr(cluster_facets, 'current_project_id', lambda: uid(7))
    body = client.get(f'{URL}/clusters/{uid(1)}/facets').json()
    assert body['cluster_uid'] == str(uid(1))
    assert body['total'] == 8


def test_a_malformed_cluster_uid_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    client = curation_client(monkeypatch, Record([]))
    assert client.get(f'{URL}/clusters/not-a-uid/facets').status_code == 422
