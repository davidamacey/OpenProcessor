"""Per-class dataset thresholds are backend constants, served as data.

The frontend's adequacy tiers (ok/low/critical at 500/100), the export
test-holdout minimum (5) and the augmentation target clamp (500..3000)
now come from ``src/services/curation/dataset_thresholds.py`` — the same
constants the training preflight enforces — on ``/train/preflight``,
``/stats/classes``, ``/classes`` and ``/test_holdout/stats``.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.services.curation import dataset_thresholds as thresholds
from src.services.curation.class_counts import ClassCounts


EXPECTED = {
    'block_below': thresholds.HARD_MIN_CROPS_PER_CLASS,
    'warn_below': thresholds.WARN_MIN_CROPS_PER_CLASS,
    'min_test_per_class': thresholds.MIN_TEST_CROPS_PER_CLASS,
    'min_train_per_class': thresholds.MIN_TRAIN_INSTANCES_PER_CLASS,
    'min_val_per_class': thresholds.MIN_VAL_INSTANCES_PER_CLASS,
    'aug_target_min': thresholds.AUG_TARGET_MIN,
    'aug_target_max': thresholds.AUG_TARGET_MAX,
}


@pytest.mark.parametrize(
    ('n', 'tier'),
    [(0, 'block'), (19, 'block'), (20, 'warn'), (499, 'warn'), (500, 'ok'), (9000, 'ok')],
)
def test_adequacy(n: int, tier: str) -> None:
    assert thresholds.adequacy(n) == tier


@pytest.mark.parametrize(('n', 'target'), [(0, 500), (800, 800), (5000, 3000)])
def test_aug_target(n: int, target: int) -> None:
    assert thresholds.aug_target(n) == target


def test_preflight_uses_the_same_constants() -> None:
    from src.services.curation import holdout
    from src.services.training import preflight_checks as preflight

    assert preflight.HARD_MIN_CROPS_PER_CLASS == thresholds.HARD_MIN_CROPS_PER_CLASS
    assert preflight.WARN_MIN_CROPS_PER_CLASS == thresholds.WARN_MIN_CROPS_PER_CLASS
    assert preflight.MIN_TEST_CROPS_PER_CLASS == thresholds.MIN_TEST_CROPS_PER_CLASS
    assert holdout.MIN_TEST_PER_CLASS == thresholds.MIN_TEST_CROPS_PER_CLASS
    assert thresholds.dataset_thresholds() == EXPECTED


class _Entry:
    def __init__(self, cid: int, name: str) -> None:
        self.class_id = cid
        self.class_name = name
        self.group = ''
        self.deprecated = False
        self.sample_count = 0
        self.validated_count = 0
        self.hotkey_letter = None


class _Reg:
    classes = [_Entry(1, 'a'), _Entry(2, 'b'), _Entry(3, 'c')]

    async def snapshot(self, *_a: Any, **_k: Any) -> Any:

        return self.load()

    def load(self) -> _Reg:
        return self


def _stats_client(monkeypatch: pytest.MonkeyPatch, counts: ClassCounts) -> TestClient:
    """``/stats/classes`` over fixed summary counts."""
    import uuid

    from src.core.db_session import get_db
    from src.routers.curation import router as curation_router

    async def no_session() -> Any:
        yield None

    monkeypatch.setattr('src.routers.curation.get_class_registry', _Reg)
    monkeypatch.setattr(
        'src.services.curation.stats_classes.read_class_counts', AsyncMock(return_value=counts)
    )
    monkeypatch.setattr(
        'src.services.curation.stats_classes.current_project_id', lambda: uuid.uuid4()
    )
    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[get_db] = no_session
    return TestClient(app)


def _client(monkeypatch: pytest.MonkeyPatch, search_resp: dict[str, Any]) -> TestClient:
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    fake = AsyncMock()
    fake.search = AsyncMock(return_value=search_resp)
    fake.count = AsyncMock(return_value={'count': 0})
    monkeypatch.setattr('src.routers.curation.get_class_registry', _Reg)
    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    return TestClient(app)


def _client_with_fake(
    monkeypatch: pytest.MonkeyPatch, search_resp: dict[str, Any]
) -> tuple[TestClient, AsyncMock]:
    """Same wiring as :func:`_client`, but also hands back the fake so a
    test can assert on the request body it was called with."""
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    fake = AsyncMock()
    fake.search = AsyncMock(return_value=search_resp)
    fake.count = AsyncMock(return_value={'count': 0})
    monkeypatch.setattr('src.routers.curation.get_class_registry', _Reg)
    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    return TestClient(app), fake


_BY_CLASS = {
    'aggregations': {
        'by_class': {
            'buckets': [
                {'key': 1, 'doc_count': 900, 'validated': {'doc_count': 600}},
                {'key': 2, 'doc_count': 300, 'validated': {'doc_count': 150}},
                {'key': 3, 'doc_count': 30, 'validated': {'doc_count': 10}},
            ]
        },
        'by_cluster': {'buckets': []},
    }
}


def test_stats_classes_serves_adequacy_and_aug_target(monkeypatch: pytest.MonkeyPatch) -> None:
    r = _stats_client(
        monkeypatch,
        ClassCounts(count={1: 900, 2: 300, 3: 30}, validated={1: 600, 2: 150, 3: 10}),
    ).get('/curation/projects/default/stats/classes')
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['thresholds'] == EXPECTED
    rows = {c['class_id']: c for c in body['classes']}
    assert (rows[1]['adequacy'], rows[1]['aug_target'], rows[1]['aug_gap']) == ('ok', 600, 0)
    assert (rows[2]['adequacy'], rows[2]['aug_target'], rows[2]['aug_gap']) == ('warn', 500, 350)
    assert rows[3]['adequacy'] == 'block'


def test_classes_list_serves_adequacy(monkeypatch: pytest.MonkeyPatch) -> None:
    r = _client(monkeypatch, _BY_CLASS).get('/curation/projects/default/classes')
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['thresholds'] == EXPECTED
    assert {c['class_id']: c['adequacy'] for c in body['classes']} == {
        1: 'ok',
        2: 'warn',
        3: 'block',
    }


_BY_CLASS_WITH_HOLDOUT_AND_EXCLUDED = {
    'aggregations': {
        'by_class': {
            'buckets': [
                {
                    'key': 1,
                    'doc_count': 900,
                    'validated': {'doc_count': 600},
                    'validated_test_holdout': {'doc_count': 5},
                    'validated_excluded': {'doc_count': 3},
                },
                {
                    'key': 2,
                    'doc_count': 30,
                    'validated': {'doc_count': 10},
                    'validated_test_holdout': {'doc_count': 5},
                    'validated_excluded': {'doc_count': 0},
                },
            ]
        },
        'by_cluster': {'buckets': []},
    }
}


def test_stats_classes_serves_trainable_minus_holdout_and_excluded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The frontend used to compute validated - holdout client-side, and
    never accounted for class_excluded crops at all. /stats/classes now
    serves the real trainable count and its gap to the hard minimum."""
    counts = ClassCounts(
        count={1: 900, 2: 30},
        validated={1: 600, 2: 10},
        validated_test_holdout={1: 5, 2: 5},
        validated_excluded={1: 3, 2: 0},
    )
    r = _stats_client(monkeypatch, counts).get('/curation/projects/default/stats/classes')
    assert r.status_code == 200, r.text
    rows = {c['class_id']: c for c in r.json()['classes']}
    assert rows[1]['validated_count'] == 600
    assert rows[1]['trainable'] == 600 - 5 - 3
    assert rows[1]['trainable_gap'] == 0
    assert rows[2]['trainable'] == 10 - 5 - 0
    assert rows[2]['trainable_gap'] == thresholds.HARD_MIN_CROPS_PER_CLASS - (10 - 5)


def test_classes_list_serves_trainable_minus_holdout_and_excluded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = _client(monkeypatch, _BY_CLASS_WITH_HOLDOUT_AND_EXCLUDED).get(
        '/curation/projects/default/classes'
    )
    assert r.status_code == 200, r.text
    rows = {c['class_id']: c for c in r.json()['classes']}
    assert rows[1]['trainable'] == 600 - 5 - 3
    assert rows[2]['trainable'] == 10 - 5 - 0
    assert rows[2]['trainable_gap'] == thresholds.HARD_MIN_CROPS_PER_CLASS - (10 - 5)


def test_classes_has_no_cluster_aggregation(monkeypatch: pytest.MonkeyPatch) -> None:
    """The class list counts items by class; the integer cluster ids it once bucketed
    (cluster_size) are gone."""
    resp = {
        'aggregations': {
            'by_class': {'buckets': [{'key': 1, 'doc_count': 5, 'validated': {'doc_count': 5}}]},
        }
    }
    client, fake = _client_with_fake(monkeypatch, resp)
    r = client.get('/curation/projects/default/classes')
    assert r.status_code == 200, r.text

    assert 'by_cluster' not in fake.search.call_args.kwargs['body']['aggs']
    rows = {c['class_id']: c for c in r.json()['classes']}
    assert rows[1]['sample_count'] == 5
    assert 'cluster_size' not in rows[1]


def test_holdout_stats_flags_deficient_classes(monkeypatch: pytest.MonkeyPatch) -> None:
    resp = {
        'hits': {'total': {'value': 12}},
        'aggregations': {
            'by_class': {'buckets': [{'key': 1, 'doc_count': 9}, {'key': 2, 'doc_count': 3}]}
        },
    }
    r = _client(monkeypatch, resp).get('/curation/projects/default/test_holdout/stats')
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['min_test_per_class'] == thresholds.MIN_TEST_CROPS_PER_CLASS
    assert {b['key']: b['deficient'] for b in body['by_class']} == {1: False, 2: True}


def test_holdout_stats_tracks_total_hits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without track_total_hits, OpenSearch silently caps the
    reported total at 10000 even when more docs match -- add it to the
    request so /test_holdout/stats never lies about the real count."""
    resp = {
        'hits': {'total': {'value': 12}},
        'aggregations': {'by_class': {'buckets': []}},
    }
    client, fake = _client_with_fake(monkeypatch, resp)
    r = client.get('/curation/projects/default/test_holdout/stats')
    assert r.status_code == 200, r.text

    body = fake.search.call_args.kwargs['body']
    assert body['track_total_hits'] is True
