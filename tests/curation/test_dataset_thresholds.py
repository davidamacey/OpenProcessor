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

from src.db.repos.class_counts import ClassCountRow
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


def _classes_client(monkeypatch: pytest.MonkeyPatch, counts: ClassCounts) -> TestClient:
    """``/classes`` over fixed summary counts (the statement: tests/db/test_stats_routes.py)."""
    from _class_registry_fake import serve_class_counts

    from src.routers.curation import router as curation_router

    monkeypatch.setattr('src.routers.curation.get_class_registry', _Reg)
    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    serve_class_counts(app, monkeypatch, lambda: (0, 0, 0), listing=lambda: counts)
    return TestClient(app)


def _holdout_client(
    monkeypatch: pytest.MonkeyPatch, total: int, rows: list[ClassCountRow]
) -> TestClient:
    """``/test_holdout/stats`` over fixed summary reads (the statements:
    tests/db/test_holdout_freeze.py)."""
    import uuid
    from contextlib import asynccontextmanager

    from src.core.db_session import get_db
    from src.routers.curation import router as curation_router
    from src.services.curation import holdout_freeze

    async def no_session() -> Any:
        yield None

    @asynccontextmanager
    async def no_tx(*_a: Any) -> Any:
        yield

    monkeypatch.setattr(holdout_freeze, 'current_project_id', lambda: uuid.uuid4())
    monkeypatch.setattr(holdout_freeze, 'project_tx', no_tx)
    monkeypatch.setattr(holdout_freeze, 'holdout_total', AsyncMock(return_value=total))
    monkeypatch.setattr(holdout_freeze, 'class_count_rows', AsyncMock(return_value=rows))
    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[get_db] = no_session
    return TestClient(app)


def _count(class_id: int, holdout: int) -> ClassCountRow:
    return ClassCountRow(class_id, holdout + 5, holdout + 2, holdout, 0, holdout)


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
    counts = ClassCounts(count={1: 900, 2: 300, 3: 30}, validated={1: 600, 2: 150, 3: 10})
    r = _classes_client(monkeypatch, counts).get('/curation/projects/default/classes')
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['thresholds'] == EXPECTED
    assert {c['class_id']: c['adequacy'] for c in body['classes']} == {
        1: 'ok',
        2: 'warn',
        3: 'block',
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
    counts = ClassCounts(
        count={1: 900, 2: 30},
        validated={1: 600, 2: 10},
        validated_test_holdout={1: 5, 2: 5},
        validated_excluded={1: 3, 2: 0},
    )
    r = _classes_client(monkeypatch, counts).get('/curation/projects/default/classes')
    assert r.status_code == 200, r.text
    rows = {c['class_id']: c for c in r.json()['classes']}
    assert rows[1]['trainable'] == 600 - 5 - 3
    assert rows[2]['trainable'] == 10 - 5 - 0
    assert rows[2]['trainable_gap'] == thresholds.HARD_MIN_CROPS_PER_CLASS - (10 - 5)


def test_classes_has_no_cluster_aggregation(monkeypatch: pytest.MonkeyPatch) -> None:
    """The class list counts items by class; the integer cluster ids it once bucketed
    (cluster_size) are gone."""
    client = _classes_client(monkeypatch, ClassCounts(count={1: 5}, validated={1: 5}))
    r = client.get('/curation/projects/default/classes')
    assert r.status_code == 200, r.text
    rows = {c['class_id']: c for c in r.json()['classes']}
    assert rows[1]['sample_count'] == 5
    assert 'cluster_size' not in rows[1]


def test_holdout_stats_flags_deficient_classes(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [_count(2, 3), _count(1, 9), _count(4, 0)]
    r = _holdout_client(monkeypatch, 12, rows).get('/curation/projects/default/test_holdout/stats')
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['total'] == 12
    assert body['min_test_per_class'] == thresholds.MIN_TEST_CROPS_PER_CLASS
    assert body['by_class'] == [
        {'key': 1, 'doc_count': 9, 'deficient': False},
        {'key': 2, 'doc_count': 3, 'deficient': True},
    ]


def test_holdout_stats_total_is_the_summary_total_not_the_listed_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The total comes from its own read, so a count past what a list would hold is never capped."""
    r = _holdout_client(monkeypatch, 25_000, [_count(1, 3)]).get(
        '/curation/projects/default/test_holdout/stats'
    )
    assert r.status_code == 200, r.text
    assert r.json()['total'] == 25_000
