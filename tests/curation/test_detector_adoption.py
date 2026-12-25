"""Adopt detector classes: the plan, the opinion row each item is given and the route."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from curation.seen_fakes import BOX, T0, seen
from src.domain.ingest_class_sources import DETECTOR_CLASS_SOURCE
from src.domain.results import DetectionResult
from src.services.curation.detector_adoption import DetectorCensus, plan_adoption
from src.services.curation.label_ops.adopt_merge import adoption_builder


if TYPE_CHECKING:
    import pytest

OP = '11111111-1111-4111-8111-111111111111'
CLASSES = {'car': (4, 'car'), 'traffic_light': (9, 'traffic_light')}


@dataclass
class _Entry:
    class_id: int
    class_name: str
    deprecated: bool = False
    group: str | None = None
    merged_into: int | None = None
    former_names: tuple[str, ...] = ()


class _Registry:
    def __init__(self, *entries: _Entry) -> None:
        self.classes = list(entries)


def test_the_plan_creates_the_unknown_names_and_skips_deprecated_and_region_classes() -> None:
    registry = _Registry(
        _Entry(1, 'car'),
        _Entry(2, 'bus', deprecated=True),
        _Entry(3, 'wheel', group='region'),
    )
    adoptable = {'car': 5, 'bus': 3, 'wheel': 2, 'zebra': 4}
    # 'okapi' is on an item a person already classed: it is not adoptable, but the registry
    # still lacks it, and every label the detector produced should be in the registry.
    seen = {**adoptable, 'okapi': 1}
    plan = plan_adoption(DetectorCensus(seen, adoptable), cast('Any', registry.classes))
    assert plan.create == ('okapi', 'zebra')
    assert plan.existing == {'car': (1, 'car')}
    # A deprecated class is never brought back and the region class never labels a whole item.
    assert set(plan.blocked) == {'bus', 'wheel'}
    assert plan.items == 9
    assert plan.blocked_items == 5


def test_the_plan_gives_a_renamed_class_the_label_it_had_and_blocks_a_retired_one() -> None:
    registry = _Registry(
        _Entry(1, 'automobile', former_names=('car',)),
        _Entry(2, 'coach', deprecated=True, former_names=('bus',)),
    )
    adoptable = {'car': 5, 'bus': 3}
    plan = plan_adoption(DetectorCensus(adoptable, adoptable), cast('Any', registry.classes))
    assert plan.existing == {'car': (1, 'automobile')}
    assert plan.blocked == ('bus',)
    assert plan.create == ()


def test_a_name_with_no_slug_is_neither_planned_nor_counted() -> None:
    registry = _Registry(_Entry(1, 'car'))
    adoptable = {'car': 5, '  ': 3, '!!!': 2}
    plan = plan_adoption(DetectorCensus(adoptable, adoptable), cast('Any', registry.classes))
    assert plan.create == ()
    assert plan.items == 5


def _detected(name: str | None = 'car') -> DetectionResult:
    return DetectionResult(
        'detector', 'primary', '1', BOX, T0, class_name=name, confidence=0.8, analyser_id=1
    )


def _adopt(name: str | None = 'car', **state: Any) -> Any:
    build = adoption_builder(CLASSES, OP, 5)
    return build(seen(detection=_detected(name), **state))


def test_adoption_writes_one_opinion_row_never_a_claim() -> None:
    act = _adopt()
    assert list(act.claims) == []  # a machine opinion is not a person's act
    [write] = act.results
    assert write.table == 'class_opinions'
    [row] = write.rows
    assert row['source'] == 'adopted_detector'
    assert (row['class_name'], row['class_id_hint'], row['outcome']) == ('car', 4, 'matched')
    assert (row['analyser_id'], row['op_id'], row['confidence']) == (5, uuid.UUID(OP), 0.8)
    assert act.classified == {
        'class_id': 4,
        'class_name': 'car',
        'class_source': DETECTOR_CLASS_SOURCE,  # a guess, never a human label
    }


def test_adoption_leaves_a_classed_locked_or_unknown_item_alone() -> None:
    assert _adopt(class_id=7, class_name='truck').empty
    assert _adopt(class_validated=True).empty
    assert _adopt(holdout=True).empty
    assert _adopt(excluded=True).empty  # excluded after the id snapshot was taken
    assert _adopt('zebra').empty
    assert _adopt(None).empty


URL = '/curation/projects/default/label_ops/adopt_detector'
PROJECT = uuid.uuid4()

# what the detector named and what became of it: three adoptable, then one item for each way an item is
# kept out (a class, a person's validation, an exclusion, the holdout) and one with no detector label
ITEMS = [
    {'detector_class_name': 'car'},
    {'detector_class_name': 'car'},
    {'detector_class_name': 'zebra'},
    {'detector_class_name': 'car', 'class_id': 1},
    {'detector_class_name': 'car', 'class_validated': True},
    {'detector_class_name': 'car', 'excluded': True},
    {'detector_class_name': 'car', 'holdout': True},
    {'detector_class_name': None},
]
DETECTOR_NAMES = ['car', 'okapi', 'zebra']  # okapi: every item that carries it already has a class


def _client(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, Any, list[dict[str, Any]]]:
    from _curation_app import shared_curation_app

    from curation.sqlite_record import bind, make_db
    from src.routers.curation import _common, label_ops as router_module, router as curation_router
    from src.services.curation import detector_adoption as service

    registry = _Registry(_Entry(1, 'car'))
    db = make_db(ITEMS, project=PROJECT)
    monkeypatch.setattr(router_module, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(service, 'detector_names', AsyncMock(return_value=DETECTOR_NAMES))
    monkeypatch.setattr(
        service,
        'ensure_detector_classes',
        AsyncMock(
            side_effect=lambda names: {slug: (20 + n, name) for n, (slug, name) in enumerate(names)}
        ),
    )
    queued: list[dict[str, Any]] = []

    async def start(*_args: Any, **kwargs: Any) -> Any:
        queued.append(kwargs)
        return uuid.uuid4(), SimpleNamespace(id=uuid.uuid4())

    monkeypatch.setattr(service.label_op_record, 'start', start)

    class _Snapshot:
        async def snapshot(self) -> Any:
            return registry

    app = shared_curation_app(curation_router)
    app.dependency_overrides[_common._registry_dep] = lambda: _Snapshot()
    bind(app, monkeypatch, db, router_module, service)
    return TestClient(app), db, queued


def test_a_dry_run_counts_the_adoptable_items_of_the_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _db, queued = _client(monkeypatch)
    resp = client.post(URL, json={})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body['dry_run'] is True
    # car: two adoptable (the classed, validated, excluded and held-out ones never count); zebra: one
    assert body['items'] == 3
    # okapi and zebra have no registry class yet
    assert body['classes_to_create'] == ['okapi', 'zebra']
    assert (body['blocked'], body['op_id']) == ([], None)
    assert queued == []


def test_a_real_run_queues_the_operation_with_the_adoptable_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, db, queued = _client(monkeypatch)
    resp = client.post(URL, json={'dry_run': False})
    assert resp.status_code == 202, resp.text
    body = resp.json()
    assert body['op_id'] is not None
    assert body['job_id'] is not None
    assert body['classes_to_create'] == ['okapi', 'zebra']
    [call] = queued
    adoptable = {
        r[0] for r in db.execute('SELECT crop_id FROM item_state WHERE item_key IN (1, 2, 3)')
    }
    assert set(call['ids']) == adoptable
    assert call['op'].selected == 3
    assert body['remaining'] == 0


def test_a_real_run_with_nothing_to_label_queues_no_job(monkeypatch: pytest.MonkeyPatch) -> None:
    client, db, queued = _client(monkeypatch)
    db.execute('UPDATE item_state SET class_id = 1')
    resp = client.post(URL, json={'dry_run': False})
    assert resp.status_code == 200, resp.text
    assert (resp.json()['op_id'], resp.json()['job_id']) == (None, None)
    assert queued == []
