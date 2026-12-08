"""``GET /training_cohorts/summary``: one matrix of classes x cohorts, counted without a per-class
fan-out. What the grouped counts return is ``tests/db/test_cohort_counts.py``."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.domain.item_filter import ItemFilter
from src.domain.list_totals import Total
from src.services.curation.cohort_summary import UNDECIDED_ID, CohortCount, build_summary
from src.services.curation.training_cohorts import cohort_catalog


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from src.services.curation.cohort_counts import CohortQuery


@dataclass
class _Class:
    class_id: int
    class_name: str
    deprecated: bool = False
    merged_into: int | None = None


def _count(total: int, groups: dict[Any, int]) -> CohortCount:
    return CohortCount(Total.exact(total), groups)


CLASSES: Any = [
    _Class(1, 'car'),
    _Class(2, 'dog'),
    _Class(3, 'bus', deprecated=True),
    _Class(4, 'old', merged_into=1),
]


def _results(**by_cohort: dict[Any, int]) -> dict[str, CohortCount]:
    return {
        c['id']: _count(sum(by_cohort.get(c['id'], {}).values()), by_cohort.get(c['id'], {}))
        for c in cohort_catalog()
    }


def test_each_cohort_count_lands_in_its_class_row() -> None:
    summary = build_summary(
        cohort_catalog(),
        _results(validated={1: 5, 2: 2}, needs_labeling={1: 7}),
        _count(0, {}),
        CLASSES,
    )
    rows = {r['class_name']: r for r in summary['rows']}
    assert set(rows) == {'car', 'dog'}  # a deprecated or merged class has no row
    assert rows['car']['counts']['validated'] == 5
    assert rows['car']['counts']['needs_labeling'] == 7
    assert rows['dog']['counts']['validated'] == 2
    assert rows['dog']['counts']['needs_labeling'] == 0
    totals = {c['id']: c['total'] for c in summary['cohorts']}
    assert totals['validated'] == 7


def test_every_row_carries_a_count_for_every_cohort() -> None:
    summary = build_summary(cohort_catalog(), _results(), _count(0, {}), CLASSES)
    ids = [c['id'] for c in summary['cohorts']]
    assert all(list(r['counts']) == ids for r in summary['rows'])


def test_undecided_proposals_count_under_the_class_of_that_name_or_a_row_of_their_own() -> None:
    summary = build_summary(
        cohort_catalog(),
        _results(),
        _count(10, {'car': 4, 'traffic light': 5, 'dog': 1}),
        CLASSES,
    )
    assert summary['cohorts'][-1]['id'] == UNDECIDED_ID
    assert summary['cohorts'][-1]['total'] == 10
    rows = {r['class_name']: r for r in summary['rows']}
    assert rows['car']['counts'][UNDECIDED_ID] == 4
    assert rows['dog']['counts'][UNDECIDED_ID] == 1
    # The registry has no such class: the detector's label is a row, after the real classes.
    light = rows['traffic_light']
    assert (light['class_id'], light['kind'], light['counts'][UNDECIDED_ID]) == (
        None,
        'detector',
        5,
    )
    assert [r['kind'] for r in summary['rows']] == ['class', 'class', 'detector']


def test_the_undecided_cohort_is_left_out_when_every_item_has_a_class() -> None:
    summary = build_summary(cohort_catalog(), _results(), _count(0, {}), CLASSES)
    assert UNDECIDED_ID not in [c['id'] for c in summary['cohorts']]
    assert all(UNDECIDED_ID not in r['counts'] for r in summary['rows'])


def test_a_cohort_whose_grouped_count_was_dropped_is_unknown_in_the_total_and_in_every_row() -> (
    None
):
    results = _results(validated={1: 5}, needs_labeling={1: 7})
    results['needs_labeling'] = CohortCount(Total.not_counted(), {}, groups_unknown=True)

    summary = build_summary(cohort_catalog(), results, _count(0, {}), CLASSES)

    totals = {c['id']: c for c in summary['cohorts']}
    assert (totals['needs_labeling']['total_unknown'], totals['validated']['total_unknown']) == (
        True,
        False,
    )
    for row in summary['rows']:
        assert row['counts_unknown'] == ['needs_labeling']
        assert (
            row['counts']['needs_labeling'] == 0
        )  # a placeholder: the marker says it means nothing


def test_a_capped_total_is_served_capped() -> None:
    results = _results()
    results['validated'] = CohortCount(Total.of_count(10_001, 10_000), {1: 9})

    summary = build_summary(cohort_catalog(), results, _count(0, {}), CLASSES)

    validated = next(c for c in summary['cohorts'] if c['id'] == 'validated')
    assert (validated['total'], validated['total_capped'], validated['total_unknown']) == (
        10_000,
        True,
        False,
    )


def test_an_undecided_cohort_that_was_not_counted_is_listed_unknown_not_left_out() -> None:
    undecided = CohortCount(Total.not_counted(), {}, groups_unknown=True)

    summary = build_summary(cohort_catalog(), _results(), undecided, CLASSES)

    last = summary['cohorts'][-1]
    assert (last['id'], last['total_unknown']) == (UNDECIDED_ID, True)
    assert all(UNDECIDED_ID in r['counts'] for r in summary['rows'])
    assert all(r['counts_unknown'] == [UNDECIDED_ID] for r in summary['rows'])


def test_a_total_over_its_budget_with_finished_groups_keeps_the_group_counts_known() -> None:
    results = _results(validated={1: 5})
    results['validated'] = CohortCount(Total.not_counted(), {1: 5})

    summary = build_summary(cohort_catalog(), results, _count(0, {}), CLASSES)

    assert next(c for c in summary['cohorts'] if c['id'] == 'validated')['total_unknown'] is True
    assert all(r['counts_unknown'] == [] for r in summary['rows'])


@pytest.mark.asyncio
async def test_the_reader_marks_a_cohort_unknown_when_its_grouped_count_ran_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.db.queries.item_filter import FilterSql
    from src.services.curation import cohort_counts

    async def where(*_a: Any) -> FilterSql:
        return FilterSql('', {})

    async def total(*_a: Any, **_k: Any) -> Total:
        return Total.exact(12)

    async def over_budget(*_a: Any, **_k: Any) -> None:
        return None

    @asynccontextmanager
    async def no_tx(*_a: Any) -> AsyncIterator[None]:
        yield

    monkeypatch.setattr(cohort_counts, 'project_tx', no_tx)
    monkeypatch.setattr(cohort_counts, '_where', where)
    monkeypatch.setattr(cohort_counts, 'count_items', total)
    monkeypatch.setattr(cohort_counts, 'grouped_item_counts', over_budget)

    query = cohort_counts.CohortQuery(ItemFilter())
    (found,), _undecided = await cohort_counts.cohort_summary_counts(
        cast('Any', object()), uuid.UUID(int=1), [query], query, cast('Any', object())
    )

    assert found.total.unknown is True  # the 12 the count did finish is not served for it
    assert found.groups_unknown is True
    assert found.groups == {}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Any:
    from src.core.db_session import get_db
    from src.routers.curation import _common, cohorts, router as curation_router

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)

    class _Registry:
        async def snapshot(self) -> Any:
            return SimpleNamespace(classes=CLASSES)

    async def no_session() -> Any:
        yield object()

    app.dependency_overrides[_common._registry_dep] = lambda: _Registry()
    app.dependency_overrides[get_db] = no_session
    calls: list[tuple[list[CohortQuery], CohortQuery]] = []

    async def counts(
        _session: Any,
        _project: Any,
        queries: list[CohortQuery],
        undecided: CohortQuery,
        _profile: Any,
    ) -> tuple[list[CohortCount], CohortCount]:
        calls.append((queries, undecided))
        return [_count(0, {}) for _ in queries], _count(0, {})

    monkeypatch.setattr(cohorts, 'cohort_summary_counts', counts)
    monkeypatch.setattr(cohorts, 'current_project_id', lambda: uuid.UUID(int=77))
    with TestClient(app) as c:
        c.calls = calls  # type: ignore[attr-defined]
        yield c


def test_the_route_asks_for_one_count_per_cohort_in_one_call(client: TestClient) -> None:
    r = client.get('/curation/projects/default/training_cohorts/summary')

    assert r.status_code == 200, r.text
    assert set(r.json()) == {'cohorts', 'rows'}
    (call,) = client.calls  # type: ignore[attr-defined]
    queries, _undecided = call
    # The catalog's cohorts, whatever the number of classes; the undecided one is its own query.
    assert len(queries) == len(cohort_catalog())


def test_the_queries_are_the_cohorts_own_filters_over_every_class(client: TestClient) -> None:
    client.get('/curation/projects/default/training_cohorts/summary')

    (queries, undecided), *_ = client.calls  # type: ignore[attr-defined]
    by_id = dict(zip((c['id'] for c in cohort_catalog()), queries, strict=True))
    assert by_id['validated'].item_filter.label_validated is True
    assert by_id['needs_labeling'].item_filter.label_validated is False
    assert by_id['low_confidence'].item_filter.classifier_conf_lt is not None
    assert all(q.item_filter.class_id is None for q in queries)
    assert undecided.item_filter.review_tab == 'to_label'
    assert undecided.mode is None


def test_a_region_cohort_is_asked_by_its_mode(client: TestClient) -> None:
    client.get('/curation/projects/default/training_cohorts/summary')

    (queries, _), *_ = client.calls  # type: ignore[attr-defined]
    modes = {q.mode for q in queries}
    # the catalog lists the region cohorts only with a region profile; whatever it lists is a mode
    assert modes - {None} == {c['id'] for c in cohort_catalog() if c['row_kind'] == 'region'}


def test_every_row_serves_the_words_for_its_class_and_detector_label() -> None:
    summary = build_summary(
        cohort_catalog(),
        _results(),
        _count(1, {'potted_plant': 1}),
        cast('Any', [*CLASSES, _Class(5, 'dining_table')]),
    )
    names = {r['class_name']: r['display_name'] for r in summary['rows']}
    assert names['dining_table'] == 'Dining table'
    assert names['potted_plant'] == 'Potted plant'
