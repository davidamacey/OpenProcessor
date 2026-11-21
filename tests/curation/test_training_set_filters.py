"""The training-set filter fields: their clauses, the scope that feeds them and their query parameters.

Offline: the clauses are text over ``item_state s`` with every value bound; the row sets are checked
by ``tests/db/test_training_set_export.py`` and the plans by ``tests/db/test_training_set_export_plans.py``.
"""

from __future__ import annotations

import re
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.queries.item_filter import FilterScope, item_filter_sql
from src.db.queries.item_filter.training_set import detector_in_clause
from src.db.repos import item_reads
from src.domain.item_filter import ItemFilter
from src.domain.training_choice import DetectorRef, TrainingChoice
from src.routers.curation._item_filter_params import item_filter_query


PROJECT = uuid.UUID(int=7)
OFF = FilterScope(detector_family=(4, 9), excluded_detector_ids=(11, 12), project_id=PROJECT)
IN_SET = (
    '(s.class_validated AND NOT s.excluded AND s.review_dismissed_at IS NULL AND '
    '(s.detector_analyser_id IS NULL OR s.detector_analyser_id <> ALL(CAST(:flt0 AS integer[]))))'
)


def _sql(scope: FilterScope = OFF, **fields: Any):
    return item_filter_sql(ItemFilter(**fields), scope)


def test_the_condition_keeps_an_object_with_no_detector_and_an_empty_list_keeps_everything() -> (
    None
):
    assert detector_in_clause('s', ':x') == (
        '(s.detector_analyser_id IS NULL OR s.detector_analyser_id <> ALL(:x))'
    )


def test_detectors_match_the_resolved_family_of_analyser_ids() -> None:
    sql = _sql(detectors=['yolo11n@1'])
    assert sql.where == 's.detector_analyser_id = ANY(CAST(:flt0 AS integer[]))'
    assert sql.params == {'flt0': [4, 9]}


def test_an_unknown_detector_has_an_empty_family_and_matches_no_object() -> None:
    sql = _sql(FilterScope(project_id=PROJECT), detectors=['ghost@1'])
    assert sql.params == {'flt0': []}  # = ANY('{}') is false for every row


def test_in_the_training_set_is_what_an_export_selects() -> None:
    sql = _sql(in_training_set=True)
    assert sql.where == IN_SET
    assert sql.params == {'flt0': [11, 12]}


def test_out_of_the_training_set_is_exclusion_or_a_switched_off_validated_object() -> None:
    sql = _sql(in_training_set=False)
    assert sql.where == (
        's.class_id IS NOT NULL AND (s.excluded OR (s.class_validated AND NOT '
        '(s.detector_analyser_id IS NULL OR s.detector_analyser_id <> ALL(CAST(:flt0 AS integer[])))))'
    )
    assert sql.params == {'flt0': [11, 12]}


def test_a_filter_without_the_switched_off_detectors_refuses_instead_of_taking_every_detector_in() -> (
    None
):
    with pytest.raises(ValueError, match='switched-off detectors'):
        _sql(FilterScope(project_id=PROJECT), in_training_set=True)


def test_excluded_reason_reads_the_partial_index_predicate() -> None:
    sql = _sql(excluded_reason=['left_out_of_training', 'blurry'])
    assert sql.where == '(s.excluded AND s.excluded_reason = ANY(CAST(:flt0 AS text[])))'
    assert sql.params == {'flt0': ['left_out_of_training', 'blurry']}


def test_the_values_are_bound_never_written_into_the_text() -> None:
    sql = _sql(detectors=['x@1'], in_training_set=False, excluded_reason=['blurry'])
    assert set(re.findall(r':(flt\d+)', sql.where)) == set(sql.params)


def test_an_unset_filter_adds_no_conjunct_and_reads_nothing() -> None:
    assert _sql(FilterScope()).where == ''


def test_the_query_parameters_build_the_three_fields() -> None:
    f = item_filter_query(
        detector_id=['yolo11n@1', 'scrfd@2'],
        in_training_set=False,
        excluded_reason=['left_out_of_training'],
    )
    assert f.detectors == ['yolo11n@1', 'scrfd@2']
    assert f.in_training_set is False
    assert f.excluded_reason == ['left_out_of_training']


def test_an_unknown_exclude_reason_is_refused() -> None:
    with pytest.raises(ValueError, match='excluded_reason'):
        ItemFilter(excluded_reason=['because'])


class _Calls:
    def __init__(self) -> None:
        self.analyser_lookups: list[list[str]] = []
        self.choice_reads = 0


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> _Calls:
    seen = _Calls()
    ids = {'yolo11n@1': (4, 9), 'scrfd@2': (6,)}

    async def lookup(session: Any, refs: Any) -> dict[str, tuple[int, ...]]:
        seen.analyser_lookups.append([r.id for r in refs])
        return {r.id: ids[r.id] for r in refs if r.id in ids}

    async def choice(session: Any, project_id: uuid.UUID) -> TrainingChoice:
        seen.choice_reads += 1
        return TrainingChoice(3, (DetectorRef('scrfd@2', 'scrfd', '2'),))

    monkeypatch.setattr(item_reads, 'detector_analyser_ids', lookup)
    monkeypatch.setattr(item_reads, 'read_choice', choice)
    return seen


@pytest.mark.asyncio
async def test_the_scope_reads_nothing_when_neither_field_is_set(calls: _Calls) -> None:
    scope = await item_reads.resolve_scope(SimpleNamespace(), PROJECT, ItemFilter())  # type: ignore[arg-type]
    assert (scope.detector_family, scope.excluded_detector_ids) == ((), None)
    assert calls.analyser_lookups == []
    assert calls.choice_reads == 0


@pytest.mark.asyncio
async def test_the_scope_resolves_the_detectors_filter_to_every_analyser_of_each_id(
    calls: _Calls,
) -> None:
    f = ItemFilter(detectors=['yolo11n@1', 'ghost@9'])
    scope = await item_reads.resolve_scope(SimpleNamespace(), PROJECT, f)  # type: ignore[arg-type]
    assert scope.detector_family == (4, 9)
    assert scope.excluded_detector_ids is None
    assert calls.choice_reads == 0


@pytest.mark.asyncio
async def test_the_scope_takes_the_saved_choice_for_in_training_set(calls: _Calls) -> None:
    f = ItemFilter(in_training_set=True)
    scope = await item_reads.resolve_scope(SimpleNamespace(), PROJECT, f)  # type: ignore[arg-type]
    assert scope.excluded_detector_ids == (6,)
    assert calls.choice_reads == 1


@pytest.mark.asyncio
async def test_an_exports_own_ids_win_over_the_saved_choice(calls: _Calls) -> None:
    f = ItemFilter(in_training_set=True)
    scope = await item_reads.resolve_scope(
        SimpleNamespace(),  # type: ignore[arg-type]
        PROJECT,
        f,
        excluded_detector_ids=(4, 9),
    )
    assert scope.excluded_detector_ids == (4, 9)
    assert calls.choice_reads == 0
    assert calls.analyser_lookups == []
