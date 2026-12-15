"""tests/db/_app_plan.py: the coverage sink, the spill refusal and the buffers reader (no database)."""

from __future__ import annotations

from typing import Any

import _app_plan
import pytest


class _Conn:
    """The two things ``app_explain`` asks of a connection before it takes the application role."""

    def __init__(self) -> None:
        self.ran: list[str] = []


def test_the_sink_gets_the_explained_statement_and_the_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink: list[dict[str, str]] = []
    monkeypatch.setattr(_app_plan, 'COVERAGE_SINK', sink)
    _app_plan._record_coverage(_Conn(), 'EXPLAIN (ANALYZE, FORMAT JSON) SELECT 1 FROM t')
    assert len(sink) == 1
    assert sink[0]['text'] == 'SELECT 1 FROM t'
    assert 'test_the_sink_gets_the_explained_statement_and_the_test' in sink[0]['node']


def test_nothing_is_recorded_without_a_sink(  # smoke: recording coverage returns without a sink
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_app_plan, 'COVERAGE_SINK', None)
    _app_plan._record_coverage(_Conn(), 'SELECT 1')


@pytest.mark.parametrize(
    'rows',
    [
        [('Sort Method: external merge  Disk: 4096kB',)],
        [('Hash  Buckets: 1024  Batches: 8  Memory Usage: 20kB  Disk: 1200kB',)],
        [([{'Plan': {'Sort Method': 'external merge', 'Sort Space Type': 'Disk'}}],)],
    ],
)
def test_a_plan_that_spilled_is_refused(rows: list[Any]) -> None:
    with pytest.raises(_app_plan.SpillInPlanError):
        _app_plan.refuses_spill(rows, 'SELECT 1')


@pytest.mark.parametrize(
    'rows',
    [
        [('Sort Method: quicksort  Memory: 25kB',)],
        [([{'Plan': {'Sort Method': 'quicksort', 'Sort Space Type': 'Memory'}}],)],
        [],
    ],
)
def test_an_in_memory_plan_passes(rows: list[Any]) -> None:
    assert _app_plan.refuses_spill(rows) is None


def test_buffers_are_hits_plus_reads_of_the_root() -> None:
    plan = {'Shared Hit Blocks': 7, 'Shared Read Blocks': 3, 'Plans': [{'Shared Hit Blocks': 99}]}
    assert _app_plan.buffers_touched(plan) == 10
    assert _app_plan.buffers_touched({}) == 0
