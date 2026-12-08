"""The stage of a memory: draft while the period is still collecting photos, else ready."""

from __future__ import annotations

import datetime as dt

import pytest

from src.domain.memory_stage import stage_of


TODAY = dt.date(2026, 11, 27)
READY_AT = dt.datetime(2026, 11, 20, 3, 0, tzinfo=dt.UTC)


@pytest.mark.parametrize('kind', ['event', 'trip', 'calendar'])
def test_a_period_that_ended_inside_the_quiet_days_is_a_draft(kind: str) -> None:
    assert stage_of(kind, TODAY - dt.timedelta(days=1), TODAY, 7, None) == 'draft'
    assert stage_of(kind, TODAY, TODAY, 7, None) == 'draft'
    assert stage_of(kind, TODAY - dt.timedelta(days=6), TODAY, 7, None) == 'draft'


@pytest.mark.parametrize('kind', ['event', 'trip', 'calendar'])
def test_it_is_ready_when_the_quiet_days_have_passed(kind: str) -> None:
    assert stage_of(kind, TODAY - dt.timedelta(days=7), TODAY, 7, None) == 'ready'
    assert stage_of(kind, dt.date(2019, 6, 14), TODAY, 7, None) == 'ready'


def test_a_period_still_running_or_ahead_is_a_draft() -> None:
    assert stage_of('calendar', TODAY + dt.timedelta(days=3), TODAY, 7, None) == 'draft'


@pytest.mark.parametrize(
    'kind', ['period', 'on_this_day', 'person', 'holiday', 'birthday', 'theme', 'prompt']
)
def test_a_kind_whose_period_does_not_collect_is_always_ready(kind: str) -> None:
    assert stage_of(kind, TODAY, TODAY, 7, None) == 'ready'


def test_once_ready_at_is_set_it_stays_ready() -> None:
    assert stage_of('trip', TODAY, TODAY, 7, READY_AT) == 'ready'


def test_zero_quiet_days_makes_everything_ready() -> None:
    assert stage_of('event', TODAY, TODAY, 0, None) == 'ready'
