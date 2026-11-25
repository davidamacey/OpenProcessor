"""The sweep's decision from the marks of the readings (pure)."""

from __future__ import annotations

import datetime as dt

import pytest

from src.domain.region_text_watermark import (
    EMPTY,
    SETTLE_S,
    Step,
    decide,
    is_newer,
    mark_of,
    with_mark,
)


NOW = dt.datetime(2026, 1, 1, 12, 0, 0, tzinfo=dt.UTC)
OLD = NOW - dt.timedelta(seconds=SETTLE_S + 1)
FRESH = NOW - dt.timedelta(seconds=SETTLE_S - 1)


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        ({'seen': [3, 4]}, (3, 4)),
        ({'seen': [3]}, EMPTY),
        ({'seen': [3, -1]}, EMPTY),
        ({'seen': [True, 1]}, EMPTY),
        ({'seen': 'x'}, EMPTY),
        ({}, EMPTY),
        (None, EMPTY),
        ([1, 2], EMPTY),
    ],
)
def test_a_mark_is_read_or_empty(value: object, expected: tuple[int, int]) -> None:
    assert mark_of(value, 'seen') == expected


@pytest.mark.parametrize(
    ('current', 'voted', 'expected'),
    [
        ((5, 0), (4, 0), True),
        ((4, 9), (4, 0), True),
        ((4, 0), (4, 0), False),
        ((3, 0), (4, 0), False),  # readings were erased: nothing to vote on
        ((0, 0), (0, 0), False),
    ],
)
def test_a_mark_is_newer_when_any_part_is_past_the_voted_one(
    current: tuple[int, int], voted: tuple[int, int], expected: bool
) -> None:
    assert is_newer(current, voted) is expected


def step(value: object, updated_at: dt.datetime | None, current, *, pending: bool = False) -> Step:
    return decide(value, updated_at, current, pending=pending, now=NOW)


def test_a_project_with_no_readings_does_nothing() -> None:
    assert step(None, None, EMPTY) is Step.IDLE


def test_readings_and_no_state_row_are_noted_first() -> None:
    assert step(None, None, (7, 0)) is Step.OBSERVE


def test_a_mark_that_moved_since_it_was_seen_is_noted_again() -> None:
    value = {'seen': [7, 0], 'voted': [3, 0]}
    assert step(value, OLD, (9, 0)) is Step.OBSERVE


def test_a_mark_unchanged_for_the_settle_time_starts_a_vote() -> None:
    value = {'seen': [7, 0], 'voted': [3, 0]}
    assert step(value, OLD, (7, 0)) is Step.START


def test_a_mark_noted_a_moment_ago_waits() -> None:
    value = {'seen': [7, 0], 'voted': [3, 0]}
    assert step(value, FRESH, (7, 0)) is Step.IDLE


def test_work_waiting_for_the_region_stage_defers_the_vote() -> None:
    value = {'seen': [7, 0], 'voted': [3, 0]}
    assert step(value, OLD, (7, 0), pending=True) is Step.IDLE


def test_a_voted_mark_means_nothing_new() -> None:
    value = {'seen': [7, 0], 'voted': [7, 0]}
    assert step(value, OLD, (7, 0)) is Step.IDLE


def test_with_mark_keeps_the_other_mark() -> None:
    assert with_mark({'seen': [1, 2]}, 'voted', (3, 4)) == {'seen': [1, 2], 'voted': [3, 4]}
    assert with_mark(None, 'seen', (1, 2)) == {'seen': [1, 2]}
