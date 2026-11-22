"""One rule for which list a photo shows in: trashed beats hidden beats archived beats shown."""

from __future__ import annotations

import datetime as dt
import itertools
import re

import pytest

from src.domain.library_visibility import (
    ARCHIVED,
    HIDDEN,
    SHOWN,
    TRASHED,
    VISIBILITY_SQL,
    visibility,
)


TRASH_TIME = dt.datetime(2026, 11, 1, tzinfo=dt.UTC)
COMBINATIONS = list(itertools.product((None, TRASH_TIME), (False, True), (False, True)))


def _expected(trashed_at: dt.datetime | None, hidden: bool, archived: bool) -> int:
    if trashed_at is not None:
        return TRASHED
    if hidden:
        return HIDDEN
    return ARCHIVED if archived else SHOWN


def test_the_values_are_the_ones_the_timeline_summary_stores() -> None:
    assert (SHOWN, ARCHIVED, HIDDEN, TRASHED) == (0, 1, 2, 3)


@pytest.mark.parametrize(('trashed_at', 'hidden', 'archived'), COMBINATIONS)
def test_all_eight_combinations(
    trashed_at: dt.datetime | None, hidden: bool, archived: bool
) -> None:
    assert visibility(trashed_at, hidden, archived) == _expected(trashed_at, hidden, archived)


def test_trashed_beats_hidden_beats_archived_beats_shown() -> None:
    assert visibility(TRASH_TIME, True, True) == TRASHED
    assert visibility(None, True, True) == HIDDEN
    assert visibility(None, False, True) == ARCHIVED
    assert visibility(None, False, False) == SHOWN


def _case_value(trashed_at: dt.datetime | None, hidden: bool, archived: bool) -> int:
    """Evaluate ``VISIBILITY_SQL`` for one row: its ``WHEN`` arms in order, each a known flag."""
    flags = {
        'trashed_at IS NOT NULL': trashed_at is not None,
        'hidden': hidden,
        'archived': archived,
    }
    arms = re.findall(r'WHEN (.+?) THEN (\d)', VISIBILITY_SQL)
    assert [condition for condition, _ in arms] == list(flags), 'an arm the test does not know'
    for condition, value in arms:
        if flags[condition]:
            return int(value)
    default = re.search(r'ELSE (\d) END', VISIBILITY_SQL)
    assert default
    return int(default.group(1))


@pytest.mark.parametrize(('trashed_at', 'hidden', 'archived'), COMBINATIONS)
def test_the_sql_form_gives_the_same_value_on_the_same_eight_rows(
    trashed_at: dt.datetime | None, hidden: bool, archived: bool
) -> None:
    assert _case_value(trashed_at, hidden, archived) == visibility(trashed_at, hidden, archived)
