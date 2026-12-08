"""One rule for which list a photo shows in: trashed beats hidden beats archived beats shown; and
which exclusion rule reaches which surface, by level."""

from __future__ import annotations

import datetime as dt
import itertools
import re
from typing import TYPE_CHECKING

import pytest

from src.domain.library_visibility import (
    ARCHIVED,
    HIDDEN,
    SHOW_LESS_WEIGHT,
    SHOWN,
    TRASHED,
    VISIBILITY_SQL,
    ActiveRule,
    created_clauses,
    has_view,
    left_out_by_surface,
    show_less_weight,
    view_clauses,
    visibility,
)


if TYPE_CHECKING:
    from collections.abc import Sequence


TRASH_TIME = dt.datetime(2026, 11, 1, tzinfo=dt.UTC)
COMBINATIONS = list(itertools.product((None, TRASH_TIME), (False, True), (False, True)))


def _expected(trashed_at: dt.datetime | None, hidden: bool, archived: bool) -> int:
    if trashed_at is not None:
        return TRASHED
    if hidden:
        return HIDDEN
    return ARCHIVED if archived else SHOWN


def test_the_values_are_the_ones_the_timeline_summary_stores() -> None:
    assert (SHOWN, ARCHIVED, HIDDEN, TRASHED) == (0, 1, 2, 3)  # locked (4) is in test_locked_folder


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
        'locked': False,  # the locked arm is first; its own cases are in tests/library/test_locked_folder.py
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


# --- exclusion rules: which rule reaches which surface (20_p2b_curate.md section 2.1) ------------

LEVELS = ('show_less', 'block', 'hide')
KINDS = ('person', 'class', 'text', 'date_range', 'annual_date', 'place', 'album')


class _Sql:
    """Each rule's test is the name ``r<key>`` and the unprocessed test ``u``, so a clause set is
    evaluated as Python on one photo's flags."""

    def excluded(self, rules: Sequence[ActiveRule]) -> str:
        return ' OR '.join(f'r{r.rule_key}' for r in rules)

    def unprocessed(self) -> str:
        return 'u'


def _rule(key: int, level: str, kind: str = 'class') -> ActiveRule:
    return ActiveRule(rule_key=key, subject_kind=kind, level=level, subject={})


def _kept(clauses: list[str], flags: dict[str, bool]) -> bool:
    """Whether a photo with ``flags`` passes every conjunct of ``clauses``, each ``NOT (t OR t ...)``
    over the tokens of :class:`_Sql`."""
    for clause in clauses:
        assert clause.startswith('NOT ('), clause
        assert clause.endswith(')'), clause
        if any(flags[t] for t in clause[len('NOT (') : -1].split(' OR ')):
            return False
    return True


@pytest.mark.parametrize('level', LEVELS)
@pytest.mark.parametrize('kind', KINDS)
def test_each_level_on_each_surface(level: str, kind: str) -> None:
    rules = [_rule(1, level, kind)]
    matched = {'r1': True, 'u': False}
    unmatched = {'r1': False, 'u': False}
    views, created = view_clauses(rules, _Sql()), created_clauses(rules, _Sql())
    assert _kept(views, matched) is (level != 'hide')
    assert _kept(created, matched) is (level == 'show_less')
    assert _kept(views, unmatched)
    assert _kept(created, unmatched)
    assert has_view(rules) is (level == 'hide')
    assert left_out_by_surface(level, 7) == {
        'views': 7 if level == 'hide' else 0,
        'created': 0 if level == 'show_less' else 7,
        'send_to_project': 0 if level == 'show_less' else 7,
    }


def test_no_rule_gives_no_clause() -> None:
    assert view_clauses([], _Sql()) == []
    assert created_clauses([], _Sql()) == []
    assert show_less_weight([], _Sql()) == '1.0'
    assert not has_view([])


def test_any_matching_rule_leaves_a_photo_out() -> None:
    rules = [_rule(1, 'hide'), _rule(2, 'hide'), _rule(3, 'block')]
    views = view_clauses(rules, _Sql())
    assert _kept(views, {'r1': False, 'r2': False, 'r3': True})
    assert not _kept(views, {'r1': False, 'r2': True, 'r3': False})
    created = created_clauses(rules, _Sql())
    assert not _kept(created, {'r1': False, 'r2': False, 'r3': True})
    assert _kept(created, {'r1': False, 'r2': False, 'r3': False})


@pytest.mark.parametrize('level', LEVELS)
def test_a_person_rule_fails_closed_on_an_unprocessed_photo(level: str) -> None:
    """INTERFACE section 7: while a person rule exists an unprocessed photo is never in a created
    output, and is out of the views while a hide-level person rule exists."""
    rules = [_rule(1, level, 'person')]
    waiting = {'r1': False, 'u': True}
    assert _kept(view_clauses(rules, _Sql()), waiting) is (level != 'hide')
    assert not _kept(created_clauses(rules, _Sql()), waiting)


@pytest.mark.parametrize('level', LEVELS)
def test_a_rule_of_another_kind_does_not_fail_closed(level: str) -> None:
    rules = [_rule(1, level, 'class')]
    waiting = {'r1': False, 'u': True}
    assert _kept(view_clauses(rules, _Sql()), waiting)
    assert _kept(created_clauses(rules, _Sql()), waiting)


def test_show_less_is_a_weight_on_created_outputs_only() -> None:
    rules = [_rule(1, 'show_less'), _rule(2, 'hide')]
    weight = show_less_weight(rules, _Sql())
    assert weight == f'(CASE WHEN (r1) THEN {SHOW_LESS_WEIGHT} ELSE 1.0 END)'
    assert show_less_weight([_rule(2, 'block')], _Sql()) == '1.0'
