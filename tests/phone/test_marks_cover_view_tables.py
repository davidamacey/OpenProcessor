"""Every table a phone's view reads is watched by a marking trigger or named as read-time only, with a reason.

Chapter 16 INTERFACE section 4, the guard test: it compiles the view clauses of every exclusion rule kind
(saved, so the decisions are read, and unsaved) and the tile reader's statement (``TILES_SQL``), collects the
tables after ``FROM`` and ``JOIN`` and the tables a ``SECURITY DEFINER`` read function of ``schema_0024``
reads, and fails for a table that is neither a trigger table of ``src/db/phone_marks.py`` nor in its
``READ_TIME_ONLY`` list. So a writer, a cascade or a later lane that changes what a phone sees through a
new table fails here until that table is marked or reasoned about.
"""

from __future__ import annotations

import re
import uuid

import pytest

from src.db import phone_marks
from src.db.migrations.schema_0024.definer_reads import CREATE_STATEMENTS
from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter.exclusions import ExclusionSql
from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos.library_tiles import TILES_SQL
from src.domain.library_visibility import ActiveRule, view_clauses


# ``IS DISTINCT FROM`` compares values: what follows it is no table
_TABLE = re.compile(
    r'\b(?:(?<!DISTINCT )FROM|JOIN)\s+(?:public\.)?([a-z_][a-z0-9_]*)\b(?!\s*\()', re.IGNORECASE
)
_CALL = re.compile(r'\bpublic\.([a-z_][a-z0-9_]*)\s*\(')
_DEFINED = re.compile(r'FUNCTION public\.(\w+)\(')

SUBJECTS: dict[str, tuple[dict[str, object], ...]] = {
    'person': ({'entity_key': 5},),
    'class': ({'class_name': 'dog'},),
    'text': ({'text': 'beach'},),
    'date_range': ({'from': '2020-01-01', 'to': '2020-02-01'},),
    'annual_date': ({'month': 3, 'day': 4},),
    'place': (
        {'country_code': 'PT'},
        {'country_code': 'PT', 'admin1': '14'},
        {'locality': 2267057},
        {'bbox': [-9.3, 38.6, -9.0, 38.8]},
    ),
    'album': ({},),
}
"""One subject of each rule kind ``exclusions.predicate`` serves (a place in each of its forms)."""


def _definer_tables() -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for statement in CREATE_STATEMENTS:
        name = _DEFINED.search(statement)
        assert name, statement
        found[name.group(1)] = set(_TABLE.findall(statement))
    return found


def tables_read(sql: str) -> set[str]:
    """The tables ``sql`` reads, through the read functions it calls too; a function whose body this
    test cannot read fails closed."""
    definers = _definer_tables()
    tables = set(_TABLE.findall(sql))
    for called in _CALL.findall(sql):
        assert called in definers, f'{called}: a function whose tables the guard cannot read'
        tables |= definers[called]
    return tables


def _rule(kind: str, subject: dict[str, object], rule_key: int | None) -> ActiveRule:
    return ActiveRule(
        rule_key=rule_key,
        subject_kind=kind,
        level='hide',
        subject=subject,
        person_key=7 if kind == 'person' else None,
        album_id=str(uuid.uuid4()) if kind == 'album' else None,
    )


def _view_sql(rule: ActiveRule) -> str:
    scope = LibraryScope(
        project_id=uuid.uuid4(),
        location_policy='store',
        class_families={'dog': (1, 2)},
        class_family_names={'dog': ('dog', 'puppy')},
    )
    where = ' AND '.join(view_clauses([rule], ExclusionSql(scope, Binder())))
    # the clauses test the row of ``photo_state s``, as ``query.build()`` and ``view_filter`` apply them
    return f'SELECT s.photo_key FROM photo_state s WHERE {where}'  # nosec B608  compiled fragments


CASES = [
    pytest.param(
        _view_sql(_rule(kind, subject, key)), id=f'{kind}-{i}-{"saved" if key else "preview"}'
    )
    for kind, subjects in SUBJECTS.items()
    for i, subject in enumerate(subjects)
    for key in (11, None)
]


def _unwatched(sql: str) -> set[str]:
    return tables_read(sql) - phone_marks.trigger_tables() - set(phone_marks.READ_TIME_ONLY)


def test_a_distinct_comparison_reads_no_table() -> None:
    sql = 'SELECT 1 FROM geo_places xg WHERE xg.admin1_code IS NOT DISTINCT FROM pp.admin1'
    assert tables_read(sql) == {'geo_places'}


def test_every_rule_kind_the_view_serves_is_compiled() -> None:
    from src.db.models.library_advanced import RULE_SUBJECT_KINDS

    assert set(SUBJECTS) == set(RULE_SUBJECT_KINDS)


@pytest.mark.parametrize('sql', CASES)
def test_every_table_a_view_rule_reads_is_marked_or_read_time_only(sql: str) -> None:
    assert _unwatched(sql) == set()


def test_every_table_the_tile_statement_reads_is_marked_or_read_time_only() -> None:
    assert {'photo_state', 'photos', 'photo_files'} <= tables_read(TILES_SQL)
    assert _unwatched(TILES_SQL) == set()


def test_a_planted_table_in_the_tile_statement_fails_the_guard() -> None:
    planted = TILES_SQL.replace(
        'LEFT JOIN photo_places pl',
        'LEFT JOIN photo_signals sg ON sg.photo_key = s.photo_key LEFT JOIN photo_places pl',
    )
    assert planted != TILES_SQL
    assert _unwatched(planted) == {'photo_signals'}


def test_every_read_time_table_gives_its_reason_and_is_not_also_watched() -> None:
    assert all(len(reason) > 40 for reason in phone_marks.READ_TIME_ONLY.values())
    assert not set(phone_marks.READ_TIME_ONLY) & phone_marks.trigger_tables()
