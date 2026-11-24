"""Plans of the statements the exclusion rules add or change (pending the wave run: PostgreSQL 18,
the 100,000-face library of ``_library_people_seed`` beside a 200,000-photo neighbour).

Each case plans the statement the module sends (built by the module, so a changed query is the one
planned) under a view of hide rules, names the index it must use and requires that the large tables
its rule tests probe (``faces``, ``face_state``, ``photo_exclusions``, ``exclusion_candidates``) are
never scanned in full. A rule test is a probe per photo: the person rule on
``ix_face_state_person_entity_key`` and ``ix_faces_photo_key``, a decision on the primary key of
``photo_exclusions``, a candidate on the unique index of ``exclusion_candidates``. The timeline page
under 20 rules reads ``ix_photo_state_taken``; the grouped month count and the person counts read the
library's photos once, so ``photo_state`` is read through its project index, never by a sequential scan.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import _library_people_seed as seed
import psycopg
import pytest

from src.db.queries.library_filter import capped_count_sql
from src.db.queries.library_filter.exclusions import (
    DECIDED_PHOTOS_SQL,
    RULE_TALLIES_SQL,
    subset_sql,
)
from src.db.queries.library_filter.objects import LibraryScope
from src.db.queries.library_filter.time import grouped_buckets_sql
from src.db.repos import core_reads, library_people_reads as people, library_search_reads as suggest
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_visibility import ActiveRule
from src.services.library import query
from src.services.library.exclusion_filters import view_filter_of


pytestmark = pytest.mark.db

_PROJECT, _PERSON = uuid.UUID(int=2), 987_654_321
_PROBED = ('faces', 'face_state', 'photo_exclusions', 'exclusion_candidates')


def _psycopg(statement: Any) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


def _rules(n: int) -> tuple[ActiveRule, ...]:
    """``n`` hide rules: a person rule, then date ranges (one per year back from 2025)."""
    person = ActiveRule(1, 'person', 'hide', {}, person_key=_PERSON)
    dates = tuple(
        ActiveRule(
            2 + i, 'date_range', 'hide', {'from': f'{2025 - i}-06-01', 'to': f'{2025 - i}-06-02'}
        )
        for i in range(n - 1)
    )
    return (person, *dates)


def _scope(n: int) -> LibraryScope:
    return LibraryScope(project_id=_PROJECT, location_policy='store', exclusion_rules=_rules(n))


_VIEW = view_filter_of(_scope(2))
_TIMELINE = query.build(_scope(20), query.ListSpec(LibraryFilterSpec()))
_ONE_RULE = query.build(_scope(2), query.ListSpec(LibraryFilterSpec()))


def _built(sql: str, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return _psycopg(sql), params


# (case, index alternatives, statement, bound values beside the planner's)
CASES: tuple[tuple[str, str, tuple[str, dict[str, Any]]], ...] = (
    ('timeline page under 20 rules', 'ix_photo_state_taken',
     _built(*_TIMELINE.statement('v', None, 101))),
    ('grouped month count under a hide rule', 'ix_photo_state_taken|ix_face_state_person_entity_key',
     _built(grouped_buckets_sql(_ONE_RULE.where, 'month'), dict(_ONE_RULE.params))),
    ('capped total under a hide rule', 'ix_photo_state_taken|ix_face_state_person_entity_key',
     _built(capped_count_sql(_ONE_RULE.where, cap_param='cap'), {**_ONE_RULE.params, 'cap': 10_001})),
    ('visible photo keys of 200', 'pk_photo_state',
     _built(subset_sql(_VIEW.where), {**_VIEW.params})),
    ('rule tallies', 'ix_photo_exclusions_rule', _built(RULE_TALLIES_SQL, {})),
    ('decided photos before a delete', 'ix_photo_exclusions_rule', _built(DECIDED_PHOTOS_SQL, {})),
    ('person photo counts in view', 'ix_face_state_person_entity_key',
     _built(people._PHOTO_COUNTS + ''.join(f' AND {w}' for w in _VIEW.where) + ' GROUP BY 1',
            dict(_VIEW.params))),
    ('people page in view', 'ix_entity_state_list',
     _built(people.people_page_statement(
         people.PEOPLE_SORTS['photos'], include_hidden=False, named=None, keyset_sql='',
         view=people.PeopleView([_PERSON], _VIEW.where, _VIEW.params)),
         {**_VIEW.params, 'exclude': [_PERSON]})),
    ('a person faces in view', 'ix_face_state_person_entity_key',
     _built(people.faces_page_statement(people.FACE_SORT, keyset_sql='', view=_VIEW.where),
            dict(_VIEW.params))),
    ('people suggestions in view', 'ix_entity_state_list',
     _built(suggest._kept(suggest._PEOPLE, suggest._PERSON_IN_VIEW, _VIEW.where),
            {**_VIEW.params, 'pattern': 'a%', 'n': 8, 'exclude': [], 'owning': ['assigned', 'confirmed']})),
    ('core word search in view', 'ix_photo_search_doc',
     _built(core_reads._ocr_hits_sql(False, _VIEW.where),
            {**_VIEW.params, 'ocr_query': 'stop:*', 'min_score': 0.0})),
    ('a face photo in view (the core face filter)', 'pk_photo_state',
     _built('SELECT f.face_key FROM faces f WHERE f.photo_key = ANY(CAST(%(keys)s AS bigint[])) AND '
            + _VIEW.on('f.photo_key')[0], dict(_VIEW.params))),
)  # fmt: skip


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        people_seed = seed.seed_people(conn, app_role=pg.settings.user('app'))
        conn.execute(
            'INSERT INTO photo_state (photo_key, project_id, taken_local, revision, updated_at) '
            'SELECT photo_key, project_id, created_at, 1, now() FROM photos WHERE project_id = %s '
            'ON CONFLICT (photo_key) DO UPDATE SET taken_local = EXCLUDED.taken_local',
            (people_seed.project,),
        )
        for table in ('photo_state', 'entity_state', 'photo_exclusions', 'exclusion_candidates'):
            conn.execute(f'ANALYZE {table}')
        conn.execute('VACUUM (ANALYZE) faces')
        yield (
            conn,
            {
                'p': people_seed.project,
                'project': people_seed.project,
                'k': people_seed.person_keys[0],
                'keys': people_seed.photo_keys[:200],
                'states': ['assigned', 'confirmed'],
                'limit': 101,
                'persons': people_seed.person_keys[:100],
                'search_limit': 101,
            },
        )


def _rebound(params: dict[str, Any], project: uuid.UUID, person: int) -> dict[str, Any]:
    swap = {_PROJECT: project, _PERSON: person}
    return {
        name: [swap.get(v, v) for v in value] if isinstance(value, list) else swap.get(value, value)
        for name, value in params.items()
    }


@pytest.mark.parametrize(('case', 'index', 'built'), CASES, ids=[c[0] for c in CASES])
def test_each_exclusion_statement_uses_its_index_and_never_scans_a_probed_table(
    planner, case: str, index: str, built: tuple[str, dict[str, Any]]
) -> None:
    conn, base = planner
    statement, bound = built
    params = {**base, **_rebound(bound, base['p'], base['k']), 'limit': 101}
    plan = '\n'.join(r[0] for r in conn.execute('EXPLAIN ' + statement, params).fetchall())
    assert any(i in plan for i in index.split('|')), f'{case}: none of {index} is used:\n{plan}'
    for table in (*_PROBED, 'photo_state'):
        assert f'Seq Scan on {table}' not in plan, f'{case}:\n{plan}'
