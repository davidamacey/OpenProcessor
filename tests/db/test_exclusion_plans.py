"""Plans of the statements the exclusion rules add or change (pending the wave run: PostgreSQL 18,
the 100,000-face library of ``_library_people_seed`` beside a 200,000-photo neighbour).

Each case plans the statement the module sends (built by the module, so a changed query is the one
planned) under a view of hide rules, names the index it must use and requires that the large tables
its rule tests probe (``faces``, ``face_state``, ``photo_exclusions``, ``exclusion_candidates``) are
never scanned in full. A rule test is a probe per photo: the person rule on
``ix_face_state_person_entity_key`` and ``ix_faces_photo_key``, a decision on the primary key of
``photo_exclusions``, a candidate on the unique index of ``exclusion_candidates``. The timeline page
under 20 rules reads ``ix_photo_state_taken``; the person counts read the library's photos once, so
``photo_state`` is read through its project index, never by a sequential scan. The month counts and
the total of the whole library under a hide rule are the stored summary less the photos the rules
hide (``query.hidden_of``): each rule kind read through its own index, then one primary-key probe of
``photo_state`` per photo, so their cost follows the hidden photos (recorded at 1% and 20%).
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any

import _library_people_seed as seed
import psycopg
import pytest
from _app_plan import APP_ROLE, app_explain, app_plan_with_bodies
from _library_people_seed import SEED_TIMEOUT_S, text_world
from _people_handle import PEOPLE_TABLES, people_from_handle, people_handle
from _research_seed import make_profile
from _vector_world import _plan_run
from fixtures.seed_cache import Seed, seed_handle

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter.exclusions import (
    ALBUM_KEY_SQL,
    AUDIT_SQL,
    DECIDED_PHOTOS_SQL,
    DELETE_ALL_RULES_SQL,
    DELETE_PERSON_RULES_SQL,
    DELETE_RULE_SQL,
    ENTITY_ID_SQL,
    ENTITY_NAMES_SQL,
    INSERT_RULE_SQL,
    PERSON_MERGES_SQL,
    RULE_COUNT_SQL,
    RULE_TALLIES_SQL,
    UPDATE_RULE_SQL,
    VIEW_REVISIONS_SQL,
    hidden_count_sql,
    hidden_months_sql,
    hidden_photos_sql,
    left_out_fingerprint_sql,
    rule_counts_sql,
    shared_left_out_keys_sql,
    subset_sql,
    tests_sql,
)
from src.db.queries.library_filter.objects import LibraryScope
from src.db.queries.library_filter.time import grouped_buckets_sql
from src.db.repos import (
    core_people_reads as core_people,
    core_reads,
    library_albums as albums_repo,
    library_people_reads as people,
    library_search_reads as suggest,
    library_track_reads as tracks,
    near_dup,
)
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_visibility import ActiveRule
from src.services.library import query
from src.services.library.exclusion_filters import ViewFilter, view_filter_of


pytestmark = [pytest.mark.db, pytest.mark.timeout(SEED_TIMEOUT_S)]

_PROJECT, _PERSON = uuid.UUID(int=2), 987_654_321
_PROBED = ('faces', 'face_state', 'photo_exclusions', 'exclusion_candidates')
_RULE_BASE, _RULES = 900_000_000, 200
"""The seeded rules take the keys after ``_RULE_BASE`` (far above any key the identity hands out),
so the statements bind the keys the decisions and candidates name."""
_RULE_KEYS = [_RULE_BASE + 1 + i for i in range(_RULES)]
_DECIDED_EVERY, _CANDIDATE_EVERY = 400, 200
"""One photo in ``_DECIDED_EVERY`` has a decision under each rule (250 per rule, half forced, half
released: 50,000 rows), and every photo is a candidate of one rule (500 per rule: 100,000 rows)."""


def _psycopg(statement: Any) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


def _rules(n: int) -> tuple[ActiveRule, ...]:
    """``n`` hide rules: a person rule, then date ranges (one per year back from 2025)."""
    person = ActiveRule(_RULE_KEYS[0], 'person', 'hide', {}, person_key=_PERSON)
    dates = tuple(
        ActiveRule(
            _RULE_KEYS[1 + i],
            'date_range',
            'hide',
            {'from': f'{2025 - i}-06-01', 'to': f'{2025 - i}-06-02'},
        )
        for i in range(n - 1)
    )
    return (person, *dates)


def _scope(n: int) -> LibraryScope:
    return LibraryScope(project_id=_PROJECT, location_policy='store', exclusion_rules=_rules(n))


_VIEW = view_filter_of(_scope(2))
_TIMELINE = query.build(_scope(20), query.ListSpec(LibraryFilterSpec()))
_ONE_RULE = query.build(_scope(2), query.ListSpec(LibraryFilterSpec()))


def _hidden(scope: LibraryScope) -> query.HiddenList:
    hidden = query.hidden_of(scope, query.ListSpec(LibraryFilterSpec()))
    assert hidden is not None
    return hidden


_HIDDEN = _hidden(_scope(2))
_COUNTS, _DATE_COUNT = Binder(prefix='xr'), Binder(prefix='xd')
_YEARLY = ActiveRule(_RULE_KEYS[2], 'annual_date', 'hide', {'month': 6, 'day': 5, 'span_days': 0})
_YEARLY_COUNT = Binder(prefix='xy')
_SHARED = Binder(prefix='xs')
_LEFT_OUT = shared_left_out_keys_sql(_rules(2), _scope(2), _SHARED)
_WRITTEN = {
    'subject_kind': 'person', 'subject': '{}', 'level': 'hide', 'enabled': True, 'note': None,
    'revision': 1, 'rule_id': None,
}  # fmt: skip
"""The binders of the rule-count cases (``rule_counts_sql`` binds its values through them)."""


def _built(sql: str, params: Any) -> tuple[str, dict[str, Any]]:
    return _psycopg(sql), dict(params)


# (case, index alternatives, statement, bound values beside the planner's)
CASES: tuple[tuple[str, str, tuple[str, dict[str, Any]]], ...] = (
    ('timeline page under 20 rules', 'ix_photo_state_taken',
     _built(*_TIMELINE.statement('v', None, 101))),
    ('grouped month count under a hide rule', 'ix_face_state_person_entity_key',
     _built(hidden_months_sql(_HIDDEN.candidates, _HIDDEN.where), _HIDDEN.params)),
    ('total under a hide rule', 'ix_face_state_person_entity_key',
     _built(hidden_count_sql(_HIDDEN.candidates, _HIDDEN.where), _HIDDEN.params)),
    ('rule counts of a person and a date rule', 'ix_face_state_person_entity_key',
     _built(rule_counts_sql(_rules(2), _scope(2), _COUNTS), _COUNTS.params)),
    ('rule count of a date rule', 'ix_photo_state_taken',
     _built(rule_counts_sql(_rules(2)[1:], _scope(2), _DATE_COUNT), _DATE_COUNT.params)),
    # the day's end is a plain column of a lateral subquery: ``day + interval`` is not leakproof, so as a qual
    # under row-level security it would be a filter over a scan, not a range of the timeline index
    ('rule count of a yearly date rule', 'ix_photo_state_taken',
     _built(rule_counts_sql((_YEARLY,), _scope(2), _YEARLY_COUNT), _YEARLY_COUNT.params)),
    ('visible photo keys of 200', 'pk_photo_state',
     _built(subset_sql(_VIEW.where), {**_VIEW.params})),
    ('rule tallies', 'ix_photo_exclusions_rule', _built(RULE_TALLIES_SQL, {'keys': _RULE_KEYS})),
    ('decided photos before a delete', 'ix_photo_exclusions_rule',
     _built(DECIDED_PHOTOS_SQL, {'keys': _RULE_KEYS[:1]})),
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
     _built(suggest.kept_sql(suggest._PEOPLE, suggest.PERSON_IN_VIEW, _VIEW.where),
            {**_VIEW.params, 'pattern': 'a%', 'n': 8, 'exclude': [], 'owning': ['assigned', 'confirmed']})),
    ('keyword suggestions in view', 'ix_entity_state_list',
     _built(suggest.keywords_sql(_VIEW.where),
            {**_VIEW.params, 'kind': 'keyword', 'pattern': 'a%', 'n': 8})),
    ('core word search in view', 'ix_photo_search_doc',
     _built(core_reads._ocr_hits_sql(False, _VIEW.where),
            {**_VIEW.params, 'ocr_query': 'stop:*', 'min_score': 0.0})),
    ('core face counts of a page of persons in view', 'ix_face_state_person_entity_key',
     _built(str(core_people.face_counts_statement(_VIEW.where)),
            {**_VIEW.params, 'ks': [_PERSON]})),
    ('album list under a hide rule', 'ix_entity_state_list',
     _built(albums_repo.album_page_sql(after=False, view=_VIEW.where, hidden=True),
            {**_VIEW.params, 'hidden_albums': [str(uuid.UUID(int=9))]})),
    ('album total under a hide rule', 'ix_entity_state_list',
     _built(albums_repo.album_total_sql(view=_VIEW.where, hidden=True),
            {**_VIEW.params, 'hidden_albums': [str(uuid.UUID(int=9))], 'cap': 1001})),
    ('library face counts of one person in view', 'ix_face_state_person_entity_key',
     _built(str(people.face_counts_statement(_VIEW.where)), dict(_VIEW.params))),
    ('core faces of one person in view', 'ix_face_state_person_entity_key',
     _built(str(core_people.person_faces_statement(_VIEW.where)), dict(_VIEW.params))),
    ('a face photo in view (the core face filter)', 'pk_photo_state',
     _built('SELECT f.face_key FROM faces f WHERE f.photo_key = ANY(CAST(%(keys)s AS bigint[])) AND '
            + _VIEW.on('f.photo_key')[0], dict(_VIEW.params))),
    # the rules' own rows (200 of a library, so the project's unique key reads them) and the entities they name
    # a library holds at most 200 rules: one page, read by the project's key or in one pass
    ('rule count', '', _built(RULE_COUNT_SQL, {})),
    ('view revisions of the enabled rules', 'uq_exclusion_rules_rule_id',
     _built(VIEW_REVISIONS_SQL, {'levels': ['hide', 'block']})),
    ('fingerprint of the person merges', 'ix_entity_state_list', _built(PERSON_MERGES_SQL, {})),
    ('a new rule', '', _built(INSERT_RULE_SQL, _WRITTEN)),
    ('an edited rule', 'pk_exclusion_rules',
     _built(UPDATE_RULE_SQL, {'level': 'hide', 'enabled': True, 'note': None, 'rule_key': _RULE_KEYS[0], 'expected': 1})),
    ('a deleted rule', 'pk_exclusion_rules', _built(DELETE_RULE_SQL, {'rule_key': _RULE_KEYS[0]})),
    ('every rule deleted', '', _built(DELETE_ALL_RULES_SQL, {})),
    ('the rules of the merged persons deleted', '',
     _built(DELETE_PERSON_RULES_SQL, {'keys': [_PERSON]})),
    ('audit of one rule', 'ix_exclusion_audit_rule', _built(AUDIT_SQL, {'rule_key': _RULE_KEYS[0], 'limit': 20})),
    ('an album key by its wire id', 'uq_entities_entity_id',
     _built(ALBUM_KEY_SQL, {'album_id': str(uuid.UUID(int=9))})),
    ('the wire id of an entity', 'pk_entities', _built(ENTITY_ID_SQL, {'key': _PERSON})),
    ('the names of entities', 'pk_entity_state', _built(ENTITY_NAMES_SQL, {'keys': [_PERSON]})),
    ('the tests of one photo', 'pk_photo_state', _built(tests_sql(_VIEW.where[:2]), {**_VIEW.params, 'photo_key': 1})),
    ('hidden photo keys of the candidates', 'ix_face_state_person_entity_key',
     _built(hidden_photos_sql(_HIDDEN.candidates, _HIDDEN.where), _HIDDEN.params)),
    ('photo keys a share may leave out', 'ix_face_state_person_entity_key', _built(_LEFT_OUT, _SHARED.params)),
    ('fingerprint of what a share leaves out', 'ix_face_state_person_entity_key',
     _built(left_out_fingerprint_sql(_LEFT_OUT), _SHARED.params)),
)  # fmt: skip


def _decisions_world(conn: Any, project: uuid.UUID) -> None:
    """The rules, a person's decisions under them and the candidates of the sweeps, at the sizes of
    ``_DECIDED_EVERY`` and ``_CANDIDATE_EVERY``."""
    conn.execute(
        'INSERT INTO exclusion_rules (rule_key, project_id, subject_kind, subject, level, revision) '
        "OVERRIDING SYSTEM VALUE SELECT k, %s, CASE WHEN k = %s THEN 'person' ELSE 'date_range' END, "
        "'{}'::jsonb, 'hide', 1 FROM unnest(%s::bigint[]) AS k",
        (project, _RULE_KEYS[0], _RULE_KEYS),
    )
    conn.execute(
        'INSERT INTO photo_exclusions (photo_key, project_id, rule_key, decision) '
        'SELECT p.photo_key, p.project_id, %s + p.photo_key %% %s, CASE WHEN p.photo_key %% 2 = 0 '
        "THEN 'forced' ELSE 'released' END FROM photos p WHERE p.project_id = %s "
        'AND p.photo_key %% %s BETWEEN 1 AND %s',
        (_RULE_BASE, _DECIDED_EVERY, project, _DECIDED_EVERY, _RULES),
    )
    conn.execute(
        'INSERT INTO exclusion_candidates (project_id, rule_key, photo_key, evidence, score) '
        "SELECT p.project_id, %s + 1 + p.photo_key %% %s, p.photo_key, 'context', 0.5 "
        'FROM photos p WHERE p.project_id = %s',
        (_RULE_BASE, _CANDIDATE_EVERY, project),
    )


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    people_seed = seed.seed_people(conn, app_role=APP_ROLE)
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, revision, updated_at) '
        'SELECT photo_key, project_id, created_at, 1, now() FROM photos WHERE project_id = %s '
        'ON CONFLICT (photo_key) DO UPDATE SET taken_local = EXCLUDED.taken_local',
        (people_seed.project,),
    )
    _decisions_world(conn, people_seed.project)
    text_world(conn, people_seed)
    for table in ('photo_state', 'entity_state', 'photo_exclusions', 'exclusion_candidates'):
        conn.execute(f'ANALYZE {table}')
    conn.execute('VACUUM (ANALYZE) faces')
    return people_handle(people_seed)


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        *PEOPLE_TABLES, 'photo_state', 'exclusion_rules', 'photo_exclusions', 'exclusion_candidates',
    ),
)  # fmt: skip


@pytest.fixture(scope='module')
def planner(pg):
    people_seed = people_from_handle(seed_handle(pg, PG_SEED))
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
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
    if 'public.op_' in statement:
        # a definer function reads the index for the bound project: its body's plan is read too
        plan = app_plan_with_bodies(conn, statement, params, project=base['p'])
    else:
        plan = '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + statement, params).fetchall())
    assert any(i in plan for i in index.split('|')), f'{case}: none of {index} is used:\n{plan}'
    for table in (*_PROBED, 'photo_state'):
        assert f'Seq Scan on {table}' not in plan, f'{case}:\n{plan}'


def _plan(conn: Any, base: dict[str, Any], built: tuple[str, dict[str, Any]]) -> tuple[str, float]:
    statement, bound = built
    params = {**base, **_rebound(bound, base['p'], base['k']), 'limit': 101}
    text_plan = '\n'.join(
        r[0] for r in app_explain(conn, 'EXPLAIN ' + statement, params).fetchall()
    )
    (top,) = app_explain(conn, 'EXPLAIN (FORMAT JSON) ' + statement, params).fetchone()
    return text_plan, float(top[0]['Plan']['Total Cost'])


def test_a_timeline_page_under_20_rules_probes_as_often_as_under_2(planner) -> None:
    """The rules share one decision probe and one person probe, so 18 more date rules add only
    expressions on the row, never a subplan: the plans hold the same number of subplans and one
    probe of ``photo_exclusions``. The estimated costs are logged for the gate's record."""
    conn, base = planner
    two, two_cost = _plan(conn, base, _built(*_ONE_RULE.statement('v', None, 101)))
    twenty, twenty_cost = _plan(conn, base, _built(*_TIMELINE.statement('v', None, 101)))
    record = f'timeline page cost: 2 rules {two_cost:.2f}, 20 rules {twenty_cost:.2f}'
    logging.getLogger(__name__).info(record)
    assert twenty.count('SubPlan') == two.count('SubPlan'), f'{record}\n{twenty}'
    assert twenty.count('on photo_exclusions') == 1, f'{record}\n{twenty}'


def _hiding_share(conn: Any, project: uuid.UUID, share: float) -> LibraryScope:
    """A scope whose one hide rule is the date range from the library's first day to the day by which
    ``share`` of its photos were taken."""
    first, upto = conn.execute(
        'SELECT min(taken_local)::date, percentile_disc(%s) WITHIN GROUP (ORDER BY taken_local::date) '
        'FROM photo_state WHERE project_id = %s',
        (share, project),
    ).fetchone()
    rule = ActiveRule(
        _RULE_KEYS[1], 'date_range', 'hide', {'from': first.isoformat(), 'to': upto.isoformat()}
    )
    return LibraryScope(project_id=project, location_policy='store', exclusion_rules=(rule,))


def test_the_counts_under_a_hide_rule_cost_what_it_hides_not_the_library(planner) -> None:
    """The month counts and the total under a rule hiding 1% and 20% of the library: no sequential
    scan of ``photo_state``, and the plan grows with the hidden photos. The estimated costs, the photos
    each rule hides and the cost of grouping the whole library under the rule (the statement this
    replaced) are logged for the gate's record."""
    conn, base = planner
    project = base['p']
    record: list[str] = []
    costs: list[float] = []
    for share in (0.01, 0.20):
        scope = _hiding_share(conn, project, share)
        hidden = _hidden(scope)
        months, months_cost = _plan(
            conn, base, _built(hidden_months_sql(hidden.candidates, hidden.where), hidden.params)
        )
        total, total_cost = _plan(
            conn, base, _built(hidden_count_sql(hidden.candidates, hidden.where), hidden.params)
        )
        statement, params = _built(hidden_count_sql(hidden.candidates, hidden.where), hidden.params)
        (n_hidden,) = conn.execute(statement, params).fetchone()
        whole = query.build(scope, query.ListSpec(LibraryFilterSpec()))
        _, whole_cost = _plan(
            conn, base, _built(grouped_buckets_sql(whole.where, 'month'), whole.params)
        )
        record.append(
            f'{share:.0%} hidden ({n_hidden} photos): months {months_cost:.2f}, total '
            f'{total_cost:.2f}; whole-library grouping {whole_cost:.2f}'
        )
        for plan in (months, total):
            assert 'Seq Scan on photo_state' not in plan, f'{record[-1]}\n{plan}'
            assert 'ix_photo_state_taken' in plan, f'{record[-1]}\n{plan}'
        costs.append(months_cost)
    logging.getLogger(__name__).info('; '.join(record))
    assert costs[0] < costs[1], '; '.join(record)


def _core_counts(view: ViewFilter) -> tuple[tuple[str, str], ...]:
    """The statements that take the photos ``view`` hides out of the totals of ``GET /query/stats``
    and ``GET /duplicates/stats``."""
    return (
        ('photos, faces and text photos', core_reads._left_out_stats_sql(view.left_out)),
        ('items per class', core_reads._left_out_classes_sql(view.left_out)),
    )


def test_the_core_counts_under_a_hide_rule_cost_what_it_hides_not_the_library(planner) -> None:
    """The core totals under a rule hiding 1% and 20% of the library are the stored totals less those
    of the photos the rule hides: no sequential scan of ``photo_state``, the rule's own index read
    (``ix_photo_state_taken``), and at 1% a cost below one pass over the library's photos under the
    view (the statement this replaced). The costs are logged for the gate's record."""
    conn, base = planner
    record: list[str] = []
    for share in (0.01, 0.20):
        view = view_filter_of(_hiding_share(conn, base['p'], share))
        one_pass = (
            'SELECT s.photo_key FROM photo_state s WHERE s.project_id = :project '  # nosec B608  constant fragments; values are bound
            f'AND NOT ({" AND ".join(view.where)})'
        )
        _, pass_cost = _plan(conn, base, _built(one_pass, view.params))
        for case, sql in _core_counts(view):
            plan, cost = _plan(conn, base, _built(sql, view.params))
            record.append(f'{share:.0%} hidden, {case}: {cost:.2f} (one pass {pass_cost:.2f})')
            assert 'Seq Scan on photo_state' not in plan, f'{record[-1]}\n{plan}'
            assert 'ix_photo_state_taken' in plan, f'{record[-1]}\n{plan}'
            if share < 0.1:
                assert cost < pass_cost, f'{record[-1]}\n{plan}'
    logging.getLogger(__name__).info('; '.join(record))


_DUP_GROUPS, _OLDER_DUP_GROUPS = 10_000, 50_000


def _dup_run(conn: Any, project: uuid.UUID) -> uuid.UUID:
    """A current image run of ``_DUP_GROUPS`` groups of two consecutive photos of the library,
    beside two earlier runs of ``_OLDER_DUP_GROUPS`` groups each, so the current run holds a tenth
    of ``near_dup_members`` as a library with a history does."""
    profile = make_profile(conn, project, 'near_dup_profile')
    runs = [
        conn.execute(
            'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, '
            'algorithm_version, profile_config_id, profile_revision, finished_at) VALUES (%s, '
            "'image', 'full', %s, '{}'::jsonb, 'frame', 'v1', %s, %s, now()) RETURNING id",
            (project, status, *profile),
        ).fetchone()[0]
        for status in ('superseded', 'superseded', 'current')
    ]
    for run, groups in zip(runs, (_OLDER_DUP_GROUPS, _OLDER_DUP_GROUPS, _DUP_GROUPS), strict=True):
        _dup_groups(conn, project, run, groups)
    for table in ('near_dup_runs', 'near_dup_groups', 'near_dup_members'):
        conn.execute(f'ANALYZE {table}')
    return runs[-1]


def _dup_groups(conn: Any, project: uuid.UUID, run: uuid.UUID, groups: int) -> None:
    """``groups`` groups of two consecutive photos of the library in ``run``."""
    conn.execute(
        'WITH ks AS (SELECT photo_key, row_number() OVER (ORDER BY photo_key) AS r FROM photos '
        'WHERE project_id = %(project)s ORDER BY photo_key LIMIT %(n)s), '
        'g AS (INSERT INTO near_dup_groups (run_id, purpose, lineage_id, representative_id, '
        "member_count, min_edge_cosine, min_cosine_to_rep) SELECT %(run)s, 'dedup', "
        'gen_random_uuid(), a.photo_key, 2, 0.99, 0.99 FROM ks a WHERE a.r %% 2 = 1 '
        'RETURNING id, representative_id) '
        'INSERT INTO near_dup_members (run_id, purpose, member_id, group_id, is_representative, '
        "cosine_to_rep) SELECT %(run)s, 'dedup', g.representative_id, g.id, true, 1.0 FROM g "
        "UNION ALL SELECT %(run)s, 'dedup', b.photo_key, g.id, false, 0.99 FROM g "
        'JOIN ks a ON a.photo_key = g.representative_id JOIN ks b ON b.r = a.r + 1',
        {'project': project, 'n': 2 * groups, 'run': run},
    )


def test_the_duplicate_totals_in_view_cost_what_the_rule_hides(pg, planner) -> None:
    """The groups and grouped photos of ``GET /duplicates/stats`` under a rule hiding 1% of the
    library: every statement the read sends reads the rule's own index and never scans
    ``photo_state``, ``near_dup_members`` or ``near_dup_groups``."""
    conn, base = planner
    run = _dup_run(conn, base['p'])
    view = view_filter_of(_hiding_share(conn, base['p'], 0.01))

    async def call(session: Any) -> Any:
        return await near_dup.group_totals_left_out(
            session, run, 'dedup', 2, view.left_out, view.params
        )

    _, plans = _plan_run(pg, call)
    assert any('ix_photo_state_taken' in p for p in plans), plans
    for plan in plans:
        for table in ('photo_state', 'near_dup_members', 'near_dup_groups'):
            assert f'Seq Scan on {table}' not in plan, plan


_GEO_BASE, _GEO_PLACES, _TRACKS = 800_000_000, 200_000, 2_000


def test_a_track_page_under_a_place_rule_probes_the_towns_by_position(planner) -> None:
    """A page of track cards under a country rule tests each track's widened box against the towns
    of the country through ``ix_geo_places_point`` (200,000 towns on a world grid, 2,000 tracks),
    never a scan of ``geo_places``."""
    conn, base = planner
    conn.execute(
        'INSERT INTO geo_places (geonames_id, name, ascii_name, country_code, lat, lon, '
        "dataset_version) SELECT %s + g, 'town', 'town', 'ZY', -85 + (g %% 425) * 0.4, "
        "-179.8 + ((g / 425) %% 900) * 0.4, '1' FROM generate_series(1, %s) AS g "
        'ON CONFLICT (geonames_id) DO NOTHING',
        (_GEO_BASE, _GEO_PLACES),
    )
    conn.execute(
        'INSERT INTO media_tracks (project_id, source_kind, file_name, start_utc, end_utc, n_points, '
        'min_lon, min_lat, max_lon, max_lat, simplified, policy_applied) '
        "SELECT %s, 'gpx_upload', 'w.gpx', now() - g * interval '1 day', "
        "now() - g * interval '1 day' + interval '1 hour', 2, -9.2 + g %% 50, 38.7, "
        "-9.1 + g %% 50, 38.8, '{}'::jsonb, 'store' FROM generate_series(1, %s) AS g",
        (base['p'], _TRACKS),
    )
    conn.execute('ANALYZE geo_places')
    conn.execute('ANALYZE media_tracks')
    rule = ActiveRule(_RULE_KEYS[1], 'place', 'hide', {'country_code': 'ZY'})
    scope = LibraryScope(project_id=_PROJECT, location_policy='store', exclusion_rules=(rule,))
    view = view_filter_of(scope)
    statement, bound = _built(tracks.tracks_page_sql('', '', view.tracks), view.params)
    plan, _cost = _plan(conn, base, (statement, bound))
    assert 'ix_geo_places_point' in plan, plan
    assert 'Seq Scan on geo_places' not in plan, plan
