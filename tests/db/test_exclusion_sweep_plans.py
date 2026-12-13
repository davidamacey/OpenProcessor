"""Plans of the statements the exclusion sweep and its review add (pending the wave run: PostgreSQL 18,
the 100,000-face library of ``_library_people_seed`` beside a 200,000-photo neighbour).

Each case plans the statement the repository sends (built by the module, so a changed query is the one
planned), names the index it must use and requires that the large tables it probes are never scanned in
full: a person's seed faces read ``ix_face_state_person_entity_key``; the photos with the person close by
in time read the capture-time range ``ix_photo_state_taken`` and probe ``ix_faces_photo_key``; the
candidate write finds its conflicts by the unique index of ``exclusion_candidates``; the review list reads
``ix_exclusion_candidates_review`` in its order; the newest audit of each rule reads
``ix_exclusion_audit_rule``; the claims since a sweep read ``ix_claims_entity``. The neighbour search is
chapter 2's ``vector_index.search`` (its own plan tests).
"""

from __future__ import annotations

import json
import re
from typing import Any

import _library_people_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from _people_handle import PEOPLE_TABLES, people_from_handle, people_handle
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import exclusion_review as review, exclusion_sweep as sweep


pytestmark = pytest.mark.db

_PROBED = (
    'faces',
    'face_state',
    'photo_state',
    'exclusion_candidates',
    'exclusion_audit',
    'claims',
)
_RULE = 910_000_001
_STATES = ['assigned', 'confirmed']
AUDITS = 3_000
"""Audit rows of the rule: one for every sweep it has had, so the history is long."""
CROWD_FACES = 50_000
"""Faces of the person whose photos the context probe looks for in the crowded case."""
OTHER_DECISIONS = 50_000
"""Decisions of other persons beside the rule's person: the claims table is not the person's alone."""


def _psycopg(statement: Any) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


# (case, index alternatives, statement, bound values beside the planner's)
CASES: tuple[tuple[str, str, str, dict[str, Any]], ...] = (
    ('the seed faces of a person', 'ix_face_state_person_entity_key',
     _psycopg(sweep._SEEDS), {'limit': 201}),
    ('the prototype faces of a person', 'pk_entity_edges|entity_edges_pkey',
     _psycopg(sweep._PROTOTYPES), {'limit': 200}),
    # a person with few faces: the planner may start from the person's faces (the person index) and
    # test each against the photo; the many-faces case below pins the capture-time range
    ('the photos with the person close by in time',
     'ix_photo_state_taken|ix_face_state_person_entity_key',
     _psycopg(sweep._CONTEXT_LINKED), {'window': 600}),
    ('the candidate write', 'uq_exclusion_candidates_rule_photo_evidence_face',
     'EXPLAIN-INSERT', {}),
    ('the review list of a rule', 'ix_exclusion_candidates_review',
     _psycopg(review._page_statement('')), {'limit': 51}),
    # the photo index leads with the page's keys and the rule is a filter on the few rows of each photo
    ('the candidate rows of a page of photos',
     'uq_exclusion_candidates_rule_photo_evidence_face|ix_exclusion_candidates_photo',
     _psycopg(review._ROWS_OF_PHOTOS), {}),
    ('the newest audit of each rule', 'ix_exclusion_audit_rule',
     _psycopg(review._LAST_AUDIT), {}),
    ('the rules whose person has decided since the last audit', 'ix_claims_entity',
     _psycopg(sweep._CHANGED_RULES), {}),
)  # fmt: skip


APP_ROLE = 'op_app'
"""The application role the vector tables are granted to (``DatabaseSettings.app_user``'s default): a recipe
holds a connection only, so the name is a constant and the ``planner`` fixture checks it against the
server's settings."""


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    people = seed.seed_people(conn, app_role=APP_ROLE)
    project, person = people.project, people.person_keys[0]
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, revision, updated_at) '
        'SELECT photo_key, project_id, created_at, 1, now() FROM photos WHERE project_id = %s '
        'ON CONFLICT (photo_key) DO UPDATE SET taken_local = EXCLUDED.taken_local',
        (project,),
    )
    conn.execute(
        'INSERT INTO exclusion_rules (rule_key, project_id, subject_kind, subject, level, '
        "revision) OVERRIDING SYSTEM VALUE VALUES (%s, %s, 'person', "
        "jsonb_build_object('entity_key', %s::bigint), 'hide', 1)",
        (_RULE, project, person),
    )
    conn.execute(
        'INSERT INTO exclusion_candidates (project_id, rule_key, photo_key, face_key, evidence, score) '
        "SELECT f.project_id, %s, f.photo_key, f.face_key, 'context', 0.26 + (f.face_key %% 40) / 100.0 "
        'FROM faces f WHERE f.project_id = %s',
        (_RULE, project),
    )
    conn.execute(
        'INSERT INTO exclusion_audit (project_id, rule_key, n_photos_excluded, n_candidates, '
        'n_reviewed, n_pending_faces, thresholds, face_model, sweep_state) SELECT %s, %s, 0, 0, 0, 0, '
        "'{}'::jsonb, 'arcface_w600k_r50', 'done' FROM generate_series(1, %s)",
        (project, _RULE, AUDITS),
    )
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, '
        "subject_face_id, subject_entity_key, payload) SELECT f.project_id, 'human', 'api', "
        "'face_confirmed', 'face', f.photo_key, f.face_id, %s, '{}'::jsonb FROM faces f "
        'WHERE f.project_id = %s ORDER BY f.face_key LIMIT 500',
        (person, project),
    )
    # a library's ledger holds the decisions of every person, not only this one's
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, '
        "subject_face_id, subject_entity_key, payload) SELECT f.project_id, 'human', 'api', "
        "'face_confirmed', 'face', f.photo_key, f.face_id, fs.person_entity_key, '{}'::jsonb "
        'FROM faces f JOIN face_state fs ON fs.face_key = f.face_key '
        'WHERE f.project_id = %s AND fs.person_entity_key IS NOT NULL AND fs.person_entity_key <> %s '
        'ORDER BY f.face_key LIMIT %s',
        (project, person, OTHER_DECISIONS),
    )
    for table in ('photo_state', 'exclusion_candidates', 'exclusion_audit', 'claims'):
        conn.execute(f'ANALYZE {table}')
    return people_handle(people)


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        *PEOPLE_TABLES,
        'photo_state',
        'exclusion_candidates',
        'exclusion_audit',
        'claims',
    ),
)


@pytest.fixture(scope='module')
def planner(pg):
    assert pg.settings.user('app') == APP_ROLE
    handle = seed_handle(pg, PG_SEED)
    people = people_from_handle(handle)
    project, person = people.project, people.person_keys[0]
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield (
            conn,
            {
                'p': project,
                'person': person,
                'rule': _RULE,
                'photos': people.photo_keys[:200],
                'faces': people.face_keys[:200],
                'evidence': ['context'] * 200,
                'scores': [0.3] * 200,
                'states': _STATES,
                'rules': [_RULE],
                'persons': [person],
                'since': ['2019-01-01T00:00:00+00:00'],
                'kinds': list(sweep.PERSON_DECISIONS),
                'limit': 51,
                'window': 600,
            },
        )


def _insert_statement() -> str:
    return _psycopg(sweep._UPSERT)


@pytest.mark.parametrize(('case', 'index', 'statement', 'extra'), CASES, ids=[c[0] for c in CASES])
def test_each_sweep_statement_uses_its_index_and_never_scans_a_probed_table(
    planner, case: str, index: str, statement: str, extra: dict[str, Any]
) -> None:
    conn, base = planner
    sql = _insert_statement() if statement == 'EXPLAIN-INSERT' else statement
    params = {**base, **extra}
    plan = '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + sql, params).fetchall())
    assert any(i in plan for i in index.split('|')), f'{case}: none of {index} is used:\n{plan}'
    for table in _PROBED:
        assert f'Seq Scan on {table}' not in plan, f'{case}:\n{plan}'


@pytest.fixture(scope='module')
def crowded(planner):
    """The library's second person with ``CROWD_FACES`` own faces: half of the library's faces."""
    conn, base = planner
    person = conn.execute(
        "SELECT entity_key FROM entities WHERE project_id = %s AND kind = 'person' "
        'ORDER BY entity_key OFFSET 1 LIMIT 1',
        (base['p'],),
    ).fetchone()[0]
    conn.execute(
        "UPDATE face_state SET person_entity_key = %s, person_state = 'assigned' WHERE face_key IN ("
        'SELECT face_key FROM face_state WHERE project_id = %s ORDER BY face_key LIMIT %s)',
        (person, base['p'], CROWD_FACES),
    )
    conn.execute('ANALYZE face_state')
    return conn, {**base, 'person': person}


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


def test_a_person_with_many_faces_is_found_by_the_capture_time_range(crowded) -> None:
    """As an ``EXISTS`` the statement let the planner start from the person's own faces
    (``ix_face_state_person_entity_key``) and match them against the page's photos: cheap for a person
    with few faces, a read of ``faces`` and ``photo_state`` whole for one with tens of thousands. The
    probe must be per photo of the page whatever the person's size: ``taken_local`` an index condition of
    ``ix_photo_state_taken`` (the window's bounds are two plain columns, not interval arithmetic over a
    column, which is not leakproof and would be a filter), and the person's face in a photo found there
    read by ``ix_faces_photo_key``."""
    conn, params = crowded
    rows = app_explain(
        conn,
        'EXPLAIN (FORMAT JSON) ' + _psycopg(sweep._CONTEXT_LINKED),
        params,
        project=params['p'],
    ).fetchone()[0]
    nodes = list(_nodes((rows if isinstance(rows, list) else json.loads(rows))[0]['Plan']))
    ranges = [n for n in nodes if n.get('Index Name') == 'ix_photo_state_taken']
    summary = [(n['Node Type'], n.get('Relation Name'), n.get('Index Name')) for n in nodes]
    assert ranges, f'the capture-time range is not read: {summary}'
    assert all('taken_local' in n.get('Index Cond', '') for n in ranges), [
        (n.get('Index Cond'), n.get('Filter')) for n in ranges
    ]
    assert any(n.get('Index Name') == 'ix_faces_photo_key' for n in nodes), summary
    assert not any(n.get('Index Name') == 'ix_face_state_person_entity_key' for n in nodes), summary
    for table in _PROBED:
        assert not any(
            n['Node Type'] == 'Seq Scan' and n.get('Relation Name') == table for n in nodes
        ), summary
