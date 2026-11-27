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

import re
from typing import Any

import _library_people_seed as seed
import psycopg
import pytest
from _app_plan import app_explain

from src.db.repos import exclusion_review as review, exclusion_sweep as sweep


pytestmark = pytest.mark.db

_PROBED = ('faces', 'face_state', 'exclusion_candidates', 'exclusion_audit', 'claims')
_RULE = 910_000_001
_STATES = ['assigned', 'confirmed']
AUDITS = 3_000
"""Audit rows of the rule: one for every sweep it has had, so the history is long."""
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
    # a person with few faces: the planner starts from the person's faces (the person index) and tests
    # each against the page's photos; with many it probes the capture-time range. Both are indexed.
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


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        people = seed.seed_people(conn, app_role=pg.settings.user('app'))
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
