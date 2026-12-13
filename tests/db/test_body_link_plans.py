"""Plans of the statements the body link adds (pending the wave run: PostgreSQL 18, the 100,000-photo
library of ``_library_people_seed`` with one person-class box per photo and 1,000 events, beside a
200,000-photo neighbour).

Each case plans the statement the repository sends (built by the module, so a changed query is the one
planned), names the index it must use and requires that the large tables it probes are never scanned in
full: the person's anchors read ``ix_face_state_person_entity_key``; the filter of an anchor's search
probes the primary key of ``membership_state`` by the event; the candidate write finds its conflicts by
the unique index of ``exclusion_candidates``; the photos of some boxes read the primary key of
``item_state``; a page of events with their labelled boxes reads the primary key of ``entities``. The
nearest-box search itself is chapter 2's ``vector_index.search`` (its own plan tests).
"""

from __future__ import annotations

import re
from typing import Any

import _library_people_seed as seed
import psycopg
import pytest
from _app_plan import APP_ROLE, app_explain
from _people_handle import PEOPLE_TABLES, people_from_handle, people_handle
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import exclusion_body_link as repo, exclusion_sweep as sweep
from src.domain.exclusion_body_link import PERSON_CLASS


pytestmark = pytest.mark.db

_PROBED = ('faces', 'face_state', 'item_state', 'membership_state')
_RULE = 920_000_001
_EVENTS = 1_000
_FILTER = (
    'SELECT s.item_key FROM item_state s WHERE s.project_id = :p AND '
    + repo.TARGET_WHERE
    + ' LIMIT 200'
)


def _psycopg(statement: Any) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


# (case, index alternatives, statement, bound values beside the planner's)
CASES: tuple[tuple[str, str, str, dict[str, Any]], ...] = (
    ('the anchors of a person', 'ix_face_state_person_entity_key', _psycopg(repo._ANCHORS), {}),
    ('the filter of an anchor search', 'membership_state_pkey|pk_membership_state',
     _psycopg(_FILTER), {}),
    ('the photos of some boxes', 'item_state_pkey|pk_item_state', _psycopg(repo._PHOTOS_OF_ITEMS), {}),
    ('the candidate write', 'uq_exclusion_candidates_rule_photo_evidence_face', 'EXPLAIN-INSERT', {}),
    ('the labeled boxes of a page of events', 'entities_pkey|pk_entities',
     _psycopg(repo._LABELLED), {}),
)  # fmt: skip


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    people = seed.seed_people(conn, app_role=APP_ROLE)
    project, person = people.project, people.person_keys[0]
    conn.execute(
        'INSERT INTO items (project_id, photo_key, crop_id) SELECT project_id, photo_key, '
        'gen_random_uuid() FROM photos WHERE project_id = %s ORDER BY photo_key',
        (project,),
    )
    conn.execute(
        'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, '
        'geometry_source, geometry_revision, region_revision, detector_class_name, created_at, '
        "updated_at) SELECT i.item_key, i.project_id, i.photo_key, i.crop_id, '{0,0,1,1}', 1, 1, "
        "'detector', 0, 0, %s, now(), now() FROM items i WHERE i.project_id = %s",
        (PERSON_CLASS, project),
    )
    conn.execute(
        "INSERT INTO entities (project_id, kind) SELECT %s, 'event' FROM generate_series(1, %s)",
        (project, _EVENTS),
    )
    conn.execute(
        'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
        "SELECT e.entity_key, p.project_id, 'photo', p.photo_key, 'machine' FROM ("
        'SELECT photo_key, project_id, row_number() OVER (ORDER BY photo_key) AS n FROM photos '
        'WHERE project_id = %s) p JOIN (SELECT entity_key, row_number() OVER (ORDER BY entity_key) '
        "AS i FROM entities WHERE project_id = %s AND kind = 'event') e ON e.i = 1 + p.n %% %s",
        (project, project, _EVENTS),
    )
    conn.execute(
        'INSERT INTO exclusion_rules (rule_key, project_id, subject_kind, subject, level, '
        "revision) OVERRIDING SYSTEM VALUE VALUES (%s, %s, 'person', "
        "jsonb_build_object('entity_key', %s::bigint), 'hide', 1)",
        (_RULE, project, person),
    )
    conn.execute(
        'INSERT INTO photo_exclusions (photo_key, project_id, rule_key, decision) '
        "SELECT photo_key, project_id, %s, 'released' FROM photos WHERE project_id = %s "
        'ORDER BY photo_key LIMIT 500',
        (_RULE, project),
    )
    for table in ('items', 'item_state', 'entities', 'membership_state', 'photo_exclusions'):
        conn.execute(f'VACUUM ANALYZE {table}')
    first = conn.execute(
        "SELECT min(entity_key) FROM entities WHERE project_id = %s AND kind = 'event'",
        (project,),
    ).fetchone()
    assert first is not None
    return people_handle(people, event=first[0])


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        *PEOPLE_TABLES, 'items', 'item_state', 'membership_state', 'exclusion_rules',
        'photo_exclusions',
    ),
)  # fmt: skip


@pytest.fixture(scope='module')
def planner(pg):
    handle = seed_handle(pg, PG_SEED)
    people = people_from_handle(handle)
    project, person = people.project, people.person_keys[0]
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        event = handle['event']
        yield (
            conn,
            {
                'p': project,
                'person': person,
                'rule': _RULE,
                'states': list(sweep.OWNING),
                'klass': PERSON_CLASS,
                'per_event': 5,
                'limit': 2_000,
                'after': 0,
                'events': 50,
                'items': people.photo_keys[:200],
                'photos': people.photo_keys[:200],
                'scores': [0.9] * 200,
                'xb_event': event,
                'xb_rule': _RULE,
                'xb_person': person,
                'xb_class': PERSON_CLASS,
                'xb_states': list(sweep.COVERING),
            },
        )


def _insert_statement() -> str:
    return _psycopg(repo._UPSERT)


@pytest.mark.parametrize(('case', 'index', 'statement', 'extra'), CASES, ids=[c[0] for c in CASES])
def test_each_body_link_statement_uses_its_index_and_never_scans_a_probed_table(
    planner, case: str, index: str, statement: str, extra: dict[str, Any]
) -> None:
    conn, base = planner
    sql = _insert_statement() if statement == 'EXPLAIN-INSERT' else statement
    params = {**base, **extra}
    plan = '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + sql, params).fetchall())
    assert any(i in plan for i in index.split('|')), f'{case}: none of {index} is used:\n{plan}'
    for table in _PROBED:
        assert f'Seq Scan on {table}' not in plan, f'{case}:\n{plan}'
