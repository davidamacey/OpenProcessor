"""Plans of lane GF's reads (pending the wave run: needs PostgreSQL 18 and 200,000 photos).

Each case runs the statement the repository sends (read from the module, so a changed query is the one
planned) against a library seeded by ``_library_gf_seed`` and names the index it must use; no plan holds a
sequential scan of its large table. The planner keeps its defaults (ruling 8). The member loader reads an
album of 100,000 member claims by photo: through ``ix_claims_photo``, never ``ix_claims_entity``.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import _library_gf_seed as seed
import psycopg
import pytest

from src.db.repos import claims as claim_repo, entities, gallery_state


pytestmark = pytest.mark.db


def _psycopg(statement: Any) -> str:
    """The text of a bound ``text()`` statement with psycopg placeholders."""
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


# (case, index that must appear, index that must not, large table, statement)
CASES: tuple[tuple[str, str, str | None, str, str], ...] = (
    ('photo claims', 'ix_claims_photo', None, 'claims', _psycopg(claim_repo._OF_PHOTO_STATE)),
    ('entity field claims', 'ix_claims_entity_fields', None, 'claims', _psycopg(claim_repo._OF_ENTITY_FIELDS)),
    ('album member claims', 'ix_claims_photo', 'ix_claims_entity', 'claims', _psycopg(claim_repo._OF_MEMBERS)),
    ('face claims', 'ix_claims_photo', None, 'claims', _psycopg(claim_repo._OF_FACES)),
    ('undo walk', 'uq_claims_op_subject', None, 'claims', _psycopg(claim_repo._LIVE_OF_OPERATION)),
    ('photo edges', 'ix_entity_edges_subject', None, 'entity_edges', _psycopg(gallery_state._PHOTO_EDGES)),
    ('face edges', 'ix_entity_edges_subject', None, 'entity_edges', _psycopg(gallery_state._FACE_EDGES)),
    ('memberships', 'pk_membership_state', None, 'membership_state', _psycopg(gallery_state._MEMBERS)),
    ('erased photo memberships', 'ix_membership_state_subject', None, 'membership_state', _psycopg(gallery_state._DELETE_PHOTO_MEMBERS)),
    ('keyword children', 'ix_entity_state_parent_key', None, 'entity_state', _psycopg(gallery_state._CHILDREN)),
    ('keyword subtree', 'ix_entity_state_parent_key', None, 'entity_state', _psycopg(entities._SUBTREE)),
    ('merge chain', 'pk_entity_state', None, 'entity_state', _psycopg(gallery_state._MERGED_INTO)),
    (
        'photo revisions',
        'pk_photo_state',
        None,
        'photo_state',
        'SELECT photo_key, revision FROM photo_state WHERE project_id = %(p)s AND photo_key = ANY(%(photos)s)',
    ),
    (
        'entity revisions',
        'pk_entity_state',
        None,
        'entity_state',
        'SELECT entity_key, revision FROM entity_state WHERE project_id = %(p)s AND entity_key = ANY(%(entities)s)',
    ),
    (
        'keyword by name',
        'uq_entity_state_keyword',
        None,
        'entity_state',
        ("SELECT entity_key FROM entity_state WHERE project_id = %(p)s AND kind = 'keyword' "
        "AND parent_key IS NULL AND name_key = 'name-7'"),
    ),
)  # fmt: skip


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        gallery = seed.seed_gallery(conn)
        entity_keys = [
            r[0]
            for r in conn.execute(
                'SELECT entity_key FROM entities WHERE project_id = %s ORDER BY entity_key LIMIT 50',
                (gallery.project,),
            )
        ]
        yield (
            conn,
            {
                'p': gallery.project,
                'photos': gallery.photo_keys,
                'entities': [gallery.album],
                'entity': gallery.album,
                'faces': [uuid.uuid4() for _ in range(50)],
                'face_keys': list(range(1, 51)),
                'keys': entity_keys,
                'op': gallery.op,
                'after': 0,
                'n': 1000,
            },
        )


def explain(conn: Any, statement: str, params: dict[str, Any]) -> str:
    return '\n'.join(r[0] for r in conn.execute('EXPLAIN ' + statement, params).fetchall())


@pytest.mark.parametrize(
    ('case', 'index', 'never', 'table', 'statement'), CASES, ids=[c[0] for c in CASES]
)
def test_each_gallery_read_uses_its_index_and_never_scans_its_table(
    planner, case: str, index: str, never: str | None, table: str, statement: str
) -> None:
    conn, params = planner
    plan = explain(conn, statement, params)
    assert index in plan, f'{case}: {index} is not used:\n{plan}'
    if never is not None:
        assert never not in plan.replace(index, ''), f'{case}: {never} is used:\n{plan}'
    assert f'Seq Scan on {table}' not in plan, plan
