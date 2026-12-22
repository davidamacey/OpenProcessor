"""Plans of lane GF's reads (pending the wave run: needs PostgreSQL 18 and 200,000 photos).

Each case runs the statement the repository sends (read from the module, so a changed query is the one
planned) against a library seeded by ``_library_gf_seed`` and names the index it must use; no plan holds a
sequential scan of its large table. The planner keeps its defaults (ruling 8). The member loader reads an
album of 100,000 member claims by photo: through ``ix_claims_photo``, never ``ix_claims_entity``.
"""

from __future__ import annotations

import asyncio
import re
import uuid
from collections.abc import Callable, Coroutine
from typing import Any

import _library_gf_seed as seed
import psycopg
import pytest
from _site_plan import plan_of
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy.dialects.postgresql.psycopg import PGDialect_psycopg

from src.db.repos import claims as claim_repo, entities, gallery_state, photo_state


pytestmark = pytest.mark.db


def _psycopg(statement: Any) -> str:
    """The text of a bound ``text()`` statement with psycopg placeholders."""
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


class _Capture:
    """A session that keeps the statement a repository function sends and answers no rows."""

    def __init__(self) -> None:
        self.statement: Any = None

    async def execute(self, statement: Any, _params: Any = None) -> Any:
        self.statement = statement
        return self

    def __iter__(self) -> Any:
        return iter(())

    def scalar_one_or_none(self) -> None:
        return None


type _Call = Callable[[Any, dict[str, Any]], Coroutine[Any, Any, Any]]


def _orm(call: _Call, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The statement the repository function builds, compiled for psycopg, and its bound values."""
    capture = _Capture()
    asyncio.run(call(capture, params))
    compiled = capture.statement.compile(dialect=PGDialect_psycopg())
    return str(compiled), dict(compiled.params)


# (case, index that must appear, index that must not, large table, statement)
CASES: tuple[tuple[str, str, str | None, str, str], ...] = (
    ('photo claims', 'ix_claims_photo', None, 'claims', _psycopg(claim_repo._OF_PHOTO_STATE)),
    ('entity field claims', 'ix_claims_entity_fields', None, 'claims', _psycopg(claim_repo._OF_ENTITY_FIELDS)),
    ('album member claims', 'ix_claims_photo', 'ix_claims_entity', 'claims', _psycopg(claim_repo._OF_MEMBERS)),
    ('face claims', 'ix_claims_photo', None, 'claims', _psycopg(claim_repo._OF_FACES)),
    ('undo walk', 'uq_claims_op_subject', None, 'claims', _psycopg(claim_repo._LIVE_OF_OPERATION)),
    ('changes since a queued act', 'ix_claims_photo', None, 'claims', _psycopg(claim_repo._CHANGED_SINCE_ASKED)),
    ('photo edges', 'ix_entity_edges_subject', None, 'entity_edges', _psycopg(gallery_state._PHOTO_EDGES)),
    ('face edges', 'ix_entity_edges_subject', None, 'entity_edges', _psycopg(gallery_state._FACE_EDGES)),
    ('memberships', 'pk_membership_state', None, 'membership_state', _psycopg(gallery_state._MEMBERS)),
    ('erased photo memberships', 'ix_membership_state_subject', None, 'membership_state', _psycopg(gallery_state._DELETE_PHOTO_MEMBERS)),
    ('keyword children', 'ix_entity_state_parent_key', None, 'entity_state', _psycopg(gallery_state._CHILDREN)),
    ('keyword subtree', 'ix_entity_state_parent_key', None, 'entity_state', _psycopg(entities._SUBTREE)),
    ('merge chain', 'pk_entity_state', None, 'entity_state', _psycopg(gallery_state._MERGED_INTO)),
)  # fmt: skip

# (case, index that must appear, large table, the repository call): the SQLAlchemy statement the code sends
ORM_CASES: tuple[tuple[str, str, str, _Call], ...] = (
    ('photo revisions', 'pk_photo_state', 'photo_state', lambda s, p: photo_state.photo_revisions(s, p['p'], p['photos'])),
    ('entity revisions', 'pk_entity_state', 'entity_state', lambda s, p: gallery_state.entity_revisions(s, p['p'], p['keys'])),
    ('keyword by name', 'uq_entity_state_keyword', 'entity_state', lambda s, p: entities.keyword_key_by_name(s, p['p'], 'name-7', None)),
    ('entity keys by id', 'uq_entities_entity_id', 'entities', lambda s, p: entities.entity_keys_by_id(s, p['p'], p['entity_ids'])),
)  # fmt: skip


def _project_album_members(conn: Any, gallery: seed.Gallery) -> None:
    """The album's ``membership_state`` rows, which the seed's member claims have no projection of: the
    read of a chunk of members is planned against an album of 100,000, where one probe per photo on the
    primary key beats reading the whole album off ``ix_membership_state_position`` (with a handful of
    members the planner rightly takes that index-only scan)."""
    conn.execute(
        'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source, '
        "position) SELECT %s, project_id, 'photo', photo_key, 'human', row_number() OVER "
        '(ORDER BY photo_key) FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
        (gallery.album, gallery.project, seed.ALBUM_MEMBERS),
    )
    conn.execute('VACUUM ANALYZE membership_state')


def _extras(conn: psycopg.Connection, handle: dict[str, Any]) -> dict[str, Any]:
    gallery = seed.gallery_from_handle(handle)
    _project_album_members(conn, gallery)
    return {
        'project': str(gallery.project),
        'album': gallery.album,
        'photos': gallery.photo_keys,
        'op': str(gallery.op),
    }


PG_SEED = Seed(_extras, on=seed.GALLERY_SEED)


@pytest.fixture(scope='module')
def planner(pg):
    handle = seed_handle(pg, PG_SEED)
    project = uuid.UUID(handle['project'])
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        entity_keys = [
            r[0]
            for r in conn.execute(
                'SELECT entity_key FROM entities WHERE project_id = %s ORDER BY entity_key LIMIT 50',
                (project,),
            )
        ]
        yield (
            conn,
            {
                'p': project,
                'photos': handle['photos'],
                'entities': [handle['album']],
                'kinds': ['favourite_set', 'text_set', 'member_removed'],
                'entity': handle['album'],
                'faces': [uuid.uuid4() for _ in range(50)],
                'face_keys': list(range(1, 51)),
                'keys': entity_keys,
                'entity_ids': [
                    str(r[0])
                    for r in conn.execute(
                        'SELECT entity_id FROM entities WHERE project_id = %s ORDER BY entity_key '
                        'LIMIT 50',
                        (project,),
                    )
                ],
                'op': uuid.UUID(handle['op']),
                'after': 0,
                'n': 1000,
            },
        )


@pytest.mark.parametrize(
    ('case', 'index', 'never', 'table', 'statement'), CASES, ids=[c[0] for c in CASES]
)
def test_each_gallery_read_uses_its_index_and_never_scans_its_table(
    planner, case: str, index: str, never: str | None, table: str, statement: str
) -> None:
    conn, params = planner
    plan = plan_of(conn, statement, params)
    assert index in plan, f'{case}: {index} is not used:\n{plan}'
    if never is not None:
        assert never not in plan.replace(index, ''), f'{case}: {never} is used:\n{plan}'
    assert f'Seq Scan on {table}' not in plan, plan


@pytest.mark.parametrize(
    ('case', 'index', 'table', 'call'), ORM_CASES, ids=[c[0] for c in ORM_CASES]
)
def test_each_orm_lookup_uses_its_index_and_never_scans_its_table(
    planner, case: str, index: str, table: str, call: _Call
) -> None:
    conn, params = planner
    statement, bound = _orm(call, params)
    plan = plan_of(conn, statement, bound)
    assert index in plan, f'{case}: {index} is not used:\n{plan}'
    assert f'Seq Scan on {table}' not in plan, plan
