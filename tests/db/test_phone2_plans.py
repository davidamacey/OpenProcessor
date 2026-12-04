"""Plans of the statements chapter 17 adds (pending the wave run: needs PostgreSQL 18).

Each lane appends one function for each statement it adds (H1 to H6 of the chapter's interface, section 4),
with its own imports: H1 the hints of a page of photos, H2 the upsert of a batch of hints, H3 the memories
that want a draft for a device, H4 the draft of a memory, H5 the ``hdr_kind`` of a page of photos (inside
chapter 16's S2), H6 the shared albums a principal may read. Every plan is explained as the application
role under row-level security (``_app_plan``) at 500,000 photos (``OP_CH2_SEED_DATABASE``) and must name
its index, hold no JIT section and no sequential scan of a large table.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from _app_plan import app_explain


pytestmark = pytest.mark.db

# --- lane B17: H1, H2, H4 over the tables of revision 0048 -----------------------------------------------
#
# The statements are written here as the lane that stores hints and drafts (L-HN) must run them; its repository
# keeps the same shape, and a change to one is a change to the other in the same commit.

PHOTO_ROWS = 100_000
HINT_KINDS = ('labels', 'text')
MEMORY_ROWS = 20_000
PAGE = 200

H1_PAGE = (
    'SELECT photo_key, kind, device_key, model, payload, at FROM phone_hints '
    'WHERE photo_key = ANY(%(photos)s) ORDER BY photo_key, kind'
)
H2_UPSERT = (
    'INSERT INTO phone_hints (photo_key, kind, project_id, device_key, model, payload, at) '
    "VALUES (%(photo)s, 'labels', %(project)s, NULL, 'Vision, iOS 26.1', '{\"labels\": []}'::jsonb, now()) "
    'ON CONFLICT (photo_key, kind) DO UPDATE SET device_key = EXCLUDED.device_key, '
    'model = EXCLUDED.model, payload = EXCLUDED.payload, at = EXCLUDED.at'
)
H4_DRAFT = (
    'SELECT memory_entity_key, draft, facts_revision, state, device_key, at FROM memory_title_drafts '
    'WHERE memory_entity_key = %(memory)s'
)


@pytest.fixture(scope='module')
def hint_seed(pg: Any) -> Iterator[tuple[Any, uuid.UUID, list[int], int]]:
    """A library of :data:`PHOTO_ROWS` photos with two hints each and :data:`MEMORY_ROWS` memories with a draft,
    beside a neighbour that holds as many; triggers off while seeding (``session_replication_role``)."""
    import psycopg
    from _plan_seed import analyse
    from _research_seed import make_project

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'b17-{uuid.uuid4().hex[:8]}')
        other = make_project(conn, f'b17-{uuid.uuid4().hex[:8]}')
        conn.execute('SET session_replication_role = replica')
        for owner in (project, other):
            conn.execute(
                'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, '
                'height, frame, decode_route, source) SELECT %(p)s, gen_random_uuid(), '
                "decode(md5(g::text), 'hex'), 'p/' || g, 10, 4, 3, 1, 'gpu', 'upload' "
                'FROM generate_series(1, %(n)s) g',
                {'p': owner, 'n': PHOTO_ROWS},
            )
            conn.execute(
                'INSERT INTO phone_hints (photo_key, kind, project_id, model, payload) '
                "SELECT p.photo_key, k, p.project_id, 'Vision, iOS 26.1', '{\"labels\": []}'::jsonb "
                'FROM photos p CROSS JOIN unnest(%(kinds)s::text[]) k WHERE p.project_id = %(p)s',
                {'p': owner, 'kinds': list(HINT_KINDS)},
            )
            conn.execute(
                "INSERT INTO entities (project_id, kind) SELECT %(p)s, 'memory' "
                'FROM generate_series(1, %(n)s)',
                {'p': owner, 'n': MEMORY_ROWS},
            )
            conn.execute(
                'INSERT INTO memory_title_drafts (memory_entity_key, project_id, draft, facts_revision, '
                "state) SELECT entity_key, project_id, 'draft ' || entity_key, 1, 'offered' "
                "FROM entities WHERE project_id = %(p)s AND kind = 'memory'",
                {'p': owner},
            )
        conn.execute('SET session_replication_role = DEFAULT')
        analyse(conn, 'photos', 'phone_hints', 'entities', 'memory_title_drafts')
        photos = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
                (project, PAGE),
            )
        ]
        memory = conn.execute(
            "SELECT min(entity_key) FROM entities WHERE project_id = %s AND kind = 'memory'",
            (project,),
        ).fetchone()
        assert memory is not None
        yield conn, project, photos, memory[0]


def _plan(conn: Any, project: uuid.UUID, statement: str, params: dict[str, Any]) -> str:
    rows = app_explain(conn, 'EXPLAIN ' + statement, params, project=project)
    return '\n'.join(r[0] for r in rows.fetchall())


def test_h1_the_hints_of_a_page_of_photos_walk_the_primary_key(hint_seed) -> None:
    conn, project, photos, _memory = hint_seed
    found = _plan(conn, project, H1_PAGE, {'photos': photos})
    assert 'pk_phone_hints' in found, found
    assert 'Seq Scan on phone_hints' not in found, found


def test_h2_the_upsert_of_a_hint_names_the_primary_key_as_its_arbiter(hint_seed) -> None:
    conn, project, photos, _memory = hint_seed
    found = _plan(conn, project, H2_UPSERT, {'photo': photos[0], 'project': project})
    assert 'Conflict Arbiter Indexes: pk_phone_hints' in found, found


def test_h4_the_draft_of_a_memory_is_read_by_the_primary_key(hint_seed) -> None:
    conn, project, _photos, memory = hint_seed
    found = _plan(conn, project, H4_DRAFT, {'memory': memory})
    assert 'pk_memory_title_drafts' in found, found
    assert 'Seq Scan on memory_title_drafts' not in found, found
