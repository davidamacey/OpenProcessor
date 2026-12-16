"""The libraries of lane L-A1's tests (database tier, pending the wave run).

``organise_world`` is a small library whose photos the tests drive through the services.
``LIBRARY_ORGANISE_SEED`` is the plan tests' library: G0a's shared library seed
(``_library_seed.seed_library``: 100,000 photos with their ``photo_state`` rows, 2 percent of them
trashed, an item on each, 5,000 library operations, beside a neighbour's 200,000 photos) plus the
faces the empty-trash count reads: one face on every second photo, in both projects. Tables are
analysed; no planner option is set.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import psycopg
from _library_gf_seed import library_photos, library_project
from _library_seed import LIBRARY_SEED
from _plan_seed import analyse
from _storage_seed import BOX, analyser
from fixtures.seed_cache import Seed


@dataclass(frozen=True)
class OrganiseWorld:
    project: uuid.UUID
    keys: list[int]
    ids: dict[int, str]
    """photo_key -> wire image id."""
    conninfo: str

    def image_ids(self, *indexes: int) -> list[str]:
        return [self.ids[self.keys[i]] for i in indexes]

    def state(self, key: int) -> tuple[Any, ...]:
        """``(favourite, pick, hidden, archived, trashed)`` of a photo."""
        with psycopg.connect(self.conninfo, autocommit=True) as conn:
            row = conn.execute(
                'SELECT favourite, pick, hidden, archived, trashed_at IS NOT NULL '
                'FROM photo_state WHERE photo_key = %s',
                (key,),
            ).fetchone()
        assert row is not None
        return tuple(row)

    def live_claims(self, op_id: str) -> int:
        with psycopg.connect(self.conninfo, autocommit=True) as conn:
            row = conn.execute(
                'SELECT count(*) FROM claims c WHERE c.op_id = %s AND c.kind <> %s AND NOT EXISTS '
                '(SELECT 1 FROM claims w WHERE w.withdraws_claim_id = c.claim_id)',
                (uuid.UUID(op_id), 'withdraw'),
            ).fetchone()
        assert row is not None
        return int(row[0])


def organise_world(pg: Any, slug: str, photos: int) -> OrganiseWorld:
    project = library_project(pg, slug)
    keys = asyncio.run(library_photos(project, photos))
    conninfo = pg.conninfo('super')
    with psycopg.connect(conninfo, autocommit=True) as conn:
        found = conn.execute(
            'SELECT photo_key, encode(uuid_send(image_id), %s) FROM photos WHERE photo_key = ANY(%s)',
            ('hex', keys),
        ).fetchall()
    return OrganiseWorld(project, keys, dict(found), conninfo)


FACE_EVERY = 2


def library_organise_recipe(conn: Any, handle: Mapping[str, Any]) -> dict[str, Any]:
    """The library under test (the parent's handle), with the faces of :data:`FACE_EVERY`-th photos added."""
    det = analyser(conn, 'face_detector', 'scrfd')
    conn.execute(
        'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, det_score) '
        "SELECT project_id, photo_key, gen_random_uuid(), %s, %s::real[], '{0,0,0,0,0,0,0,0,0,0}', 0.9 "
        'FROM photos WHERE photo_key %% %s = 0 ORDER BY photo_key',
        (det, BOX, FACE_EVERY),
    )
    analyse(conn, 'faces')
    return dict(handle)


LIBRARY_ORGANISE_SEED = Seed(
    library_organise_recipe, defer_foreign_keys=('faces',), on=LIBRARY_SEED
)
"""The library with the faces of every second photo, on :data:`_library_seed.LIBRARY_SEED`."""
