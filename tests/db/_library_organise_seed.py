"""A small library for the organising acts: photos with their ``photo_state`` rows, as the tests of
lane L-A1 drive them through the services (database tier, pending the wave run)."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from typing import Any

import psycopg
from _library_gf_seed import library_photos, library_project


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
