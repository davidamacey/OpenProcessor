"""The reads behind the XMP sidecar export: which photos a person edited, and what each serves.

Every function takes a session inside ``project_tx`` and never commits. Both reads are set reads:
the first pages by the photo key (keyset, never ``OFFSET``) and the second takes a chunk of keys.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, text


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession

# A photo a person edited: a live capture or text claim of an operation, a keyword a person put on it,
# or an edge (a person's or one read from the file) to a keyword a person renamed or moved, or whose
# ancestor they did. A creation is not a change: the ``entity_named`` claim that shares its operation
# with the keyword's ``entity_created`` is left out, so a keyword the import made does not put every
# photo it names in each export. Each branch reads its own index in photo-key order and stops at the
# page size, so a page costs the page, not the library (DISTINCT: a photo has several keywords, and
# the limit counts photos): ix_claims_photo (photo_key, claim_id) with uq_claims_withdraws to find a
# withdrawal, ix_membership_state_subject (project_id, subject_kind, subject_key). The renamed branch
# reads the project's keywords by ix_entity_state_list, their claims by ix_claims_entity_fields, the
# subtree by ix_entity_state_parent_key and one probe of the membership primary key per keyword.
_EDITED = text(
    """WITH RECURSIVE claimed AS (
  SELECT DISTINCT c.photo_key FROM claims c
  WHERE c.project_id = :p AND c.photo_key > :after
    AND c.kind IN ('capture_corrected', 'text_set') AND c.op_id IS NOT NULL
    AND NOT EXISTS (SELECT 1 FROM claims w WHERE w.withdraws_claim_id = c.claim_id)
  ORDER BY c.photo_key LIMIT :n
), changed AS (
  SELECT es.entity_key FROM entity_state es
  WHERE es.project_id = :p AND es.kind = 'keyword'
    AND EXISTS (
      SELECT 1 FROM claims c
      WHERE c.subject_entity_key = es.entity_key AND c.subject_kind = 'entity'
        AND c.kind = 'entity_named' AND c.actor_kind = 'human' AND c.op_id IS NOT NULL
        AND NOT EXISTS (SELECT 1 FROM claims w WHERE w.withdraws_claim_id = c.claim_id)
        AND NOT EXISTS (
          SELECT 1 FROM claims k
          WHERE k.subject_entity_key = c.subject_entity_key AND k.subject_kind = 'entity'
            AND k.kind = 'entity_created' AND k.op_id = c.op_id)
    )
), under AS (
  SELECT entity_key FROM changed
  UNION
  SELECT s.entity_key FROM entity_state s JOIN under u ON s.parent_key = u.entity_key
  WHERE s.kind = 'keyword'
), renamed AS (
  SELECT DISTINCT m.photo_key FROM under u
  CROSS JOIN LATERAL (
    SELECT ms.subject_key AS photo_key FROM membership_state ms
    WHERE ms.entity_key = u.entity_key AND ms.subject_kind = 'photo' AND ms.subject_key > :after
    ORDER BY ms.subject_key LIMIT :n
  ) m
  ORDER BY m.photo_key LIMIT :n
), tagged AS (
  SELECT DISTINCT ms.subject_key AS photo_key FROM membership_state ms
  WHERE ms.project_id = :p AND ms.subject_kind = 'photo' AND ms.subject_key > :after
    AND ms.source = 'human'
  ORDER BY ms.subject_key LIMIT :n
)
SELECT photo_key FROM (
  SELECT photo_key FROM claimed UNION SELECT photo_key FROM tagged
  UNION SELECT photo_key FROM renamed
) e
ORDER BY photo_key LIMIT :n"""
)
# photos, photo_state and photo_capture on their photo keys. The altitude is the file's own and
# belongs to the position only while the served position is the file's.
_ROWS = text(
    """SELECT p.photo_key, p.storage_key, ps.taken_local, ps.taken_utc, ps.lat, ps.lon,
       CASE WHEN pc.lat = ps.lat AND pc.lon = ps.lon THEN pc.altitude_m END AS altitude_m,
       ps.title, ps.caption, ps.favourite, ps.pick
FROM photos p
JOIN photo_state ps ON ps.photo_key = p.photo_key
LEFT JOIN photo_capture pc ON pc.photo_key = p.photo_key
WHERE p.photo_key = ANY(:keys) AND ps.trashed_at IS NULL
ORDER BY p.photo_key"""
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


@dataclass(frozen=True)
class SidecarRow:
    """What one photo serves, as a sidecar is written from it."""

    photo_key: int
    storage_key: str
    taken_local: dt.datetime | None
    taken_utc: dt.datetime | None
    lat: float | None
    lon: float | None
    altitude_m: float | None
    title: str | None
    caption: str | None
    favourite: bool = False
    pick: str = 'none'
    """``pick``, ``reject`` or ``none``: with ``favourite`` the XMP rating of the photo."""


async def edited_photo_keys(
    session: AsyncSession, project: uuid.UUID, after: int, limit: int
) -> list[int]:
    """The next ``limit`` keys above ``after`` of photos a person edited, or that carry a keyword a
    person renamed or moved (or one under it), ascending."""
    rows = await session.execute(_EDITED, {'p': project, 'after': after, 'n': limit})
    return [r.photo_key for r in rows]


async def sidecar_rows(session: AsyncSession, photo_keys: Iterable[int]) -> list[SidecarRow]:
    """The served values of the photos of the set that are not in the trash, in one statement."""
    rows = await session.execute(_ROWS, {'keys': sorted(set(photo_keys))})
    return [SidecarRow(**r._mapping) for r in rows]
