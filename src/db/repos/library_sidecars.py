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

# A photo a person edited: a live capture or text claim of an operation, or a keyword a person put
# on it. Each branch reads its own index in photo-key order and stops at the page size, so a page
# costs the page, not the library (DISTINCT: a photo has several keywords, and the limit counts photos): ix_claims_photo (photo_key, claim_id) with uq_claims_withdraws to
# find a withdrawal, ix_membership_state_subject (project_id, subject_kind, subject_key).
_EDITED = text(
    """WITH claimed AS (
  SELECT DISTINCT c.photo_key FROM claims c
  WHERE c.project_id = :p AND c.photo_key > :after
    AND c.kind IN ('capture_corrected', 'text_set') AND c.op_id IS NOT NULL
    AND NOT EXISTS (SELECT 1 FROM claims w WHERE w.withdraws_claim_id = c.claim_id)
  ORDER BY c.photo_key LIMIT :n
), tagged AS (
  SELECT DISTINCT ms.subject_key AS photo_key FROM membership_state ms
  WHERE ms.project_id = :p AND ms.subject_kind = 'photo' AND ms.subject_key > :after
    AND ms.source = 'human'
  ORDER BY ms.subject_key LIMIT :n
)
SELECT photo_key FROM (SELECT photo_key FROM claimed UNION SELECT photo_key FROM tagged) e
ORDER BY photo_key LIMIT :n"""
)
# photos, photo_state and photo_capture on their photo keys. The altitude is the file's own and
# belongs to the position only while the served position is the file's.
_ROWS = text(
    """SELECT p.photo_key, p.storage_key, ps.taken_local, ps.taken_utc, ps.lat, ps.lon,
       CASE WHEN pc.lat = ps.lat AND pc.lon = ps.lon THEN pc.altitude_m END AS altitude_m,
       ps.title, ps.caption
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


async def edited_photo_keys(
    session: AsyncSession, project: uuid.UUID, after: int, limit: int
) -> list[int]:
    """The next ``limit`` keys above ``after`` of photos a person edited, ascending."""
    rows = await session.execute(_EDITED, {'p': project, 'after': after, 'n': limit})
    return [r.photo_key for r in rows]


async def sidecar_rows(session: AsyncSession, photo_keys: Iterable[int]) -> list[SidecarRow]:
    """The served values of the photos of the set that are not in the trash, in one statement."""
    rows = await session.execute(_ROWS, {'keys': sorted(set(photo_keys))})
    return [SidecarRow(**r._mapping) for r in rows]
