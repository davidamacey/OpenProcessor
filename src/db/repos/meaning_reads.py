"""Reads of the stored matches of meanings (INTERFACE section 12, statements R1 to R8).

A meaning is an entity of kind ``meaning`` with one ``meaning_details`` row; a photo match is a
``membership_state`` row (subject kind ``photo``, ``weight`` the score). Every function takes a session
inside ``project_tx`` and keys in batches, never one photo at a time, and never commits. Every read of
meanings filters ``meaning_details.active``: a meaning the document no longer holds matches nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, text


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())

# R5 for a batch: which of the photos are members of an active utility meaning (the subject index)
_UTILITY_OF = text(
    """WITH held AS MATERIALIZED (
  SELECT entity_key, subject_key FROM membership_state
  WHERE project_id = :project AND subject_kind = 'photo' AND subject_key = ANY(:keys)
)
SELECT DISTINCT h.subject_key FROM held h
JOIN meaning_details d ON d.entity_key = h.entity_key
WHERE d.meaning_kind = 'utility' AND d.active"""
).bindparams(bindparam('keys', type_=_KEYS))

# R8: each active utility meaning reads at most :lim members after the cursor from the primary key of
# membership_state (already in photo-key order); the few lists are merged and cut again
_UTILITY_PAGE = text(
    """SELECT subject_key FROM (
  SELECT m.subject_key
  FROM meaning_details d
  CROSS JOIN LATERAL (
    SELECT subject_key FROM membership_state
    WHERE entity_key = d.entity_key AND subject_kind = 'photo' AND subject_key > :after
    ORDER BY subject_key LIMIT :lim
  ) m
  WHERE d.project_id = :project AND d.meaning_kind = 'utility' AND d.active
) u GROUP BY subject_key ORDER BY subject_key LIMIT :lim"""
)


@dataclass(frozen=True)
class KeyPage:
    """Photo keys in ascending order and the cursor of the next page (``None``: the end)."""

    photo_keys: list[int]
    next_cursor: int | None


async def utility_photo_keys(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> set[int]:
    """The photos among ``photo_keys`` that are stored matches of an active utility meaning."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return set()
    found = await session.execute(_UTILITY_OF, {'project': project, 'keys': wanted})
    return {int(r.subject_key) for r in found}


async def utility_photo_page(
    session: AsyncSession, project: uuid.UUID, cursor: int | None, limit: int
) -> KeyPage:
    """A page of the photos that match an active utility meaning, by photo key; ``cursor`` is the last
    key of the page before (``None``: the first page)."""
    rows = await session.execute(
        _UTILITY_PAGE, {'project': project, 'after': cursor or 0, 'lim': limit + 1}
    )
    keys = [int(r.subject_key) for r in rows]
    page = keys[:limit]
    return KeyPage(page, page[-1] if len(keys) > limit else None)


__all__ = ['KeyPage', 'utility_photo_keys', 'utility_photo_page']
