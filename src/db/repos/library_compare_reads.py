"""What the compare view reads about a few photos at once (plan 17 section 5): their folded state and signals.

One statement for all the photos asked about: ``photo_state`` by its primary key (``photo_key = ANY``) with
``photo_signals`` joined by its primary key. The photos themselves, the faces and the main detections are the
``photo_reads.photo_sources`` and ``library_focus_reads`` reads. The statement is a module constant so the plan test
reads the very text the code sends. Every function runs inside the caller's ``project_tx``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.types import BigInteger


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

COMPARE_STATE_SQL = text(
    'SELECT s.photo_key, s.taken_local, sig.sharpness, sig.exposure FROM photo_state s '
    'LEFT JOIN photo_signals sig ON sig.photo_key = s.photo_key '
    'WHERE s.project_id = :project AND s.photo_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


@dataclass(frozen=True)
class CompareState:
    """The folded capture time and the stored signals of one photo; ``None`` is a signal nobody measured."""

    taken_local: dt.datetime | None
    sharpness: float | None
    exposure: float | None


async def compare_states(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, CompareState]:
    """The state of each photo asked about; a photo with no state row has no entry."""
    if not photo_keys:
        return {}
    rows = await session.execute(
        COMPARE_STATE_SQL, {'project': project_id, 'keys': sorted(set(photo_keys))}
    )
    return {r.photo_key: CompareState(r.taken_local, r.sharpness, r.exposure) for r in rows}
