"""The reads behind ``GET {L}/videos/{image_id}/people``: who is in one video and the spans of their tracks.

Every function takes a session inside ``project_tx``. Only a track's exemplar is a face of the people service
(``INTERFACE.md`` section 8), so a person is in a video when an exemplar of one of its tracks is theirs.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, Text, bindparam, text

from src.db.repos.person_faces import OWNING


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

# The tracks of one video (the primary key of video_face_tracks) with the person each exemplar is placed in (the
# primary key of face_state) and the exemplar's own face (the primary key of faces: its id and quality name the
# person's face tile), in time order.
_SPANS = text(
    'SELECT fs.person_entity_key AS person_key, t.start_s, t.end_s, f.face_id, f.quality '
    'FROM video_face_tracks t JOIN face_state fs ON fs.face_key = t.exemplar_face_key '
    'JOIN faces f ON f.face_key = t.exemplar_face_key '
    'WHERE t.photo_key = :photo AND fs.person_entity_key IS NOT NULL AND fs.person_state = ANY(:states) '
    'ORDER BY t.start_s, t.track_no LIMIT :cap'
).bindparams(bindparam('states', type_=ARRAY(Text())))
# The persons by key (the primary key of entity_state, then of entities).
_PERSONS = text(
    'SELECT e.entity_key, en.entity_id, e.name, e.hidden FROM entity_state e '
    "JOIN entities en ON en.entity_key = e.entity_key WHERE e.entity_key = ANY(:keys) AND e.kind = 'person'"
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


@dataclass(frozen=True)
class TrackSpan:
    person_key: int
    start_s: float
    end_s: float
    exemplar_face_id: uuid.UUID
    quality: float | None


@dataclass(frozen=True)
class VideoPersonRow:
    entity_key: int
    person_id: uuid.UUID
    name: str | None
    hidden: bool


async def person_spans(session: AsyncSession, photo_key: int, *, cap: int) -> list[TrackSpan]:
    """The spans of the video's tracks whose exemplar a person holds (assigned or confirmed), oldest first, at
    most ``cap``."""
    rows = await session.execute(_SPANS, {'photo': photo_key, 'states': list(OWNING), 'cap': cap})
    return [TrackSpan(r.person_key, r.start_s, r.end_s, r.face_id, r.quality) for r in rows]


async def persons_by_key(session: AsyncSession, keys: Sequence[int]) -> list[VideoPersonRow]:
    """The persons the keys name, by key."""
    if not keys:
        return []
    rows = await session.execute(_PERSONS, {'keys': sorted(set(keys))})
    return [
        VideoPersonRow(r.entity_key, r.entity_id, r.name, bool(r.hidden))
        for r in sorted(rows, key=lambda r: r.entity_key)
    ]
