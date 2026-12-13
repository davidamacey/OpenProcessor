"""Reads of the RAW+JPEG pass: the RAW photos to start from, the photos of one second, and what the rule reads.

The rule is :mod:`src.domain.raw_pairs`; the writes of a stack are those of the edited-copy pass
(:mod:`src.db.repos.library_edited_copies`: ``memberships``, ``write_stack_group``, ``join_group``).
Statements, with the index each one reads (every plan runs as the application role,
``tests/db/test_library9_plans.py``, RP1 to RP3; no new index):

- ``RAW_KEYS_SQL`` (RP2): the photos with a capture time whose original is named like a camera RAW, by
  ``ix_photo_state_added (project_id, photo_key DESC)``, keyset on the key, ``photos`` by primary key.
- ``CANDIDATES_SQL`` (RP1): the named photos by ``photo_state`` primary key; each one's neighbours are one probe of
  ``ix_photo_state_taken (project_id, taken_local DESC, photo_key DESC)`` over its own second. Which neighbours are
  a RAW or a still, the body and the confirmation are the caller's (the rule is in Python, once).
- ``FACTS_SQL`` (RP3): the named photos by ``photo_state``, ``photos`` and ``photo_capture`` primary keys.
"""

from __future__ import annotations

import re
import uuid
from typing import TYPE_CHECKING, Final

from sqlalchemy import text

from src.domain.raw_formats import RAW_SUFFIXES
from src.domain.raw_pairs import Facts


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

CANDIDATES_PER_PHOTO: Final = 500
"""The most photos looked at in the second of one photo: a second holds a handful, and 500 is a batch stamped with
one time, not the copies of a shot. The bound keeps the planner to a probe of the second of each named photo."""
RAW_NAME_PATTERN: Final = '\\.(' + '|'.join(re.escape(s[1:]) for s in RAW_SUFFIXES) + ')$'
"""The names of the table's camera RAW suffixes, for a regular-expression match on the lower-cased name (the part
before any ``#`` fragment of an object-store reference)."""

_NAME = "lower(split_part(coalesce(p.source_identifier, p.storage_key), '#', 1))"
RAW_KEYS_SQL = text(
    'SELECT s.photo_key FROM photo_state s JOIN photos p ON p.photo_key = s.photo_key '  # nosec B608  constant fragments; values are bound
    'WHERE s.project_id = :project AND s.photo_key < :after AND s.taken_local IS NOT NULL '
    "AND s.trashed_at IS NULL AND s.media_kind = 'photo' "
    f'AND {_NAME} ~ :raw_name '
    'ORDER BY s.photo_key DESC LIMIT :lim'
)
CANDIDATES_SQL = text(
    "WITH named AS MATERIALIZED (SELECT p.photo_key, date_trunc('second', p.taken_local) AS window_from, "
    "date_trunc('second', p.taken_local) + interval '1 second' AS window_to "
    'FROM photo_state p WHERE p.photo_key = ANY(:keys) AND p.project_id = :project '
    "AND p.trashed_at IS NULL AND p.media_kind = 'photo' AND p.taken_local IS NOT NULL) "
    'SELECT n.photo_key, o.photo_key AS other_key '
    'FROM named n JOIN LATERAL (SELECT s.photo_key FROM photo_state s '
    'WHERE s.project_id = :project '
    'AND s.taken_local >= n.window_from AND s.taken_local < n.window_to '
    "AND s.trashed_at IS NULL AND s.media_kind = 'photo' AND s.photo_key <> n.photo_key "
    'ORDER BY s.taken_local DESC NULLS LAST, s.photo_key DESC LIMIT :per_photo) o ON true '
    'ORDER BY n.photo_key, o.photo_key'
)
# The second is two plain comparisons against bounds computed once per named photo in a MATERIALIZED CTE, for the
# reasons set out below ``CANDIDATES_SQL`` in ``library_edited_copies``: a qual that is not leakproof
# (``timestamp - interval``, ``date_trunc``) cannot be an index condition under row-level security, and a
# lateral subquery with a LIMIT keeps the planner to one probe of ``ix_photo_state_taken`` per named photo.
FACTS_SQL = text(
    'SELECT s.photo_key, coalesce(p.source_identifier, p.storage_key) AS name, s.taken_local, '  # nosec B608  constant fragments; values are bound
    'c.time_precision, c.camera_serial, c.camera_make, c.camera_model, p.width, p.height '
    'FROM photo_state s JOIN photos p ON p.photo_key = s.photo_key '
    'JOIN photo_capture c ON c.photo_key = s.photo_key '
    'WHERE s.photo_key = ANY(:keys) AND s.project_id = :project AND s.taken_local IS NOT NULL '
    "AND s.trashed_at IS NULL AND s.media_kind = 'photo' "
    'ORDER BY s.photo_key'
)


async def raw_keys_page(
    session: AsyncSession, project_id: uuid.UUID, after: int | None, limit: int
) -> list[int]:
    """Up to ``limit`` keys below ``after`` (newest first) of photos with a capture time and no trash mark whose
    original is named like a camera RAW: the photos a full run starts from."""
    found = await session.execute(
        RAW_KEYS_SQL,
        {
            'project': project_id,
            'after': 1 << 62 if after is None else after,
            'raw_name': RAW_NAME_PATTERN,
            'lim': limit,
        },
    )
    return [int(r[0]) for r in found]


async def neighbours(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> list[tuple[int, int]]:
    """``(named photo, other photo)`` for every not-trashed still picture taken in the same second as a named photo
    (one with a capture time), among the first :data:`CANDIDATES_PER_PHOTO` of each second."""
    found = await session.execute(
        CANDIDATES_SQL,
        {'project': project_id, 'keys': list(photo_keys), 'per_photo': CANDIDATES_PER_PHOTO},
    )
    return [(int(r[0]), int(r[1])) for r in found]


async def facts(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, Facts]:
    """What the rule reads of each named photo that has a capture time and a capture row (others are absent)."""
    found = await session.execute(FACTS_SQL, {'project': project_id, 'keys': list(photo_keys)})
    return {
        int(r[0]): Facts(
            photo_key=int(r[0]),
            name=r[1],
            taken=r[2],
            subsecond=r[3] == 'subsecond',
            serial=r[4],
            make=r[5],
            model=r[6],
            width=int(r[7]),
            height=int(r[8]),
        )
        for r in found
    }
