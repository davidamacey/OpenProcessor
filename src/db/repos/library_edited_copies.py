"""Reads and writes of the edited-copy pass: the candidate pairs and the stacks it writes.

Statements, with the index each one reads (every plan runs as the application role,
``tests/db/test_library9_plans.py``, EC1 and EC2):

- ``edit_keys_page`` (EC2): the photos that carry a software tag and a capture time, by
  ``ix_photo_state_added (project_id, photo_key DESC)``, keyset on the key, ``photo_capture`` by primary key.
- ``candidate_pairs`` (EC1): the named photos by ``photo_state`` primary key; each one's candidates are one
  probe of ``ix_photo_state_taken (project_id, taken_local DESC, photo_key DESC)`` over the two-second window
  and ``photo_capture`` by primary key. The window and the same camera are the statement's; the software
  and the vector cosine are the caller's.
- ``memberships``: the groups of the run that hold the named photos, by ``near_dup_members`` primary key
  ``(run_id, purpose, member_id)`` and ``near_dup_groups`` primary key.
- ``write_stack_group``: one group and its members, ``write_groups`` plus the reason (the RAW-pair pass
  ``src.services.library.stack_pass`` writes through it as well, with ``raw_pair``).
- ``join_group``: one member row, and the group row by primary key.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy import text

from src.db.repos.near_dup import GroupToWrite, new_ids, write_groups
from src.domain.edited_copies import WINDOW_SECONDS


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class CandidatePair:
    """A photo and one photo taken within the window with the same camera and another software tag."""

    photo_key: int
    other_key: int
    software: str | None
    other_software: str | None
    camera_model: str
    gap_s: float
    """Seconds between the two capture times."""


@dataclass(frozen=True)
class Held:
    """The group of the run a photo is in: its reason, representative and size."""

    group_id: uuid.UUID
    reason: str
    representative_id: int
    member_count: int


EDIT_KEYS_SQL = text(
    'SELECT s.photo_key FROM photo_state s JOIN photo_capture c ON c.photo_key = s.photo_key '
    'WHERE s.project_id = :project AND s.photo_key < :after AND s.taken_local IS NOT NULL '
    "AND s.trashed_at IS NULL AND s.media_kind = 'photo' AND c.software IS NOT NULL "
    'ORDER BY s.photo_key DESC LIMIT :lim'
)
CANDIDATES_PER_PHOTO: Final = 500
"""The most photos looked at in the window of one photo: a window of two seconds holds a handful, and 500 is a
burst of one scene (or a batch stamped with one time), not the copies of a photo. The bound is also what keeps
the planner to a probe of the window of each named photo (see the note below :data:`CANDIDATES_SQL`)."""
CANDIDATES_SQL = text(
    'WITH named AS MATERIALIZED (SELECT p.photo_key, p.taken_local, '
    'p.taken_local - make_interval(secs => :window) AS window_from, '
    'p.taken_local + make_interval(secs => :window) AS window_to, '
    'pc.camera_make, pc.camera_model, pc.camera_serial, pc.software '
    'FROM photo_state p JOIN photo_capture pc ON pc.photo_key = p.photo_key '
    'WHERE p.photo_key = ANY(:keys) AND p.project_id = :project AND p.trashed_at IS NULL '
    "AND p.media_kind = 'photo' "
    'AND p.taken_local IS NOT NULL AND pc.camera_make IS NOT NULL AND pc.camera_model IS NOT NULL) '
    'SELECT n.photo_key, o.photo_key AS other_key, n.software, oc.software AS other_software, '
    'n.camera_model, abs(extract(epoch FROM o.taken_local - n.taken_local))::float8 AS gap_s '
    'FROM named n JOIN LATERAL (SELECT s.photo_key, s.taken_local FROM photo_state s '
    'WHERE s.project_id = :project '
    'AND s.taken_local >= n.window_from AND s.taken_local <= n.window_to '
    "AND s.trashed_at IS NULL AND s.media_kind = 'photo' AND s.photo_key <> n.photo_key "
    'ORDER BY s.taken_local DESC NULLS LAST, s.photo_key DESC LIMIT :per_photo) o ON true '
    'JOIN photo_capture oc ON oc.photo_key = o.photo_key '
    'WHERE oc.camera_make = n.camera_make AND oc.camera_model = n.camera_model '
    'AND (n.camera_serial IS NULL OR oc.camera_serial IS NULL OR n.camera_serial = oc.camera_serial) '
    'AND oc.software IS DISTINCT FROM n.software '
    'ORDER BY n.photo_key, o.photo_key'
)
# Two things keep the window from being an index range of ix_photo_state_taken, and both are met here.
# 1. The planner may use a qual as an index condition under row-level security only if it is leakproof
#    (https://www.postgresql.org/docs/18/ddl-rowsecurity.html), and ``timestamp - interval`` and
#    ``make_interval`` are not (pg_proc.proleakproof), though ``timestamp >= timestamp`` is. The bounds are
#    therefore computed once per named photo in a MATERIALIZED CTE (not flattened into the lateral
#    subquery, https://www.postgresql.org/docs/18/queries-with.html) and the window is two plain comparisons.
# 2. A range against two bounds taken from the outer row is priced by PostgreSQL at a fixed share of the
#    table (0.5 percent) however narrow it is, so a join of the two sides looks cheaper than a probe per
#    photo. A lateral subquery with a LIMIT is not flattened into the join
#    (https://www.postgresql.org/docs/18/sql-select.html, LATERAL), so the planner has only the probe of
#    ``ix_photo_state_taken`` per named photo, with ``photo_capture`` by primary key afterwards.


async def edit_keys_page(
    session: AsyncSession, project_id: uuid.UUID, after: int | None, limit: int
) -> list[int]:
    """Up to ``limit`` keys below ``after`` (newest first) of photos with a software tag, a capture
    time and no trash mark: the photos that can be the edit of another."""
    found = await session.execute(
        EDIT_KEYS_SQL,
        {'project': project_id, 'after': 1 << 62 if after is None else after, 'lim': limit},
    )
    return [int(r[0]) for r in found]


async def candidate_pairs(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> list[CandidatePair]:
    """The pairs of each named photo (not trashed, with a capture time and a camera) with every photo
    not trashed whose capture time is within :data:`WINDOW_SECONDS`, the same camera make and model (and
    serial when both have one) and another software tag (one side may have none), among the first
    :data:`CANDIDATES_PER_PHOTO` photos of each window."""
    found = await session.execute(
        CANDIDATES_SQL,
        {
            'project': project_id,
            'keys': list(photo_keys),
            'window': WINDOW_SECONDS,
            'per_photo': CANDIDATES_PER_PHOTO,
        },
    )
    return [CandidatePair(r[0], r[1], r[2], r[3], r[4], float(r[5])) for r in found]


async def memberships(
    session: AsyncSession, run_id: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, Held]:
    """The dedup group of the run each named photo is in (a photo in no group is absent)."""
    found = await session.execute(
        text(
            'SELECT nm.member_id, g.id, g.reason, g.representative_id, g.member_count '
            'FROM near_dup_members nm JOIN near_dup_groups g ON g.id = nm.group_id '
            "WHERE nm.run_id = :run AND nm.purpose = 'dedup' AND nm.member_id = ANY(:keys)"
        ),
        {'run': run_id, 'keys': list(photo_keys)},
    )
    return {int(r[0]): Held(r[1], r[2], int(r[3]), int(r[4])) for r in found}


async def write_stack_group(
    session: AsyncSession, run_id: uuid.UUID, reason: str, original: int, edits: Mapping[int, float]
) -> uuid.UUID:
    """A group of reason ``reason`` (``edited_copy`` or ``raw_pair``): the original (the still of a RAW pair) is
    the representative and the automatic top, each edit (the RAW) sits at its cosine with it. Returns the
    lineage id."""
    (lineage,) = await new_ids(session, 1)
    lowest = min(edits.values())
    members = sorted({original, *edits})
    await write_groups(
        session,
        run_id,
        'dedup',
        [
            GroupToWrite(
                lineage_id=lineage,
                representative_id=original,
                members=members,
                cosine_to_rep={original: 1.0, **edits},
                min_edge_cosine=lowest,
                min_cosine_to_rep=lowest,
                auto_top_key=original,
                reason=reason,
            )
        ],
    )
    return lineage


async def join_group(
    session: AsyncSession,
    run_id: uuid.UUID,
    group_id: uuid.UUID,
    photo_key: int,
    *,
    cosine_to_rep: float,
    pair_cosine: float,
    reset_top: bool,
) -> None:
    """Add ``photo_key`` to the group: one member row, the count and the lowest cosines of the group
    row. ``reset_top`` clears the stored automatic top so the ranking job picks again (a near-copy group
    gained a member; an edited group keeps its original as the top)."""
    await session.execute(
        text(
            'INSERT INTO near_dup_members (run_id, purpose, member_id, group_id, is_representative, '
            "cosine_to_rep) VALUES (:run, 'dedup', :key, :group, false, :cos)"
        ),
        {'run': run_id, 'key': photo_key, 'group': group_id, 'cos': cosine_to_rep},
    )
    await session.execute(
        text(
            'UPDATE near_dup_groups SET member_count = member_count + 1, '
            'min_edge_cosine = least(min_edge_cosine, :pair), '
            'min_cosine_to_rep = least(min_cosine_to_rep, :cos), '
            'auto_top_key = CASE WHEN :reset THEN NULL ELSE auto_top_key END WHERE id = :group'
        ),
        {'pair': pair_cosine, 'cos': cosine_to_rep, 'reset': reset_top, 'group': group_id},
    )
