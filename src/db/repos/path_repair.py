"""The reads of the same-path repair: the folder keys that more than one present photo holds, and what the repair
must know about those photos before it removes any.

Every function takes a session inside ``project_tx`` and never commits. Each statement is a module constant so the
plan test reads the very text the code sends; the index each one uses:

* ``GROUPS_SQL``: the folder keys with two or more present photos, in key order after ``:after`` (keyset paging,
  never ``OFFSET``): one ordered range read of ``ix_photos_storage_key`` that groups as it goes;
* ``FACTS_SQL``: for the photos of one page, whether a combine copy is among them and how many live human claims
  each holds: ``uq_photo_provenance_source`` (leads with ``photo_key``), then ``ix_claims_photo`` and
  ``uq_claims_withdraws``, one probe per photo of the page.

PostgreSQL 18 on the pieces used: an aggregate with ``ORDER BY`` inside it
(https://www.postgresql.org/docs/18/sql-expressions.html#SYNTAX-AGGREGATES), ``GROUP BY ... HAVING`` and
``LIMIT`` (https://www.postgresql.org/docs/18/sql-select.html), and why a page is a key comparison and not an
``OFFSET`` (https://www.postgresql.org/docs/18/queries-limit.html: the skipped rows are still computed).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import text


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

GROUPS_SQL = text(
    'SELECT storage_key, array_agg(photo_key ORDER BY created_at, photo_key) AS photo_keys, '
    'array_agg(created_at ORDER BY created_at, photo_key) AS created, '
    'array_agg(image_id ORDER BY created_at, photo_key) AS image_ids '
    'FROM photos '
    "WHERE project_id = :project AND source_state = 'present' AND media_kind = 'photo' "
    'AND storage_key > :after AND starts_with(storage_key, :source) '
    'AND NOT starts_with(storage_key, :state) '
    'GROUP BY storage_key HAVING count(*) > 1 '
    'ORDER BY storage_key LIMIT :n'
)
FACTS_SQL = text(
    'SELECT k.photo_key, '
    "EXISTS (SELECT 1 FROM photo_provenance v WHERE v.photo_key = k.photo_key AND v.kind = 'combine') "
    'AS combined, '
    '(SELECT count(*) FROM claims c WHERE c.photo_key = k.photo_key AND c.project_id = :project '
    "AND c.actor_kind = 'human' AND c.kind <> 'withdraw' "
    'AND NOT EXISTS (SELECT 1 FROM claims w WHERE w.withdraws_claim_id = c.claim_id)) '
    'AS human_claims '
    'FROM unnest(CAST(:keys AS bigint[])) AS k(photo_key)'
)


@dataclass(frozen=True)
class SamePathGroup:
    """One folder key and its present photos, the oldest first."""

    storage_key: str
    photo_keys: tuple[int, ...]
    created_at: tuple[dt.datetime, ...]
    image_ids: tuple[uuid.UUID, ...]
    """The photos' ``image_id``, in the order of ``photo_keys``: what a person reads instead of the integer key."""


@dataclass(frozen=True)
class PhotoFacts:
    combined: bool
    human_claims: int


async def same_path_groups_page(
    session: AsyncSession,
    project: uuid.UUID,
    after: str,
    limit: int,
    *,
    source_prefix: str,
    state_prefix: str,
) -> list[SamePathGroup]:
    """The next ``limit`` folder keys after ``after`` that hold more than one present photo.

    ``source_prefix`` is the prefix of a folder source's keys and ``state_prefix`` the one of the project's own
    folder under it (uploads are not a watched folder). Start with ``after = ''``; the next page's ``after`` is
    the last group's ``storage_key``."""
    rows = await session.execute(
        GROUPS_SQL,
        {
            'project': project,
            'after': after,
            'source': source_prefix,
            'state': state_prefix,
            'n': limit,
        },
    )
    return [
        SamePathGroup(r.storage_key, tuple(r.photo_keys), tuple(r.created), tuple(r.image_ids))
        for r in rows
    ]


async def photo_facts(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, PhotoFacts]:
    """Whether each photo is a combine copy and how many live human claims it holds (a claim a later claim
    withdrew is not live). One statement for the photos."""
    if not photo_keys:
        return {}
    rows = await session.execute(FACTS_SQL, {'project': project, 'keys': sorted(set(photo_keys))})
    return {r.photo_key: PhotoFacts(bool(r.combined), int(r.human_claims)) for r in rows}
