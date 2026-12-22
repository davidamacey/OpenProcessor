"""The claim log: append, the undo walk, and what the fold reads (15a sections 2.2, 3.5 and 7).

Every function takes a session already inside ``project_tx`` and never commits. The table is append
only (trigger ``claims_append_only``); nothing here updates or deletes a claim except
:mod:`src.services.erasure`, which does so under its own guard.

``append_claims`` is ``INSERT ... ON CONFLICT DO NOTHING``: with no conflict target it covers both
unique keys of the log, ``uq_claims_op_subject`` (a replayed chunk of an operation writes nothing
twice, M4) and ``uq_claims_withdraws`` (a claim is withdrawn once). "The conflict_target can be
omitted" for DO NOTHING (https://www.postgresql.org/docs/18/sql-insert.html).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, Text, bindparam, case, exists, null, select, text
from sqlalchemy.dialects.postgresql import UUID as PG_UUID, insert as pg_insert
from sqlalchemy.orm import aliased

from src.db.models.claims import Claim as ClaimRow
from src.db.params import chunked_rows
from src.db.repos.claim_rows import CLAIM_COLUMNS, claim_from_row, draft_row
from src.db.repos.upserts import any_of
from src.domain.wire_ids import to_uuid, to_wire


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claim_kinds import ClaimKind
    from src.domain.claims import Claim, ClaimDraft

_COLUMN_LIST = ', '.join(CLAIM_COLUMNS)
_QUALIFIED = ', '.join(f'c.{c}' for c in CLAIM_COLUMNS)
_W_QUALIFIED = ', '.join(f'w.{c}' for c in CLAIM_COLUMNS)

# The live and withdrawn item and box claims of a set of items, and the withdraws naming them, in
# one statement. A claim belongs to the item whose photo and wire id it names (claim_match makes an
# item that took a claim group carry the group's id, so the id is the join). A withdraw has no
# subject of its own (it names its target), so it is found through ``uq_claims_withdraws``.
_FOR_ITEMS = text(
    f"""
    WITH wanted AS (
      SELECT item_key, photo_key, crop_id FROM items WHERE item_key = ANY(:keys)
    ), body AS (
      SELECT w.item_key, {_QUALIFIED}
      FROM wanted w JOIN claims c ON c.photo_key = w.photo_key AND c.subject_crop_id = w.crop_id
      WHERE c.subject_kind IN ('item', 'box')
    )
    SELECT item_key, {_COLUMN_LIST} FROM body
    UNION ALL
    SELECT b.item_key, {_W_QUALIFIED}
    FROM body b JOIN claims w ON w.withdraws_claim_id = b.claim_id
    ORDER BY item_key, claim_id
    """  # nosec B608  column names come from the CLAIM_COLUMNS constant, values are bound
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))

# The item and box claims of a set of photos and the withdraws naming them: what attach matches to a
# run's objects (15a section 3.4), whether or not the item a group names still has a row (a dormant
# group waits for a later detection). ``ix_claims_photo (photo_key, claim_id)`` serves the photo read,
# ``uq_claims_withdraws`` the withdraws; a withdraw is returned under the photo of the claim it names.
_OF_PHOTOS = text(
    f"""
    WITH body AS (
      SELECT {_QUALIFIED} FROM claims c
      WHERE c.photo_key = ANY(:photos) AND c.subject_kind IN ('item', 'box')
    )
    SELECT photo_key AS owner_photo, {_COLUMN_LIST} FROM body
    UNION ALL
    SELECT b.photo_key, {_W_QUALIFIED}
    FROM body b JOIN claims w ON w.withdraws_claim_id = b.claim_id
    ORDER BY owner_photo, claim_id
    """  # nosec B608  column names come from the CLAIM_COLUMNS constant, values are bound
).bindparams(bindparam('photos', type_=ARRAY(BigInteger())))


def _owned(owner: str, where: str) -> str:
    """The claims ``where`` selects, each under its ``owner`` (an expression over ``c``), and the
    withdraws naming them under their target's owner, in claim order per owner: the shape of
    :data:`_OF_PHOTOS` for the gallery loaders."""
    return f"""
    WITH body AS (
      SELECT {owner} AS owner, {_QUALIFIED} FROM claims c WHERE {where}
    )
    SELECT owner, {_COLUMN_LIST} FROM body
    UNION ALL
    SELECT b.owner, {_W_QUALIFIED}
    FROM body b JOIN claims w ON w.withdraws_claim_id = b.claim_id
    ORDER BY owner, claim_id
    """  # nosec B608  column names come from the CLAIM_COLUMNS constant, values are bound


_KEYS = ARRAY(BigInteger())
# The photo and media claims of a set of photos (``ix_claims_photo``): what fold_photo reads.
_OF_PHOTO_STATE = text(
    _owned('c.photo_key', "c.photo_key = ANY(:photos) AND c.subject_kind IN ('photo', 'media')")
).bindparams(bindparam('photos', type_=_KEYS))
# The field claims of a set of entities, without their member claims: the predicate is the one of the
# partial index ``ix_claims_entity_fields``, so the planner can use it.
_OF_ENTITY_FIELDS = text(
    _owned(
        'c.subject_entity_key',
        "c.subject_entity_key = ANY(:entities) AND c.subject_kind = 'entity' "
        "AND c.kind NOT IN ('member_added', 'member_removed')",
    )
).bindparams(bindparam('entities', type_=_KEYS))
# The member claims of a set of entities on a set of photos, each under its (entity, photo) pair, read by
# photo (``ix_claims_photo``): never through ``ix_claims_entity``, which would read every member claim
# of an album of 100,000 photos.
_OF_MEMBERS = text(
    _owned(
        'ARRAY[c.subject_entity_key, c.photo_key]',
        'c.photo_key = ANY(:photos) AND c.subject_entity_key = ANY(:entities) '
        "AND c.kind IN ('member_added', 'member_removed')",
    )
).bindparams(bindparam('photos', type_=_KEYS), bindparam('entities', type_=_KEYS))
# The face claims of a set of faces, read through the photos that hold them (``ix_claims_photo``; no
# index on subject_face_id is needed).
_OF_FACES = text(
    _owned(
        'c.subject_face_id',
        "c.photo_key = ANY(:photos) AND c.subject_kind = 'face' AND c.subject_face_id = ANY(:faces)",
    )
).bindparams(bindparam('photos', type_=_KEYS), bindparam('faces', type_=ARRAY(PG_UUID())))

_LIVE_OF_OPERATION = text(
    """
    SELECT c.claim_id, c.photo_key, c.subject_crop_id, i.item_key, c.subject_kind,
           c.subject_entity_key, c.subject_face_id
    FROM claims c
    LEFT JOIN items i ON i.photo_key = c.photo_key AND i.crop_id = c.subject_crop_id
    WHERE c.op_id = :op AND c.kind <> 'withdraw' AND c.claim_id > :after
      AND NOT EXISTS (SELECT 1 FROM claims w WHERE w.withdraws_claim_id = c.claim_id)
    ORDER BY c.claim_id
    LIMIT :n
    """
)


# What a person decided on these photos after the operation's job was asked for, live claims only. A
# decision made by another queued act counts from when that act was asked, not from when it was written.
# An operation without a job was written as it was asked: no rows. ``ix_claims_photo`` serves the photos.
_CHANGED_SINCE_ASKED = text(
    f"""
    WITH asked AS (
      SELECT j.created_at AS asked_at FROM label_operations o JOIN jobs j ON j.id = o.job_id
      WHERE o.id = :op
    )
    SELECT {_QUALIFIED}
    FROM asked a
    JOIN claims c ON c.photo_key = ANY(:photos) AND c.at > a.asked_at
    LEFT JOIN label_operations o ON o.id = c.op_id
    LEFT JOIN jobs j ON j.id = o.job_id
    WHERE c.actor_kind = 'human' AND c.kind = ANY(:kinds) AND c.op_id IS DISTINCT FROM :op
      AND COALESCE(j.created_at, o.created_at, c.at) > a.asked_at
      AND NOT EXISTS (SELECT 1 FROM claims w WHERE w.withdraws_claim_id = c.claim_id)
    """  # nosec B608  column names come from the CLAIM_COLUMNS constant, values are bound
).bindparams(
    bindparam('photos', type_=ARRAY(BigInteger())), bindparam('kinds', type_=ARRAY(Text()))
)


def combine_origin_claims_statement(photo_keys: Sequence[int]) -> Select[*tuple[Any, ...]]:
    """What the item wire says of a combined item's origin, by set: the combine claims of the
    photos (``ix_claims_photo``), each with whether a withdraw names it (``uq_claims_withdraws``).
    Only a conflict claim reads its payload. Inside ``project_tx``: row security adds the project."""
    withdraw = aliased(ClaimRow)
    return (
        select(
            ClaimRow.photo_key,
            ClaimRow.subject_crop_id,
            ClaimRow.kind,
            ClaimRow.actor,
            case((ClaimRow.kind == 'combine_conflict', ClaimRow.payload), else_=null()).label(
                'payload'
            ),
            exists().where(withdraw.withdraws_claim_id == ClaimRow.claim_id).label('withdrawn'),
        )
        .where(
            any_of(ClaimRow.photo_key, sorted(set(photo_keys))),
            ClaimRow.actor_kind == 'combine',
            ClaimRow.subject_crop_id.is_not(None),
        )
        .order_by(ClaimRow.photo_key, ClaimRow.claim_id)
    )


@dataclass(frozen=True)
class OperationClaim:
    """One live claim of an operation: what the undo walk withdraws and which item to fold."""

    claim_id: int
    photo_key: int | None
    crop_id: str | None
    item_key: int | None
    subject_kind: str | None = None
    entity_key: int | None = None
    face_id: str | None = None
    """What a gallery undo locks and refolds; the item undo walk reads only ``item_key``."""


async def append_claims(
    session: AsyncSession, project_id: uuid.UUID, drafts: Sequence[ClaimDraft]
) -> list[int]:
    """Append the drafts; the ids of the rows inserted, ascending. A draft whose operation key or
    withdraw target already holds a row inserts nothing (the replay of a chunk, a second undo)."""
    inserted: list[int] = []
    rows = [draft_row(project_id, d) for d in drafts]
    for chunk in chunked_rows(rows):
        result = await session.execute(
            pg_insert(ClaimRow).values(chunk).on_conflict_do_nothing().returning(ClaimRow.claim_id)
        )
        inserted.extend(r.claim_id for r in result)
    return sorted(inserted)


async def changed_since_asked(
    session: AsyncSession, op_id: str, photo_keys: Sequence[int], kinds: Sequence[ClaimKind]
) -> list[Claim]:
    """The live human claims of ``kinds`` on the photos that are newer than the asking of operation
    ``op_id``'s job: what a queued act must not overwrite (:mod:`src.domain.later_changes`)."""
    rows = await session.execute(
        _CHANGED_SINCE_ASKED,
        {'op': uuid.UUID(op_id), 'photos': list(photo_keys), 'kinds': [k.value for k in kinds]},
    )
    return [claim_from_row(row) for row in rows]


async def load_claims_for_items(
    session: AsyncSession, item_keys: Iterable[int]
) -> dict[int, list[Claim]]:
    """The claims of each item, withdraws included, in claim order: ``ItemInputs.claims``."""
    wanted = sorted(set(item_keys))
    claims: dict[int, list[Claim]] = {k: [] for k in wanted}
    if not wanted:
        return claims
    rows = await session.execute(_FOR_ITEMS, {'keys': wanted})
    for row in rows:
        claims[row.item_key].append(claim_from_row(row))
    return claims


async def load_subject_claims_of_photos(
    session: AsyncSession, photo_keys: Iterable[int]
) -> dict[int, list[Claim]]:
    """The item and box claims of each photo, withdraws included, in claim order: what
    :func:`src.domain.claim_match.match_items` groups by the item they name."""
    wanted = sorted(set(photo_keys))
    claims: dict[int, list[Claim]] = {k: [] for k in wanted}
    if not wanted:
        return claims
    rows = await session.execute(_OF_PHOTOS, {'photos': wanted})
    for row in rows:
        claims[row.owner_photo].append(claim_from_row(row))
    return claims


async def live_claims_of_operation(
    session: AsyncSession, op_id: str, *, after_claim_id: int = 0, limit: int = 1000
) -> list[OperationClaim]:
    """The next page of an operation's claims no withdraw names yet, by claim id: the undo walk
    (15a section 3.5). A dead job resumes with ``after_claim_id`` 0 and finds only what is left."""
    rows = await session.execute(
        _LIVE_OF_OPERATION, {'op': uuid.UUID(op_id), 'after': after_claim_id, 'n': limit}
    )
    return [
        OperationClaim(
            r.claim_id,
            r.photo_key,
            None if r.subject_crop_id is None else to_wire(r.subject_crop_id),
            r.item_key,
            r.subject_kind,
            r.subject_entity_key,
            None if r.subject_face_id is None else to_wire(r.subject_face_id),
        )
        for r in rows
    ]


async def _load_owned(
    session: AsyncSession, statement: Any, params: dict[str, Any], owners: Sequence[Any]
) -> dict[Any, list[Claim]]:
    claims: dict[Any, list[Claim]] = {o: [] for o in owners}
    if not owners:
        return claims
    for row in await session.execute(statement, params):
        claims[row.owner].append(claim_from_row(row))
    return claims


async def load_photo_claims(
    session: AsyncSession, photo_keys: Iterable[int]
) -> dict[int, list[Claim]]:
    """The photo and media claims of each photo, withdraws included, in claim order: what
    :func:`src.domain.fold_photo.fold_photo` reads. One statement for the set."""
    wanted = sorted(set(photo_keys))
    return await _load_owned(session, _OF_PHOTO_STATE, {'photos': wanted}, wanted)


async def load_entity_claims(
    session: AsyncSession, entity_keys: Iterable[int]
) -> dict[int, list[Claim]]:
    """The field claims of each entity (no member claims), withdraws included, in claim order:
    what :func:`src.domain.fold_entity.fold_entity` reads (``ix_claims_entity_fields``)."""
    wanted = sorted(set(entity_keys))
    return await _load_owned(session, _OF_ENTITY_FIELDS, {'entities': wanted}, wanted)


async def load_member_claims(
    session: AsyncSession, pairs: Iterable[tuple[int, int]]
) -> dict[tuple[int, int], list[Claim]]:
    """The ``member_added`` and ``member_removed`` claims of each (entity, photo) pair, withdraws
    included, in claim order: one statement for the set, read by photo (``ix_claims_photo``). The
    read covers every entity on every photo of the set; a pair not asked for is dropped."""
    wanted = sorted(set(pairs))
    claims: dict[tuple[int, int], list[Claim]] = {p: [] for p in wanted}
    if not wanted:
        return claims
    params = {
        'photos': sorted({p for _e, p in wanted}),
        'entities': sorted({e for e, _p in wanted}),
    }
    for row in await session.execute(_OF_MEMBERS, params):
        found = claims.get((row.owner[0], row.owner[1]))
        if found is not None:
            found.append(claim_from_row(row))
    return claims


async def load_face_claims(
    session: AsyncSession, photo_keys: Iterable[int], face_ids: Iterable[str]
) -> dict[str, list[Claim]]:
    """The claims of each face (its wire id), withdraws included, in claim order, read through the
    photos that hold the faces (``ix_claims_photo``)."""
    faces = sorted(set(face_ids))
    params = {'photos': sorted(set(photo_keys)), 'faces': [to_uuid(f) for f in faces]}
    by_uuid = await _load_owned(session, _OF_FACES, params, [to_uuid(f) for f in faces])
    return {to_wire(k): v for k, v in by_uuid.items()}
