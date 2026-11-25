"""The claims the purge of text on an object empties (sink S3), inside an erasure guard.

``claims`` is append only: no UPDATE, and a DELETE only while a running erasure job of the project allows
it (``op_erasure_allows``). A claim's id is its rank in every fold layer, in the pin of the item's box, in
the order of undo and in the revision counters, so the purge keeps every claim id
(:mod:`src.domain.claim_text`). Each claim that holds a reading (a ``box_text_set`` claim, or a
``box_created`` claim with a text) is deleted and inserted again in the same transaction with its
original ``claim_id`` and every other column as it was, its text ``None``. The withdraws the delete takes
with it (``withdraws_claim_id`` cascades) are inserted again with their ids too, layer by layer.

``INSERT ... OVERRIDING SYSTEM VALUE`` is what lets an identity column that is ``GENERATED ALWAYS`` take
a given value (PostgreSQL INSERT, https://www.postgresql.org/docs/18/sql-insert.html); it needs the
INSERT privilege only. The rows travel as ``to_jsonb`` and come back through ``jsonb_populate_recordset``,
so no column is listed by hand and none changes type on the way.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import BigInteger, bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY, JSONB

from src.db.models.claims import Claim as ClaimRow
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_text import TEXT_KINDS, holds_reading, without_reading


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS: Final = ARRAY(BigInteger())
_COLUMNS: Final = ', '.join(c.name for c in ClaimRow.__table__.columns)
_KIND_VALUES: Final = frozenset(k.value for k in TEXT_KINDS)
_KINDS: Final = ', '.join(f"'{v}'" for v in sorted(_KIND_VALUES))

TEXT_CLAIM: Final = f"(c.kind IN ({_KINDS}) AND c.payload ->> 'text' <> '')"
"""A box claim that holds a reading: a non-empty text (``None`` and the empty "no text" are not one)."""

IN_SCOPE: Final = (
    'NOT EXISTS (SELECT 1 FROM items i WHERE i.project_id = :project AND i.photo_key = c.photo_key '
    'AND i.crop_id = c.subject_crop_id AND i.item_key <> ALL(CAST(:items AS bigint[])))'
)
"""A claim of the photo is in the purge's scope unless its item exists and is not one of ``:items``.
A claim names its item by photo and crop id and has no foreign key to it: the claims of an item that
has vanished (a drawn box that was undone and then lost its detection) still hold their reading, so
the class scope applies to an item that exists and to nothing else."""

# The claims of the photos that hold a reading and are in scope, by ix_claims_photo (the photos); the
# item of a claim is looked up by its photo and crop id.
HOLDING: Final = text(
    'SELECT to_jsonb(c) AS claim FROM claims c '  # nosec B608
    "WHERE c.project_id = :project AND c.subject_kind = 'box' "
    f'AND c.photo_key = ANY(CAST(:photos AS bigint[])) AND {IN_SCOPE} AND {TEXT_CLAIM} '
    'ORDER BY c.claim_id'
).bindparams(bindparam('photos', type_=_KEYS), bindparam('items', type_=_KEYS))

# The withdraws that name the given claims, by uq_claims_withdraws.
WITHDRAWS_OF: Final = text(
    'SELECT to_jsonb(c) AS claim FROM claims c WHERE c.project_id = :project '
    'AND c.withdraws_claim_id = ANY(:ids) ORDER BY c.claim_id'
).bindparams(bindparam('ids', type_=_KEYS))

# The delete takes the withdraws of the ids with it (the foreign key cascades): they were read first.
DELETE_BY_ID: Final = text(
    'DELETE FROM claims WHERE project_id = :project AND claim_id = ANY(:ids)'
).bindparams(bindparam('ids', type_=_KEYS))

INSERT_AGAIN: Final = text(
    f'INSERT INTO claims ({_COLUMNS}) OVERRIDING SYSTEM VALUE '  # nosec B608 columns of the model
    f'SELECT {_COLUMNS} FROM jsonb_populate_recordset(NULL::claims, :rows)'
).bindparams(bindparam('rows', type_=JSONB))


def emptied(row: dict[str, Any]) -> dict[str, Any]:
    """The stored claim as it is inserted again: its text removed when it holds one, else as it was."""
    payload = row['payload']
    if isinstance(payload, dict) and holds_reading(ClaimKind(row['kind']), payload):
        return {**row, 'payload': without_reading(payload)}
    return row


async def _withdraw_layers(
    session: AsyncSession, project: uuid.UUID, ids: Sequence[int]
) -> list[list[dict[str, Any]]]:
    """The withdraws of the claims, then the withdraws of those, until none is left."""
    layers: list[list[dict[str, Any]]] = []
    frontier = list(ids)
    while frontier:
        rows = [
            r.claim
            for r in await session.execute(WITHDRAWS_OF, {'project': project, 'ids': frontier})
        ]
        if not rows:
            break
        layers.append(rows)
        frontier = [r['claim_id'] for r in rows]
    return layers


async def empty_reading_claims(
    session: AsyncSession, project: uuid.UUID, photos: Sequence[int], items: Sequence[int]
) -> int:
    """Remove the reading from every claim of the photos that holds one and is in scope (the claim of
    an item that no longer exists, or of one of ``items``), keeping every claim id; how many claims
    held a reading. Run inside the erasure guard of the project's running row, after the items are
    locked. A second call finds nothing."""
    held = [
        r.claim
        for r in await session.execute(
            HOLDING, {'project': project, 'photos': list(photos), 'items': list(items)}
        )
    ]
    if not held:
        return 0
    ids = [r['claim_id'] for r in held]
    layers = await _withdraw_layers(session, project, ids)
    await session.execute(DELETE_BY_ID, {'project': project, 'ids': ids})
    for rows in [[emptied(r) for r in held], *layers]:
        await session.execute(INSERT_AGAIN, {'rows': rows})
    return len(held)
