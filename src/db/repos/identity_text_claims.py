"""The claims the purge of text on an object removes or rewrites (sink S3), inside an erasure guard.

``claims`` is append only; a running erasure job of the project is the one thing that lets a row go
(``op_erasure_allows``), and nothing may be updated. So:

* every ``box_text_set`` claim of the chunk's photos is deleted (its withdraws go with it, by cascade);
* a box whose ``box_created`` claim carries text is rewritten: its whole claim chain is deleted and
  inserted again, in the same order, with the text of the ``box_created`` claim left out. The whole
  chain, not the one claim, because the fold keeps the claim with the highest id per aspect (geometry,
  state, life): a lone new ``box_created`` would out-rank a later move, state or deletion of the box and
  bring a deleted box back. Withdraws of the chain's claims are inserted again against the new ids.

Both run in the caller's transaction after ``runner``'s guard (``erasure.set_guard``) is set.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import BigInteger, bindparam, insert, text
from sqlalchemy.dialects.postgresql import ARRAY

from src.db.models.claims import Claim as ClaimRow


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_COLUMNS: Final = tuple(c.name for c in ClaimRow.__table__.columns)
_QUALIFIED: Final = ', '.join(f'c.{name}' for name in _COLUMNS)
_KEYS: Final = ARRAY(BigInteger())

TEXT_CLAIM: Final = (
    "(c.kind = 'box_text_set' OR (c.kind = 'box_created' AND c.payload ->> 'text' IS NOT NULL))"
)
"""A box claim that holds a reading (the typed reading, or a drawn box with its text)."""

# The typed readings of the photos' boxes, by ix_claims_photo; a withdraw naming one is deleted by the
# foreign key's cascade.
DELETE_TEXT_SET: Final = text(
    "DELETE FROM claims WHERE project_id = :project AND kind = 'box_text_set' "
    'AND photo_key = ANY(:photos) RETURNING claim_id'
).bindparams(bindparam('photos', type_=_KEYS))

# Every claim of the boxes whose creation claim holds text, in claim order: the photos by
# ix_claims_photo, the box named by its crop and box id. Withdraws are read apart, by their target.
TEXT_BOX_CHAIN: Final = text(
    'WITH hit AS (SELECT DISTINCT subject_crop_id, subject_box_id FROM claims '  # nosec B608
    "WHERE project_id = :project AND kind = 'box_created' AND payload ->> 'text' IS NOT NULL "
    'AND photo_key = ANY(:photos)) '
    f'SELECT {_QUALIFIED} FROM claims c JOIN hit h ON c.subject_crop_id = h.subject_crop_id '
    "AND c.subject_box_id = h.subject_box_id WHERE c.project_id = :project AND c.subject_kind = 'box' "
    'AND c.photo_key = ANY(:photos) ORDER BY c.claim_id'
).bindparams(bindparam('photos', type_=_KEYS))

# The withdraws that name the given claims (uq_claims_withdraws).
WITHDRAWS_OF: Final = text(
    f'SELECT {_QUALIFIED} FROM claims c WHERE c.withdraws_claim_id = ANY(:ids) '  # nosec B608
    'ORDER BY c.claim_id'
).bindparams(bindparam('ids', type_=_KEYS))

DELETE_BY_ID: Final = text('DELETE FROM claims WHERE claim_id = ANY(:ids)').bindparams(
    bindparam('ids', type_=_KEYS)
)


async def delete_text_set_claims(
    session: AsyncSession, project: uuid.UUID, photos: Sequence[int]
) -> int:
    """Delete the ``box_text_set`` claims of ``photos``; how many went."""
    rows = await session.execute(DELETE_TEXT_SET, {'project': project, 'photos': list(photos)})
    return len(rows.all())


def _without_text(row: Mapping[str, Any]) -> dict[str, Any]:
    """The claim as it is inserted again: no ``claim_id``, a ``box_created`` claim without its text."""
    values = {k: v for k, v in row.items() if k != 'claim_id'}
    payload = values['payload']
    if row['kind'] == 'box_created' and isinstance(payload, dict) and 'text' in payload:
        values['payload'] = {**payload, 'text': None}
    return values


async def _insert_in_order(
    session: AsyncSession, rows: Sequence[Mapping[str, Any]], ids: Mapping[int, int]
) -> list[int]:
    """Insert ``rows`` in their order (identity values rise with it) and the new claim id of each.
    A withdraw names its target's new id."""
    values = [
        {**_without_text(r), 'withdraws_claim_id': ids.get(r['withdraws_claim_id'])}
        if r['withdraws_claim_id'] is not None
        else _without_text(r)
        for r in rows
    ]
    result = await session.execute(
        insert(ClaimRow).returning(ClaimRow.claim_id, sort_by_parameter_order=True), values
    )
    return [r.claim_id for r in result]


async def _withdraw_layers(
    session: AsyncSession, chain_ids: Iterable[int]
) -> list[list[dict[str, Any]]]:
    """The withdraws of the claims, then the withdraws of those, until none is left."""
    layers: list[list[dict[str, Any]]] = []
    frontier = sorted(chain_ids)
    while frontier:
        rows = [
            dict(r) for r in (await session.execute(WITHDRAWS_OF, {'ids': frontier})).mappings()
        ]
        if not rows:
            break
        layers.append(rows)
        frontier = [r['claim_id'] for r in rows]
    return layers


async def rewrite_text_created_claims(
    session: AsyncSession, project: uuid.UUID, photos: Sequence[int]
) -> int:
    """Rewrite the claim chain of every box of ``photos`` whose ``box_created`` claim holds text, with
    the text left out; the number of ``box_created`` claims that held text. Run after
    :func:`delete_text_set_claims`, so a chain holds no typed reading."""
    chain = [
        dict(r)
        for r in (
            await session.execute(TEXT_BOX_CHAIN, {'project': project, 'photos': list(photos)})
        ).mappings()
    ]
    if not chain:
        return 0
    holding = sum(
        1
        for r in chain
        if r['kind'] == 'box_created'
        and isinstance(r['payload'], dict)
        and r['payload'].get('text') is not None
    )
    layers = await _withdraw_layers(session, (r['claim_id'] for r in chain))
    await session.execute(DELETE_BY_ID, {'ids': sorted(r['claim_id'] for r in chain)})
    ids: dict[int, int] = {}
    groups: list[Sequence[Mapping[str, Any]]] = [chain, *layers]
    for rows in groups:
        new = await _insert_in_order(session, rows, ids)
        ids.update(zip((r['claim_id'] for r in rows), new, strict=True))
    return holding
