"""The embedding state of each item of a page, in each item space the project serves.

An item is ``embedded`` when the space's vector table holds its row, else the reason of its
``vector_gaps`` row (``not_selected`` or ``failed``), else ``deferred``: the rules of the
``embedding_state`` filter and the dashboard breakdown (:mod:`src.db.repos.vector_state_counts`),
probed here by the same primary keys. The spaces are one read; the states of the whole page in all
of them are one more statement (a union of one probe per space; a project holds at most
``MAX_LIVE_SPACES_PER_TARGET`` live item spaces), never one per item. A space still ``pending`` has
no table yet and is left out. The table name reaches a statement only through
:func:`src.db.vector_names.checked_table`.

The session is already inside ``project_tx``. Nothing is written.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, select, text

from src.db.models.embeddings import EmbeddingSpace
from src.db.vector_names import checked_table
from src.domain.embedding_spaces import Status, Target
from src.domain.embedding_state import DEFERRED, EMBEDDED


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

SERVING = (Status.BUILDING.value, Status.READY.value, Status.RETIRING.value)


@dataclass(frozen=True)
class ItemSpace:
    """What a probe needs of an item space: its id, its key and its table."""

    id: uuid.UUID
    space_key: str
    vector_table: str


# One probe per space; ``{table}`` is a checked name, every value a bound parameter.
_PROBE = (
    'SELECT i.item_key, CAST(:key{n} AS text) AS space_key, CASE '
    'WHEN EXISTS (SELECT 1 FROM {table} v WHERE v.subject_key = i.item_key) THEN CAST(:embedded AS text) '
    'ELSE coalesce((SELECT g.reason FROM vector_gaps g '
    'WHERE g.space_id = CAST(:space{n} AS uuid) AND g.subject_key = i.item_key), CAST(:deferred AS text)) END AS state '
    'FROM unnest(CAST(:keys AS bigint[])) AS i(item_key)'
)


async def read_embedding_states(
    session: AsyncSession, project: uuid.UUID, item_keys: Sequence[int]
) -> dict[int, dict[str, str]]:
    """``{item key: {space key: state}}`` for the items of a page; no item space serving, none."""
    if not item_keys:
        return {}
    rows = await session.execute(
        select(EmbeddingSpace.id, EmbeddingSpace.space_key, EmbeddingSpace.vector_table)
        .where(
            EmbeddingSpace.project_id == project,
            EmbeddingSpace.target == Target.ITEM.value,
            EmbeddingSpace.status.in_(SERVING),
        )
        .order_by(EmbeddingSpace.created_at, EmbeddingSpace.space_key)
    )
    return await states_in_spaces(
        session, [ItemSpace(r.id, r.space_key, r.vector_table) for r in rows], item_keys
    )


async def states_in_spaces(
    session: AsyncSession, spaces: Sequence[ItemSpace], item_keys: Sequence[int]
) -> dict[int, dict[str, str]]:
    """The states of ``item_keys`` in each of ``spaces``: one statement, a probe per space."""
    if not spaces or not item_keys:
        return {}
    probes = ' UNION ALL '.join(
        _PROBE.format(n=n, table=checked_table(s.vector_table)) for n, s in enumerate(spaces)
    )
    params: dict[str, object] = {
        'keys': list(item_keys),
        'embedded': EMBEDDED,
        'deferred': DEFERRED,
    }
    for n, s in enumerate(spaces):
        params[f'key{n}'] = s.space_key
        params[f'space{n}'] = s.id
    statement = text(probes).bindparams(  # nosec B608  checked table names, bound values
        bindparam('keys', type_=ARRAY(BigInteger))
    )
    out: dict[int, dict[str, str]] = {}
    for row in await session.execute(statement, params):
        out.setdefault(row.item_key, {})[row.space_key] = row.state
    return out
