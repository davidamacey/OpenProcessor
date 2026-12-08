"""What the registry-growth reclassification reads (slice S8d): the VLM answers the registry could
not resolve, by label, and the items that carry one.

Every function takes a session inside ``project_tx``. The unmatched answers are read through
``ix_class_opinions_raw_label`` (project, raw label); each item is probed by the primary key of
``item_state``. The lock rule is :data:`~src.db.queries.rerun_locks.CLASS_LOCKED`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import BigInteger, bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY

from src.db.queries.rerun_locks import CLASS_LOCKED


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

MAX_LABELS = 50_000
"""Most (label, confidence) groups one read returns."""

_ELIGIBLE = (
    "o.source = 'vlm' AND o.outcome = 'unmatched' AND o.raw_label IS NOT NULL "
    f'AND NOT s.class_validated AND NOT s.excluded AND NOT {CLASS_LOCKED}'  # nosec B608
)
_LABELS = text(
    'SELECT o.raw_label, o.confidence_cat, count(*) AS n FROM class_opinions o '  # nosec B608
    'JOIN item_state s ON s.item_key = o.item_key AND s.project_id = :p '
    f'WHERE o.project_id = :p AND {_ELIGIBLE} '
    'GROUP BY o.raw_label, o.confidence_cat ORDER BY o.raw_label, o.confidence_cat LIMIT :cap'
)
_CHUNK = text(
    'SELECT o.item_key, o.analyser_id FROM class_opinions o '  # nosec B608
    'JOIN item_state s ON s.item_key = o.item_key AND s.project_id = :p '
    f'WHERE o.project_id = :p AND o.raw_label = :label AND {_ELIGIBLE} '
    'AND o.confidence_cat IS NOT DISTINCT FROM :conf '
    'AND o.item_key <> ALL(:skip) AND (:only IS NULL OR o.item_key = ANY(:only)) '
    'LIMIT :n'
).bindparams(
    bindparam('skip', type_=ARRAY(BigInteger())), bindparam('only', type_=ARRAY(BigInteger()))
)


@dataclass(frozen=True)
class UnmatchedLabel:
    """One unresolved answer text with the confidence the model gave it and how many items carry it."""

    raw_label: str
    confidence: str | None
    items: int


@dataclass(frozen=True)
class UnmatchedOpinion:
    item_key: int
    analyser_id: int


async def unmatched_labels(session: AsyncSession, project_id: uuid.UUID) -> list[UnmatchedLabel]:
    """The unresolved answers of items a person has not decided, grouped by label and confidence."""
    rows = await session.execute(_LABELS, {'p': project_id, 'cap': MAX_LABELS})
    return [UnmatchedLabel(r.raw_label, r.confidence_cat, int(r.n)) for r in rows]


async def unmatched_chunk(
    session: AsyncSession,
    project_id: uuid.UUID,
    label: UnmatchedLabel,
    *,
    skip: Sequence[int] = (),
    only: Sequence[int] | None = None,
    limit: int,
) -> list[UnmatchedOpinion]:
    """Up to ``limit`` eligible items that carry ``label``, not in ``skip``; with ``only`` the
    answer is limited to those keys (the read again under the item locks)."""
    rows = await session.execute(
        _CHUNK,
        {
            'p': project_id,
            'label': label.raw_label,
            'conf': label.confidence,
            'skip': list(skip),
            'only': None if only is None else list(only),
            'n': limit,
        },
    )
    return [UnmatchedOpinion(int(r.item_key), int(r.analyser_id)) for r in rows]


__all__ = [
    'MAX_LABELS',
    'UnmatchedLabel',
    'UnmatchedOpinion',
    'unmatched_chunk',
    'unmatched_labels',
]
