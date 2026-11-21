"""The lock rule of the re-runs as SQL over ``item_state s`` (15a section 4.4, slice S8d).

Each fragment is the predicate of one function of :mod:`src.domain.fold_locks`, read from the
folded columns, so a scope counts what a run leaves alone (``locked_skipped``) with one statement and
never pages items. ``tests/curation/test_reprocess_locks.py`` runs the fragments and ``fold_locks``
over one table of random state rows, so they cannot drift apart.

A run never overrides a person: claims decide what is kept, and these predicates only select the
items a scope leaves out of its counts. Every fragment is a plain boolean (never NULL), so ``NOT``
of it is safe. The constants are code constants, never request values.

* ``class_locked``: ``is_locked_class`` over ``class_source``, ``class_validated``, ``holdout``;
* ``geometry_locked``: the human part of ``is_locked_geometry`` (``geometry_source = 'human'``); the
  import and holdout parts are already in ``class_locked``;
* ``box_locked``: ``box_is_locked`` over the item's ``box_state`` rows (``uq_box_state_item_box``);
* ``region_set_locked``: a validated region set a person or an import set (``is_locked_item``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import BigInteger, bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY

from src.config.region_rejection import REJECT_REASON_HUMAN
from src.config.region_source import CANDIDATE_IMPORT
from src.domain.ingest_class_sources import LABEL_IMPORT_CLASS_SOURCE


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.sql.elements import TextClause

CLASS_LOCKED = (
    "COALESCE((strpos(s.class_source, 'human') > 0"
    f" OR (s.class_source = '{LABEL_IMPORT_CLASS_SOURCE}' AND s.class_validated)"
    ' OR s.holdout), FALSE)'
)
GEOMETRY_LOCKED = "COALESCE(s.geometry_source = 'human', FALSE)"
BOX_LOCKED = (
    'EXISTS (SELECT 1 FROM box_state b WHERE b.item_key = s.item_key AND ('  # nosec B608  fixed fragments
    f"b.source = 'human' OR b.rejection_reason = '{REJECT_REASON_HUMAN}' OR b.text_source = 'human'"
    f" OR (b.source = '{CANDIDATE_IMPORT}' AND b.state <> 'proposed')))"
)
REGION_SET_LOCKED = (
    "COALESCE(s.region_validated AND s.region_verifier IN ('human', 'import'), FALSE)"
)
ITEM_LOCKED = f'({CLASS_LOCKED} OR {GEOMETRY_LOCKED} OR {BOX_LOCKED} OR {REGION_SET_LOCKED})'

_KEYS = bindparam('keys', type_=ARRAY(BigInteger()))


def locked_count_statement(predicate: str = ITEM_LOCKED) -> TextClause:
    """``count(*)`` of the items on ``:keys`` (photo keys, ``ix_item_state_photo_rank``) the predicate
    holds for."""
    return text(
        f'SELECT count(*) FROM item_state s WHERE s.photo_key = ANY(:keys) AND {predicate}'  # nosec B608  fixed fragments
    ).bindparams(_KEYS)


async def count_locked_on_photos(
    session: AsyncSession, photo_keys: Sequence[int], predicate: str = ITEM_LOCKED
) -> int:
    """The items on ``photo_keys`` the rule locks: the ``locked_skipped`` of a re-detect or an
    open-vocabulary pass (one statement; the box rows are read by item for ``box_locked``)."""
    if not photo_keys:
        return 0
    row = await session.execute(
        locked_count_statement(predicate), {'keys': sorted(set(photo_keys))}
    )
    return int(row.scalar_one())


__all__ = [
    'BOX_LOCKED',
    'CLASS_LOCKED',
    'GEOMETRY_LOCKED',
    'ITEM_LOCKED',
    'REGION_SET_LOCKED',
    'count_locked_on_photos',
    'locked_count_statement',
]
