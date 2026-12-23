"""Rows the holdout freeze writes for near-duplicate moves.

Takes a session already inside ``project_tx`` and never commits: the rows belong to the freeze's
own transaction, so a database error refuses the freeze.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import and_, func, not_, select, text, update
from sqlalchemy.exc import DBAPIError

from src.db.models.datasets import HoldoutFreeze
from src.db.models.near_dup import HoldoutNearDupMove
from src.db.models.projects import Project
from src.db.repos.upserts import any_of, upsert_distinct
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Sequence

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

_LOCK_NOT_AVAILABLE = '55P03'


@dataclass(frozen=True)
class Move:
    item_id: int
    anchor_item_id: int
    group_id: uuid.UUID


async def record_moves(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    freeze_id: uuid.UUID,
    run_id: uuid.UUID | None,
    moves: Sequence[Move],
) -> None:
    """One row per moved item. A rerun of the freeze (``force``) rewrites the row of an item
    already moved, so the row always names the latest freeze."""
    await upsert_distinct(
        session,
        HoldoutNearDupMove,
        [
            {
                'project_id': project_id,
                'item_id': m.item_id,
                'anchor_item_id': m.anchor_item_id,
                'group_id': m.group_id,
                'freeze_id': freeze_id,
                'run_id': run_id,
            }
            for m in moves
        ],
        key=('project_id', 'item_id'),
    )


COHORT_PAGE = 10_000

NO_CLASS_STRATUM = -1
"""The stratum of a validated item with no class: a cohort of its own (15a 3.3 ``holdout_frozen``
payload, ``machine_class: null`` = frozen as "no class"), as before the record. -1 is never a
class id."""

# Every validated item, whoever validated it (a person, an import or a combine): a workspace built
# from an imported labelled dataset has no other
_COHORT_SQL = text(
    'SELECT item_key, coalesce(class_id, :no_class) AS class_id, crop_id FROM item_state '
    'WHERE project_id = :project AND item_key > :after AND class_validated '
    'ORDER BY item_key LIMIT :limit'
)

_HOLDOUT_TOTAL_SQL = text(
    'SELECT coalesce(sum(n) FILTER (WHERE holdout), 0)::bigint '
    'FROM sum_items_now WHERE project_id = :project'
)


@dataclass(frozen=True)
class CohortRow:
    item_key: int
    class_id: int
    crop_id: str


async def cohort_page(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    after: int,
    limit: int = COHORT_PAGE,
) -> list[CohortRow]:
    """The freeze cohort (validated items; no class is the :data:`NO_CLASS_STRATUM`) after item
    key ``after``, by ``pk_item_state`` in key order: the freeze reads it in pages, never all at once."""
    rows = await session.execute(
        _COHORT_SQL,
        {'project': project_id, 'after': after, 'limit': limit, 'no_class': NO_CLASS_STRATUM},
    )
    return [CohortRow(r.item_key, r.class_id, to_wire(r.crop_id)) for r in rows]


async def holdout_total(session: AsyncSession, project_id: uuid.UUID) -> int:
    """Items held out now, from the summary (``sum_items_now``, its primary-key range)."""
    return int((await session.execute(_HOLDOUT_TOTAL_SQL, {'project': project_id})).scalar_one())


@dataclass(frozen=True)
class PhotoReach:
    n_photos_moved: int
    n_photos_total: int


async def photo_reach(
    session: AsyncSession, cohort: Select[Any], held_keys: Collection[int]
) -> PhotoReach:
    """What holding ``held_keys`` out does to the photos of ``cohort`` (``export_cohort``): how many go
    to the test set that are not in it now, and how many there are. An export files a photo with any
    held-out object under ``test`` with all its objects, so photos move, not objects."""
    c = cohort.subquery('c')
    photo = (
        select(
            func.bool_or(any_of(c.c.item_key, sorted(held_keys))).label('moves'),
            func.bool_or(c.c.holdout).label('held'),
        )
        .group_by(c.c.photo_key)
        .subquery('p')
    )
    row = (
        await session.execute(
            select(
                func.count().filter(and_(photo.c.moves, not_(photo.c.held))).label('moved'),
                func.count().label('total'),
            ).select_from(photo)
        )
    ).one()
    return PhotoReach(row.moved, row.total)


async def queue_on_project(session: AsyncSession, project_id: uuid.UUID) -> None:
    """Take the project row lock ``freeze_holdout`` takes, before the freeze reads what is in
    progress: two freezes of one project start one after the other."""
    await session.execute(
        select(Project.id).where(Project.id == project_id).with_for_update(key_share=True)
    )


class FreezeBusyError(Exception):
    """Another request is writing the freeze's claims (its row is locked)."""


async def hold_freeze(session: AsyncSession, freeze_id: uuid.UUID) -> None:
    """Lock the freeze row for the writer that continues it (``FOR NO KEY UPDATE NOWAIT``), or
    raise :class:`FreezeBusyError` at once when another writer holds it.

    Lock order of every writer that takes both: this row (or a run row) first, then the item
    locks in ascending item key, chunk by chunk (``human.write_chunk``). ``NO KEY UPDATE`` leaves
    the ``KEY SHARE`` that a move row's foreign key takes free, so an item run's absorb never
    waits on a freeze being written."""
    try:
        await session.execute(
            select(HoldoutFreeze.id)
            .where(HoldoutFreeze.id == freeze_id)
            .with_for_update(key_share=True, nowait=True)
        )
    except DBAPIError as exc:
        if getattr(exc.orig, 'sqlstate', None) == _LOCK_NOT_AVAILABLE:
            raise FreezeBusyError(str(freeze_id)) from exc
        raise


async def stamp_freeze(
    session: AsyncSession,
    freeze_id: uuid.UUID,
    *,
    image_run_id: uuid.UUID | None,
    item_run_id: uuid.UUID | None,
    moved: int,
) -> None:
    await session.execute(
        update(HoldoutFreeze)
        .where(HoldoutFreeze.id == freeze_id)
        .values(
            near_dup_image_run_id=image_run_id,
            near_dup_item_run_id=item_run_id,
            moved_by_near_dup=moved,
        )
    )
