"""The holdout guard: a held-out item's near-duplicates are held out with it.

At freeze, ``H`` is the selected cohort ``H0`` plus every member of every current item-level
``leak`` group that holds an item of ``H0`` (a group is a connected component, so the closure is
transitive by construction). Holding an item out is a ``holdout_frozen`` claim on the record
(:func:`freeze_builder`), written as a bulk human act: the freeze through ``human.write_act``, an
item run's absorb chunk by chunk inside the run's transaction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.core.exceptions import RequestRejectedError
from src.db.params import chunked
from src.db.repos import items, near_dup as repo
from src.db.repos.fold_load import load_registry
from src.db.repos.near_dup_holdout import Move, record_moves, stamp_freeze
from src.db.repos.records import current_holdout_freeze, save_label_operation
from src.db.session import project_tx
from src.domain import claim_builders
from src.domain.fold_class import freeze_machine_class
from src.services.events.publish import apublish
from src.services.near_duplicates import status as near_dup_status
from src.services.record.context import fold_context
from src.services.record.human import CHUNK, Act, open_operation, write_chunk
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.record.human import Builder, BuilderFor, Seen

FREEZE_OP_KIND = 'holdout_freeze'
"""``label_operations.kind`` of a freeze and of an absorb (15a 3.5): never listed, never undone."""
FREEZE_WRITER = 'human:holdout_freeze'
ABSORB_WRITER = 'human:holdout_absorb'


def freeze_builder(project_id: uuid.UUID, freeze_id: uuid.UUID) -> BuilderFor:
    """The act that holds an item out under ``freeze_id``: one ``holdout_frozen`` claim that
    records the machine class the item shows now (``None``: frozen with no class)."""

    async def build_for(session: AsyncSession, op_id: str) -> Builder:
        registry = await load_registry(session, project_id)
        settings = (await fold_context(session, project_id)).settings

        def build(seen: Seen) -> Act:
            machine = freeze_machine_class(seen.inputs, registry, settings)
            return Act(
                claim_builders.holdout_freeze(
                    seen.view, freeze_id=str(freeze_id), machine_class=machine, op_id=op_id
                )
            )

        return build

    return build_for


@dataclass(frozen=True)
class Closure:
    moves: tuple[Move, ...]
    image_run_id: uuid.UUID | None
    item_run_id: uuid.UUID | None
    moved_ids: tuple[str, ...] = ()
    """The crop ids of the moved items (what the freeze flags and snapshots)."""


def _moves(
    held: Collection[int], groups: Collection[repo.StoredGroup | repo.GroupToWrite]
) -> list[Move]:
    """Each member of a leak group that holds a held-out item, not held out itself, anchored on
    the lowest-key held-out member of its group."""
    moves: dict[int, Move] = {}
    for group in groups:
        anchors = sorted(set(held).intersection(group.members))
        if not anchors:
            continue
        for member in group.members:
            if member not in held:
                moves.setdefault(member, Move(member, anchors[0], group.lineage_id))
    return sorted(moves.values(), key=lambda m: m.item_id)


async def leak_closure(
    session: AsyncSession, project_id: uuid.UUID, selected: Collection[str]
) -> Closure:
    """The items the current item-level leak groups pull into the holdout with ``selected``
    (crop ids, turned into item keys in one read).

    Runs inside ``project_tx``. Each moved item names its anchor (the lowest-key selected member
    of its group). A project with no current item run moves nothing.
    """
    image = await repo.current_run(session, project_id, 'image')
    item = await repo.current_run(session, project_id, 'item')
    image_id = None if image is None else image.id
    if item is None:
        return Closure((), image_id, None)
    held = set((await items.item_keys_by_crop_id(session, project_id, selected)).values())
    moves = _moves(held, await repo.load_groups(session, item.id, 'leak'))
    wire_ids = await repo.member_wire_ids(session, project_id, 'item', [m.item_id for m in moves])
    return Closure(
        tuple(moves), image_id, item.id, tuple(sorted(wire_ids[m.item_id] for m in moves))
    )


async def record_closure(
    session: AsyncSession, project_id: uuid.UUID, freeze_id: uuid.UUID, closure: Closure
) -> None:
    """Write the move rows and the run ids and count on the freeze record (same transaction)."""
    await record_moves(
        session, project_id, freeze_id=freeze_id, run_id=closure.item_run_id, moves=closure.moves
    )
    await stamp_freeze(
        session,
        freeze_id,
        image_run_id=closure.image_run_id,
        item_run_id=closure.item_run_id,
        moved=len(closure.moves),
    )


async def _stale_levels(session: AsyncSession, project_id: uuid.UUID) -> list[dict[str, object]]:
    current = await near_dup_status.status(session, project_id)
    return [
        {
            'level': lv.level,
            'stale_reasons': list(lv.stale_reasons),
            'pending_count': lv.pending_count,
        }
        for lv in current.levels
        if lv.stale_reasons
    ]


def _refuse(levels: list[dict[str, object]]) -> RequestRejectedError:
    return RequestRejectedError(
        status_code=409, detail={'code': 'near_dup_stale', 'levels': levels}
    )


async def _has_freeze(session: AsyncSession, project_id: uuid.UUID) -> bool:
    async with project_tx(session, project_id):
        return await current_holdout_freeze(session, project_id) is not None


async def require_fresh_when_frozen(session: AsyncSession, project_id: uuid.UUID) -> None:
    """Refuse (409 ``near_dup_stale``) a training export while the groups are stale, but only
    once a holdout is frozen (owner decision 2026-11-08): before any freeze there is no holdout
    for a near-duplicate to leak across, so an export is never refused for this. The body names
    each stale level so the status route can say which job to start."""
    if not await _has_freeze(session, project_id):
        return
    stale = await _stale_levels(session, project_id)
    if stale:
        raise _refuse(stale)


async def require_freezable(session: AsyncSession, project_id: uuid.UUID) -> None:
    """Refuse (409 ``near_dup_stale``) a freeze that would split near-duplicates across it.

    A re-freeze is refused while any level is stale. The first freeze pulls the near-duplicates
    of its cohort in from the current item-level run, so it is refused only when there is no
    current item-level run at all.
    """
    if await _has_freeze(session, project_id):
        stale = await _stale_levels(session, project_id)
    else:
        stale = [
            lv
            for lv in await _stale_levels(session, project_id)
            if lv['level'] == 'item' and lv['stale_reasons'] == ['no_run']
        ]
    if stale:
        raise _refuse(stale)


async def absorb(
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    run_id: uuid.UUID,
    leak: Collection[repo.GroupToWrite],
) -> int:
    """After a freeze: move the non-held-out members of mixed leak groups into the holdout.

    Called by an item-level run inside its transaction once its run rows are written and flipped
    (lock order: the run rows first, then the item locks in ascending item key, the same as the
    freeze's freeze row then items). A project with no frozen holdout absorbs nothing. Which
    members are held out is read from the record (``item_state.holdout``); the moved items get a
    ``holdout_frozen`` claim of the current freeze as one operation, chunk by chunk, then the move
    rows and the ``holdout.near_dup_absorbed`` event, all in the run's transaction. Returns the
    number of items moved.
    """
    freeze = await current_holdout_freeze(session, project_id)
    if freeze is None:
        return 0
    grouped = [g for g in leak if len(g.members) > 1]
    facts = await repo.member_facts(
        session, project_id, 'item', {m for g in grouped for m in g.members}
    )
    moves = _moves({key for key, fact in facts.items() if fact.in_holdout}, grouped)
    if not moves:
        return 0
    params = {'freeze_id': str(freeze.id), 'run_id': str(run_id)}
    op_id = await open_operation(
        session, project_id, kind=FREEZE_OP_KIND, created_by=ABSORB_WRITER, params=params
    )
    build = await freeze_builder(project_id, freeze.id)(session, str(op_id))
    context = await fold_context(session, project_id)
    written: set[int] = set()
    for chunk in chunked(sorted({m.item_id for m in moves}), 1, cap=CHUNK):
        outcome = await write_chunk(session, project_id, chunk, build, context=context)
        written.update(outcome.written)
    # an item deleted since the run read it is not in the record: it is not moved
    moves = [m for m in moves if m.item_id in written]
    await save_label_operation(
        session,
        project_id,
        op_id,
        status='written',
        params={**params, 'count': len(moves), 'finished_at': now_iso()},
    )
    if not moves:
        return 0
    await record_moves(session, project_id, freeze_id=freeze.id, run_id=run_id, moves=moves)
    await apublish(
        'holdout.near_dup_absorbed',
        {'run_id': str(run_id), 'moved': len(moves), 'freeze_id': str(freeze.id)},
        project=project_id,
        session=session,
    )
    return len(moves)
