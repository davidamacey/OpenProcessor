"""The human-act service: what every person's act on the record goes through (15c section 3, 15a 3.5 and 7).

One act is one ``label_operations`` row, opened first (:func:`open_operation`, lock rank 1), and its
claims, written in chunks of :data:`CHUNK` items. A chunk (:func:`write_chunk`) runs inside the
caller's transaction (``project_tx``) and never commits: it takes the item locks in the plan's order
(rank 6, the same scope ``apply`` will take), reads the items as the person's act sees them
(:class:`Seen`, the fold of the committed record), lets the act's builder turn each into claims
(:class:`Act`), and hands them to :func:`~src.services.record.apply.apply`, which appends them, folds
the items and stores the state. A chunk replayed after a crash appends nothing twice: the claim's
unique key is (operation, kind, subject) (``claims.append_claims``, ``ON CONFLICT DO NOTHING``).

The builders are the pure functions of :mod:`src.domain.claim_builders` and
:mod:`src.domain.claim_builders_region`; a route or a job body supplies the callable that picks one
and the guards that refuse (an unknown class, a stale revision). Events of the chunk are rows in the
same transaction (``insert_events_async``: one statement per chunk; the listener's tick delivers them
after the commit, as ``publish.py`` documents).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from itertools import batched
from typing import TYPE_CHECKING, Any

from src.db.repos.events import insert_events_async
from src.db.repos.fold_load import load_item_inputs, load_registry
from src.db.repos.items import item_keys_of_photos, lock_items, photo_keys_of_items
from src.db.repos.records import (
    create_label_operation,
    new_label_operation_id,
    prune_label_operations,
)
from src.db.repos.state import load_ranks
from src.domain.claim_builders import ItemView
from src.domain.fold import fold_item
from src.domain.fold_class import chosen_detection, present_opinions
from src.domain.history import HUMAN_LABEL_WRITER
from src.services.record.apply import ApplyOutcome, apply


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.results import ResultWrite
    from src.domain.claim_payloads import HiddenOpinion
    from src.domain.claims import ClaimDraft
    from src.domain.fold_state import ItemFold, ItemState
    from src.domain.results import ItemInputs
    from src.services.record.apply import FoldContext

CHUNK = 1000
"""Items per transaction of a bulk act (15a section 7): small enough that the item locks are held
for milliseconds, large enough that the claim insert and the state update are one statement each."""

LABEL_OPS_KEEP = 200
"""Bulk operations kept per project; the oldest are pruned when a new one is opened."""

SINGLE_LABEL_OPS_KEEP = 1000
"""Single label writes kept per project, counted apart from the bulk operations so that a run of
single labels never evicts a bulk one (15a section 3.5, m4). Their claims stay: ``claims.op_id``
has no foreign key."""

CROP_CLASSIFIED = 'crop.classified'


@dataclass(frozen=True)
class Seen:
    """One item as the person's act sees it, read under the item lock."""

    key: int
    view: ItemView
    inputs: ItemInputs
    fold: ItemFold

    @property
    def state(self) -> ItemState:
        return self.fold.state

    def hidden(self) -> tuple[HiddenOpinion, ...]:
        """Every machine result present now: what a clear of the class records (Q10)."""
        return present_opinions(self.inputs)


@dataclass(frozen=True)
class Act:
    """What an act writes on one item. Nothing at all (the default) is a refusal by the act's own
    rule: the item is skipped and counted, never an error of the chunk."""

    claims: Sequence[ClaimDraft] = ()
    results: Sequence[ResultWrite] = ()
    classified: Mapping[str, Any] | None = None
    """The ``crop.classified`` event of the item (``class_id``, ``class_name``, ``class_source``;
    ``crop_id`` is added), or ``None`` when the act changes no class."""

    @property
    def empty(self) -> bool:
        return not self.claims and not self.results


type Builder = Callable[[Seen], Act]


@dataclass(frozen=True)
class ChunkOutcome:
    written: tuple[int, ...] = ()
    """Items the builder wrote something for (claims appended, or a replayed chunk's no-ops)."""
    skipped: tuple[int, ...] = ()
    """Items that exist and for which the builder wrote nothing."""
    missing: tuple[int, ...] = ()
    """Requested items that no longer exist (deleted while the person decided): skip, or 404."""
    applied: ApplyOutcome | None = None
    """What ``apply`` did; ``None`` when no item had anything to write."""
    appended: int = field(default=0)
    """Claims inserted now; zero for a replay of a chunk."""


def chunks(keys: Iterable[int]) -> Iterator[list[int]]:
    """The keys in ascending order, :data:`CHUNK` at a time: the order every writer locks in."""
    for chunk in batched(sorted(set(keys)), CHUNK):
        yield list(chunk)


async def open_operation(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    kind: str,
    created_by: str,
    params: Any,
    op_id: uuid.UUID | None = None,
    job_id: uuid.UUID | None = None,
) -> uuid.UUID:
    """Write the operation's row (status ``writing``) before any claim, and prune the oldest rows
    beyond the caps. The claims carry its id as ``op_id``; the id is taken first when the caller
    needs it to build them (``new_label_operation_id``)."""
    key = op_id if op_id is not None else await new_label_operation_id(session)
    await create_label_operation(
        session, project, kind=kind, created_by=created_by, params=params, op_id=key, job_id=job_id
    )
    await prune_label_operations(
        session,
        project,
        keep=LABEL_OPS_KEEP,
        single_keep=SINGLE_LABEL_OPS_KEEP,
        single_writer=HUMAN_LABEL_WRITER,
    )
    return key


async def lock_scope(session: AsyncSession, keys: Sequence[int], *, ranked: bool) -> list[int]:
    """Lock the items an act writes, in the scope ``apply`` will use, and return the keys that exist.

    A rank-changing act (a drawn item, geometry, exclude, restore, a withdraw), or an item with no
    state row yet, ranks the whole photo, so every sibling is locked together in ascending order;
    taking only the named items first and the siblings in ``apply`` would go back within rank 6
    and could deadlock (15a section 7)."""
    wanted = sorted(set(keys))
    if not wanted:
        return []
    if not ranked:
        ranked = set(await load_ranks(session, wanted)) != set(wanted)
    if ranked:
        photos = await photo_keys_of_items(session, wanted)
        locked = await lock_items(session, await item_keys_of_photos(session, photos))
    else:
        locked = await lock_items(session, wanted)
    held = set(locked)
    return [k for k in wanted if k in held]


def _view(inputs: ItemInputs, fold: ItemFold) -> ItemView:
    machine = chosen_detection(inputs.detections)
    return ItemView(
        crop_id=inputs.item.crop_id,
        photo_key=inputs.item.photo_key,
        frame=inputs.frame,
        bbox=fold.state.bbox,
        machine_bbox=None if machine is None else machine.bbox,
    )


async def see_items(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int], *, context: FoldContext
) -> dict[int, Seen]:
    """The fold of each existing item's committed record. Called under the item locks, so no other
    writer changes what is read before the claims are appended."""
    loaded = await load_item_inputs(session, keys, text_consensus=context.text_consensus)
    registry = await load_registry(session, project)
    seen: dict[int, Seen] = {}
    for key in sorted(loaded):
        inputs = loaded[key].inputs
        fold = fold_item(inputs, registry, context.settings)
        if fold is not None:
            seen[key] = Seen(key, _view(inputs, fold), inputs, fold)
    return seen


async def write_chunk(
    session: AsyncSession,
    project: uuid.UUID,
    keys: Sequence[int],
    build: Builder,
    *,
    context: FoldContext,
    ranked: bool = False,
) -> ChunkOutcome:
    """Write one chunk of an act: lock, read, build, ``apply``, events. At most :data:`CHUNK` items.

    ``ranked`` says the act can change an item's rank among its photo's items (see
    :func:`lock_scope`); an act that does not say so and turns out to write such a claim still folds
    correctly, because ``apply`` widens its own scope, but it would lock out of order, so a builder
    of ``exclude``, ``restore``, geometry, a drawn item or a withdraw is always called with it.
    """
    requested = sorted(set(keys))
    if len(requested) > CHUNK:
        msg = f'a chunk holds at most {CHUNK} items, got {len(requested)}'
        raise ValueError(msg)
    locked = await lock_scope(session, requested, ranked=ranked)
    seen = await see_items(
        session, project, [k for k in requested if k in set(locked)], context=context
    )
    acts = {key: build(item) for key, item in seen.items()}
    written = sorted(k for k, act in acts.items() if not act.empty)
    missing = tuple(k for k in requested if k not in seen)
    skipped = tuple(k for k in sorted(seen) if k not in set(written))
    if not written:
        return ChunkOutcome(skipped=skipped, missing=missing)
    applied = await apply(
        session,
        project,
        claims=[c for k in written for c in acts[k].claims],
        results=[r for k in written for r in acts[k].results],
        item_keys=written,
        context=context,
    )
    await _announce(
        session,
        project,
        [
            {**classified, 'crop_id': seen[k].view.crop_id}
            for k in written
            if (classified := acts[k].classified)
        ],
    )
    return ChunkOutcome(tuple(written), skipped, missing, applied, len(applied.appended))


async def _announce(
    session: AsyncSession, project: uuid.UUID, payloads: Sequence[Mapping[str, Any]]
) -> None:
    now = time.time()
    await insert_events_async(
        session,
        project,
        [(CROP_CLASSIFIED, {'topic': 'crop', 'ts': now, **p}) for p in payloads],
    )
