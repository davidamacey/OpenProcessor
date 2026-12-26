"""Writing VLM answers onto the record: class opinions, assist answers and box attributes.

Every function opens its own session in ``project_tx`` and none is called with a session held across
a VLM call: the caller reads the crops (:func:`read_crops`), closes the session, calls the model, and
writes. A machine answer is a result row, never a claim, so it cannot undo a person's decision: the
fold ranks it (15a 4.2). What a writer still owns is the races of a call that takes seconds: the
box moved meanwhile (the answer describes another crop: dropped), the item was frozen into the test
holdout meanwhile (an opinion is dropped) and a newer assist run wrote first (the statement's guard,
``_assist_guard``).

PostgreSQL ``INSERT ... ON CONFLICT DO UPDATE`` semantics for the upserts are in
``src/db/repos/upserts.py``; ``SELECT ... FOR UPDATE`` order in ``items.lock_items``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id
from src.db.repos import photo_reads
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.assist_answers import stored_answers
from src.db.repos.combine_reads import target_revisions
from src.db.repos.items import item_keys_by_crop_id, lock_items
from src.db.repos.rerun_writes import held_out_among
from src.db.repos.results import ResultWrite, upsert_results
from src.db.session import async_session_factory, project_tx
from src.services.curation.vlm_class_batch import publish_classified
from src.services.curation.vlm_rows import assist_analyser_key, assist_answer_row, vlm_analyser_key
from src.services.record.apply import apply
from src.services.record.context import fold_context


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.photo_reads import CropSource
    from src.services.curation.assist.slot_write import RunMeta
    from src.services.curation.vlm_class_batch import VlmContext


async def read_crops(crop_ids: Sequence[str]) -> dict[str, CropSource]:
    """The items among the wire ids with their photo and box: one statement, one short session."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        return await photo_reads.crop_sources(session, project, crop_ids)


async def _unmoved(
    session: AsyncSession, crops: Mapping[str, CropSource], keys: Sequence[int]
) -> set[int]:
    """The locked items whose box is still the one the model was shown (same crop revision)."""
    shown = {c.item_key: c.crop_revision for c in crops.values()}
    now = await target_revisions(session, keys)
    return {k for k in keys if k in now and k in shown and now[k][0] == shown[k]}


async def write_vlm_opinions(
    ctx: VlmContext, rows: Mapping[str, dict[str, Any]], crops: Mapping[str, CropSource]
) -> int:
    """Store ``{crop id: opinion row}`` (:func:`~src.services.curation.vlm_rows.opinion_row`).

    Under the item locks, a row whose box moved during the call is dropped, and so is one whose
    item was frozen into the test holdout meanwhile. A VLM row carries the time of its write, so
    written over the stored answer it would be dated after the freeze, and the item would lose the
    class it was frozen with once a person moved it. A first answer on a held item is dropped too,
    although ``attach`` lets a first answer in: a VLM answer also sets the item's VLM fields (needs
    new class, the suggestion, the empty flag, the confidence), which the freeze does not bind, while
    the answers of ingest change no field of a frozen item. The rest are upserted and folded in the
    same transaction. After the commit the matched answers are published for the live screens.
    Returns the rows written.
    """
    keyed = {crops[c].item_key: (c, row) for c, row in rows.items() if c in crops}
    if not keyed:
        return 0
    project = current_project_id()
    key, params = vlm_analyser_key(
        ctx.labeler.identity.model, ctx.pack_stamp, ctx.labeler.identity.endpoint_ref
    )
    async with async_session_factory()() as session, project_tx(session, project):
        unmoved = await _unmoved(session, crops, await lock_items(session, keyed))
        kept = sorted(unmoved - await held_out_among(session, sorted(unmoved)))
        if not kept:
            return 0
        kind, name, version = key
        analyser = await get_or_create_analyser(
            session, kind=kind, name=name, version=version, params=params, config_ref=params
        )
        write = ResultWrite(
            'class_opinions',
            [{'item_key': k, 'analyser_id': analyser, **keyed[k][1]} for k in kept],
        )
        await apply(
            session,
            project,
            results=[write],
            item_keys=kept,
            context=await fold_context(session, project),
        )
    await publish_classified(
        {
            keyed[k][0]: {
                'class_id': keyed[k][1]['class_id_hint'],
                'class_name': keyed[k][1]['class_name'],
                'class_source': 'vlm',
            }
            for k in kept
            if keyed[k][1]['outcome'] == 'matched'
        }
    )
    return len(kept)


async def write_assist_answers(
    meta: RunMeta, rows: Mapping[str, dict[str, Any]], crops: Mapping[str, CropSource]
) -> int:
    """Store ``{crop id: item row}`` (:func:`~src.services.curation.vlm_rows.assist_answer_row`).

    The statement replaces the item-level columns only: a row never names ``box_attributes``, so
    the box answers of an earlier run stay. An answer of an older run than the stored one is
    skipped by ``_assist_guard``; a box that moved during the call drops its row. Callers never
    send a holdout item (their selections exclude it). Returns the rows written.
    """
    keyed = {crops[c].item_key: row for c, row in rows.items() if c in crops}
    if not keyed:
        return 0
    project = current_project_id()
    (kind, name, version), params = assist_analyser_key(meta)
    async with async_session_factory()() as session, project_tx(session, project):
        kept = sorted(await _unmoved(session, crops, await lock_items(session, keyed)))
        if not kept:
            return 0
        analyser = await get_or_create_analyser(
            session, kind=kind, name=name, version=version, params=params, config_ref=params
        )
        write = ResultWrite(
            'assist_answers', [{'item_key': k, 'analyser_id': analyser, **keyed[k]} for k in kept]
        )
        await upsert_results(session, project, [write])
    return len(kept)


async def write_assist_box_attributes(
    meta: RunMeta, by_crop: Mapping[str, Mapping[str, list[dict[str, str]]]]
) -> int:
    """Store ``{crop id: {box id: attributes}}`` into ``assist_answers.box_attributes``.

    Under the item locks the stored row of each item is read: the entries of other boxes are kept
    and the named boxes replaced. A stored row keeps its analyser, ``run_id`` and
    ``run_created_at`` (so the item-level answer is not re-attributed and the guard holds); an
    item with no row gets one carrying this run. A box row never names ``attributes``, so an item
    answer is not overwritten. Returns the rows written.
    """
    if not by_crop:
        return 0
    project = current_project_id()
    (kind, name, version), params = assist_analyser_key(meta)
    async with async_session_factory()() as session, project_tx(session, project):
        by_key = await item_keys_by_crop_id(session, project, list(by_crop))
        locked = await lock_items(session, by_key.values())
        if not locked:
            return 0
        stored = await stored_answers(session, locked)
        analyser = await get_or_create_analyser(
            session, kind=kind, name=name, version=version, params=params, config_ref=params
        )
        named = {by_key[c]: boxes for c, boxes in by_crop.items() if c in by_key}
        rows = [
            _box_row(meta, analyser, key, named[key], stored.get(key))
            for key in locked
            if key in named
        ]
        await upsert_results(session, project, [ResultWrite('assist_answers', rows)])
    return len(rows)


def _box_row(
    meta: RunMeta,
    analyser: int,
    item_key: int,
    named: Mapping[str, list[dict[str, str]]],
    stored: Any,
) -> dict[str, Any]:
    kept = [b for b in (stored.box_attributes if stored else []) if b.get('box_id') not in named]
    entries = [*kept, *({'box_id': box_id, 'attributes': attrs} for box_id, attrs in named.items())]
    if stored is not None:
        run = {
            'analyser_id': stored.analyser_id,
            'run_id': stored.run_id,
            'run_created_at': stored.run_created_at,
        }
    else:
        item = assist_answer_row(meta, class_name=None, class_confidence=None, attributes={})
        run = {
            'analyser_id': analyser,
            'run_id': item['run_id'],
            'run_created_at': item['run_created_at'],
        }
    return {'item_key': item_key, **run, 'box_attributes': entries}


__all__ = [
    'read_crops',
    'write_assist_answers',
    'write_assist_box_attributes',
    'write_vlm_opinions',
]
