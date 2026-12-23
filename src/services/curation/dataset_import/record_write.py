"""What a dataset import writes on the record, one image at a time (15a section 3.5).

The photo and its objects reach the record through ``index_items`` (the same engine call as an
upload; the import's boxes are objects of the ``import`` analyser, see
:class:`~src.services.curation.ingest_index.ImportOrigin`). This module writes the rest in ONE
transaction per image: the labels and region boxes as claims of the import actor (or, for
``label_trust: suggestion``, machine rows that carry the import's id), the photo's
``photo_provenance`` row of kind ``import``, and the proposal notes. All claims belong to one
label operation per import (its row carries ``dataset_import_id``; its id is the import's), so an
undo finds them by it.

Never overriding a person is the fold's rule, not a check here: an import claim ranks below every
live claim of a person and the fold reports the loss (``ApplyOutcome.conflicts``), which is what
``locked_conflict`` counts. A frozen holdout item is never written.
"""

from __future__ import annotations

import dataclasses
import uuid
from itertools import batched
from typing import TYPE_CHECKING, Any

from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.fold_load import load_registry
from src.db.repos.item_notes import NewNote, add_import_notes
from src.db.repos.items import item_keys_by_crop_id, item_keys_of_photos
from src.db.repos.photo_provenance import NewProvenance, insert_provenance
from src.db.repos.photos import photo_keys_by_image_id
from src.db.repos.records import get_label_operation, save_label_operation
from src.db.session import async_session_factory, project_tx
from src.services.config_store.bound_project import bound_project_id
from src.services.curation.dataset_import.holdout_record import freeze_act
from src.services.curation.dataset_import.item_labels import label_act
from src.services.curation.dataset_import.region_labels import person_owns, region_write
from src.services.curation.ingest_index import IMPORT_ANALYSER_NAME
from src.services.record.context import fold_context
from src.services.record.human import CHUNK, Act, open_operation, see_items, write_chunk
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.fold_state import FoldSettings
    from src.domain.results import RegistrySnapshot
    from src.services.curation.dataset_import.context import ImportContext
    from src.services.curation.dataset_import.mapping import MapTarget
    from src.services.curation.dataset_import.scan import LabelBox, ScanEntry
    from src.services.curation.proposal_merge import MergePlan
    from src.services.record.human import Seen

OPERATION_KIND = 'import'


@dataclasses.dataclass
class ImageRecordWrite:
    conflicts: set[str] = dataclasses.field(default_factory=set)
    """Wire ids of the items whose import claim lost to a person's (``locked_conflict``)."""
    boxes: dict[str, list[dict[str, Any]]] = dataclasses.field(default_factory=dict)
    """The region boxes the import added, by parent item."""
    locked_regions: int = 0
    """Parents a person (or the holdout) owns: their regions were not written."""


@dataclasses.dataclass(frozen=True)
class RegionTarget:
    boxes: list[LabelBox]
    negative: bool = False
    standalone: bool = False


async def read_photo_items(image_id: str) -> list[dict[str, Any]]:
    """The items the record holds on the photo, as the fold shows them, in the plain shape the
    planning reads (a photo the project does not store has none)."""
    project = await bound_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        photos = await photo_keys_by_image_id(session, project, [image_id])
        if not photos:
            return []
        keys = await item_keys_of_photos(session, photos.values())
        context = await fold_context(session, project)
        seen = await see_items(session, project, keys, context=context)
    return [plain(s) for s in seen.values()]


def plain(seen: Seen) -> dict[str, Any]:
    state = seen.state
    return {
        'crop_id': state.crop_id,
        'bbox_norm': list(state.bbox),
        'class_id': state.class_id,
        'class_name': state.class_name,
        'class_source': state.class_source,
        'label_source': state.label_source,
        'test_holdout': state.holdout,
        'excluded': state.excluded,
        'person_owns': person_owns(seen),
        'import_ids': list(state.import_ids),
        'locked': state.label_locked or state.geometry_locked,
        'detector_bbox_norm': seen.view.machine_bbox,
    }


async def ensure_operation(ctx: ImportContext) -> uuid.UUID:
    """The import's label operation, opened once (a resumed import finds it)."""
    async with ctx.operation_lock:
        if ctx.operation_id is not None:
            return ctx.operation_id
        project = await bound_project_id()
        op_id = uuid.UUID(ctx.import_id)
        async with async_session_factory()() as session, project_tx(session, project):
            if await get_label_operation(session, project, op_id) is None:
                await open_operation(
                    session,
                    project,
                    kind=OPERATION_KIND,
                    created_by=ctx.writer,
                    params={'import_id': ctx.import_id},
                    op_id=op_id,
                    dataset_import_id=op_id,
                )
        ctx.operation_id = op_id
        return op_id


async def finish_operation(ctx: ImportContext, *, count: int) -> None:
    """The import's operation ``written`` with its count, after its last chunk."""
    if ctx.operation_id is None:
        return
    project = await bound_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        await save_label_operation(
            session,
            project,
            ctx.operation_id,
            status='written',
            params={'import_id': ctx.import_id, 'count': count, 'finished_at': now_iso()},
        )


def _joined(acts: list[Act]) -> Act:
    return Act(
        claims=[c for a in acts for c in a.claims],
        results=[r for a in acts for r in a.results],
        classified=next((a.classified for a in acts if a.classified), None),
    )


@dataclasses.dataclass(frozen=True)
class Freezing:
    """The items an import holds out (a ``test`` frame of a frozen split) and what the freeze
    reads of the project: the registry and the fold settings."""

    crop_ids: frozenset[str]
    registry: RegistrySnapshot
    settings: FoldSettings


def _builder(
    ctx: ImportContext,
    op_id: str,
    analyser_id: int,
    classes: dict[str, MapTarget],
    regions: dict[str, RegionTarget],
    out: ImageRecordWrite,
    freezing: Freezing | None = None,
) -> Any:
    def build(seen: Seen) -> Act:
        cid = seen.view.crop_id
        acts: list[Act] = []
        if cid in classes:
            acts.append(label_act(ctx, seen, classes[cid], op_id=op_id, analyser_id=analyser_id))
        if cid in regions:
            target = regions[cid]
            written = region_write(
                ctx,
                seen,
                target.boxes,
                op_id=op_id,
                analyser_id=analyser_id,
                negative=target.negative,
                standalone=target.standalone,
            )
            if written.locked:
                out.locked_regions += 1
            if written.boxes:
                out.boxes[cid] = written.boxes
            acts.append(written.act)
        if freezing is not None and cid in freezing.crop_ids:
            acts.append(
                freeze_act(
                    ctx, seen, op_id=op_id, registry=freezing.registry, settings=freezing.settings
                )
            )
        return _joined(acts)

    return build


async def _provenance(
    session: AsyncSession,
    project: uuid.UUID,
    ctx: ImportContext,
    entry: ScanEntry,
    state: str,
    image_id: str,
) -> None:
    photos = await photo_keys_by_image_id(session, project, [image_id])
    if image_id not in photos:
        return
    await insert_provenance(
        session,
        project,
        [
            NewProvenance(
                photo_key=photos[image_id],
                kind='import',
                import_id=uuid.UUID(ctx.import_id),
                dataset_split=entry.split or None,
                source_stem=entry.source_stem,
                stratum=entry.stratum or None,
                hard_negative=bool(entry.hard_negative),
                label_state=state,
                negative_for=tuple(ctx.negative_for) if state == 'negative' else (),
            )
        ],
    )


async def _notes(
    session: AsyncSession,
    project: uuid.UUID,
    ctx: ImportContext,
    analyser_id: int,
    merge_plan: MergePlan,
) -> None:
    keys = await item_keys_by_crop_id(
        session, project, [crop_id for crop_id, _ in merge_plan.merged_into_locked]
    )
    note = f'{ctx.service.profile.name}:match'
    await add_import_notes(
        session,
        project,
        [
            NewNote(key, 'proposal', analyser_id, uuid.UUID(ctx.import_id), {'note': note})
            for key in keys.values()
        ],
    )


async def write_image(
    ctx: ImportContext,
    entry: ScanEntry,
    state: str,
    image_id: str,
    *,
    classes: dict[str, MapTarget],
    regions: dict[str, RegionTarget],
    merge_plan: MergePlan | None,
    frozen: frozenset[str] = frozenset(),
) -> ImageRecordWrite:
    """Write one image's labels, regions, provenance row and proposal notes.

    ``classes`` and ``regions`` are keyed by the wire id of the item they write on; ``frozen`` is
    the wire ids of the items the import holds out (each gets a ``holdout_frozen`` claim after its
    other claims, see :func:`~src.services.curation.dataset_import.holdout_record.freeze_act`). The first
    transaction also carries the provenance row and the notes; an image of more than
    :data:`~src.services.record.human.CHUNK` items goes on in further transactions. A replay
    appends nothing twice (the claims' unique key is the operation, kind and subject)."""
    op_id = await ensure_operation(ctx)
    project = await bound_project_id()
    out = ImageRecordWrite()
    targets = sorted({*classes, *regions, *frozen})
    batches = list(batched(targets, CHUNK)) or [()]
    for number, batch in enumerate(batches):
        async with async_session_factory()() as session, project_tx(session, project):
            analyser_id = await get_or_create_analyser(
                session,
                kind='import',
                name=IMPORT_ANALYSER_NAME,
                version=ctx.import_id,
                params={'import_id': ctx.import_id},
            )
            if number == 0:
                await _provenance(session, project, ctx, entry, state, image_id)
                if merge_plan is not None and merge_plan.merged_into_locked:
                    await _notes(session, project, ctx, analyser_id, merge_plan)
            keys = await item_keys_by_crop_id(session, project, batch)
            if not keys:
                continue
            context = await fold_context(session, project)
            freezing = (
                Freezing(frozen, await load_registry(session, project), context.settings)
                if frozen
                else None
            )
            build = _builder(ctx, str(op_id), analyser_id, classes, regions, out, freezing)
            outcome = await write_chunk(
                session, project, list(keys.values()), build, context=context, ranked=True
            )
            if outcome.applied is not None:
                out.conflicts |= {
                    c.crop_id for c in outcome.applied.conflicts if c.kind == 'locked_conflict'
                }
    return out


__all__ = [
    'OPERATION_KIND',
    'ImageRecordWrite',
    'RegionTarget',
    'ensure_operation',
    'finish_operation',
    'plain',
    'read_photo_items',
    'write_image',
]
