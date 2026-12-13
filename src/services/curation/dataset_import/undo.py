"""Undo one import on the record (15a section 3.5): withdraw its claims, delete its rows, re-attach.

The walk is over the import's photos (``photo_provenance`` rows of the import, keyset on
``ix_photo_provenance_import_id``), one transaction per page: the live claims of the import's
operation on the page's items are withdrawn (one ``withdraw`` per claim, through the same
``write_chunk`` every act uses), the rows carrying the import's id are deleted, and the photos are
attached again with no found objects, which folds every item and deletes the ones that kept
neither a detection nor a live asserting claim. An item a person claimed therefore stays, with
the person's class; an item only the import made is gone. The exclusions the import's reconcile
wrote are among the withdrawn claims: the items of an earlier import fold back. A dead job resumes with the same call:
every step finds only what is left.

With ``remove_images`` the photos the import brought in (its ledger says it created them) that no
other import, no combine and no live human claim holds are erased for good after the page commits,
through the erasure runner (``erase_photos`` with the page's keys as ``ImportPhotos``,
``reach_copies=False``: a workspace undo never reaches copies in other projects); the others stay
(``images_kept``). A person may label one of them between the commit and the erase: the runner's
chunk checks the same rule again under its photo locks and keeps such a photo, and the report counts
it kept. The undo
was refused as a whole when a trained model saw any photo of the import
(``refuse_protected_undo``), so the runner asks no protection again.

A dry run runs the same pages in ONE transaction and rolls it back, so the counts are what the
write would do.
"""

from __future__ import annotations

import dataclasses
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_key
from src.db.params import chunked
from src.db.repos.classes import class_item_counts
from src.db.repos.erasure import import_photos_to_erase
from src.db.repos.import_rows import delete_import_rows
from src.db.repos.items import item_keys_of_photos
from src.db.repos.photo_locks import lock_photos
from src.db.repos.photo_provenance import delete_import_provenance, import_provenance_statement
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders import LiveOperation, withdraw_operation
from src.domain.claim_builders_import import IMPORT_DROPPED_REASON
from src.domain.claim_kinds import ClaimKind
from src.domain.label_ops import UndoOutcome, live_claims_beside, live_claims_of, undo_outcome
from src.services.classes.registry import get_class_registry
from src.services.config_store.bound_project import bound_project_id
from src.services.curation.training_protection import refuse_protected_undo
from src.services.erasure.runner import ImportPhotos, erase_photos, photos_erased
from src.services.record.attach import attach
from src.services.record.context import fold_context
from src.services.record.human import CHUNK, Act, write_chunk


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.classes.registry import ClassRegistry
    from src.services.record.human import Seen

PAGE_PHOTOS = 200
_MAX_SAMPLES = 20


@dataclass
class UndoReport:
    import_id: str
    dry_run: bool
    items_deleted: int = 0
    items_restored: int = 0
    items_reinstated: int = 0
    items_kept_human_edited: int = 0
    items_kept_shared: int = 0
    class_labels_removed: int = 0
    boxes_removed: int = 0
    boxes_kept_human_edited: int = 0
    proposals_deleted: int = 0
    holdout_flags_cleared: int = 0
    images_deleted: int = 0
    images_kept: int = 0
    classes_deprecated: list[str] = field(default_factory=list)
    samples: dict[str, list[Any]] = field(
        default_factory=lambda: {'kept_human_edited': [], 'boxes_kept_human_edited': []}
    )

    def sample(self, key: str, value: Any) -> None:
        if len(self.samples[key]) < _MAX_SAMPLES:
            self.samples[key].append(value)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class _DryRunDoneError(Exception):
    """Ends the dry run's transaction: nothing is committed."""


def _count_boxes(report: UndoReport, live: list[Any], beside: list[Any]) -> None:
    """The boxes the import's claims made: gone with the withdrawal, or kept because a person (any
    other operation) also holds a claim on the box."""
    held = {c.subject.box_id for c in beside if c.subject.box_id is not None}
    for claim in live:
        if claim.kind is not ClaimKind.BOX_CREATED:
            continue
        if claim.subject.box_id in held:
            report.boxes_kept_human_edited += 1
            report.sample('boxes_kept_human_edited', claim.subject.box_id)
        else:
            report.boxes_removed += 1


def _withdrawer(import_id: str, report: UndoReport) -> Any:
    def build(seen: Seen) -> Act:
        claims = seen.inputs.claims
        outcome = undo_outcome(claims, import_id, unresolved_without=False)
        live = live_claims_of(claims, import_id)
        if outcome is UndoOutcome.RESTORED:
            report.items_restored += 1
            report.class_labels_removed += sum(1 for c in live if c.kind is ClaimKind.CLASS_SET)
            # the removals of this import's reconcile: the items an earlier import wrote come back
            report.items_reinstated += any(
                c.kind is ClaimKind.EXCLUDED
                and getattr(c.payload, 'reason', None) == IMPORT_DROPPED_REASON
                for c in live
            )
        elif outcome is not UndoOutcome.ALREADY_UNDONE:
            report.items_kept_human_edited += 1
            report.sample('kept_human_edited', seen.view.crop_id)
        if not live:
            return Act()
        report.holdout_flags_cleared += sum(1 for c in live if c.kind is ClaimKind.HOLDOUT_FROZEN)
        _count_boxes(report, live, live_claims_beside(claims, import_id))
        operation = LiveOperation(import_id, '', tuple(c.claim_id for c in live))
        return Act(claims=withdraw_operation(seen.view, operation, op_id=import_id))

    return build


async def _undo_page(
    session: AsyncSession,
    project: uuid.UUID,
    import_id: uuid.UUID,
    photos: list[int],
    report: UndoReport,
    *,
    remove_images: bool,
) -> list[int]:
    """Undo one page in ``session``; the photos to erase once it commits (none without
    ``remove_images``)."""
    await lock_photos(session, photos)
    keys = await item_keys_of_photos(session, photos)
    context = await fold_context(session, project)
    build = _withdrawer(str(import_id), report)
    for batch in chunked(sorted(set(keys)), 1, cap=CHUNK):
        await write_chunk(session, project, batch, build, context=context, ranked=True)
    gone = await delete_import_rows(session, import_id, keys)
    report.boxes_removed += gone.boxes
    attached = await attach(session, project, photos, {}, context, lock_key=current_project_key())
    report.items_deleted += len(attached.deleted)
    erase = (
        await import_photos_to_erase(session, project, import_id, photos) if remove_images else []
    )
    report.images_deleted += len(erase)
    report.images_kept += len(photos) - len(erase)
    return erase


async def _pages(
    session: AsyncSession, project: uuid.UUID, import_id: uuid.UUID, after: int
) -> tuple[list[int], int]:
    rows = (
        await session.execute(import_provenance_statement(project, import_id, after, PAGE_PHOTOS))
    ).all()
    return [r.photo_key for r in rows], (rows[-1].provenance_key if rows else after)


async def _walk(
    project: uuid.UUID,
    import_id: uuid.UUID,
    report: UndoReport,
    session: AsyncSession | None,
    *,
    remove_images: bool,
    job_id: uuid.UUID | None = None,
) -> None:
    """Every page of the import's photos; ``session`` (a dry run) runs them all in its one
    transaction and erases nothing, else each page is its own and its photos to erase go through
    the runner under ``job_id`` after the page commits (an erased photo's provenance row goes with
    it, so a resumed walk does not meet it again)."""
    after = 0
    erased = await photos_erased(job_id) if session is None and job_id is not None else 0
    while True:
        if session is not None:
            photos, after = await _pages(session, project, import_id, after)
            if not photos:
                return
            await _undo_page(
                session, project, import_id, photos, report, remove_images=remove_images
            )
            continue
        async with async_session_factory()() as own, project_tx(own, project):
            photos, after = await _pages(own, project, import_id, after)
            if not photos:
                return
            erase = await _undo_page(
                own, project, import_id, photos, report, remove_images=remove_images
            )
        if erase and job_id is not None:
            result = await erase_photos(
                job_id, project, ImportPhotos(tuple(erase), import_id), reach_copies=False
            )
            held_meanwhile = len(erase) - (result.n_photos - erased)
            erased = result.n_photos
            report.images_deleted -= held_meanwhile
            report.images_kept += held_meanwhile


async def _deprecate_classes(
    session: AsyncSession,
    project: uuid.UUID,
    registry: ClassRegistry,
    created: dict[str, int],
    report: UndoReport,
    *,
    dry_run: bool,
) -> None:
    """Deprecate the classes the import created when no item has them any more."""
    for _dataset_class, class_id in sorted(created.items()):
        if (await class_item_counts(session, project, class_id)).total:
            continue
        entry = (await registry.snapshot()).get(class_id)
        if entry is None or entry.deprecated:
            continue
        report.classes_deprecated.append(entry.class_name)
        if not dry_run:
            await registry.set_deprecated(class_id, True)


async def undo_record(
    import_id: str,
    *,
    dry_run: bool = False,
    remove_images: bool = False,
    job_id: uuid.UUID | None = None,
    deprecate_created_classes: bool = True,
    created_classes: dict[str, int] | None = None,
    registry: ClassRegistry | None = None,
) -> UndoReport:
    """Undo (or, with ``dry_run``, count) one import of the bound project. Refused as a whole (409
    ``protected_by_model``) while a trained model of the project saw any of its photos.

    ``remove_images`` erases the photos only the import holds; a real undo then needs the undo
    job's ``job_id`` (the erasure runner's rows and audit name it)."""
    if remove_images and not dry_run and job_id is None:
        msg = 'an undo that removes images needs the job id of the undo job'
        raise ValueError(msg)
    await refuse_protected_undo(import_id)
    project = await bound_project_id()
    op = uuid.UUID(import_id)
    report = UndoReport(import_id=import_id, dry_run=dry_run)
    created = created_classes if deprecate_created_classes else {}
    classes = registry or (get_class_registry() if created else None)
    if dry_run:
        try:
            async with async_session_factory()() as session, project_tx(session, project):
                await _walk(project, op, report, session, remove_images=remove_images)
                if created and classes is not None:
                    await _deprecate_classes(
                        session, project, classes, created or {}, report, dry_run=True
                    )
                raise _DryRunDoneError
        except _DryRunDoneError:
            return report
    await _walk(project, op, report, None, remove_images=remove_images, job_id=job_id)
    async with async_session_factory()() as session, project_tx(session, project):
        await delete_import_provenance(session, project, op)
        if created and classes is not None:
            await _deprecate_classes(session, project, classes, created, report, dry_run=False)
    return report


__all__ = ['UndoReport', 'undo_record']
