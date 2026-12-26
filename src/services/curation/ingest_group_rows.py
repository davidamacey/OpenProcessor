"""What a commit group derives from its prepared photos before it writes them: the derivative, capture and ledger rows
of the photos written as new, the photos a re-run replaces output on, the items created, the library answer of each new
photo (faces under the ids the face rule gave them), and the boxes a person's claim holds on a refreshed photo.

Split out of :mod:`src.services.curation.ingest_index`, which decides what the group stores in its transaction; each
function here reads the group and writes nothing but ``held_items``, one read.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from src.db.repos.analysers import LedgerEntry
from src.db.repos.photo_refresh import PhotoFace, held_item_counts
from src.db.repos.results import ResultWrite
from src.domain.photo_refresh import Geometry
from src.domain.staged_analysis import STAGE_OFF_REASON
from src.services.curation.ingest_box_models import BOX_MODEL_STAGES
from src.services.curation.ingest_classify_items import LEDGER_KIND as CLASSIFY_KIND
from src.services.curation.ingest_library import LibraryPhoto
from src.services.curation.ingest_objects import (
    Detectors,
    box_model_unrun_analyser,
    classify_unrun_analyser,
)
from src.services.curation.ingest_refresh import FaceRefresh, Refresh, plan_faces
from src.services.curation.ingest_rerun import Replaces
from src.services.source_backfill.capture import capture_row


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.curation.ingest_index import ImageContext, PreparedImage, _Group
    from src.services.curation.ingest_recipe import IngestRecipe
    from src.services.curation.item_doc import DetectedItem
    from src.services.record.attach import AttachOutcome


def photo_rows(
    group: _Group, policy: str | None, *, renditions: int, reader: int
) -> tuple[list[ResultWrite], list[dict[str, Any]], list[LedgerEntry]]:
    """The ``photo_derivatives`` and ``photo_capture`` rows of the new photos, and their ledger."""
    derivatives: list[dict[str, Any]] = []
    captures: list[dict[str, Any]] = []
    ledger: list[LedgerEntry] = []
    for i in sorted(group.inserted):
        ctx, key = group.prepared[i].ctx, group.photo_keys[i]
        frame = ctx.require_frame()
        derivatives.append(
            {
                'photo_key': key,
                'analyser_id': renditions,
                'thumbhash': frame.thumbhash,
                'aspect': ctx.width / ctx.height,
                'grid_key': frame.grid_key,
            }
        )
        ledger.append(LedgerEntry(key, 'renditions', renditions, 'done'))
        if ctx.capture is None or ctx.capture.parser is None or policy is None:
            ledger.append(LedgerEntry(key, 'capture_parser', reader, 'failed', 'unavailable'))
        else:
            captures.append(capture_row(ctx.capture, policy, photo_key=key, analyser_id=reader))
            ledger.append(LedgerEntry(key, 'capture_parser', reader, 'done'))
    results = [ResultWrite('photo_derivatives', derivatives)] if derivatives else []
    return results, captures, ledger


async def box_model_ledgers(
    session: AsyncSession, group: _Group, detectors: Detectors, recipe: IngestRecipe
) -> list[LedgerEntry]:
    """The ledger rows of the models of a branch of their own (``pose``, ``obb``), one per stage and photo of the
    group: ``done`` for a photo the model ran on in this call (a new one, or a stored one a reprocess of the stage
    went over, which also replaces its waiting row); for a photo stored now without a run of it, ``skipped`` for
    ``stage_off`` while the project's choice runs no such stage, and ``pending`` while it does (a dataset import
    hands over boxes of its own), so the reprocess of the stage finds either."""
    ledger: list[LedgerEntry] = []
    for stage in BOX_MODEL_STAGES:
        ran = {
            i: detectors[origin.pair]
            for i in group.photo_keys
            for origin in group.prepared[i].box_models
            if origin.stage == stage
        }
        ledger += await _stage_ledger(
            group,
            stage,
            ran,
            partial(box_model_unrun_analyser, session, stage),
            stage_on=recipe.runs(stage),
        )
    return ledger


async def classify_ledger(
    session: AsyncSession,
    group: _Group,
    classified: Mapping[int, int],
    *,
    grown: set[int],
    lost: set[int],
    classify_on: bool,
) -> list[LedgerEntry]:
    """The ``classifier`` ledger row of each photo of the group, as :func:`box_model_ledgers` writes theirs.
    ``classified`` is the classifier's analyser of the photos it answered. A stored photo that gained items
    without a classify run (``grown``: an import, a re-detect) waits again, or says the stage was off, and so does
    a photo holding an item whose answer was deleted and not replaced (``lost``), even one the classifier ran on."""
    return await _stage_ledger(
        group,
        CLASSIFY_KIND,
        {i: analyser for i, analyser in classified.items() if i not in lost},
        lambda: classify_unrun_analyser(session),
        stage_on=classify_on,
        again=grown | lost,
    )


async def _stage_ledger(
    group: _Group,
    kind: str,
    ran: Mapping[int, int],
    unrun_analyser: Callable[[], Awaitable[int]],
    *,
    stage_on: bool,
    again: Collection[int] = (),
) -> list[LedgerEntry]:
    """The ledger rows of one model stage: ``done`` with its analyser for the photos in ``ran``; ``pending`` (the
    stage is on) or ``skipped`` (off) for the other photos stored now and for those in ``again``."""
    ledger: list[LedgerEntry] = []
    unrun: int | None = None
    for i, key in sorted(group.photo_keys.items()):
        if i in ran:
            ledger.append(LedgerEntry(key, kind, ran[i], 'done'))
        elif i in group.inserted or i in again:
            unrun = unrun if unrun is not None else await unrun_analyser()
            if stage_on:
                ledger.append(LedgerEntry(key, kind, unrun, 'pending'))
            else:
                ledger.append(LedgerEntry(key, kind, unrun, 'skipped', STAGE_OFF_REASON))
    return ledger


def grown_photos(group: _Group, attached: AttachOutcome) -> set[int]:
    """The photos of the group that gained an item in this attach."""
    created = set(attached.created)
    return {
        i
        for i in group.photo_keys
        if any(attached.item_keys.get(cid) in created for cid in group.prepared[i].cids)
    }


def text_written(ctx: ImageContext) -> bool:
    """Whether the engine's answer carries the photo's whole-photo text (the OCR branch ran and read it)."""
    library = ctx.require_frame().library
    return library is not None and library.text is not None


def kept_items(
    prepared: Sequence[PreparedImage], group: _Group, attached: AttachOutcome
) -> list[tuple[int, DetectedItem]]:
    """``(item key, detected item)`` of each object of a refreshed photo whose item the run found again (attach kept
    it): its box and item-text vectors, and its region readings, stand for the old pixels, so the region stage reads
    it again when a profile covers it."""
    created = set(attached.created)
    return [
        (attached.item_keys[cid], item)
        for i in sorted(group.refreshed)
        for cid, item in zip(prepared[i].cids, prepared[i].items, strict=True)
        if attached.item_keys.get(cid) not in created
    ]


def replaced_photos(group: _Group) -> dict[Replaces, list[int]]:
    """The stored photos of the group by what a re-run replaces on them (a new photo has none). A refreshed photo
    whose geometry is kept (a colour or exposure edit) loses the boxes of the detectors and the box models that run
    again; one whose geometry changed had every unclaimed machine box deleted by the refresh."""
    by_replaces: dict[Replaces, list[int]] = {}
    for i, key in group.photo_keys.items():
        replaces = group.prepared[i].replaces
        refreshed = group.refreshed.get(i)
        if refreshed is not None and not refreshed.geometry_changed:
            ran = tuple(origin.model for origin in group.prepared[i].box_models)
            replaces = Replaces(detectors=True, box_models=ran)
        elif i in group.inserted:
            replaces = None
        if replaces is not None:
            by_replaces.setdefault(replaces, []).append(key)
    return by_replaces


def new_items(
    prepared: Sequence[PreparedImage], group: _Group, attached: AttachOutcome
) -> list[tuple[int, DetectedItem]]:
    """``(item key, detected item)`` of each object whose item this call created."""
    created = set(attached.created)
    return [
        (attached.item_keys[cid], item)
        for i in sorted(group.photo_keys)
        for cid, item in zip(prepared[i].cids, prepared[i].items, strict=True)
        if attached.item_keys.get(cid) in created
    ]


def library_photos(group: _Group, *, with_refreshed: bool = False) -> list[LibraryPhoto]:
    """The new photos of the group with the faces and text the engine answered; a photo whose
    frame carries no library answer gets no row (its two face ledger rows stay ``pending``, written
    by :func:`store_new_photos`). With ``with_refreshed`` the photos edited in place come too (a workspace writes
    their faces again; a library's face rule handles them through :func:`face_rule`)."""
    photos = []
    for i in sorted(group.inserted | group.refreshed.keys() if with_refreshed else group.inserted):
        ctx = group.prepared[i].ctx
        answer = ctx.require_frame().library
        if answer is not None:
            plan = group.faces.get(i)
            photos.append(
                LibraryPhoto(
                    group.photo_keys[i],
                    ctx.image_id,
                    ctx.width,
                    ctx.height,
                    answer,
                    None if plan is None else plan.face_ids,
                )
            )
    return photos


def face_rule(
    ctx: ImageContext,
    refresh: Refresh,
    old: Sequence[PhotoFace],
    vectors: Mapping[int, Sequence[float]] | None = None,
) -> FaceRefresh | None:
    """The faces of a refreshed photo against the engine's answer for its new pixels. ``None`` when the engine gave no
    answer about faces (the branch failed or did not run, or the frame carries no library answer): that is not an
    answer of "no faces", so every old face and its vector stays and the ledger row says what happened. A branch that
    ran and found none deletes the old machine faces."""
    library = ctx.require_frame().library
    if library is None or library.faces_status != 'done' or library.faces is None:
        return None
    boxes = library.faces['face_boxes']
    stored = refresh.resolved
    return plan_faces(
        old,
        boxes,
        ctx.image_id,
        ctx.content.sha256,
        Geometry(stored.frame, stored.width, stored.height),
        Geometry(refresh.content.frame, refresh.content.width, refresh.content.height),
        old_vectors=vectors,
        new_vectors=library.faces.get('face_embeddings', ()),
    )


async def held_items(
    session: AsyncSession, group: _Group, attached: AttachOutcome
) -> dict[int, int]:
    """For each refreshed photo whose geometry changed, how many boxes and faces a person's claim keeps where they
    were while the pixels moved under them: the items attach kept without finding them again, and the person's
    drawn faces."""
    moved = [i for i, refresh in group.refreshed.items() if refresh.geometry_changed]
    if not moved:
        return {}
    items = await held_item_counts(
        session, [group.photo_keys[i] for i in moved], sorted(attached.item_keys.values())
    )
    drawn = {i: group.faces[i].drawn_kept if i in group.faces else 0 for i in moved}
    return {i: drawn[i] + items.get(group.photo_keys[i], 0) for i in moved}
