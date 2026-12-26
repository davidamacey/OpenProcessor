"""Curation router sub-module — recorded bulk label and move operations."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException, Query
from fastapi.responses import JSONResponse

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.db.session import project_tx
from src.routers.curation._accept_machine_models import AcceptMachineRequest
from src.routers.curation._common import RegistryDep, router
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.routers.curation._selection_write_models import LabelOpAccepted
from src.schemas.curation.label_ops import (
    AcceptedClassCount,
    AcceptHeldBack,
    AcceptMachineResponse,
    AdoptDetectorRequest,
    AdoptDetectorResponse,
    LabelOpList,
    LabelOpUndoRequest,
    LabelOpUndoResponse,
)
from src.services.curation.accept_machine import AcceptPlan, plan_accept, start_accept
from src.services.curation.detector_adoption import detector_census, plan_adoption, start_adoption
from src.services.curation.item_selection import SelectionError
from src.services.curation.label_ops.undo import start as undo_start, undo_dry_run
from src.services.curation.label_ops.views import list_label_ops
from src.services.curation.list_cursor import CursorError


@router.get('/label_ops', response_model=LabelOpList)
async def get_label_ops(
    limit: int = Query(default=20, ge=1, le=50),
    undoable: bool | None = Query(default=None, description='true: only undoable operations.'),
    cursor: CursorQ = None,
) -> dict[str, Any]:
    """The project's recorded bulk label and move operations, newest first.

    ``current`` is how many items still carry the operation's label; an
    operation is ``undoable`` while that is above zero and it is not being
    written or undone. Class ids are never served: identity is the name.
    Page with ``cursor`` (the previous page's ``next_cursor``); ``next_cursor`` is
    null at the end. A cursor this list did not serve is 400 ``cursor_invalid``.
    """
    try:
        return await list_label_ops(limit=limit, undoable_only=bool(undoable), cursor=cursor)
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@router.post(
    '/label_ops/{op_id}/undo',
    response_model=None,
    responses={
        200: {'model': LabelOpUndoResponse, 'description': 'A dry run: counts, nothing written.'},
        202: {'model': LabelOpAccepted, 'description': 'The undo pass is queued as a job.'},
        404: {'description': 'label_op_not_found: unknown, malformed or pruned operation.'},
        409: {
            'description': 'already_undone, job_busy (another undo is running) or '
            'label_op_in_progress (the operation is still being written).'
        },
    },
)
async def undo_op(
    op_id: str,
    payload: LabelOpUndoRequest,
    session: DbSessionDep,
    _job_key: JobStartKey = None,
) -> Any:
    """Undo a bulk label or move: every claim the operation made is withdrawn, item by item.

    The answer counts what each item gets: ``restored``, ``already_undone``, ``kept_holdout``
    (a later holdout freeze keeps the class), ``kept_changed`` (a later decision of the same
    kind stands) and ``kept_stale_class`` (the class it goes back to is gone, or its old name
    can no longer be tied to one class). ``dry_run`` (the default) counts and writes nothing;
    send ``{"dry_run": false}`` to queue the pass as a ``label_undo`` job (202 with the job id
    and the ``op_id``).
    """
    if payload.dry_run:
        return await undo_dry_run(op_id)
    job = await undo_start(session, current_project_id(), op_id)
    return JSONResponse(
        status_code=202, content=LabelOpAccepted(op_id=op_id, job_id=str(job.id)).model_dump()
    )


@router.post(
    '/label_ops/adopt_detector',
    response_model=None,
    responses={
        200: {'model': AdoptDetectorResponse, 'description': 'A dry run, or nothing to label.'},
        202: {'model': AdoptDetectorResponse, 'description': 'The operation is queued as a job.'},
        409: {'description': 'project_read_only.'},
    },
)
async def adopt_detector(
    payload: AdoptDetectorRequest,
    registry: RegistryDep,
    session: DbSessionDep,
    _job_key: JobStartKey = None,
) -> Any:
    """Give the items the detector named but nobody classed that class, as an undoable operation.

    Each item with a detector label and no class gets the registry class of that name as a
    machine label (`class_source` `detector`, never validated); the registry classes the
    detector's labels need are added first, so every label the detector produced is in the
    registry. A person's, an import's or a validated class, a test-holdout item and an excluded
    one are never written, and a detector name that matches a deprecated class or the region class
    is skipped and reported. The operation shows in `GET /label_ops` and is undone like a bulk
    label. `dry_run` (the default) counts and writes nothing; send `{"dry_run": false}` to run it
    (202 with the operation and its job). One operation writes at most 20,000 items: `remaining`
    says how many are left, adopt again for them.
    """
    doc = await registry.snapshot()
    if payload.dry_run:
        project = current_project_id()
        async with project_tx(session, project):
            census = await detector_census(session, project)
        plan = plan_adoption(census, doc.classes)
        return AdoptDetectorResponse(
            dry_run=True,
            items=plan.items,
            classes_to_create=list(plan.create),
            blocked=list(plan.blocked),
            blocked_items=plan.blocked_items,
            remaining=0,
        )
    started = await start_adoption(session, current_project_id(), doc)
    body = AdoptDetectorResponse(
        dry_run=False,
        items=started.plan.items,
        classes_to_create=list(started.created),
        blocked=list(started.plan.blocked),
        blocked_items=started.plan.blocked_items,
        remaining=started.remaining,
        op_id=None if started.op_id is None else str(started.op_id),
        job_id=None if started.job_id is None else str(started.job_id),
    )
    return JSONResponse(
        status_code=200 if started.op_id is None else 202, content=body.model_dump()
    )


def _accept_body(plan: AcceptPlan, **extra: Any) -> AcceptMachineResponse:
    return AcceptMachineResponse(
        items=plan.items,
        by_class=[AcceptedClassCount(class_name=n, count=c) for n, c in plan.by_class],
        held_back=AcceptHeldBack(**vars(plan.held_back)),
        **extra,
    )


@router.post(
    '/label_ops/accept_machine',
    response_model=None,
    responses={
        200: {'model': AcceptMachineResponse, 'description': 'A dry run, or nothing qualified.'},
        202: {'model': AcceptMachineResponse, 'description': 'The operation is queued as a job.'},
        409: {'description': 'project_read_only.'},
        422: {'description': 'A malformed bar or filter.'},
    },
)
async def accept_machine(
    payload: AcceptMachineRequest,
    registry: RegistryDep,
    session: DbSessionDep,
    _job_key: JobStartKey = None,
) -> Any:
    """Validate the machine's class on every item whose label clears a bar, as an undoable operation.

    The detector's and the VLM's labels that reach `min_confidence` (and the chosen `sources`,
    inside the optional `filter`) become validated labels, `label_source` `human_bulk_accept`:
    a person's decision, so the lock rule protects them from then on. Never written: an item a
    person or an import validated, one in the test holdout, an excluded or review-dismissed one,
    one drawn into an open accuracy audit, and one whose class is deprecated or the region class;
    `held_back` counts each. The operation shows in `GET /label_ops` and is undone like a bulk
    label (the machine class returns). `dry_run` (the default) counts and writes nothing; send
    `{"dry_run": false}` to run it (202 with the operation and its job). One operation writes at
    most 20,000 items: `remaining` says how many are left, accept again for them.
    """
    doc = await registry.snapshot()
    project = current_project_id()
    try:
        if payload.dry_run:
            plan = await plan_accept(
                session,
                project,
                doc.classes,
                min_confidence=payload.min_confidence,
                sources=payload.sources,
                item_filter=payload.filter,
            )
            return _accept_body(plan, dry_run=True, remaining=0)
        started = await start_accept(
            session,
            project,
            doc.classes,
            min_confidence=payload.min_confidence,
            sources=payload.sources,
            item_filter=payload.filter,
        )
    except SelectionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    body = _accept_body(
        started.plan,
        dry_run=False,
        remaining=started.remaining,
        op_id=None if started.op_id is None else str(started.op_id),
        job_id=None if started.job_id is None else str(started.job_id),
    )
    return JSONResponse(
        status_code=200 if started.op_id is None else 202, content=body.model_dump()
    )
