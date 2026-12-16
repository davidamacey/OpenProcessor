"""Curation router sub-module: auto-label loops.

``POST /assist/loops`` sizes a loop (a dry run, the default) or queues it as a job, which
samples each cluster, asks the VLM, propagates a class to a cluster that passes its
statistical gate and splits one that does not. The routes only adapt HTTP; the rules (the
plan, the pins, one loop per project, the lock rule, rollback) live in
:mod:`src.services.curation.assist_loop`. Nothing here writes a label except ``rollback`` and the review decisions (a person's accept or
correction, one recorded label operation).
"""

from typing import Annotated

from fastapi import Query

from src.core.db_session import DbSessionDep
from src.core.job_start_key import IdempotencyKeyHeader
from src.domain.assist_loop_review import ReviewQueue
from src.routers.curation._common import router
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.schemas.curation.assist_loop import (
    AssistLoopBudgetEdit,
    AssistLoopList,
    AssistLoopMetrics,
    AssistLoopRequest,
    AssistLoopState,
    LoopDecision,
    LoopMembersPage,
    LoopNodePage,
    LoopRollbackRequest,
    LoopRollbackResponse,
    ReviewAnswer,
    ReviewDecisionBody,
    ReviewPage,
)
from src.services.curation.assist_loop import service
from src.services.curation.assist_loop.prepare import prepare_loop
from src.services.curation.list_cursor import CursorError


@router.post('/assist/loops', response_model=AssistLoopState)
async def create_assist_loop(
    body: AssistLoopRequest,
    session: DbSessionDep,
    idempotency_key: IdempotencyKeyHeader = None,
) -> AssistLoopState:
    """Size an auto-label loop, and queue it unless ``dry_run`` (the default).

    The response is the plan: the clusters and eligible items in scope, the sample each
    needs, the VLM crops the first draws cost and whether that fits ``budget``, plus the
    endpoints and prompt pack pinned. A start needs ``budget.max_vlm_crops``. Refusals:
    409 ``assist_loop_busy``, ``vlm_not_configured``, ``clustering_running`` (a clustering
    run is live); 422 ``invalid_request``, ``no_class_names``, ``no_roots``,
    ``vlm_external_not_acknowledged`` and the other external-endpoint refusals (the main or
    the audit endpoint). A loop never overwrites a human,
    validated, imported-validated, excluded or holdout item; what it propagates is a machine
    label (``assist_propagated``) that rollback can undo."""
    prepared = await prepare_loop(session, body)
    if body.dry_run:
        return service.dry_run_state(prepared)
    return await service.start_loop(session, prepared, idempotency_key=idempotency_key)


@router.get('/assist/loops', response_model=AssistLoopList)
async def list_assist_loops(
    session: DbSessionDep,
    active: Annotated[bool, Query(description='Only queued, running and pausing loops.')] = False,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> AssistLoopList:
    """The newest loops, newest first."""
    return await service.list_states(session, active_only=active, limit=limit)


@router.get('/assist/loops/{loop_id}', response_model=AssistLoopState)
async def get_assist_loop(loop_id: str, session: DbSessionDep) -> AssistLoopState:
    """One loop: its status, budget, per-level record, totals, audit and what may be done
    with it now (`control`). A loop whose worker died reads `interrupted` until resumed."""
    return await service.get_state(session, loop_id)


@router.get('/assist/loops/{loop_id}/nodes', response_model=LoopNodePage)
async def list_assist_loop_nodes(
    loop_id: str,
    session: DbSessionDep,
    level: Annotated[int | None, Query(ge=0)] = None,
    decision: Annotated[LoopDecision | None, Query()] = None,
    cursor: CursorQ = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> LoopNodePage:
    """The nodes of the loop's tree by level then path, with each node's vote distribution
    and decision (`review_*`, `stale` and `unvisited` nodes are the ones left for review)."""
    try:
        return await service.node_page(
            session, loop_id, level=level, decision=decision, cursor=cursor, limit=limit
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@router.get('/assist/loops/{loop_id}/nodes/{node_path}/members', response_model=LoopMembersPage)
async def list_assist_loop_node_members(
    loop_id: str,
    node_path: str,
    session: DbSessionDep,
    cursor: CursorQ = None,
    limit: Annotated[int, Query(ge=1, le=5000)] = 500,
) -> LoopMembersPage:
    """The crop ids pinned in a node at the snapshot, in id order: every member, including
    ones the lock rule keeps out of the loop."""
    try:
        return await service.member_page(session, loop_id, node_path, cursor=cursor, limit=limit)
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@router.post('/assist/loops/{loop_id}/cancel', response_model=AssistLoopState)
async def cancel_assist_loop(loop_id: str, session: DbSessionDep) -> AssistLoopState:
    """Stop a live loop after the requests in flight; what it wrote stays (roll it back to
    undo). Cancel is final: a stopped loop that should continue is paused, not canceled. A
    loop still waiting for a worker is canceled at once. 409 `job_finished` for a loop that
    already ended."""
    return await service.cancel(session, loop_id)


@router.post('/assist/loops/{loop_id}/pause', response_model=AssistLoopState)
async def pause_assist_loop(loop_id: str, session: DbSessionDep) -> AssistLoopState:
    """Ask the loop to pause at its next node boundary (`control.state` is `pausing` until
    it does); requests in flight finish. A queued loop pauses at once; a paused one stays
    paused. 409 `job_cancelling` or `job_finished` otherwise."""
    return await service.pause(session, loop_id)


@router.post('/assist/loops/{loop_id}/resume', response_model=AssistLoopState)
async def resume_assist_loop(loop_id: str, session: DbSessionDep) -> AssistLoopState:
    """Queue a `paused` or `interrupted` loop again; it continues from its tables. 409
    `resume_blocked` names the reason (`project_paused`, `vlm_unavailable`), `job_busy` while
    another loop is live, `job_finished` for a loop that ended."""
    return await service.resume(session, loop_id)


@router.patch('/assist/loops/{loop_id}/budget', response_model=AssistLoopState)
async def edit_assist_loop_budget(
    loop_id: str, body: AssistLoopBudgetEdit, session: DbSessionDep
) -> AssistLoopState:
    """Set limits of a queued, running or paused loop. A limit under what is already spent
    plus reserved is 409 `budget_below_spent`; the loop is never resumed by an edit."""
    return await service.edit_budget(session, loop_id, body)


@router.post('/assist/loops/{loop_id}/rollback', response_model=LoopRollbackResponse)
async def rollback_assist_loop(
    loop_id: str,
    session: DbSessionDep,
    body: LoopRollbackRequest | None = None,
) -> LoopRollbackResponse:
    """Undo the loop's propagations (only those of `node_paths` when given): each is a label
    operation whose opinion rows are deleted. A dry run (the default) counts. 409 `assist_loop_running` while the loop is live:
    cancel or pause it first."""
    return await service.rollback(session, loop_id, body or LoopRollbackRequest())


@router.get('/assist/loops/{loop_id}/review', response_model=ReviewPage)
async def get_assist_loop_review(
    loop_id: str,
    session: DbSessionDep,
    queue: Annotated[ReviewQueue, Query(description='`verify` or `blind_audit`.')],
    cursor: CursorQ = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ReviewPage:
    """A page of the labels the loop wrote, for a person to check. `verify` shows each label with
    its class, grouped by class (the class with the largest propagated node first), with a seeded
    5 % random share mixed in; `blind_audit` is a seeded sample of at least 30 labels (about 1 %)
    that never shows the class. Each item carries the `served_at` to send back with its decision.
    A labelled item that a person has since decided, or whose class a person owns, is not served."""
    try:
        return await service.review_page(session, loop_id, queue, cursor=cursor, limit=limit)
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@router.post('/assist/loops/{loop_id}/review', response_model=ReviewAnswer)
async def decide_assist_loop_review(
    loop_id: str, body: ReviewDecisionBody, session: DbSessionDep
) -> ReviewAnswer:
    """Record 1 to 200 review decisions. Accepted and corrected items are written as one label
    operation (undo it with `POST /label_ops/{op_id}/undo`); an item whose class a person, a
    validated import or the holdout owns is refused per item with `item_locked` and not touched.
    A decision repeated for the same item and queue answers the stored one (`repeated`)."""
    return await service.decide_review(session, loop_id, body)


@router.get('/assist/loops/{loop_id}/metrics', response_model=AssistLoopMetrics)
async def get_assist_loop_metrics(loop_id: str, session: DbSessionDep) -> AssistLoopMetrics:
    """What the loop achieved: labels per hour, VLM crops per label, its audit agreement and, from
    people's answers, its precision against a person (blind audit only) and the review minutes per
    100 labels."""
    return await service.metrics(session, loop_id)
