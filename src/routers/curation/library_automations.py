"""Curation router sub-module: rules with a closed list of actions (``{L}`` is ``/library`` of a project).

``GET {L}/automations`` lists the rules with the closed lists they are built from (the triggers and the actions,
with their words); ``PUT {L}/automations/{rule_id}`` saves a rule as its next revision (a new id creates it);
``DELETE`` removes it (what it did stays done); ``POST {L}/automations/{rule_id}/preview`` counts the photos an
unsaved rule would act on now and writes nothing; ``GET {L}/automations/{rule_id}/runs`` lists what the rule did,
each run one operation the person undoes with the library operations undo; ``POST {L}/automations/{rule_id}/run``
starts the rule now (202 with the job) through the tick's job and its one-at-a-time group. Thin adapters over
:mod:`src.services.library.automations`; every route needs a library project (409 ``project_not_library``).
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import Depends, HTTPException, Query, Response

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.domain.library_rules import RuleError
from src.routers._read_only import READ_ONLY_POST
from src.routers.curation._common import router
from src.routers.curation._cursor_params import cursor_refused
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_organise import DEFAULT_PAGE, MAX_PAGE
from src.schemas.curation.library_rules import RuleInvalidDetail
from src.schemas.curation.library_tidy import (
    Automation,
    AutomationPreview,
    AutomationRuns,
    Automations,
)
from src.services.curation.list_cursor import CursorError
from src.services.library import automations
from src.services.library.scope import require_library


TAG = 'Library rules'
LIBRARY = [Depends(require_library)]
_RULE_INVALID: dict[int | str, dict[str, Any]] = {
    422: {'description': '`rule_invalid`: `detail` is a `RuleInvalidDetail`.'}
}


def _rule_invalid(exc: RuleError) -> HTTPException:
    detail = RuleInvalidDetail(error='rule_invalid', message=exc.message, path=exc.path)
    return HTTPException(status_code=422, detail=detail.model_dump())


@router.get('/library/automations', response_model=Automations, tags=[TAG], dependencies=LIBRARY)
async def list_automations(
    session: DbSessionDep,
    cursor: Annotated[
        str | None, Query(description='The `next_cursor` of the previous page.')
    ] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = DEFAULT_PAGE,
) -> Automations:
    """The rules, oldest first, with the triggers and actions a rule is built from and the words of each.
    400 `cursor_invalid` for a cursor this list did not serve."""
    try:
        return await automations.list_automations(
            session, current_project_id(), cursor=cursor, limit=limit
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@router.put(
    '/library/automations/{rule_id}',
    response_model=Automation,
    responses=_RULE_INVALID,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def put_automation(session: DbSessionDep, rule_id: str, body: Automation) -> Automation:
    """Save the rule as its next revision; an id the library does not hold creates it. Every action gets an id
    here (an action that keeps its id keeps what it has acted on; one whose album or keyword changed is a new
    action). 422 for a filter outside the rule grammar, an action outside the closed list or one that names an
    album the library lacks; 409 at 200 rules."""
    try:
        return await automations.put_automation(session, current_project_id(), rule_id, body)
    except RuleError as exc:
        raise _rule_invalid(exc) from exc


@router.delete('/library/automations/{rule_id}', status_code=204, tags=[TAG], dependencies=LIBRARY)
async def delete_automation(session: DbSessionDep, rule_id: str) -> Response:
    """Delete the rule. What it did stays done and its runs stay in the operations list, still undoable."""
    await automations.delete_automation(session, current_project_id(), rule_id)
    return Response(status_code=204)


@router.post(
    '/library/automations/{rule_id}/preview',
    response_model=AutomationPreview,
    responses=_RULE_INVALID,
    openapi_extra=READ_ONLY_POST,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def preview_automation(
    session: DbSessionDep, rule_id: str, body: Automation
) -> AutomationPreview:
    """How many photos the rule in the body (saved or not) would act on now, counted to 10,000 inside a
    budget (`n_photos_unknown` when it ran over). Writes nothing; `rule_id` is the saved rule it would replace
    (an id the library does not hold previews a new rule)."""
    try:
        return await automations.preview(session, current_project_id(), rule_id, body)
    except RuleError as exc:
        raise _rule_invalid(exc) from exc


@router.get(
    '/library/automations/{rule_id}/runs',
    response_model=AutomationRuns,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def list_automation_runs(
    session: DbSessionDep,
    rule_id: str,
    cursor: Annotated[
        str | None, Query(description='The `next_cursor` of the previous page.')
    ] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = DEFAULT_PAGE,
) -> AutomationRuns:
    """What the rule did, newest first: one operation per action per run, each with its Undo (the library
    operations undo with `op_id`). 404 for a rule the library does not hold."""
    try:
        return await automations.list_runs(
            session, current_project_id(), rule_id, cursor=cursor, limit=limit
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@router.post(
    '/library/automations/{rule_id}/run',
    response_model=JobRefWire,
    status_code=202,
    responses={
        404: {'description': '`not_found`: the library holds no such rule.'},
        409: {
            'description': "`job_busy`: a run of the library's rules is going on (`active_job_id`)."
        },
        422: {'description': '`validation_failed`: the rule is off.'},
    },
    tags=[TAG],
    dependencies=LIBRARY,
)
async def run_automation(
    session: DbSessionDep, rule_id: str, _job_key: JobStartKey = None
) -> JobRefWire:
    """Run the rule now: the same job the five-minute tick starts, for this rule only, one run at a time per
    library. The answer is the job; its runs list shows what it did, each run undoable."""
    return await automations.start_run(session, current_project_id(), rule_id)
