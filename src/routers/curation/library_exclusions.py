"""Curation router sub-module: the exclusion rules of a library (``{L}`` is ``/library`` of a project).

``GET {L}/exclusions`` lists the rules with their counts, ``POST`` adds one, ``GET``, ``PATCH`` and
``DELETE {L}/exclusions/{rule_id}`` read, change (at the revision edited against, 409
``revision_conflict``) and delete one (an operation the library's undo takes back).
``POST {L}/exclusions/preview`` counts what an unsaved rule would leave out of each surface,
``GET .../{rule_id}/coverage`` what a rule covers and what still waits, and
``POST {L}/exclusions/reset`` deletes every rule (409 ``confirm_mismatch`` when the count the person
confirmed is not the count now). ``POST .../{rule_id}/sweep`` starts the search for more photos of a
person rule's person, ``GET .../{rule_id}/candidates`` lists what it found and ``POST
.../candidates/decide`` keeps or releases photos. Thin adapters over :mod:`src.services.library.exclusions`; every
route needs a library project (409 ``project_not_library``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_curate import (
    ExclusionCandidates,
    ExclusionCoverage,
    ExclusionCreated,
    ExclusionDecisionRequest,
    ExclusionPreview,
    ExclusionPreviewRequest,
    ExclusionResetRequest,
    ExclusionResetResponse,
    ExclusionRule,
    ExclusionRuleCreate,
    ExclusionRulePatch,
    ExclusionRules,
)
from src.schemas.curation.library_organise import LibraryOpResponse, PageQuery
from src.services.curation.list_cursor import CursorError
from src.services.library import exclusion_review, exclusion_sweep as sweep, exclusions
from src.services.library.scope import require_library
from src.services.rejections import rejection


TAG = 'Library exclusions'
LIBRARY = [Depends(require_library)]


def _missing(rule_id: str) -> Exception:
    return rejection(404, 'not_found', f'no exclusion rule {rule_id} in this library')


@router.get('/library/exclusions', response_model=ExclusionRules, tags=[TAG], dependencies=LIBRARY)
async def list_exclusions(session: DbSessionDep) -> ExclusionRules:
    """Every rule of the library, oldest first, with what it leaves out and what still waits."""
    return await exclusions.list_rules(session, current_project_id())


@router.post(
    '/library/exclusions', response_model=ExclusionCreated, tags=[TAG], dependencies=LIBRARY
)
async def create_exclusion(
    session: DbSessionDep, body: ExclusionRuleCreate, _job_key: JobStartKey = None
) -> ExclusionCreated:
    """A new rule, enabled. It applies on the next read of every surface. 422 for a person or album
    the library does not hold, a yearly date given by a holiday the library's country does not have (or
    with no holiday country set), or a library that holds 200 rules already. A person rule starts a
    sweep for more photos of the person; `sweep_job_id` is its job, null for any other rule."""
    return await sweep.create_rule(session, current_project_id(), body)


@router.post(
    '/library/exclusions/preview', response_model=ExclusionPreview, tags=[TAG], dependencies=LIBRARY
)
async def preview_exclusion(
    session: DbSessionDep, body: ExclusionPreviewRequest
) -> ExclusionPreview:
    """How many photos the rule would leave out of the views (`views`), out of memories, featured
    photos, slideshows and renders (`created`), and out of a send to a project (`send_to_project`),
    before it is saved; `n_waiting` counts the photos not yet checked for faces."""
    return await exclusions.preview_rule(session, current_project_id(), body)


@router.post(
    '/library/exclusions/reset',
    response_model=ExclusionResetResponse,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def reset_exclusions(
    session: DbSessionDep, body: ExclusionResetRequest
) -> ExclusionResetResponse:
    """Delete every rule; a dry run counts them. Everything the rules left out comes back."""
    return await exclusions.reset_rules(session, current_project_id(), body)


@router.get(
    '/library/exclusions/{rule_id}', response_model=ExclusionRule, tags=[TAG], dependencies=LIBRARY
)
async def get_exclusion(session: DbSessionDep, rule_id: str) -> ExclusionRule:
    """One rule with the revision to edit against."""
    try:
        return await exclusions.get_rule(session, current_project_id(), rule_id)
    except exclusions.RuleNotFoundError as exc:
        raise _missing(rule_id) from exc


@router.patch(
    '/library/exclusions/{rule_id}', response_model=ExclusionRule, tags=[TAG], dependencies=LIBRARY
)
async def patch_exclusion(
    session: DbSessionDep, rule_id: str, body: ExclusionRulePatch
) -> ExclusionRule:
    """Change the level, switch the rule on or off, or change its note."""
    try:
        return await exclusions.patch_rule(session, current_project_id(), rule_id, body)
    except exclusions.RuleNotFoundError as exc:
        raise _missing(rule_id) from exc


@router.delete(
    '/library/exclusions/{rule_id}',
    response_model=LibraryOpResponse,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def delete_exclusion(
    session: DbSessionDep, rule_id: str, _job_key: JobStartKey = None
) -> LibraryOpResponse:
    """Delete the rule: everything it left out comes back on the next read. `op_id` is the
    operation to undo, which brings the rule and the decisions made under it back."""
    try:
        return await exclusions.delete_rule(session, current_project_id(), rule_id)
    except exclusions.RuleNotFoundError as exc:
        raise _missing(rule_id) from exc


@router.get(
    '/library/exclusions/{rule_id}/coverage',
    response_model=ExclusionCoverage,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def exclusion_coverage(session: DbSessionDep, rule_id: str) -> ExclusionCoverage:
    """What the rule covers, its candidates, the photos decided, the photos not yet checked for
    faces, and its newest sweeps (null sweep fields while it has none)."""
    try:
        return await exclusions.coverage(session, current_project_id(), rule_id)
    except exclusions.RuleNotFoundError as exc:
        raise _missing(rule_id) from exc


@router.post(
    '/library/exclusions/{rule_id}/sweep',
    status_code=202,
    response_model=JobRefWire,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def sweep_exclusion(
    session: DbSessionDep, rule_id: str, _job_key: JobStartKey = None
) -> JobRefWire:
    """Search the library again for the photos of the rule's person (a job). 404 for an unknown rule,
    422 for a rule that names no person, 409 `job_busy` while a sweep of the rule runs. The job fails
    with `exclusion_thresholds_missing` when the library's face model has no fitted thresholds."""
    return await sweep.start_sweep(session, current_project_id(), rule_id)


@router.get(
    '/library/exclusions/{rule_id}/candidates',
    response_model=ExclusionCandidates,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def list_exclusion_candidates(
    session: DbSessionDep, rule_id: str, q: Annotated[PageQuery, Query()]
) -> ExclusionCandidates:
    """The photos a sweep found that wait for a decision, best match first, each with its evidence
    (`face`, `context` or `body`). A photo is listed once."""
    try:
        return await exclusion_review.list_candidates(session, current_project_id(), rule_id, q)
    except exclusions.RuleNotFoundError as exc:
        raise _missing(rule_id) from exc
    except CursorError as exc:
        raise api_error(400, 'cursor_invalid', str(exc)) from exc


@router.post(
    '/library/exclusions/{rule_id}/candidates/decide',
    response_model=LibraryOpResponse,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def decide_exclusion_candidates(
    rule_id: str, body: ExclusionDecisionRequest, _job_key: JobStartKey = None
) -> LibraryOpResponse:
    """Keep photos under the rule (`forced`) or release them (`released`), as one operation `op_id`
    undoes. A candidate face is confirmed or rejected for the rule's person with it. A photo id the
    library does not hold is left out."""
    try:
        return await exclusion_review.decide(current_project_id(), rule_id, body)
    except exclusions.RuleNotFoundError as exc:
        raise _missing(rule_id) from exc
