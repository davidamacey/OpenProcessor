"""Curation router sub-module: the per-project processing choice.

``GET /processing`` serves which stages of the photo pipeline the project runs, with every decision
(what each stage needs, what a missing stage breaks, which presets this project can use);
``PUT /processing`` replaces the choice; ``POST /processing/preview`` answers what a proposed
choice would look like and why it is refused, writing nothing. Both kinds of project have these
routes. The rules are in :mod:`src.domain.processing_choice`, the storage in
:mod:`src.services.curation.processing_store`.
"""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from src.config.project_context import current_project, current_project_id
from src.core.db_session import DbSessionDep
from src.domain import processing_words as words
from src.domain.processing_choice import ChoiceError
from src.routers._read_only import READ_ONLY_POST
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.schemas.curation.config_common import ApiErrorResponse
from src.schemas.curation.processing import ProcessingProposal, ProcessingUpdate, ProcessingView
from src.services.curation import processing_store
from src.services.curation.processing_backfill import backfill_steps
from src.services.curation.processing_store import StoredChoiceInvalidError
from src.services.curation.processing_view import view_of


TAG = 'Processing'
_CONFLICT: dict[int | str, dict[str, Any]] = {409: {'model': ApiErrorResponse}}
_REFUSED: dict[int | str, dict[str, Any]] = {
    409: {'model': ApiErrorResponse},
    422: {'model': ApiErrorResponse},
}


def _refusal(status: int, err: ChoiceError, **fields: int) -> HTTPException:
    """The ``processing_invalid`` answer: the reason code, the stage at fault and the sentence."""
    return api_error(
        status,
        'processing_invalid',
        words.refusal(err.reason, err.stage),
        reason=err.reason,
        stage=err.stage,
        **fields,
    )


@router.get('/processing', response_model=ProcessingView, tags=[TAG], responses=_CONFLICT)
async def get_processing(session: DbSessionDep) -> ProcessingView:
    """The project's processing choice: the preset and stages it runs (everything until a person
    picks), one row per stage with what it needs, the presets this project can use, what each
    stage that is off costs, and the switches that live in other sections. 409 `processing_invalid`
    when the stored choice breaks the rules (write a new one to repair it)."""
    project_id = current_project_id()
    try:
        stored = await processing_store.read(session, project_id, current_project().record.kind)
    except StoredChoiceInvalidError as err:
        # the revision is what a repairing write has to send
        raise _refusal(409, err.error, current_revision=err.revision) from err
    return await view_of(session, project_id, stored.choice, stored.row)


@router.put('/processing', response_model=ProcessingView, tags=[TAG], responses=_REFUSED)
async def put_processing(body: ProcessingUpdate, session: DbSessionDep) -> ProcessingView:
    """Replace the choice with a preset or a whole stage set. Nothing is added or dropped to make a
    set valid: a refused set answers 422 `processing_invalid` with the reason, the stage at fault
    and the sentence. 409 `revision_conflict` when `expected_revision` is not the settings
    revision, 409 `in_use` while a faces purge runs and faces would turn on. Affects new photos
    only; stored data is never changed. A library's `faces` stage is its `faces_enabled` setting
    and the two are written together. The answer's `backfill` lists, for each stage the write turned on, the
    request that fills it for the photos stored while it was off."""
    project_id = current_project_id()
    kind = current_project().record.kind
    try:
        before = (await processing_store.read(session, project_id, kind)).choice.stages
    except StoredChoiceInvalidError:
        before = None  # a write that repairs a broken choice has no "before" to compare with
    try:
        stored = await processing_store.write(
            session, project_id, kind, body, expected_revision=body.expected_revision
        )
    except ChoiceError as err:
        raise _refusal(422, err) from err
    steps = [] if before is None else backfill_steps(stored.choice.stages - before, kind)
    return await view_of(session, project_id, stored.choice, stored.row, steps)


@router.post(
    '/processing/preview',
    response_model=ProcessingView,
    tags=[TAG],
    responses={422: {'model': ApiErrorResponse}},
    openapi_extra=READ_ONLY_POST,
)
async def preview_processing(body: ProcessingProposal, session: DbSessionDep) -> ProcessingView:
    """The view of a proposed choice, written nowhere: the effects the picker warns about, or the
    422 `processing_invalid` that says why the set is refused."""
    project_id = current_project_id()
    try:
        choice, row = await processing_store.preview(
            session, project_id, current_project().record.kind, body
        )
    except ChoiceError as err:
        raise _refusal(422, err) from err
    return await view_of(session, project_id, choice, row)
