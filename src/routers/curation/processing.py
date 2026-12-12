"""Curation router sub-module: the per-project processing choice, for photos and for a library's videos.

``GET /processing`` serves which stages of the photo pipeline the project runs, with every decision
(what each stage needs, what a missing stage breaks, which presets this project can use);
``PUT /processing`` replaces the choice; ``POST /processing/preview`` answers what a proposed
choice would look like and why it is refused, writing nothing. Both kinds of project have these
routes. The three `/processing/video` routes are the same for the tasks that run on a library's videos
(a library only). The rules are in :mod:`src.domain.processing_choice`, the storage in
:mod:`src.services.curation.processing_store`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import Depends, HTTPException

from src.config.project_context import current_project, current_project_id
from src.core.db_session import DbSessionDep
from src.domain import processing_words as words
from src.domain.stage_choice import ChoiceError
from src.routers._read_only import READ_ONLY_POST
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.schemas.curation.config_common import ApiErrorResponse
from src.schemas.curation.processing import (
    ProcessingProposal,
    ProcessingUpdate,
    ProcessingView,
    VideoChoiceBody,
    VideoChoiceUpdate,
    VideoChoiceView,
)
from src.services.curation import processing_store, processing_video
from src.services.curation.processing_backfill import backfill_steps
from src.services.curation.processing_store import StoredChoiceInvalidError
from src.services.curation.processing_view import view_of
from src.services.curation.video_processing_facts import ModelUnreadableError
from src.services.library.scope import require_library


if TYPE_CHECKING:
    from src.domain.processing_words import FamilyWords

TAG = 'Processing'
_CONFLICT: dict[int | str, dict[str, Any]] = {409: {'model': ApiErrorResponse}}
_REFUSED: dict[int | str, dict[str, Any]] = {
    409: {'model': ApiErrorResponse},
    422: {'model': ApiErrorResponse},
}


def _unreadable(err: ModelUnreadableError) -> HTTPException:
    """The model whose manifest cannot be read, named: what the server can run on a video is not known."""
    return api_error(
        409,
        'model_manifest_unreadable',
        words.MODEL_UNREADABLE.format(model=err.model),
        model=err.model,
    )


def _refusal(
    status: int, err: ChoiceError, family: FamilyWords[Any, Any] = words.PHOTO, **fields: int | str
) -> HTTPException:
    """The ``processing_invalid`` answer: the reason code, the stage at fault and the sentence."""
    return api_error(
        status,
        'processing_invalid',
        words.refusal(err.reason, err.stage, family),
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


_VIDEO = [Depends(require_library)]


@router.get(
    '/processing/video',
    response_model=VideoChoiceView,
    tags=[TAG],
    responses=_CONFLICT,
    dependencies=_VIDEO,
)
async def get_video_processing(session: DbSessionDep) -> VideoChoiceView:
    """The tasks that run on the library's videos (everything until a person picks): the preset and stages,
    the detector and the classes kept from it, the still interval, one row per stage with what it needs and why
    it cannot run, the presets, what each task that is off costs, the detectors and intervals on offer, and the
    video tasks that run although the photo task of the same name is off. 409 `project_not_library` for a
    workspace; 409 `processing_invalid` when the stored choice breaks the rules (write a new one to repair it)."""
    try:
        return await processing_video.get(session, current_project_id())
    except StoredChoiceInvalidError as err:
        raise _refusal(409, err.error, words.VIDEO, current_revision=err.revision) from err
    except ModelUnreadableError as err:
        raise _unreadable(err) from err


@router.put(
    '/processing/video',
    response_model=VideoChoiceView,
    tags=[TAG],
    responses=_REFUSED,
    dependencies=_VIDEO,
)
async def put_video_processing(body: VideoChoiceUpdate, session: DbSessionDep) -> VideoChoiceView:
    """Replace the video choice with a preset or a whole stage set, a detector, classes and a still interval.
    Nothing is added or dropped to make it valid: a refused choice answers 422 `processing_invalid` with the
    reason, the stage at fault and the sentence. 409 `revision_conflict` when `expected_revision` is not the
    settings revision. Affects videos analyzed from now on; stored results are never changed. `faces` is on only
    while the library's setting and the server's both are, and is read, never written, here. The answer's
    `backfill` lists, for each stage the write turned on, the request that opens the videos analyzed while it
    was off."""
    try:
        return await processing_video.put(session, current_project_id(), body)
    except ChoiceError as err:
        raise _refusal(422, err, words.VIDEO) from err
    except ModelUnreadableError as err:
        raise _unreadable(err) from err


@router.post(
    '/processing/video/preview',
    response_model=VideoChoiceView,
    tags=[TAG],
    responses={422: {'model': ApiErrorResponse}},
    openapi_extra=READ_ONLY_POST,
    dependencies=_VIDEO,
)
async def preview_video_processing(body: VideoChoiceBody, session: DbSessionDep) -> VideoChoiceView:
    """The view of a proposed video choice, written nowhere: the effects the picker warns about, or the 422
    `processing_invalid` that says why the choice is refused."""
    try:
        return await processing_video.preview(session, current_project_id(), body)
    except ChoiceError as err:
        raise _refusal(422, err, words.VIDEO) from err
    except ModelUnreadableError as err:
        raise _unreadable(err) from err
