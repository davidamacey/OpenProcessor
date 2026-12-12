"""The video choice a file asks for at upload: resolved against the library's, never wider.

A file's ``video`` choice (:class:`~src.schemas.curation.processing.VideoChoiceBody`) is an automatic-path request,
so the library's video choice is its ceiling (plan 13, section 4.4): the file's stages narrow it with
:func:`~src.domain.video_choice.narrow_video`, a stage the library has off is refused (422 ``processing_invalid``,
``stage_not_in_choice``), and the detector, classes, interval and stills are the library's. A file that states one of
those and differs from the library's is refused too (reason ``file_choice_widens``), never silently overridden. The
document is what :func:`~src.db.repos.video_frames.set_requested_choice` stores as the video's ``requested_choice``,
the one path every own choice takes (the video analysis job reads it, :mod:`src.services.library.video.analyse_choice`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory, project_tx
from src.domain import processing_words
from src.domain.stage_choice import ChoiceError
from src.domain.video_choice import VIDEO_STAGES, narrow_video, stored_video_form
from src.services.curation import processing_store, video_processing_facts
from src.services.curation.ingest_detector import IngestProfileUnresolvedError
from src.services.library.video import analyse_choice as choice_rules
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.processing import VideoChoiceBody

WIDENS = 'file_choice_widens'
_OTHER_FIELDS = ('detector', 'classes', 'sample_every_s', 'keep_stills')


async def choice_inputs_or_refuse(
    session: AsyncSession, project: uuid.UUID
) -> choice_rules.ChoiceInputs:
    """The inputs a video choice is resolved against (inside ``project_tx``), each way they cannot be read an
    answer of the routes.

    Raises:
        RequestRejectedError: 409 for a stored library choice that breaks the rules (``processing_invalid``), an
            unreadable model manifest or a detection profile that names no detector.
    """
    try:
        return await choice_rules.choice_inputs(session, project)
    except processing_store.StoredChoiceInvalidError as err:
        raise processing_store.refused(err.error, 409, family=processing_words.VIDEO) from err
    except video_processing_facts.ModelUnreadableError as err:
        raise RequestRejectedError(
            409,
            {
                'error': 'model_manifest_unreadable',
                'message': processing_words.MODEL_UNREADABLE.format(model=err.model),
                'model': err.model,
            },
        ) from err
    except IngestProfileUnresolvedError as err:
        raise RequestRejectedError(
            409, {'error': 'detection_profile_unresolved', 'message': str(err)}
        ) from err


def file_choice_document(
    body: VideoChoiceBody, inputs: choice_rules.ChoiceInputs
) -> dict[str, Any]:
    """The ``requested_choice`` document of one file: the library's choice narrowed to the file's stages.

    Raises:
        RequestRejectedError: 422 ``processing_invalid``: the file's choice breaks the rules (an unknown stage or
            class, a model that is not installed, ...), turns on a stage the library has off
            (``stage_not_in_choice``), or states a detector, classes, interval or stills the library's differ from
            (``file_choice_widens``).
    """
    try:
        asked = processing_store.proposed_video_choice(
            body, faces_allowed=inputs.faces_allowed, facts=inputs.facts
        )
        narrowed = narrow_video(
            inputs.library,
            {stage: asked.runs(stage) for stage in VIDEO_STAGES},
            faces_allowed=inputs.faces_allowed,
        )
    except ChoiceError as err:
        raise processing_store.refused(err, family=processing_words.VIDEO) from err
    detect = narrowed.runs('detect')
    for name in _OTHER_FIELDS:
        if name not in body.model_fields_set:
            continue
        if name in {'detector', 'classes'} and not detect:
            continue
        stated = getattr(asked, name)
        if name == 'detector':
            stated = stated or inputs.facts.default_detector
        kept = getattr(narrowed, name)
        if name == 'detector':
            kept = kept or inputs.facts.default_detector
        if stated != kept:
            raise rejection(
                422,
                'processing_invalid',
                f'A file cannot change {name.replace("_", " ")} of its library at upload; '
                'analyze the video again to ask for that.',
                reason=WIDENS,
            )
    return stored_video_form(narrowed)


async def requested_documents(
    project: uuid.UUID, bodies: Sequence[VideoChoiceBody | None]
) -> list[dict[str, Any] | None]:
    """One ``requested_choice`` document per file (``None``: it follows the library's); the library's choice and the
    server's facts are read once, and only when some file has a choice of its own."""
    if all(body is None for body in bodies):
        return [None] * len(bodies)
    async with async_session_factory()() as session, project_tx(session, project):
        inputs = await choice_inputs_or_refuse(session, project)
    return [None if body is None else file_choice_document(body, inputs) for body in bodies]
