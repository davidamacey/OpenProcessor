"""``What is this?``: the vision model of the person's own server says what the main plant, animal or
landmark of one photo is, and the answer is shown once and never kept.

``start_lookup`` checks that the photo is one the person can see and that the active endpoint runs on this host
(:func:`~src.services.labeling.vlm_url_policy.on_this_host`; a picture never goes to another machine), then
queues the job ``library_lookup`` on the interactive queue. The job checks both again, reads the preview the
viewer shows, asks the fixed question of RQ12 (``docs/research/lookup_eval.md``) and returns the answer as its
result; the reaper clears that result within the hour (``retention.SHORT_RESULT_KINDS``). The answer is in no
claim, no search copy, no sidecar, no export, no event payload, no exception message and no log line: the
only lines written about a look-up name the job and how it ended. ``lookup_answer`` reads the result back.

The result is ``{answer, model_label}``: both set is an answer, both null means the endpoint was not on this
host when the job ran, and a label with no answer means the model gave none.
"""

from __future__ import annotations

import asyncio
import io
import uuid
from typing import TYPE_CHECKING, Any, Final, cast

from PIL import Image

from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.repos import jobs as jobs_repo, library_photo_reads as photo_reads
from src.db.session import async_session_factory, project_tx
from src.domain import derived_keys, job_states
from src.domain.understand_words import WORDS
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_understand import LOOKUP_ANSWER_MAX, LookUpAnswer, LookUpState
from src.services.curation.derived_files import derived_bytes, rendition_store_key
from src.services.curation.image_serving import derived_photo, find_photo
from src.services.jobs import service as jobs_service
from src.services.jobs.bound import bound_job_project
from src.services.labeling import vlm_catalog, vlm_endpoints
from src.services.labeling.vlm_labeler_lookup import LOOKUP_QUESTION, LOOKUP_SYSTEM, answer_of
from src.services.library import exclusion_filters, settings
from src.services.library.memories.labeler import active_labeler
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.labeling.vlm_labeler import VlmLabeler
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

JOB_KIND: Final = 'library_lookup'
QUEUE_WAIT_EXCEEDED: Final = 'queue_wait_exceeded'
"""The ``error_code`` of a job that waited past its kind's ``max_queue_wait_s``: both slots of the
interactive worker were busy."""
PREVIEW_LONG_SIDE: Final = 1024
"""The long side of the picture sent, the size ``docs/research/lookup_eval.md`` measured the model at."""
PREVIEW_QUALITY: Final = 85


def served(language: str) -> Mapping[str, str]:
    """The look-up's sentences in ``language`` (English for a language with no file)."""
    return cast('Mapping[str, str]', (WORDS.get(language) or WORDS['en'])['lookup'])


async def _served_words(session: AsyncSession, project: uuid.UUID) -> Mapping[str, str]:
    async with project_tx(session, project):
        values = await settings.read_values(session, project)
    return served(values.language)


async def _require_visible(session: AsyncSession, project: uuid.UUID, image_id: str) -> int:
    """The photo's key when the person can see it.

    Raises:
        RequestRejectedError: 404 for an id this library does not hold, a trashed photo or one a hide
            rule leaves out.
    """
    found = await find_photo(session, project, image_id)
    async with project_tx(session, project):
        base = await photo_reads.photo_base(session, project, found.photo_key)
        kept = await exclusion_filters.visible_photo_keys(session, project, [found.photo_key])
    if base is None or base['trashed_at'] is not None or not kept:
        raise RequestRejectedError(status_code=404, detail=f'image not found: {image_id}')
    return found.photo_key


async def _local_labeler() -> tuple[VlmLabeler | None, bool]:
    """The project's active labeler, and whether it runs on this host (never for ``None``). The
    locality is computed fresh, not from the listing cache."""
    labeler = await active_labeler()
    if labeler is None:
        return None, False
    return labeler, await settings.labeler_on_this_host(labeler)


def _model_label() -> str | None:
    """The catalogue name of the model the active endpoint runs, else the model's own id."""
    endpoint = vlm_endpoints.active_vlm_endpoint()
    if endpoint is None:
        return None
    entry = vlm_catalog.catalog_entry(
        endpoint.body.catalog_id
    ) or vlm_catalog.catalog_entry_for_root(endpoint.model_id)
    return entry.hf_repo if entry is not None else endpoint.model_id


async def start_lookup(session: AsyncSession, project: uuid.UUID, image_id: str) -> JobRefWire:
    """Queue the look-up of one photo.

    Raises:
        RequestRejectedError: 404 for a photo the person cannot see; 409 ``vlm_not_configured`` with no
            active endpoint and 409 ``vlm_external_not_acknowledged`` when it is not on this host (both with the
            served sentence); 409 ``job_busy`` naming the running look-up of the same photo.
    """
    await _require_visible(session, project, image_id)
    words = await _served_words(session, project)
    labeler, on_host = await _local_labeler()
    if labeler is None:
        raise rejection(409, 'vlm_not_configured', words['unavailable'])
    if not on_host:
        raise rejection(409, 'vlm_external_not_acknowledged', words['refused'])
    started = await jobs_service.start_job(
        session, JOB_KIND, project, params={'image_id': image_id}, requested_by='api'
    )
    label = words['job_label']
    return JobRefWire(kind=JOB_KIND, kind_label=label, id=str(started.job.id), label=label)


def _state_of(row: jobs_repo.JobRow) -> tuple[LookUpState, str | None, str | None]:
    """``(state, answer, model_label)`` of a look-up job row."""
    if row.status in job_states.ACTIVE:
        return 'running', None, None
    result = row.result if isinstance(row.result, dict) else {}
    answer, label = result.get('answer'), result.get('model_label')
    if row.status == job_states.COMPLETED and isinstance(answer, str):
        return 'done', answer, label
    if row.status == job_states.COMPLETED and result and label is None:
        return 'unavailable', None, None
    return 'failed', None, label


async def lookup_answer(
    session: AsyncSession, project: uuid.UUID, image_id: str, job_id: str
) -> LookUpAnswer:
    """The state of a look-up and, when it is done, its answer.

    Raises:
        RequestRejectedError: 404 for a job that is not a look-up of this photo in this library.
    """
    words = await _served_words(session, project)
    try:
        wanted = uuid.UUID(job_id)
    except ValueError:
        raise jobs_service.rejection(404, 'job_not_found', f'no job {job_id}') from None
    async with project_tx(session, project):
        row = await session.run_sync(lambda sync: jobs_repo.get(sync, wanted, project))
    if row is None or row.kind != JOB_KIND or row.params.get('image_id') != image_id:
        raise jobs_service.rejection(404, 'job_not_found', f'no look-up {job_id} for this photo')
    state, answer, label = _state_of(row)
    sentence = {
        'running': words['caveat'],
        'done': words['caveat'],
        'unavailable': words['unavailable'],
        'failed': words['busy'] if row.error_code == QUEUE_WAIT_EXCEEDED else words['failed'],
    }[state]
    return LookUpAnswer(state=state, answer=answer, caveat=sentence, model_label=label)


def _fit_preview(stored: bytes) -> bytes:
    """``stored`` as a JPEG whose long side is at most :data:`PREVIEW_LONG_SIDE`, in proportion
    ([``Image.thumbnail``](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.thumbnail)
    never enlarges). Nothing is stored."""
    with Image.open(io.BytesIO(stored)) as source:
        picture = source.convert('RGB')
    picture.thumbnail((PREVIEW_LONG_SIDE, PREVIEW_LONG_SIDE))
    out = io.BytesIO()
    picture.save(out, 'JPEG', quality=PREVIEW_QUALITY)
    return out.getvalue()


async def _preview_jpeg(session: AsyncSession, project: uuid.UUID, image_id: str) -> bytes:
    """The preview the viewer shows (the largest thumbnail; written once by the engine on a miss), shrunk
    in memory to the long side the model was measured at."""
    photo = derived_photo(await find_photo(session, project, image_id))
    key = await rendition_store_key(photo, derived_keys.RENDITIONS[-1].long_side)
    stored = await asyncio.to_thread(derived_bytes, key)
    return await asyncio.to_thread(_fit_preview, stored)


async def run_lookup_job(ctx: JobContext) -> dict[str, Any]:
    """``library_lookup``: ask the model on this host what the photo shows. The result is the answer; no
    log line or error message holds it."""
    image_id = str(ctx.params['image_id'])
    async with bound_job_project(ctx) as project:
        labeler, on_host = await _local_labeler()
        label = _model_label()
        if labeler is None or not on_host or label is None:
            _log(ctx, 'unavailable')
            return {'answer': None, 'model_label': None}
        async with async_session_factory()() as session:
            await _require_visible(session, project, image_id)
            jpeg = await _preview_jpeg(session, project, image_id)
        reply = await labeler.look_up(jpeg, LOOKUP_SYSTEM, LOOKUP_QUESTION)
    if reply is None:
        _log(ctx, 'nothing')
        return {'answer': None, 'model_label': label}
    _log(ctx, 'done')
    return {'answer': answer_of(reply, LOOKUP_ANSWER_MAX), 'model_label': label}


def _log(ctx: JobContext, outcome: str) -> None:
    logger.info('library_lookup', job_id=str(ctx.job_id), outcome=outcome)
