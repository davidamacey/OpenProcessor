"""A question in the person's own words, read into the chips of the library search, with no model.

``start_ask`` queues the job ``library_search_ask`` on the interactive queue. The job reads the library's
``questions`` setting when it runs: ``off`` answers ``off`` and reads nothing; otherwise the question is read
by rules against what the library holds (:func:`src.services.library.understand.understand_question`: the
question words file, then the sentence parser over the people, places, albums, keywords, objects, cameras,
dates and meanings of the library), and the answer is the ``Understood`` the search takes. No model is asked
and no request leaves the server. The result holds names of the library, so the reaper clears it within the
hour (``retention.SHORT_RESULT_KINDS``); the only line written about a question names the job and how it
ended, never the question. ``ask_answer`` reads the result back.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, Final, cast

from src.core.logging import get_logger
from src.db.repos import jobs as jobs_repo
from src.db.session import async_session_factory, project_tx
from src.domain import job_states
from src.domain.understand_words import WORDS
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_understand import AskAnswer, AskRequest, AskState, Understood
from src.services.jobs import service as jobs_service
from src.services.jobs.bound import bound_job_project
from src.services.library import settings, understand


if TYPE_CHECKING:
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

JOB_KIND: Final = 'library_search_ask'
QUEUE_WAIT_EXCEEDED: Final = 'queue_wait_exceeded'
"""The ``error_code`` of a job that waited past its kind's ``max_queue_wait_s``."""
OFF: Final = 'off'


def served(language: str) -> Mapping[str, str]:
    """The question's sentences in ``language`` (English for a language with no file)."""
    return cast('Mapping[str, str]', (WORDS.get(language) or WORDS['en'])['ask'])


async def _values(session: AsyncSession, project: uuid.UUID) -> settings.LibraryValues:
    async with project_tx(session, project):
        return await settings.read_values(session, project)


async def start_ask(session: AsyncSession, project: uuid.UUID, body: AskRequest) -> JobRefWire:
    """Queue the reading of one question; the job decides by the setting it finds when it runs."""
    words = served((await _values(session, project)).language)
    started = await jobs_service.start_job(
        session, JOB_KIND, project, params={'question': body.question}, requested_by='api'
    )
    label = words['job_label']
    return JobRefWire(kind=JOB_KIND, kind_label=label, id=str(started.job.id), label=label)


def _state_of(row: jobs_repo.JobRow) -> tuple[AskState, Understood | None]:
    """``(state, understood)`` of a question job row."""
    if row.status in job_states.ACTIVE:
        return 'running', None
    result = row.result if isinstance(row.result, dict) else {}
    if row.status == job_states.COMPLETED and result.get('state') == OFF:
        return 'off', None
    found = result.get('understood')
    if row.status == job_states.COMPLETED and isinstance(found, dict):
        return 'done', Understood.model_validate(found)
    return 'failed', None


async def ask_answer(session: AsyncSession, project: uuid.UUID, job_id: str) -> AskAnswer:
    """The state of a question and, when it is done, its chips.

    Raises:
        RequestRejectedError: 404 for a job that is not a question of this library.
    """
    words = served((await _values(session, project)).language)
    wanted = parse_dashed(job_id)
    if wanted is None:
        raise jobs_service.rejection(404, 'job_not_found', f'no job {job_id}')
    async with project_tx(session, project):
        row = await session.run_sync(lambda sync: jobs_repo.get(sync, wanted, project))
    if row is None or row.kind != JOB_KIND:
        raise jobs_service.rejection(404, 'job_not_found', f'no question {job_id}')
    state, understood = _state_of(row)
    sentence = {
        'running': words['job_label'],
        'done': words['done'],
        'off': words['off'],
        'failed': words['busy'] if row.error_code == QUEUE_WAIT_EXCEEDED else words['failed'],
    }[state]
    return AskAnswer(state=state, understood=understood, note=sentence, model_label=None)


async def run_ask_job(ctx: JobContext) -> dict[str, Any]:
    """``library_search_ask``: read the question by rules. The result is the ``Understood``; no log line or
    error message holds the question."""
    question = str(ctx.params['question'])
    async with bound_job_project(ctx) as project, async_session_factory()() as session:
        if (await _values(session, project)).questions == OFF:
            _log(ctx, OFF)
            return {'state': OFF}
        understood = await understand.understand_question(session, project, question)
    _log(ctx, 'done')
    return {'state': 'done', 'understood': understood.model_dump(mode='json')}


def _log(ctx: JobContext, outcome: str) -> None:
    logger.info(JOB_KIND, job_id=str(ctx.job_id), outcome=outcome)
