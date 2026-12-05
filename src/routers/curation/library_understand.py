"""Curation router sub-module: understanding what a person types (the understood sentence, the
question, the look-up).

``GET {L}/search/understand`` splits a typed sentence into chips and leftover words by rules and
database reads only (no model, no job); ``POST {L}/search/ask`` reads a question by the same rules as a
job, and ``POST {L}/photos/{image_id}/lookup`` asks the vision model about one photo; each has its read.
Each is a thin adapter over one service function; the paths are literal beside ``{L}/search``, so each
resolves to its own handler.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_understand import (
    AskAnswer,
    AskRequest,
    LookUpAnswer,
    UnderstandQuery,
    Understood,
)
from src.services.library import ask, lookup, understand
from src.services.library.scope import require_library


_LIBRARY = [Depends(require_library)]


@router.get(
    '/library/search/understand',
    response_model=Understood,
    tags=['Library search'],
    dependencies=_LIBRARY,
)
async def get_library_understand(
    session: DbSessionDep, q: Annotated[UnderstandQuery, Query()]
) -> Understood:
    """A typed sentence as the chips it names (people, places, dates, cameras, albums, keywords,
    objects, meanings) and the words left for the search. Person, place, date, camera and album chips are
    applied: their terms are in `filter` and their words are not in `query`. Keyword, object and meaning
    chips are offered (`applied` false) and rank through `query`; `apply` turns an offered chip into a
    filter, `drop` removes chips (their words return), `pick` chooses an alternative. The photos are
    `GET .../library/search` with the served `query` as `q` and the served `filter`."""
    return await understand.understand(session, current_project_id(), q)


@router.post(
    '/library/search/ask',
    response_model=JobRefWire,
    tags=['Library search'],
    dependencies=_LIBRARY,
)
async def start_library_ask(body: AskRequest, session: DbSessionDep) -> JobRefWire:
    """Read a question in the person's own words as the chips of the search: the job `library_search_ask` on
    the interactive queue, answered in well under a second. No model is asked: the question is read by rules
    against what the library holds (people, places, albums, keywords, objects, cameras, dates, meanings) plus
    the question's own words for favorites, a quoted phrase read in the picture, videos and a color of the
    photo. With the library setting `questions` `off` the answer's state is `off` and nothing is read."""
    return await ask.start_ask(session, current_project_id(), body)


@router.get(
    '/library/search/ask/{job_id}',
    response_model=AskAnswer,
    tags=['Library search'],
    dependencies=_LIBRARY,
)
async def get_library_ask(job_id: str, session: DbSessionDep) -> AskAnswer:
    """The state of a question and, when `done`, its `understood`: the chips, the words the search ranks by
    (`query`, without the words that only frame a question) and the merged `filter`; the photos are `GET
    .../library/search` with that `query` as `q` and that `filter`. Every chip holds words of the question
    and a served filter term; `model_label` is null (no model reads a question). The answer is kept for an
    hour at most; after that the state is `failed`. 404 for a job that is not a question of this library."""
    return await ask.ask_answer(session, current_project_id(), job_id)


@router.post(
    '/library/photos/{image_id}/lookup',
    response_model=JobRefWire,
    tags=['Library'],
    dependencies=_LIBRARY,
)
async def start_photo_lookup(image_id: str, session: DbSessionDep) -> JobRefWire:
    """Ask the vision model of this computer what the main plant, animal or landmark of the photo is: the job
    `library_lookup`, one picture and one fixed question, answered in a few seconds and never stored. 404
    for a photo the person cannot see (unknown, trashed or under a hide rule); 409 `vlm_not_configured`
    with no active model and 409 `vlm_external_not_acknowledged` when the active model does not run on
    this computer (no picture is sent, the `message` is a served sentence); 409 `job_busy` with the
    `active_job_id` of the look-up already running for this photo."""
    return await lookup.start_lookup(session, current_project_id(), image_id)


@router.get(
    '/library/photos/{image_id}/lookup/{job_id}',
    response_model=LookUpAnswer,
    tags=['Library'],
    dependencies=_LIBRARY,
)
async def get_photo_lookup(image_id: str, job_id: str, session: DbSessionDep) -> LookUpAnswer:
    """The state of a look-up and, when `done`, its `answer` (at most 400 characters; "not sure" when the
    model was not) with the served `caveat` and the name of the model that wrote it. The answer is kept for
    an hour at most; after that the state is `failed`. 404 for a job that is not a look-up of this photo."""
    return await lookup.lookup_answer(session, current_project_id(), image_id, job_id)


__all__ = ['router']
