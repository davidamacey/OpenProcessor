"""Curation router sub-module: text on an object (``{P}`` is ``/curation/projects/{project}``).

``GET {P}/identity_text/groups`` pages the one-text groups and ``GET {P}/identity_text/words`` serves
the words of the modes, the match kinds and the tiers. ``POST {P}/region_text/reread`` and
``POST {P}/region_text/vote`` start the jobs of the same names and ``GET {P}/region_text/runs``
lists their runs. The photos of a text open through the
crops list (``region_text``, ``same_text_as``); there is no route of their own. These are workspace
routes: the readings belong to workspace projects.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Header, HTTPException, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._common import RegionProfileDep, router
from src.routers.curation._cursor_params import cursor_refused
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_identity_text import (
    IdentityTextGroups,
    IdentityTextWords,
    RegionTextRereadRequest,
    RegionTextRuns,
    RegionTextVoteRequest,
)
from src.schemas.curation.library_organise import PageQuery
from src.services.curation import identity_text_groups, region_text_jobs
from src.services.curation.identity_text_words import identity_text_words
from src.services.curation.list_cursor import CursorError


TAG = 'Text on objects'
PageParams = Annotated[PageQuery, Query()]
IdempotencyKey = Annotated[
    str | None,
    Header(
        alias='Idempotency-Key', description='8-200 characters; a repeat answers the first job.'
    ),
]


@router.get('/identity_text/groups', response_model=IdentityTextGroups, tags=[TAG])
async def list_identity_text_groups(session: DbSessionDep, page: PageParams) -> IdentityTextGroups:
    """The groups of one folded text each, in folded-text order, holding readings of tier partial
    or confident. A group opens through the crops list with its representative's `same_text_as`.
    No group while the effective mode is `off`."""
    try:
        return await identity_text_groups.list_groups(
            session, current_project_id(), page.cursor, page.limit
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@router.get('/identity_text/words', response_model=IdentityTextWords, tags=[TAG])
async def get_identity_text_words() -> IdentityTextWords:
    """The label and help line of every mode, match kind and tier, and the two sentences of an
    empty text screen."""
    return identity_text_words()


@router.post('/region_text/reread', response_model=JobRefWire, status_code=202, tags=[TAG])
async def reread_region_text(
    session: DbSessionDep,
    body: RegionTextRereadRequest,
    _profile: RegionProfileDep,
    idempotency_key: IdempotencyKey = None,
) -> JobRefWire:
    """Read the text of the accepted stored boxes of the items the filter keeps, with the OCR reader
    of the active region profile, boxes a person or an import validated included. It writes only
    readings: a box, its state, its class and a reading a person typed are never changed, and no
    item goes back to the region worker. A box that exists only as a person's or an import's drawing
    is counted, not read. The run's counts say what it did. 409 `job_busy` while a re-read or a
    vote runs; 422 `identity_text_filter_refused` for a filter that names a text."""
    try:
        return await region_text_jobs.start_reread(
            session, current_project_id(), body.filter, idempotency_key
        )
    except region_text_jobs.RereadRefusedError as exc:
        raise HTTPException(
            status_code=422, detail={'error': exc.code, 'message': str(exc)}
        ) from exc


@router.post('/region_text/vote', response_model=JobRefWire, status_code=202, tags=[TAG])
async def vote_region_text(
    session: DbSessionDep,
    body: RegionTextVoteRequest,
    _profile: RegionProfileDep,
    idempotency_key: IdempotencyKey = None,
) -> JobRefWire:
    """Vote again over the photos of one object, by the method and basis of the active region
    profile (the method `off` writes nothing). A reading a person typed decides its group. 409
    `job_busy` while a re-read or a vote runs; 422 `vote_filter_unsupported` for a filter."""
    try:
        return await region_text_jobs.start_vote(
            session, current_project_id(), body.filter, idempotency_key
        )
    except region_text_jobs.RereadRefusedError as exc:
        raise HTTPException(
            status_code=422, detail={'error': exc.code, 'message': str(exc)}
        ) from exc


@router.get('/region_text/runs', response_model=RegionTextRuns, tags=[TAG])
async def list_region_text_runs(
    session: DbSessionDep, page: PageParams, _profile: RegionProfileDep
) -> RegionTextRuns:
    """The re-read, vote and region-pass runs, newest first, with their counts. Codes and counts
    only; no reading."""
    try:
        return await region_text_jobs.runs_page(
            session, current_project_id(), page.cursor, page.limit
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc
