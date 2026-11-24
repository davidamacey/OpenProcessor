"""Curation router sub-module: text on an object (``{P}`` is ``/curation/projects/{project}``).

``GET {P}/identity_text/groups`` pages the one-text groups and ``GET {P}/identity_text/words`` serves
the words of the modes, the match kinds and the tiers. The photos of a text open through the
crops list (``region_text``, ``same_text_as``); there is no route of their own. These are workspace
routes: the readings belong to workspace projects.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.routers.curation._cursor_params import cursor_refused
from src.schemas.curation.library_identity_text import IdentityTextGroups, IdentityTextWords
from src.schemas.curation.library_organise import PageQuery
from src.services.curation import identity_text_groups
from src.services.curation.identity_text_words import identity_text_words
from src.services.curation.list_cursor import CursorError


TAG = 'Text on objects'
PageParams = Annotated[PageQuery, Query()]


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
