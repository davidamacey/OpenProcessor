"""Which home the events were last cut with.

The places stage finds the residences and the events job cuts events and trips with them (``knowledge_graph_plan.md``
section 7.2). A full events build records the fingerprint of the stored home model it started with; the next graph
build compares the home it just wrote with that record, so a re-cut the events job could not start (it was busy) or
did not finish is asked for again until it has happened. The record is a machine key of the library settings row
(``home_model_cut``): it never moves the settings revision.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.db.repos import graph_entities, settings as settings_repo
from src.domain.graph_model import HomeModel
from src.domain.graph_places import home_model
from src.services.library import settings as library_settings


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

CUT_KEY: Final = 'home_model_cut'
NO_HOME: Final = HomeModel((), None, None).fingerprint()
"""The fingerprint of a library with no residence: what a library never cut with a home has been cut with."""
BY: Final = 'graph build'


async def stored_fingerprint(session: AsyncSession, project: uuid.UUID) -> str:
    """The fingerprint of the home model the graph holds now (the homes of ``place_details``)."""
    stored = await graph_entities.frequent_places(session, project)
    return home_model((s.fact for s in stored), None, None).fingerprint()


async def cut_fingerprint(session: AsyncSession, project: uuid.UUID) -> str:
    """The fingerprint of the home the events were last cut with; :data:`NO_HOME` when they never were."""
    return (await library_settings.read_values(session, project)).home_model_cut or NO_HOME


async def record_cut(session: AsyncSession, project: uuid.UUID, fingerprint: str) -> None:
    """Remember the home a full events build was cut with."""
    await settings_repo.merge_library_keys(session, project, {CUT_KEY: fingerprint}, by=BY)
