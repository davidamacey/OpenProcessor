"""The home the events are cut with, and which one they were last cut with.

The places stage finds the residences and the events job cuts events and trips with them (``knowledge_graph_plan.md``
section 7.2). A full events build records the fingerprint of the stored home model it started with; the next graph
build compares the home it just wrote with that record, so a re-cut the events job could not start (it was busy) or
did not finish is asked for again until it has happened. The record is a machine key of the library settings row
(``home_model_cut``): it never moves the settings revision.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Final

from src.db.repos import graph_entities, library_events as events_repo, settings as settings_repo
from src.domain.graph_model import HomeModel
from src.domain.graph_places import HOME, PlaceFact, home_model as home_model_of
from src.domain.place_keys import parse_place_key
from src.services.library import settings as library_settings


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

CUT_KEY: Final = 'home_model_cut'
NO_HOME: Final = HomeModel((), None, None).fingerprint()
"""The fingerprint of a library with no residence: what a library never cut with a home has been cut with."""
BY: Final = 'graph build'


def _home_place_key(setting: str | None, homes: Sequence[PlaceFact]) -> str | None:
    """The place key home is in: the person's ``home_place``, else the gazetteer place of the residence that
    started last."""
    if setting is not None:
        return setting
    residences = sorted(
        (p for p in homes if p.kind == HOME and p.within is not None),
        key=lambda p: p.active_from or dt.date.min,
    )
    return residences[-1].within if residences else None


async def _home_country(
    session: AsyncSession, setting: str | None, homes: Sequence[PlaceFact]
) -> str | None:
    """The country of home. A place key of a country or region names it; a town's key does not, so the town's
    country is read from the data set (``None`` for a town the data set lacks)."""
    key = _home_place_key(setting, homes)
    if key is None:
        return None
    parsed = parse_place_key(key)
    if parsed.level != 'locality':
        return parsed.country
    return await events_repo.town_country(session, parsed.geonames_id or 0)


async def home_model(session: AsyncSession, project: uuid.UUID, policy: str) -> HomeModel | None:
    """The home the events are cut with: the residences the graph's places stage stored (a human ``home_place``
    already won there), the library's time zone and the home country. ``None`` under ``drop``: no position is
    kept, so no event is away. While the graph holds no residence the model has none, so only the camera's clock
    can say an event is away; the places stage finds the residences, and the events are cut again when they change
    (:mod:`~src.services.library.graph.home_cut`)."""
    if policy == 'drop':
        return None
    values = await library_settings.read_values(session, project)
    homes = [s.fact for s in await graph_entities.frequent_places(session, project)]
    return home_model_of(
        homes, values.time_zone, await _home_country(session, values.home_place, homes)
    )


async def stored_fingerprint(session: AsyncSession, project: uuid.UUID) -> str:
    """The fingerprint of the home model the graph holds now (the homes of ``place_details``)."""
    stored = await graph_entities.frequent_places(session, project)
    return home_model_of((s.fact for s in stored), None, None).fingerprint()


async def cut_fingerprint(session: AsyncSession, project: uuid.UUID) -> str:
    """The fingerprint of the home the events were last cut with; :data:`NO_HOME` when they never were."""
    return (await library_settings.read_values(session, project)).home_model_cut or NO_HOME


async def record_cut(session: AsyncSession, project: uuid.UUID, fingerprint: str) -> None:
    """Remember the home a full events build was cut with."""
    await settings_repo.merge_library_keys(session, project, {CUT_KEY: fingerprint}, by=BY)
