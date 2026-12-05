"""The stages ``presence`` and ``copresence`` of the graph build (``knowledge_graph_plan.md`` section 7.5).

``presence`` writes ``present_at`` (person to event) event chunk by event chunk: a chunk is read by keyset
(``graph_reads.presence_chunk``, G1), turned into the wanted rows by :mod:`src.domain.graph_people`, and diffed against
the rows those events supported (``graph_relations.touched_by_events``, G4) in the chunk's own transaction.

``copresence`` writes ``with`` (person to person, both directions). The weights decay with the day, so every pair is
computed again from all the events, then written in one diff: the symmetric writer takes both directions of a pair
in one call, so the rows of one relation cannot be split by source key.

Neither stage writes a row for a person under a ``block`` or ``hide`` rule (``ctx.excluded``); a person under a
``show_less`` rule counts less toward co-presence.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.db.queries.library_filter.exclusions import rules_of
from src.db.repos import graph_reads, graph_relations
from src.db.session import async_session_factory, project_tx
from src.domain.graph_model import StageResult
from src.domain.graph_people import PRESENT_AT, WITH, CoPresence, events_presence, present_relations
from src.domain.library_visibility import PERSON_RULE, SHOW_LESS
from src.services.library import query
from src.services.library.memories.profile import load_profile


if TYPE_CHECKING:
    import uuid
    from collections.abc import AsyncIterator

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.graph_people import EventPresence
    from src.services.library.graph.stages import StageContext

PRESENCE_VERSION: Final = '1'
COPRESENCE_VERSION: Final = '1'
CHUNK: Final = 2_000
"""Events per read and per transaction of ``presence``."""
STORED_PAGE: Final = 5_000
"""Source keys per page when ``copresence`` reads the stored ``with`` rows."""


async def show_less_persons(session: AsyncSession, project: uuid.UUID) -> frozenset[int]:
    """The ``entity_key`` of every person under an enabled ``show_less`` rule (the live end of the merge chain);
    ``session`` is not inside ``project_tx``."""
    async with project_tx(session, project):
        scope = await query.library_scope(session, project, positions=False)
    return frozenset(
        rule.person_key
        for rule in rules_of(scope)
        if rule.subject_kind == PERSON_RULE
        and rule.level == SHOW_LESS
        and rule.person_key is not None
    )


async def _chunks(
    ctx: StageContext, min_photos: int
) -> AsyncIterator[tuple[AsyncSession, list[EventPresence]]]:
    """The presence of the library's events, :data:`CHUNK` events at a time, each inside an open project transaction
    that commits when the caller asks for the next chunk. Stops between chunks when the job is cancelled."""
    after = 0
    while not ctx.cancelled():
        async with async_session_factory()() as session, project_tx(session, ctx.project):
            rows = await graph_reads.presence_chunk(session, ctx.project, after, CHUNK)
            events = events_presence(rows, min_photos=min_photos, excluded=ctx.excluded)
            yield session, events
        if len(events) < CHUNK:
            return
        after = events[-1].event_key


async def _min_photos(ctx: StageContext) -> int:
    async with async_session_factory()() as session, project_tx(session, ctx.project):
        return (await load_profile(session, ctx.project)).standout.people_min_photos


async def presence(ctx: StageContext) -> StageResult:
    """``present_at``: every person with an owning face in enough of an event's shown photos."""
    written = deleted = unchanged = 0
    async for session, events in _chunks(ctx, await _min_photos(ctx)):
        keys = [e.event_key for e in events]
        result = await graph_relations.write_diff(
            session,
            ctx.project,
            PRESENT_AT,
            ctx.analyser_id,
            ctx.today,
            [row for e in events for row in present_relations(e)],
            await graph_relations.touched_by_events(session, PRESENT_AT, keys),
        )
        written += result.written
        deleted += result.deleted
        unchanged += result.unchanged
    return StageResult(written, deleted, unchanged)


async def _stored_pairs(session: AsyncSession, project: uuid.UUID) -> list[tuple[int, int]]:
    stored: list[tuple[int, int]] = []
    after = 0
    while page := await graph_relations.stored_chunk(session, project, WITH, after, STORED_PAGE):
        stored.extend(page)
        after = page[-1][0]
    return stored


async def copresence(ctx: StageContext) -> StageResult:
    """``with``: how much two persons were together, decayed to the library's day."""
    profile = ctx.profile
    async with async_session_factory()() as session:
        show_less = await show_less_persons(session, ctx.project)
    co = CoPresence(
        today=ctx.today,
        half_life_days=profile.half_life_days,
        together_bonus=profile.together_bonus,
        show_less=show_less,
    )
    async for _session, events in _chunks(ctx, await _min_photos(ctx)):
        for event in events:
            co.add(event)
    if ctx.cancelled():
        return StageResult(0, 0, 0)
    async with async_session_factory()() as session, project_tx(session, ctx.project):
        return await graph_relations.write_diff(
            session,
            ctx.project,
            WITH,
            ctx.analyser_id,
            ctx.today,
            co.relations(),
            await _stored_pairs(session, ctx.project),
        )
