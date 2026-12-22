"""Theme memories: a meaning of kind ``theme`` ("snow", "beach") with enough stored matches, one memory for
each scope its ``trend_scopes`` name: ``generic`` (all its photos), ``person`` (a named person's photos of it,
at least :data:`~src.schemas.curation.memories_profile.CandidateMinimums.person` of them, the top
:data:`TOP_GROUPS`) and ``place`` (the same for a place).

The photos are the meaning's stored matches (``membership_state``, folded with a person's removals), read by
key; no vector is searched. The mood and the title row of a theme memory are the meaning's own ``mood`` and
``title_family`` (the builder reads them from the document).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.db.repos import library_place_reads, meaning_reads, theme_reads as reads
from src.domain.country_names import country_name
from src.services.library.meanings import document, status
from src.services.library.memories.candidate_types import BuildContext, Candidate, Scope, span_facts


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.meaning_set import MeaningEntry

TOP_GROUPS: Final = 20
"""The people (and the places) of one meaning that get a memory: the ones with most photos."""
THEME: Final = 'theme'


def _candidate(
    entry: MeaningEntry,
    group: reads.Group,
    *,
    scope: Scope | None,
    subject: str,
    extra: dict[str, object],
) -> Candidate:
    start, end = group.first_taken.date(), group.last_taken.date()
    return Candidate(
        THEME,
        subject,
        start,
        end,
        group.n,
        span_facts(start, end) | {'meaning': entry.name} | extra,
        entity_key=group.meaning_key,
        scope=scope,
    )


def _place_label(group: reads.Group, regions: dict[tuple[str, str], str], *, towns: bool) -> str:
    if towns and group.locality:
        return group.locality
    if group.country and group.admin1 and (group.country, group.admin1) in regions:
        return regions[(group.country, group.admin1)]
    return country_name(group.country or '')


async def theme_candidates(session: AsyncSession, ctx: BuildContext) -> list[Candidate]:
    """The theme memories the library's meanings allow. Meanings that are off, or a theme meaning with no
    ``trend_scopes``, make none."""
    loaded = await document.load_set()
    if loaded is None or not (await status.current(session, ctx.project, loaded)).on:
        return []
    stored = await meaning_reads.meaning_entities(session, ctx.project)
    entries = {
        m.name: m
        for m in loaded.body.meanings
        if m.kind == THEME and m.trend_scopes and m.name in stored and stored[m.name].active
    }
    keys = {name: stored[name].entity_key for name in entries}
    where, params, minimums = ctx.eligibility.where, ctx.eligibility.params, ctx.profile.minimums
    by_key = {key: entries[name] for name, key in keys.items()}
    out: list[Candidate] = []

    generic = [k for k, m in by_key.items() if 'generic' in m.trend_scopes]
    for group in await reads.generic_groups(session, ctx.project, generic, where, params):
        if group.n >= minimums.event:
            entry = by_key[group.meaning_key]
            out.append(
                _candidate(
                    entry, group, scope=None, subject=f'theme:{entry.name}:generic', extra={}
                )
            )

    wanted = [k for k, m in by_key.items() if 'person' in m.trend_scopes]
    for group in await reads.person_groups(
        session,
        ctx.project,
        wanted,
        where,
        params,
        min_photos=minimums.person,
        top=TOP_GROUPS,
    ):
        entry = by_key[group.meaning_key]
        out.append(
            _candidate(
                entry,
                group,
                scope=Scope('person', person_key=group.person_key),
                subject=f'theme:{entry.name}:person:{group.person_key}',
                extra={'person': group.person_name},
            )
        )

    wanted = [k for k, m in by_key.items() if ctx.names.places and 'place' in m.trend_scopes]
    places = await reads.place_groups(
        session, ctx.project, wanted, where, params, min_photos=minimums.person, top=TOP_GROUPS
    )
    regions = await library_place_reads.admin1_names(
        session,
        sorted(
            {
                (g.country, g.admin1)
                for g in places
                if g.country is not None and g.admin1 is not None
            }
        ),
    )
    for group in places:
        entry = by_key[group.meaning_key]
        out.append(
            _candidate(
                entry,
                group,
                scope=Scope('place', place=group.place),
                subject=f'theme:{entry.name}:place:{group.place}',
                extra={'place': _place_label(group, regions, towns=ctx.names.towns)},
            )
        )
    return out
