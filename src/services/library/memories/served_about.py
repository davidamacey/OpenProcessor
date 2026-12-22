"""What a memory says it is about and why it was made, served on the memory's page (``knowledge_graph_plan.md``
sections 8.3 and 12).

``about`` reads the ``about`` rows the build stored for the memory (G15), strongest subject first, and names each subject:
a person by its name, a group by its named members, an event or a trip by the title the events lists serve, a holiday or
a place by the name a machine gave it. A subject with no name to say (an unnamed person) is left out: a chip with no
words tells nothing. ``why`` is the sentence of the memory's kind, then one sentence for each graph term that lifted it
(the stored ``reasons.terms``), all from the language's template table.

A place, and the town in an event's title, are named only as the location policy allows
(:mod:`src.services.library.event_places`).

A memory about a person the library's rules keep out is never served (:func:`~.detail.get_memory` refuses it), so no
subject is checked again here. The session is inside ``project_tx``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.repos import calendar_matches as match_reads, graph_fact_reads, graph_trigger_reads
from src.domain.graph_served import ABOUT_KIND_OF_ENTITY, ABOUT_MAX
from src.domain.library_event_titles import event_title
from src.domain.memory_titles import join_list
from src.schemas.curation.library_create import MemoryAboutFact
from src.services.library import event_places


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.place_names import PlaceNames


async def about_facts(
    session: AsyncSession,
    project: uuid.UUID,
    memory_key: int,
    language: str,
    templates: Mapping[str, Any],
) -> list[MemoryAboutFact]:
    """The subjects the memory is about, each with its wire id and a label, strongest first (at most
    :data:`~src.domain.graph_served.ABOUT_MAX`)."""
    stored = sorted(
        await graph_trigger_reads.about_of_memories(session, project, [memory_key]),
        key=lambda a: (-a.weight, a.subject_key),
    )
    labels = {
        e.entity_key: e
        for e in await graph_fact_reads.entity_labels(
            session, project, [a.subject_key for a in stored][: graph_fact_reads.MAX_KEYS]
        )
        if e.kind in ABOUT_KIND_OF_ENTITY
    }
    names = await event_places.names_now(session, project)
    titles = await _event_titles(session, project, labels, language, names)
    members = await _group_names(session, project, labels)
    facts: list[MemoryAboutFact] = []
    for a in stored:
        entity = labels.get(a.subject_key)
        if entity is None:
            continue
        kind = ABOUT_KIND_OF_ENTITY[entity.kind]
        if kind == 'group':
            label = join_list(members.get(entity.entity_key, []), templates) or entity.name
        elif kind in ('event', 'trip'):
            label = titles.get(entity.entity_key)
        else:
            label = entity.name
        if kind == 'place' and not names.names(entity.place_key):
            continue
        if label:
            facts.append(
                MemoryAboutFact(
                    kind=kind,
                    id=str(entity.entity_id),
                    label=label,
                    place=entity.place_key if names.names(entity.place_key) else None,
                )
            )
    return facts[:ABOUT_MAX]


async def _event_titles(
    session: AsyncSession,
    project: uuid.UUID,
    labels: Mapping[int, graph_fact_reads.EntityLabel],
    language: str,
    names: PlaceNames,
) -> dict[int, str]:
    keys = [k for k, e in labels.items() if e.kind in ('event', 'trip')]
    rows = await match_reads.event_rows(session, project, keys)
    return {
        key: event_title(
            row.kind,
            row.start_local,
            row.end_local,
            row.place_label if names.event_labels else None,
            language,
        )
        for key, row in rows.items()
    }


async def _group_names(
    session: AsyncSession,
    project: uuid.UUID,
    labels: Mapping[int, graph_fact_reads.EntityLabel],
) -> dict[int, list[str]]:
    keys = [k for k, e in labels.items() if e.kind == 'social_group']
    named: dict[int, list[str]] = {}
    for m in await graph_fact_reads.group_members(session, project, keys):
        if m.name:
            named.setdefault(m.group_key, []).append(m.name)
    return named
