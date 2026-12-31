"""Storing one memory: the entity, the generator's rows and the member edges, in one transaction.

A new memory is a machine entity of kind ``memory`` in the state ``suggested`` titled by the winning title
source; a rebuild keeps the entity (so a person's claims stay folded over the new base), rewrites the
details, chapters, member details and the generator's edges, and refolds the entity so its cover follows
the new ``cover`` row. A rebuild renames nothing a person named (their title is a claim over the
base) but keeps the base title true: a title the generator wrote from facts that changed (the years of
an on-this-day memory) is rewritten, while a hosted model's title is kept as first given so a rebuild
does not make it flip. A photo a person took out stays out: the pool never held it, and a human
``member_removed`` claim beats a machine edge when the pair is folded.

Locks follow the storage design: the entity (rank 4), then the photos (rank 5).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.db.repos import graph_relations, graph_trigger_reads, library_memory_writes as writes
from src.db.repos.entities import lock_entities
from src.db.repos.gallery_state import (
    create_machine_entities,
    store_entity_states,
    store_memberships,
)
from src.db.repos.photo_locks import lock_photos
from src.db.repos.results import ResultWrite, upsert_results
from src.db.session import async_session_factory, project_tx
from src.domain.graph_model import Relation
from src.services.library.memories.candidate_types import ENTITY_KINDS


ABOUT = 'about'

if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.memory_selection import Pick, Selection
    from src.services.library.memories.about import Subject
    from src.services.library.memories.candidates import Candidate


@dataclass(frozen=True)
class MemoryPlan:
    """Everything a memory is made of, decided before anything is written."""

    candidate: Candidate
    title: str
    title_source: str
    subtitle: str | None
    mood: str
    score: float
    selection: Selection
    chapter_titles: tuple[str, ...]
    reasons: tuple[tuple[str, str], ...]
    chapter_captions: tuple[str | None, ...] = ()
    """One caption per chapter title; none given (a memory made from a person's words) means no captions."""
    stage: str = 'ready'
    """``draft`` or ``ready`` (:func:`src.domain.memory_stage.stage_of`)."""
    ready_at: dt.datetime | None = None
    """When the memory first became ready; ``None`` leaves a stored value alone (the generator never clears it)."""
    built_at: dt.datetime | None = None
    """The instant of this write; ``None`` leaves a stored value alone."""
    score_terms: Mapping[str, float] | None = None
    """The named terms of ``score`` as they were at build time (the ones that depend on the day too); ``None``
    leaves a stored value alone (a memory made from a person's words has no score of the build)."""
    about: tuple[Subject, ...] = ()
    """What the memory is about (:mod:`~src.services.library.memories.about`): its ``about`` relations."""
    reason_terms: Mapping[str, float] = field(default_factory=dict)
    """The graph terms that lifted the memory's event over the standout bar, with their values."""
    new_hosted_title: bool = False
    """A hosted model gave ``title`` in this build (it is not the stored one handed through)."""


def refreshed_title(plan: MemoryPlan) -> str | None:
    """The base title a rebuild writes over the stored one; ``None`` keeps it (a hosted model's, given before)."""
    return None if plan.title_source == 'vlm' and not plan.new_hosted_title else plan.title


def _items(pairs: tuple[tuple[str, str], ...]) -> list[dict[str, str]]:
    return [{'label': label, 'value': value} for label, value in pairs]


def _details(
    plan: MemoryPlan, key: int, analyser_id: int, version: str, event_key: int | None
) -> dict[str, Any]:
    c = plan.candidate
    lifecycle: dict[str, Any] = {'stage': plan.stage, 'n_new_photos': 0}
    if plan.ready_at is not None:
        lifecycle['ready_at'] = plan.ready_at
    if plan.built_at is not None:
        lifecycle['built_at'] = plan.built_at
    if plan.score_terms is not None:
        lifecycle['score_terms'] = dict(plan.score_terms)
    return {
        **lifecycle,
        'entity_key': key,
        'kind': c.kind,
        'period_start': c.period_start,
        'period_end': c.period_end,
        'score': plan.score,
        'mood': plan.mood,
        'title_source': plan.title_source,
        'subtitle': plan.subtitle,
        'reasons': {
            'subject': c.subject,
            'items': _items(plan.reasons),
            **({'terms': dict(plan.reason_terms)} if plan.reason_terms else {}),
        },
        'event_entity_key': event_key,
        'generator_version': version,
        'analyser_id': analyser_id,
    }


def chapter_rows(plan: MemoryPlan, key: int) -> list[dict[str, Any]]:
    """The ``memory_chapters`` rows of the plan: each chapter's title and its caption (none when the plan
    holds fewer captions than chapters)."""
    return [
        {
            'entity_key': key,
            'idx': i,
            'title': t,
            'caption': plan.chapter_captions[i] if i < len(plan.chapter_captions) else None,
        }
        for i, t in enumerate(plan.chapter_titles)
    ]


def _member_row(key: int, pick: Pick) -> dict[str, Any]:
    return {
        'entity_key': key,
        'photo_key': pick.shot.photo_key,
        'chapter_idx': pick.chapter,
        'position': pick.position,
        'role': pick.role,
        'caption': None,
        'reasons': _items(tuple((r.label, r.value) for r in pick.reasons)),
    }


async def _edges(
    session: AsyncSession, project: uuid.UUID, key: int, analyser_id: int, wanted: set[int]
) -> list[tuple[int, int]]:
    """Make the generator's edges of the memory exactly ``wanted``; the (entity, photo) pairs to refold."""
    stored = await writes.edge_photos(session, key)
    touched = {p for p, a in stored if a != analyser_id or p not in wanted}
    here = {p for p, a in stored if a == analyser_id}
    await writes.delete_edges_except(session, key, analyser_id, wanted)
    add = sorted(wanted - here)
    if add:
        await upsert_results(
            session,
            project,
            [
                ResultWrite(
                    'entity_edges',
                    [
                        {
                            'entity_key': key,
                            'subject_kind': 'photo',
                            'subject_key': p,
                            'analyser_id': analyser_id,
                            'weight': None,
                        }
                        for p in add
                    ],
                )
            ],
        )
    return [(key, p) for p in sorted(touched | set(add))]


async def write_about(
    session: AsyncSession,
    project: uuid.UUID,
    key: int,
    analyser_id: int,
    built_on: dt.date,
    subjects: tuple[Subject, ...],
) -> None:
    """Make the ``about`` rows of the memory exactly ``subjects``: the stored ones are read in one statement and the
    diff is written through the one relation writer. A subject erased meanwhile is left out (the subjects are
    locked first, in key order)."""
    stored = [
        (r.memory_key, r.subject_key)
        for r in await graph_trigger_reads.about_of_memories(session, project, [key])
    ]
    held = set(await lock_entities(session, [s.entity_key for s in subjects]))
    wanted = [
        Relation(key, ABOUT, s.entity_key, s.weight) for s in subjects if s.entity_key in held
    ]
    await graph_relations.write_diff(session, project, ABOUT, analyser_id, built_on, wanted, stored)


async def write_memory(
    project: uuid.UUID,
    plan: MemoryPlan,
    existing: int | None,
    analyser_id: int,
    version: str,
) -> int:
    """Write the memory (a new entity when ``existing`` is ``None``) in one transaction; its entity key."""
    async with async_session_factory()() as session, project_tx(session, project):
        if existing is None:
            (ref,) = await create_machine_entities(
                session,
                project,
                'memory',
                [(plan.title, {'analyser_id': analyser_id, 'state': 'suggested'})],
            )
            key = ref.entity_key
        else:
            key = existing
        cand = plan.candidate
        named = cand.entity_key if cand.kind in ENTITY_KINDS else None
        locked = await lock_entities(session, [key] if named is None else [key, named])
        if existing is not None and (title := refreshed_title(plan)) is not None:
            await writes.rename_machines(session, {key: title})
        held = set(await lock_photos(session, [p.shot.photo_key for p in plan.selection.picks]))
        picks = [p for p in plan.selection.picks if p.shot.photo_key in held]
        await writes.write_details(
            session,
            project,
            [_details(plan, key, analyser_id, version, named if named in locked else None)],
        )
        await writes.replace_chapters(
            session,
            project,
            [key],
            chapter_rows(plan, key),
        )
        await writes.replace_members(session, project, [key], [_member_row(key, p) for p in picks])
        pairs = await _edges(session, project, key, analyser_id, {p.shot.photo_key for p in picks})
        await store_memberships(session, project, pairs)
        if existing is not None or plan.about:
            built = (plan.built_at or dt.datetime.now(dt.UTC)).date()
            await write_about(session, project, key, analyser_id, built, plan.about)
        await store_entity_states(session, project, [key])
    return key
