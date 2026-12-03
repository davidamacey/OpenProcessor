"""The meanings build: score every photo's stored frame vector against the phrases of the document and
write the matches as edges of the meaning entities (INTERFACE section 12, statements B1 to B5).

A run takes the photos the ``meanings`` ledger has not closed for the current analyser (statement B1,
:func:`src.db.repos.analysers.photos_needing`, 5,000 at a time, resumable: the work list is the ledger), or
the photos a request names. For each batch it reads the vectors (B2: by key, or by the frame stream when
the batch is a dense run of keys, as in a full rebuild) and the guard facts (B3), scores them with the
rule of :mod:`src.domain.meanings`, writes only the edges that differ (B4) and the keep-out rows of the
utility meanings that differ (B4b: a photo at or above a keep-out limit that is not a match), refolds the
pairs it touched with ``store_memberships`` once, and closes the ledger (B5). Group mode (:mod:`.group`) then judges the
events of the batch's photos, and, after the last batch of a run that names no photos, the events the events
job changed since their last judging (:func:`.group.judge_waiting_events`).

The analyser is ``meaning_set`` at ``<document revision>@<model_key>@<version>`` with the canonical body as
its parameters, so an edit or a model change puts every photo back on the work list and the difference
writes only what changed. With no limit for the library's model (no number of its own and no phrase
floor) nothing is written: no entity, no edge, no ledger row. The phrases are encoded before the first
session; a session is never open while the encoder or the scoring runs.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from src.db.repos import event_judge_work, meaning_reads as reads
from src.db.repos.analysers import (
    LedgerEntry,
    get_or_create_analyser,
    newest_photo_waiting,
    photos_needing,
    record_ledger,
)
from src.db.repos.entities import lock_entities
from src.db.repos.gallery_state import store_memberships
from src.db.repos.meaning_writes import (
    Pair,
    touch_details,
    write_edge_difference,
    write_keep_out_difference,
)
from src.db.repos.photo_locks import lock_photos
from src.db.repos.photos import photo_keys_by_image_id
from src.db.repos.vector_stream import read_vectors_by_keys, stream_frame_vectors
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import EmbeddingSpaceError
from src.domain.meanings import Guards, guards_hold, kept_out, matches, score_photos
from src.domain.wire_ids import WireIdError, to_uuid
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library.meanings import entities, group, phrases, status, template
from src.services.library.search import frame_space
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid
    from collections.abc import AsyncIterator, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.embedding_spaces import ResolvedSpace
    from src.domain.meanings import Limits, PhotoFacts
    from src.schemas.curation.meaning_set import MeaningEntry, MeaningSetBody
    from src.services.jobs.service import Outbox
    from src.tasks.runtime.context import JobContext

JOB_KIND: Final = 'library_meanings_build'
JOB_LABEL: Final = 'Find things in photos'
LEDGER_KIND: Final = 'meanings'
ANALYSER_NAME: Final = 'meaning_set'
BATCH: Final = 5_000
MAX_PASSES: Final = 5
"""Reads of the work list in one job: a bound on a library that gains photos faster than they close."""
NEWEST_WINDOW: Final = 2_000
"""How many of the newest photos the short-slot tick looks at for a photo waiting on the ledger."""
STREAM_MIN: Final = 1_000
STREAM_SPREAD: Final = 2
"""A batch of at least :data:`STREAM_MIN` keys that spans at most this many times its length is read from
the frame stream (one walk of the vector table's key) instead of by key."""


@dataclass(frozen=True)
class ScoredMeaning:
    """A meaning the model can score, with its phrase vectors and its limits."""

    name: str
    entity_key: int
    entry: MeaningEntry
    limits: Limits
    phrases: np.ndarray
    contrast: np.ndarray | None
    guards: Guards


@dataclass(frozen=True)
class Run:
    """What one run of the build is judged by."""

    project: uuid.UUID
    space: ResolvedSpace
    model: str
    revision: int
    analyser_id: int
    keys: entities.MeaningKeys
    scored: list[ScoredMeaning]
    needs: reads.GuardNeeds

    @property
    def group_meanings(self) -> list[group.GroupMeaning]:
        return [
            group.GroupMeaning(s.entity_key, s.phrases, s.limits.group, s.entry.min_share or 0.0)
            for s in self.scored
            if s.entry.mode == 'group' and s.limits.group is not None
        ]


def analyser_version(revision: int, model: str) -> str:
    return f'{revision}@{model}'


async def meanings_analyser(
    session: AsyncSession, body: MeaningSetBody, revision: int, model: str
) -> int:
    """The analyser of a document revision under a model; its parameters are the canonical body."""
    return await get_or_create_analyser(
        session,
        kind='meanings',
        name=ANALYSER_NAME,
        version=analyser_version(revision, model),
        params=body.model_dump(mode='json'),
    )


def _guards(entry: MeaningEntry) -> Guards:
    return Guards(
        frozenset(entry.require_classes),
        frozenset(entry.forbid_classes),
        frozenset(entry.data_guards),
        entry.text_area_min,
        entry.require_class_min_share,
    )


def scored_meanings(
    body: MeaningSetBody,
    limits: Mapping[str, Limits | None],
    vectors: Mapping[str, np.ndarray],
    keys: Mapping[str, int],
) -> list[ScoredMeaning]:
    """The meanings with limits for the model, each with its phrase vectors (``vectors``, by text)."""
    scored: list[ScoredMeaning] = []
    for m in body.meanings:
        own = limits.get(m.name)
        if own is None or m.name not in keys:
            continue
        contrast = [vectors[t] for t in m.contrast_phrases]
        scored.append(
            ScoredMeaning(
                m.name,
                keys[m.name],
                m,
                own,
                np.stack([vectors[t] for t in m.phrases]),
                np.stack(contrast) if contrast else None,
                _guards(m),
            )
        )
    return scored


def guard_needs(scored: Sequence[ScoredMeaning]) -> reads.GuardNeeds:
    """What the guards of the scored meanings, and the text gate of their keep-out bands, need read for a
    batch of photos."""
    gated = any(
        s.limits.keep_out is not None and s.limits.keep_out_text_min is not None for s in scored
    )
    return reads.GuardNeeds(
        class_names=sorted(
            {c for s in scored for c in (*s.guards.require_classes, *s.guards.forbid_classes)}
        ),
        camera_make=any('no_camera_make' in s.guards.data_guards for s in scored),
        text_area=gated or any('text_area_min' in s.guards.data_guards for s in scored),
        faces=any('no_faces' in s.guards.data_guards for s in scored),
        text_read=gated,
    )


def match_batch(
    photo_keys: Sequence[int],
    matrix: np.ndarray,
    scored: Sequence[ScoredMeaning],
    facts: Mapping[int, PhotoFacts] | None,
) -> dict[Pair, float]:
    """The ``(meaning entity key, photo key)`` pairs that match, with the score of each (the rule of
    :mod:`src.domain.meanings`: the best phrase cosine, strictly above the contrast, guards held)."""
    wanted: dict[Pair, float] = {}
    if not len(photo_keys):
        return wanted
    for s in scored:
        scores = score_photos(matrix, s.phrases, s.contrast)
        guarded = bool(s.guards.require_classes or s.guards.forbid_classes or s.guards.data_guards)
        ok = (
            guards_hold(s.guards, [facts[k] for k in photo_keys])
            if guarded and facts is not None
            else None
        )
        hit = matches(scores, s.limits.photo, ok)
        for i in np.flatnonzero(hit):
            wanted[(s.entity_key, photo_keys[int(i)])] = float(scores.score[int(i)])
    return wanted


def keep_out_batch(
    photo_keys: Sequence[int],
    matrix: np.ndarray,
    scored: Sequence[ScoredMeaning],
    wanted: Mapping[Pair, float],
    facts: Mapping[int, PhotoFacts] | None = None,
) -> dict[Pair, float]:
    """The ``(meaning entity key, photo key)`` pairs a meaning with a keep-out limit keeps out of
    created outputs without listing them (at or above the limit, not in ``wanted``), with the score.
    A band with a text gate lets out a photo whose text was read and is short of it; without ``facts``
    the plain band holds."""
    out: dict[Pair, float] = {}
    if not len(photo_keys):
        return out
    for s in scored:
        if s.limits.keep_out is None:
            continue
        scores = score_photos(matrix, s.phrases)
        listed = np.fromiter(
            ((s.entity_key, k) in wanted for k in photo_keys), dtype=bool, count=len(photo_keys)
        )
        photo_facts = None if facts is None else [facts[k] for k in photo_keys]
        band = kept_out(
            scores,
            s.limits.keep_out,
            listed,
            text_min=s.limits.keep_out_text_min,
            facts=photo_facts,
        )
        for i in np.flatnonzero(band):
            out[(s.entity_key, photo_keys[int(i)])] = float(scores.score[int(i)])
    return out


@dataclass(frozen=True)
class BatchCounts:
    photos: int = 0
    inserted: int = 0
    updated: int = 0
    removed: int = 0
    events: int = 0

    def __add__(self, other: BatchCounts) -> BatchCounts:
        return BatchCounts(
            self.photos + other.photos,
            self.inserted + other.inserted,
            self.updated + other.updated,
            self.removed + other.removed,
            self.events + other.events,
        )


async def _vectors(session: AsyncSession, run: Run, keys: Sequence[int]) -> dict[int, np.ndarray]:
    """B2: the frame vectors of ``keys`` (a photo without one is absent). A dense run of keys, the
    shape of a full rebuild, walks the space once instead of probing it key by key."""
    if len(keys) >= STREAM_MIN and keys[-1] - keys[0] + 1 <= STREAM_SPREAD * len(keys):
        block = await stream_frame_vectors(
            session, run.project, run.space.space_key, keys[0] - 1, keys[-1] - keys[0] + 1
        )
        wanted = set(keys)
        return {k: block.matrix[i] for i, k in enumerate(block.photo_keys) if k in wanted}
    return await read_vectors_by_keys(
        session, run.project, table=run.space.vector_table, dim=run.space.dim, keys=keys
    )


async def build_batch(run: Run, keys: Sequence[int]) -> BatchCounts:
    """Score one batch of photos and write the difference; the photos without a vector are left on the
    work list (no ledger row), the others are closed."""
    async with async_session_factory()() as session, project_tx(session, run.project):
        found = await _vectors(session, run, sorted(set(keys)))
        facts = (
            await reads.guard_facts(session, run.project, sorted(found), run.needs)
            if found and run.needs.any
            else None
        )
    ordered = sorted(found)
    matrix = np.stack([found[k] for k in ordered]) if ordered else np.zeros((0, run.space.dim))
    matrix = matrix.astype(np.float32, copy=False)
    wanted = await asyncio.to_thread(match_batch, ordered, matrix, run.scored, facts)
    kept = await asyncio.to_thread(keep_out_batch, ordered, matrix, run.scored, wanted, facts)
    async with async_session_factory()() as session, project_tx(session, run.project):
        await lock_entities(session, run.keys.every)
        held = await lock_photos(session, ordered)
        in_hand = set(held)
        write = await write_edge_difference(
            session,
            run.project,
            analyser_id=run.analyser_id,
            meaning_keys=run.keys.every,
            photo_keys=held,
            wanted={pair: s for pair, s in wanted.items() if pair[1] in in_hand},
        )
        await write_keep_out_difference(
            session,
            run.project,
            photo_keys=held,
            wanted={pair: s for pair, s in kept.items() if pair[1] in in_hand},
        )
        await store_memberships(session, run.project, write.pairs)
        await record_ledger(
            session,
            run.project,
            [LedgerEntry(k, LEDGER_KIND, run.analyser_id, 'done') for k in held],
        )
    events = await group.judge_events_of(
        run.project,
        analyser_id=run.analyser_id,
        vector_table=run.space.vector_table,
        meanings=run.group_meanings,
        photo_keys=held,
    )
    return BatchCounts(len(held), write.inserted, write.updated, write.removed, events)


async def _work_list(run: Run, only: Sequence[int] | None) -> AsyncIterator[list[int]]:
    """The batches of one run: the photos named, or the pages of the ledger's work list (B1)."""
    if only is not None:
        ordered = sorted(set(only))
        for start in range(0, len(ordered), BATCH):
            yield ordered[start : start + BATCH]
        return
    after = 0
    while True:
        async with async_session_factory()() as session, project_tx(session, run.project):
            page = await photos_needing(
                session,
                run.project,
                kind=LEDGER_KIND,
                analyser_id=run.analyser_id,
                after_photo_key=after,
                limit=BATCH,
            )
        if not page:
            return
        after = page[-1]
        yield page


async def _current(project: uuid.UUID) -> status.Current:
    async with async_session_factory()() as session:
        return await status.read_current(session, project)


async def prepare(project: uuid.UUID) -> tuple[status.Current, ResolvedSpace] | str:
    """The state a run starts from, or the reason it writes nothing: ``off`` (no limit for the model), or
    ``text_model_unavailable``. A library with no document gets the shipped set first, but only when the
    shipped set can be scored for its model."""
    cur = await _current(project)
    if cur.loaded is None and template.scorable_for(cur.model):
        await template.install()
        cur = await _current(project)
    elif cur.loaded is not None and await template.refresh_unedited(cur.model):
        cur = await _current(project)
    if not cur.on or cur.loaded is None or cur.model is None:
        return 'off'
    return cur, await frame_space()


async def _encode(cur: status.Current, space: ResolvedSpace) -> dict[str, np.ndarray] | str:
    assert cur.loaded is not None
    try:
        async with phrases.text_encoder(space) as encoder:
            return await phrases.encode(encoder, phrases.phrases_of(cur.loaded.body), space)
    except (EmbeddingSpaceError, phrases.TextModelNotReadyError):
        return 'text_model_unavailable'


async def start_run(project: uuid.UUID) -> Run | str:
    """Everything a run needs before its first batch, or the reason it writes nothing."""
    prepared = await prepare(project)
    if isinstance(prepared, str):
        return prepared
    cur, space = prepared
    assert cur.loaded is not None
    assert cur.model is not None
    encoded = await _encode(cur, space)
    if isinstance(encoded, str):
        return encoded
    async with async_session_factory()() as session, project_tx(session, project):
        analyser_id = await meanings_analyser(
            session, cur.loaded.body, cur.loaded.revision, cur.model
        )
    keys = await entities.sync(project, cur.loaded, analyser_id)
    scored = scored_meanings(cur.loaded.body, cur.limits, encoded, keys.by_name)
    return Run(
        project,
        space,
        cur.model,
        cur.loaded.revision,
        analyser_id,
        keys,
        scored,
        guard_needs(scored),
    )


async def _keys_of(project: uuid.UUID, image_ids: Sequence[str]) -> list[int]:
    async with async_session_factory()() as session, project_tx(session, project):
        return sorted((await photo_keys_by_image_id(session, project, image_ids)).values())


async def drain(run: Run, only: Sequence[int] | None, ctx: JobContext) -> BatchCounts:
    """Score the work list, then read it again while a pass closed photos: a photo that arrived during
    the build is taken by this job, not left for the next night (the job's exclusive group refuses a
    second build while this one is active, so the coalescing is here). A pass that closes nothing ends
    it, which keeps a photo with no vector (it stays on the list) from looping, and so does a job that
    names its photos, which reads the list once."""
    totals = BatchCounts()
    for _ in range(MAX_PASSES):
        closed = 0
        async for batch in _work_list(run, only):
            if ctx.cancelled():
                return totals
            done = await build_batch(run, batch)
            closed += done.photos
            totals += done
            await ctx.progress(totals.photos, None, 'meanings', _counts(totals))
        if only is not None or not closed:
            break
    return totals


async def run_meanings_job(ctx: JobContext) -> dict[str, Any]:
    """``library_meanings_build``: the photos in ``photo_ids`` when the request names some, else the
    ledger's work list. The result holds counts only."""
    image_ids: list[str] | None = ctx.params.get('photo_ids') or None
    totals = BatchCounts()
    async with bound_job_project(ctx) as project:
        run = await start_run(project)
        if isinstance(run, str):
            return {'state': 'off', 'reason': run, 'photos': 0}
        only = None if image_ids is None else await _keys_of(project, image_ids)
        totals += await drain(run, only, ctx)
        if only is None and not ctx.cancelled():
            totals += BatchCounts(
                events=await group.judge_waiting_events(
                    project,
                    analyser_id=run.analyser_id,
                    vector_table=run.space.vector_table,
                    meanings=run.group_meanings,
                )
            )
        async with async_session_factory()() as session, project_tx(session, project):
            await touch_details(session, project)
    return {'state': 'on', 'model': run.model, 'revision': run.revision, **_counts(totals)}


def _counts(t: BatchCounts) -> dict[str, int]:
    return {
        'photos': t.photos,
        'edges_inserted': t.inserted,
        'edges_updated': t.updated,
        'edges_removed': t.removed,
        'event_rows': t.events,
    }


async def start_build(
    session: AsyncSession, project: uuid.UUID, photo_ids: Sequence[str] | None
) -> str:
    """Queue the build (all photos, or ``photo_ids``); the job id.

    Raises:
        RequestRejectedError: 422 for an id that is not a photo id, 409 ``meanings_off`` while the
            library's model has nothing to score with, 409 ``job_busy`` while a build runs.
    """
    try:
        for image_id in photo_ids or ():
            to_uuid(image_id)
    except (WireIdError, ValueError) as exc:
        raise rejection(422, 'validation_failed', f'{image_id!r} is not a photo id') from exc
    cur = await status.read_current(session, project)
    return await _queue(session, project, cur, photo_ids, outbox=None)


async def enqueue_build(
    session: AsyncSession, project: uuid.UUID, cur: status.Current, outbox: Outbox
) -> str:
    """Queue the build of every photo inside the caller's open project transaction; ``cur`` is read
    there (:func:`status.current`), so a flip made earlier in the transaction counts.

    Raises:
        RequestRejectedError: as :func:`start_build`.
    """
    return await _queue(session, project, cur, None, outbox=outbox)


async def _queue(
    session: AsyncSession,
    project: uuid.UUID,
    cur: status.Current,
    photo_ids: Sequence[str] | None,
    *,
    outbox: Outbox | None,
) -> str:
    if not cur.on and not (cur.loaded is None and template.scorable_for(cur.model)):
        raise rejection(409, 'meanings_off', status.reason_of(cur))
    started = await start_job(
        session,
        JOB_KIND,
        project,
        params={} if photo_ids is None else {'photo_ids': list(photo_ids)},
        requested_by='api',
        outbox=outbox,
    )
    return str(started.job.id)


async def wants_run(session: AsyncSession, project: uuid.UUID) -> bool:
    """Whether the nightly tick starts a build: the library has no document and the shipped set can be
    scored for its model, or meanings are on and a photo waits on the ledger."""
    cur = await status.read_current(session, project)
    if cur.loaded is None:
        return template.scorable_for(cur.model)
    return await _open_work(session, project, cur, vector_table=None)


async def wants_incremental_run(session: AsyncSession, project: uuid.UUID) -> bool:
    """Whether the short-slot tick starts a build: meanings are on and one of the library's
    :data:`NEWEST_WINDOW` newest photos waits on the ledger, or an event waits to be judged. Two bounded
    indexed reads however large the library; a photo older than the window, and the first load of the
    shipped set, are left to the nightly tick (:func:`wants_run`)."""
    cur = await status.read_current(session, project)
    if cur.loaded is None:
        return False
    try:
        space = await frame_space()
    except EmbeddingSpaceError:
        return False
    return await _open_work(session, project, cur, vector_table=space.vector_table)


async def _open_work(
    session: AsyncSession,
    project: uuid.UUID,
    cur: status.Current,
    *,
    vector_table: str | None,
) -> bool:
    """Meanings on and a photo or an event waiting: the whole work list, or, with ``vector_table``, the
    newest photos that have a vector there."""
    if not cur.on or cur.model is None or cur.loaded is None:
        return False
    async with project_tx(session, project):
        analyser_id = await meanings_analyser(
            session, cur.loaded.body, cur.loaded.revision, cur.model
        )
        if vector_table is not None:
            waiting = await newest_photo_waiting(
                session,
                project,
                vector_table=vector_table,
                kind=LEDGER_KIND,
                analyser_id=analyser_id,
                window=NEWEST_WINDOW,
            )
        else:
            waiting = bool(
                await photos_needing(
                    session, project, kind=LEDGER_KIND, analyser_id=analyser_id, limit=1
                )
            )
        return waiting or bool(
            await event_judge_work.waiting(session, project, after_photo_key=0, limit=1)
        )


__all__ = [
    'BATCH',
    'JOB_KIND',
    'JOB_LABEL',
    'LEDGER_KIND',
    'BatchCounts',
    'Run',
    'ScoredMeaning',
    'analyser_version',
    'build_batch',
    'drain',
    'enqueue_build',
    'guard_needs',
    'keep_out_batch',
    'match_batch',
    'meanings_analyser',
    'prepare',
    'run_meanings_job',
    'scored_meanings',
    'start_build',
    'start_run',
    'wants_incremental_run',
    'wants_run',
]
