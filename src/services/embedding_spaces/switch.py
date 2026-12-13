"""A library's encoder switch: re-embed its photos, boxes and objects with the library's chosen encoder.

A library's frame, item and box spaces are made by the encoder the library chose (``pe`` or
``mobileclip``, :func:`~src.services.library.encoder_choice.chosen_encoder`; the install's
``OP_CORE_ENCODER`` until it chooses). When that encoder is not the one the library was embedded
with, :func:`start_switch` registers (or builds again) the
encoder's three spaces as candidates and queues one ``embedding_reindex`` build for each, marked
``switch``. The build that finishes last calls :func:`promote_when_built`: when all three are ready,
each run is finished and complete and no photo, box or object lacks a vector, one fenced
transaction makes the three primary (one ``config_epoch`` bump) and retires the old three. The
clear runs of the old spaces and the rebuild of what reads the primary (stacks, clusters) are
queued in that same transaction, so a crash after the flip cannot lose them. Photos, boxes,
faces, places, people and edits are never touched; only vector spaces change.

A space the library once held and retired (a switch the other way, or a refused first start) is
brought back by :func:`~src.services.embedding_spaces.spaces.revive_space` as a fresh build, never
reused: photos and boxes changed since it was demoted.

Nothing here keeps state in the process: the fences of :func:`~src.services.embedding_spaces.flip.promote_all`
decide a race between two finishers, and the job service's exclusive scope
(``<target>:<space_key>``) lets the three builds of one key run side by side.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.core.exceptions import RequestRejectedError
from src.db.repos import (
    embedding_reindex_runs as reindex_runs,
    embedding_spaces as repo,
    reindex_reads as reads,
)
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import EmbeddingSpaceError, Role, Status, Target, space_key
from src.domain.job_states import ACTIVE, INTERRUPTED
from src.services.core_encoder import encoder_of
from src.services.embedding_spaces import promotion, spaces, start
from src.services.embedding_spaces.capacity import RecordCapacity
from src.services.embedding_spaces.dependents import is_job_busy
from src.services.embedding_spaces.reindex import ReindexMode
from src.services.library.encoder_choice import chosen_key
from src.services.library.settings import read_values
from src.services.projects.store import versions_of_encoder


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.core_encoder import CoreEncoder, CoreKey
    from src.services.embedding_spaces.capacity import SpaceCapacity

TARGETS = (*spaces.DEFAULT_TARGETS, Target.VIDEO_FRAME, Target.VIDEO_TRACK)
"""What the switch moves: the library's frame, item and box spaces and its video-frame and video-track spaces, so both
encoders stay usable for video. Neither has pictures in the record to re-embed (the sampled frame is not kept, and a
track's vector cannot be made again from a stored still): their builds find nothing, and the analysis fills them as
videos are analysed again (``ANALYSIS_TARGETS``). A track vector made by the other encoder is refused, never stored
(``video_frames.usable_appearance``)."""
REQUESTER = 'library_encoder'

#: A job that has not ended: running or waiting (``interrupted`` is resumed by the runtime).
LIVE_JOB_STATES = ACTIVE | {INTERRUPTED}
#: What a lost race between two finishers raises from the fenced flip: the other one won.
_LOST_RACE = frozenset({'embedding_space_already_primary', 'embedding_space_changed'})


@dataclass(frozen=True)
class Wanted:
    """The space the library's chosen encoder makes the vectors of one target in."""

    target: Target
    model_key: str
    version: int
    space_key: str


def _find(rows: list[repo.SpaceRow], target: Target, key: str) -> repo.SpaceRow | None:
    return next((s for s in rows if s.target is target and s.space_key == key), None)


def _primary(rows: list[repo.SpaceRow], target: Target) -> repo.SpaceRow | None:
    return next((s for s in rows if s.target is target and s.role is Role.PRIMARY), None)


@dataclass(frozen=True)
class Snapshot:
    """What the switch reads, once: the library's chosen encoder and spaces, the newest run of each
    wanted space with its counts, and how many subjects each target has."""

    spaces: list[repo.SpaceRow]
    wanted: list[Wanted]
    runs: dict[Target, dict[str, Any]]
    subjects: dict[Target, int]
    frame_model: repo.ModelVersionRow | None
    encoder: CoreKey
    """The library's chosen encoder: what ``wanted`` is made by."""
    settings_revision: int
    """The revision of the library settings the choice was read at."""

    def space(self, target: Target, key: str) -> repo.SpaceRow | None:
        return _find(self.spaces, target, key)

    def primary(self, target: Target) -> repo.SpaceRow | None:
        return _primary(self.spaces, target)

    def unflipped(self) -> list[Wanted]:
        """The wanted spaces whose target is not on the chosen encoder yet."""
        return [
            w
            for w in self.wanted
            if (p := self.primary(w.target)) is None or p.space_key != w.space_key
        ]

    @property
    def on_chosen_encoder(self) -> bool:
        """Whether every target's primary space is the chosen encoder's."""
        return not self.unflipped()


def run_is_complete(run: dict[str, Any] | None) -> bool:
    """Whether a run ended after visiting every subject it started from and failing none (the
    switch promotes on nothing less: a photo with no vector would be a hole in search).

    A run whose counts are complete but whose job has not finished its verify step yet is not
    complete: ``finished_at`` is set only after the space is ready."""
    if run is None or run['docs_total'] is None or run['finished_at'] is None:
        return False
    visited = int(run['docs_done']) + int(run['docs_skipped'])
    return int(run['docs_failed']) == 0 and visited == int(run['docs_total'])


def run_is_live(run: dict[str, Any] | None) -> bool:
    return run is not None and bool(run['job_status'] in LIVE_JOB_STATES)


async def has_missing(session: AsyncSession, project_id: uuid.UUID, space: repo.SpaceRow) -> bool:
    """Whether some photo, box or object of the library has no vector in ``space`` (a subject that
    moved while it was read, one added outside the guarded writers): the keyset page of the
    backfill, one row, so the first hole answers."""
    async with project_tx(session, project_id):
        found = await reads.page_docs(
            session,
            project_id,
            space.target,
            space.vector_table,
            after=0,
            limit=1,
            missing_only=True,
        )
    return bool(found)


async def _wanted(session: AsyncSession, encoder: CoreEncoder) -> list[Wanted]:
    versions = await versions_of_encoder(session, encoder)
    out = []
    for target in TARGETS:
        row = versions['frame' if target in (Target.FRAME, Target.VIDEO_FRAME) else 'crop']
        out.append(
            Wanted(target, row.model_key, row.version, space_key(row.model_key, row.version))
        )
    return out


async def read(session: AsyncSession, project_id: uuid.UUID) -> Snapshot:
    """The snapshot, in one project transaction (existing reads only: the space list, the newest
    run of each wanted space, the subject counts that summaries already keep)."""
    async with project_tx(session, project_id):
        values = await read_values(session, project_id)
        encoder = encoder_of(chosen_key(values))
        wanted = await _wanted(session, encoder)
        rows = await repo.list_spaces(session, project_id)
        found = [(w, s) for w in wanted if (s := _find(rows, w.target, w.space_key)) is not None]
        latest = await reindex_runs.latest_runs_by_space(session, [s.id for _w, s in found])
        runs: dict[Target, dict[str, Any]] = {}
        for w, s in found:
            if s.id in latest:
                view = await reindex_runs.get_run_view(session, latest[s.id].run_id)
                if view is not None:
                    runs[w.target] = view
        subjects = {t: await reads.count_subjects(session, project_id, t) for t in TARGETS}
        primary = _primary(rows, Target.FRAME)
        frame_model = (
            None
            if primary is None
            else await repo.get_model_version_by_id(session, primary.model_version_id)
        )
    return Snapshot(rows, wanted, runs, subjects, frame_model, encoder.key, values.revision)


def _clearing(w: Wanted) -> EmbeddingSpaceError:
    return EmbeddingSpaceError(
        'embedding_space_state',
        f'the old {w.target.value} vectors are still being cleared; start the re-embed again '
        'when that finishes',
    )


async def _clear_again(
    session: AsyncSession, project_id: uuid.UUID, row: repo.SpaceRow, requested_by: str
) -> None:
    """Queue the clear run of a retiring space; a clear that already runs is left to finish."""
    try:
        await start.queue_clear(session, project_id, row, requested_by=requested_by)
    except RequestRejectedError as busy:
        if not is_job_busy(busy):
            raise


async def _start_target(
    session: AsyncSession,
    project_id: uuid.UUID,
    capacity: SpaceCapacity,
    snap: Snapshot,
    w: Wanted,
    *,
    key: str | None,
    requested_by: str,
) -> start.Started | None:
    """The build of one wanted space, or ``None`` when nothing is to be started for it."""
    space = snap.space(w.target, w.space_key)
    run = snap.runs.get(w.target)
    if space is None:
        return await start.register_and_build(
            session,
            project_id,
            capacity,
            model_key=w.model_key,
            version=w.version,
            target=w.target,
            dim=None,
            idempotency_key=key,
            requested_by=requested_by,
            switch=True,
        )
    if space.role is Role.PRIMARY or run_is_live(run):
        return None

    async def build(mode: ReindexMode) -> start.Started:
        return await start.build_again(
            session,
            project_id,
            capacity,
            target=w.target,
            key=w.space_key,
            mode=mode,
            batch_size=64,
            idempotency_key=key,
            requested_by=requested_by,
            switch=True,
        )

    if space.status is Status.RETIRING:
        await _clear_again(session, project_id, space, requested_by)
        raise _clearing(w)
    if space.status is Status.RETIRED:
        await spaces.revive_space(session, project_id, target=w.target, key=w.space_key)
        return await build(ReindexMode.BUILD)
    if space.role is Role.OPTIONAL:
        # a former primary that was demoted without its clear: its vectors are stale, never reused
        await start.retire_and_clear(
            session, project_id, target=w.target, key=w.space_key, requested_by=requested_by
        )
        raise _clearing(w)
    if space.status is not Status.READY:
        return await build(ReindexMode.BUILD)
    if run_is_complete(run) and not await has_missing(session, project_id, space):
        return None
    return await build(ReindexMode.BACKFILL)


async def _retry_clears(session: AsyncSession, project_id: uuid.UUID, requested_by: str) -> None:
    """Queue the clear of every old space a finished switch left retiring (its clear failed or
    was never queued); a space of a library's targets that is retiring is never a person's A/B."""
    async with project_tx(session, project_id):
        leftovers = [
            s
            for s in await repo.list_spaces(session, project_id)
            if s.target in TARGETS and s.status is Status.RETIRING
        ]
    for row in leftovers:
        await _clear_again(session, project_id, row, requested_by)


async def start_switch(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    idempotency_key: str | None,
    requested_by: str = REQUESTER,
    capacity: SpaceCapacity | None = None,
) -> list[start.Started]:
    """Queue the builds the switch still needs and, when none is needed and all three spaces are
    built, make them primary. Returns the builds queued (empty: nothing was to be done).

    The three builds of one library start with one key each (``<key>:<target>``), so a repeat of
    the request answers the same jobs once they exist; a new attempt after a failure needs a new
    key. A space the library once held and retired is built again from nothing.

    Raises:
        EmbeddingSpaceError: a wanted space is still being cleared (``embedding_space_state``), the
            subject count cannot be read (``embedding_capacity_unknown``), or the job service
            refuses.
    """
    snap = await read(session, project_id)
    if snap.on_chosen_encoder:
        await _retry_clears(session, project_id, requested_by)
        return []
    room = capacity or RecordCapacity(project_id)
    started: list[start.Started] = []
    for w in snap.wanted:
        key = None if idempotency_key is None else f'{idempotency_key}:{w.target.value}'
        found = await _start_target(
            session, project_id, room, snap, w, key=key, requested_by=requested_by
        )
        if found is not None:
            started.append(found)
    if not started:
        await promote_when_built(project_id)
    return started


async def _all_built(session: AsyncSession, project_id: uuid.UUID, snap: Snapshot) -> bool:
    """Whether every space still to flip is a ready candidate, its run finished complete, and no
    subject is without a vector in it."""
    for w in snap.unflipped():
        space = snap.space(w.target, w.space_key)
        if space is None or space.status is not Status.READY or space.role is not Role.CANDIDATE:
            return False
        if not run_is_complete(snap.runs.get(w.target)):
            return False
        if await has_missing(session, project_id, space):
            return False
    return True


async def promote_when_built(project_id: uuid.UUID) -> bool:
    """Make the chosen encoder's spaces primary when all of them are built and complete.

    Returns whether this call made them primary. A second caller finds them primary (or loses the
    fence) and does nothing; a loss while the library is still not on its chosen encoder is not
    a race and raises. A short run or a hole promotes nothing: the next ``POST re_embed`` runs a
    backfill on the short space and tries again. A target that is already on the chosen encoder
    (a hand promote) is left as it is.

    After the flip the old primaries are retiring: their clear runs are queued, and what reads the
    primary space (stacks, clusters) is rebuilt on the new vectors, as the promote route does. The
    flip and those jobs are written in one transaction
    (:func:`~src.services.embedding_spaces.promotion.promote_and_queue`): an error anywhere before
    the commit leaves nothing flipped and nothing queued, and the next call does all of it. The
    caller binds the library's project (a job binds its own), else this refuses.
    """
    async with async_session_factory()() as session:
        snap = await read(session, project_id)
        if snap.on_chosen_encoder or not await _all_built(session, project_id, snap):
            return False
    keys = [(w.target, w.space_key) for w in snap.unflipped()]
    async with async_session_factory()() as session:
        try:
            await promotion.promote_and_queue(
                session,
                project_id,
                keys,
                force=True,
                retire_previous=True,
                requested_by=REQUESTER,
            )
        except EmbeddingSpaceError as lost:
            if lost.code in _LOST_RACE and (await read(session, project_id)).on_chosen_encoder:
                return False
            raise
    return True
