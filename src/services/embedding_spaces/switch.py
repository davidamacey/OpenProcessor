"""A library's encoder switch: re-embed its photos, boxes and objects with the install's encoder.

A library's frame, item and box spaces are made by the install's library encoder
(``OP_CORE_ENCODER``, :func:`~src.services.core_encoder.core_encoder`). When the install's encoder
is not the one the library was embedded with, :func:`start` registers (or builds again) the
encoder's three spaces as candidates and queues one ``embedding_reindex`` build for each, marked
``switch``. The build that finishes last calls :func:`promote_when_built`: when all three are ready
and each run is complete, one fenced transaction makes the three primary (one ``config_epoch``
bump) and the old three are retired and cleared by the existing jobs. Photos, boxes, faces, places,
people and edits are never touched; only vector spaces change.

Nothing here keeps state in the process: the fences of :func:`~src.services.embedding_spaces.flip.promote_all`
decide a race between two finishers, and the job service's exclusive scope
(``<target>:<space_key>``) lets the three builds of one key run side by side.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.db.repos import embedding_spaces as repo
from src.db.repos.reindex_reads import count_subjects
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import EmbeddingSpaceError, Role, Status, Target, space_key
from src.domain.job_states import ACTIVE, INTERRUPTED
from src.services.core_encoder import core_encoder
from src.services.embedding_spaces import flip, reindex_runs, start
from src.services.embedding_spaces.capacity import RecordCapacity
from src.services.embedding_spaces.reindex import ReindexMode
from src.services.projects.store import versions_of_encoder


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.embedding_spaces.capacity import SpaceCapacity

TARGETS = (Target.FRAME, Target.ITEM, Target.BOX)
REQUESTER = 'library_encoder'

#: A job that has not ended: running or waiting (``interrupted`` is resumed by the runtime).
LIVE_JOB_STATES = ACTIVE | {INTERRUPTED}
#: What a lost race between two finishers raises from the fenced flip: the other one won.
_LOST_RACE = frozenset({'embedding_space_already_primary', 'embedding_space_changed'})


@dataclass(frozen=True)
class Wanted:
    """The space the install's encoder makes the vectors of one target of a library in."""

    target: Target
    model_key: str
    version: int
    space_key: str


@dataclass(frozen=True)
class Snapshot:
    """What the switch reads, once: the library's spaces, the newest run of each wanted space with
    its counts, and how many subjects each target has."""

    spaces: list[repo.SpaceRow]
    wanted: list[Wanted]
    runs: dict[Target, dict[str, Any]]
    subjects: dict[Target, int]
    frame_model: repo.ModelVersionRow | None

    def space(self, target: Target, key: str) -> repo.SpaceRow | None:
        return next((s for s in self.spaces if s.target is target and s.space_key == key), None)

    def primary(self, target: Target) -> repo.SpaceRow | None:
        return next((s for s in self.spaces if s.target is target and s.role is Role.PRIMARY), None)

    @property
    def on_install_encoder(self) -> bool:
        """Whether every target's primary space is the install encoder's."""
        return all(
            (p := self.primary(w.target)) is not None and p.space_key == w.space_key
            for w in self.wanted
        )


def run_is_complete(run: dict[str, Any] | None) -> bool:
    """Whether a run visited every subject it started from and failed none (the switch promotes on
    nothing less: a photo with no vector would be a hole in search)."""
    if run is None or run['docs_total'] is None:
        return False
    visited = int(run['docs_done']) + int(run['docs_skipped'])
    return int(run['docs_failed']) == 0 and visited == int(run['docs_total'])


def run_is_live(run: dict[str, Any] | None) -> bool:
    return run is not None and bool(run['job_status'] in LIVE_JOB_STATES)


async def _wanted(session: AsyncSession) -> list[Wanted]:
    encoder = core_encoder()
    versions = await versions_of_encoder(session, encoder)
    out = []
    for target in TARGETS:
        row = versions['frame' if target is Target.FRAME else 'crop']
        out.append(
            Wanted(target, row.model_key, row.version, space_key(row.model_key, row.version))
        )
    return out


async def read(session: AsyncSession, project_id: uuid.UUID) -> Snapshot:
    """The snapshot, in one project transaction (existing reads only: the space list, the newest
    run of each wanted space, the subject counts that summaries already keep)."""
    async with project_tx(session, project_id):
        wanted = await _wanted(session)
        spaces = await repo.list_spaces(session, project_id)
        found = [(w, s) for w in wanted if (s := _find(spaces, w)) is not None]
        latest = await reindex_runs.latest_runs_by_space(session, [s.id for _w, s in found])
        runs: dict[Target, dict[str, Any]] = {}
        for w, s in found:
            if s.id in latest:
                view = await reindex_runs.get_run_view(session, latest[s.id].run_id)
                if view is not None:
                    runs[w.target] = view
        subjects = {t: await count_subjects(session, project_id, t) for t in TARGETS}
        primary = next(
            (s for s in spaces if s.target is Target.FRAME and s.role is Role.PRIMARY), None
        )
        frame_model = (
            None
            if primary is None
            else await repo.get_model_version_by_id(session, primary.model_version_id)
        )
    return Snapshot(spaces, wanted, runs, subjects, frame_model)


def _find(spaces: list[repo.SpaceRow], w: Wanted) -> repo.SpaceRow | None:
    return next((s for s in spaces if s.target is w.target and s.space_key == w.space_key), None)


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
    space = _find(snap.spaces, w)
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
    if space.status in (Status.PENDING, Status.FAILED, Status.BUILDING):
        return await start.build_again(
            session,
            project_id,
            capacity,
            target=w.target,
            key=w.space_key,
            mode=ReindexMode.BUILD,
            batch_size=64,
            idempotency_key=key,
            requested_by=requested_by,
            switch=True,
        )
    if space.status is Status.READY:
        if run_is_complete(run):
            return None
        return await start.build_again(
            session,
            project_id,
            capacity,
            target=w.target,
            key=w.space_key,
            mode=ReindexMode.BACKFILL,
            batch_size=64,
            idempotency_key=key,
            requested_by=requested_by,
            switch=True,
        )
    raise EmbeddingSpaceError(
        'embedding_space_state',
        f'this library once held its {w.target.value} vectors in {w.space_key}, which is '
        f'{space.status.value}; a retired space cannot be built again',
    )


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
    the request answers the same jobs.

    Raises:
        EmbeddingSpaceError: a wanted space is retired (it cannot be built again), the subject count
            cannot be read (``embedding_capacity_unknown``), or the job service refuses.
    """
    snap = await read(session, project_id)
    if snap.on_install_encoder:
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


async def promote_when_built(project_id: uuid.UUID) -> bool:
    """Make the install encoder's spaces primary when all three are ready and every run is complete.

    Returns whether this call made them primary. A second caller finds them primary (or loses the
    fence) and does nothing. A short run promotes nothing: the next ``POST re_embed`` runs a
    backfill on the short space and tries again.
    """
    async with async_session_factory()() as session:
        snap = await read(session, project_id)
    if snap.on_install_encoder:
        return False
    for w in snap.wanted:
        space = _find(snap.spaces, w)
        if space is None or space.status is not Status.READY:
            return False
        if not run_is_complete(snap.runs.get(w.target)):
            return False
    async with async_session_factory()() as session:
        try:
            flipped = await flip.promote_all(
                session, project_id, [(w.target, w.space_key) for w in snap.wanted], force=True
            )
        except EmbeddingSpaceError as lost:
            if lost.code in _LOST_RACE:
                return False
            raise
        for result in flipped:
            if result.previous is not None:
                await start.retire_and_clear(
                    session,
                    project_id,
                    target=result.previous.target,
                    key=result.previous.space_key,
                    requested_by=REQUESTER,
                )
    return True
