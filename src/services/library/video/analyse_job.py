"""The video analysis job (``library_video_analyse``, chapter 14): one video through the video engine.

The job holds one server-streamed ``Analyse`` call to a video engine per video (``src/clients/video_engine.py``).
For each still the engine sends, the photo engine runs the library's plan (``analyse_stills``); at each window
end the stills, the faces joined to the engine's tracks, the ended object tracks and the resume point are
written in one transaction (``video_frames.store_window``). A pause, a restart or the end of the 30 minute slice
stops at a window boundary and the next delivery resumes at ``library_videos.analysed_to_s``. After the last
window the poster is cut from the best still of the first third that has no scene cut next to it (else the best
still anywhere) and the video becomes eligible.

The tasks of a run are its :class:`~src.services.library.video.analyse_choice.RunChoice`, resolved before the job
opens its ports: the request states them to an engine that takes a task statement, and an engine that runs one fixed
set is sent only a choice that is that set. The first window of a run carries the reset of what an earlier analysis
stored and the record of what this run is made with (``video_frames.RunStart``), so a refusal or a failure before
that commit leaves the video as it was.

No database session is held across a call to an engine: each write opens its own short transaction through the
:class:`Ports`. Failures: a refusal of the engine is final (the ledger row is ``failed`` with the code as its
reason) except ``video_codec`` and ``video_unreadable`` of the original, which ask for the analysis copy (an H.264
transcode the engine reads) and wait for it, as the engine's own words for a file it cannot read are not proof that
no decoder can; an engine that is down or
draining, one that does not hold the detector the request names (it is loaded and asked once more), or a window
that does not arrive in time, is retried with a backoff of 1, 5 and 15 minutes; a choice no ready engine can run, an
engine that refuses its task statement and a detector that is still not loaded after one load are refusals
(``video_engine_lacks_tasks``, ``video_tasks_rejected``) the nightly check opens again; a call the
engine still holds for the video from an earlier attempt (this job owns the video's one analysis, so it is stale)
is cancelled and the video started again within seconds, not counted as a failure; a video in
flight when the engine fails twice is sent ``solo`` the next time and refused ``video_engine_failed`` the third.

An engine that refuses the server's sign-in (the video engine, or the photo engine on a still or a model load)
is none of these: the job ends at once as ``engine_credentials_refused``, with no backoff and nothing marked, and
the next analysis of the video goes on from the last stored window.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol

from src.clients import video_engine as engine_client
from src.clients._video_engine_pb import video_engine_v1_pb2 as pb
from src.config.engine_client import VIDEO_REFUSED_MESSAGE
from src.core.logging import get_logger
from src.db.repos.video_frames import RunStart
from src.domain.decode_route import VIDEO_GPU, VIDEO_PREPARED
from src.domain.job_failure import EngineCredentialsRefusedError, JobFailedError
from src.domain.video_analysis import (
    MAX_FRAMES_PER_VIDEO,
    REOPEN_REASONS,
    refusal_from_facts,
    window_wait_bound_s,
)
from src.domain.video_track_join import TrackedFace
from src.domain.video_words import REFUSAL_WORDS
from src.domain.wire_ids import to_wire
from src.services.library.video.analyse_choice import RunChoice, runs_fixed_set, starts_from_zero
from src.services.library.video.analyse_stills import (
    PhotoEngineDownError,
    PosterResult,
    StillAnalysis,
    StillBox,
    StillFailure,
    raise_if_down,
)
from src.services.library.video.analyse_window import (
    Assembled,
    Carry,
    EndedTrack,
    EngineStill,
    Pick,
    TrackBox,
    assemble_window,
)
from src.tasks.runtime.context import JobResult, Paused, Yield


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from src.db.repos.video_frames import StoredWindow, VideoJobFacts, WindowWrite
    from src.services.library.video.analyse_choice import ChoiceInputs
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

KIND: Final = 'library_video_analyse'
ENGINE_CLIENT: Final = 'video_engine'
#: Waits before the 2nd, 3rd and 4th try of a video whose engine is unavailable or too slow (minutes 1, 5, 15).
BACKOFF_S: Final = (60.0, 300.0, 900.0)
#: How long a video waits when every engine's waiting line is full; not counted as a failure.
BUSY_WAIT_S: Final = 30.0
#: Engine failures with the video in flight before it is sent alone, and before it is refused.
SOLO_AFTER: Final = 2
REFUSE_AFTER: Final = 3
ANALYSIS_COPY: Final = 'analysis_copy'
CopyState = Literal['ready', 'preparing', 'failed']
#: Refusals of the original that the analysis copy may cure: no NVDEC decoder for the codec or profile, or a file
#: (an action camera's HEVC with data tracks) the engine's source bin could not be built for.
COPY_REFUSALS: Final = frozenset({'video_codec', 'video_unreadable'})
ENGINE_FAILED: Final = 'video_engine_failed'
LACKS_TASKS: Final = 'video_engine_lacks_tasks'
TASKS_REJECTED: Final = 'video_tasks_rejected'
MODEL_MISSING: Final = 'model_missing'
TICK_S: Final = 1.0
#: Tries to take back a video the engine still holds from an earlier call, and the wait after each Cancel (the
#: engine ends the stale call within a poll tick, or at once when it is blocked writing); past the tries the
#: usual backoff counts it.
TAKEOVER_TRIES: Final = 5
TAKEOVER_WAIT_S: Final = 2.0

REFUSALS: Final = {
    pb.VIDEO_UNREADABLE: 'video_unreadable',
    pb.VIDEO_CODEC: 'video_codec',
    pb.VIDEO_TOO_LONG: 'video_too_long',
    pb.VIDEO_TOO_LARGE: 'video_too_large',
    pb.VIDEO_CORRUPT: 'video_corrupt',
}


class VideoDb(Protocol):
    """What the job reads and writes in the database; each call is its own short transaction."""

    async def facts(self) -> VideoJobFacts | None: ...

    async def choice_inputs(self) -> ChoiceInputs:
        """What a run's choice is resolved against (see :class:`~...analyse_choice.ChoiceReads`)."""
        ...

    async def resume(self, photo_key: int, *, from_zero: bool) -> tuple[int, int]:
        """``(track base, next segment)`` of the video; a run that starts from zero numbers after what survives
        its reset."""
        ...

    async def write_window(self, photo_key: int, write: WindowWrite) -> StoredWindow:
        """Store the window in one transaction; the store keys of the still files its reset dropped and the number
        of tracks whose appearance vector was refused."""
        ...

    async def refuse(self, photo_key: int, code: str, *, basis: str | None = None) -> None: ...

    async def analysis_copy_ready(self) -> bool: ...

    async def mark_waiting_for_copy(self, photo_key: int) -> None:
        """Leave the ledger row ``pending`` with the reason the dispatcher skips, until the copy's job starts the
        analysis."""
        ...

    async def request_analysis_copy(self) -> CopyState:
        """Ask for the progressive copy (a no-op while it prepares) and say where it stands: ``failed`` is a copy
        that could not be made and is not tried again yet, so no job is coming to start the analysis."""
        ...

    async def finish_video(
        self,
        photo_key: int,
        poster_t_s: float | None,
        poster: PosterResult | None,
        route: str,
        *,
        faces: bool,
    ) -> None:
        """Store the poster and the video's own rows, set the ledger; ``faces`` is whether faces ran."""
        ...


class Blobs(Protocol):
    def write(self, key: str, data: bytes) -> None: ...

    def read(self, key: str) -> bytes: ...

    def delete(self, key: str) -> None: ...


@dataclass
class Ports:
    """Everything the job touches outside itself: the engines, the database, the store and the photo engine."""

    engine: engine_client.EngineApi
    db: VideoDb
    blobs: Blobs
    analyse_still: Callable[[bytes, float], Awaitable[StillAnalysis | StillFailure]]
    poster_call: Callable[[bytes], Awaitable[PosterResult | None]]
    follow_ups: Callable[[bool], Awaitable[dict[str, list[str]]]]
    """``follow_ups(analysed)``: queues the jobs that follow the video; a refused one (``analysed`` false) is
    followed only by the jobs that read the file and not the analysis (its captions)."""
    class_names: Callable[[Sequence[str]], Awaitable[Mapping[str, str]]]
    media_path: Callable[[str], Any]
    """``media_path(route)``: an async context manager yielding the local file for ``video_gpu`` (the original) or
    ``video_prepared`` (the analysis copy)."""
    still_key: Callable[[float], str]
    prepare: Callable[[Sequence[str], Sequence[str]], Awaitable[None]]
    """``prepare(models, keep)``: loads ``models`` on the frame engine, unloading idle ones for them on a full
    card, never one of ``keep``; raises :class:`~src.clients.video_engine.VideoEngineUnavailableError` when they
    cannot be loaded now."""
    plan: RunChoice
    """The tasks of this run: what the request states, what each still runs, what the first window records."""
    crop_encoder: str | None = None
    """The served model of the library's crop encoder, the space the object tracks' vectors are made in; ``None``:
    the library has no video-track space, so no track gets a vector."""
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep


@dataclass
class State:
    """The job's checkpoint: what a later slice or attempt needs."""

    windows_done: int = 0
    in_flight_failures: int = 0
    transient_failures: int = 0
    route: str = VIDEO_GPU
    carry: Carry = field(default_factory=Carry)
    seen_events: int = 0
    """Events of the current stream (not kept): whether the engine had the video in flight when it failed."""
    takeovers: int = 0
    """Stale engine calls cancelled in this delivery (not kept)."""
    tracks_without_vector: int = 0
    """Tracks that came with an appearance vector which was not stored (no space, another model's, another width)."""
    copy_failed: bool = False
    """The copy job started this run because it could not make the analysis copy (a parameter of the job, not kept)."""

    def wire(self) -> dict[str, Any]:
        return {
            'windows_done': self.windows_done,
            'in_flight_failures': self.in_flight_failures,
            'transient_failures': self.transient_failures,
            'route': self.route,
            'poster': self.carry.poster.wire(),
            'pending': self.carry.pending.wire(),
            'prev_segment': self.carry.prev_segment,
            'fallback': self.carry.fallback.wire(),
            'failed_stills': self.carry.failed_stills,
            'tracks_without_vector': self.tracks_without_vector,
        }

    @classmethod
    def load(cls, saved: Mapping[str, Any] | None) -> State:
        saved = saved or {}
        carry = Carry(
            poster=Pick.load(saved.get('poster')),
            pending=Pick.load(saved.get('pending')),
            prev_segment=saved.get('prev_segment'),
            fallback=Pick.load(saved.get('fallback')),
            failed_stills=int(saved.get('failed_stills', 0)),
        )
        return cls(
            int(saved.get('windows_done', 0)),
            int(saved.get('in_flight_failures', 0)),
            int(saved.get('transient_failures', 0)),
            str(saved.get('route', VIDEO_GPU)),
            carry,
            tracks_without_vector=int(saved.get('tracks_without_vector', 0)),
        )


@dataclass(frozen=True)
class Refused:
    code: str
    basis: str | None = None
    """What an engine's refusal was made under; ``None`` for any other refusal."""


@dataclass(frozen=True)
class Finished:
    windows: int


Stop = JobResult | Paused | Yield
"""How a delivery ends other than by finishing or refusing the video: a result, a pause or the end of the slice."""


def pre_check(facts: VideoJobFacts) -> str | None:
    """The refusal the stored facts already decide (no call to the engine)."""
    return refusal_from_facts(facts.duration_s, facts.width, facts.height)


class LacksTasksError(Exception):
    """An engine is ready, but none of the ready ones runs this video's tasks."""


def pick_replica(
    statuses: Sequence[engine_client.ReplicaStatus], stated: bool
) -> tuple[str, pb.EngineStatus]:
    """The address and status of the ready engine that runs the tasks with the most free slots (then the shortest
    waiting line). ``stated``: the tasks are more than the fixed set a ``tasks_version`` 0 engine runs.

    Raises:
        VideoEngineSignInRefusedError: no engine is ready and one refuses this client.
        VideoEngineUnavailableError: no engine is ready.
        LacksTasksError: engines are ready and none runs the tasks.
    """
    ready = [(s.url, s.status) for s in statuses if s.usable and s.status is not None]
    if not ready:
        why = '; '.join(f'{s.url}: {s.reason or "not ready"}' for s in statuses) or 'no engine'
        if any(s.refused for s in statuses):
            raise engine_client.VideoEngineSignInRefusedError(
                f'the video engine refused this client ({why})'
            )
        raise engine_client.VideoEngineUnavailableError(f'no video engine is ready ({why})')
    able = [
        (s.url, s.status) for s in statuses if s.status is not None and s.runs_tasks(stated=stated)
    ]
    if not able:
        raise LacksTasksError(f'no ready video engine runs these tasks ({len(ready)} ready)')
    return max(able, key=lambda r: (r[1].slots_free, -r[1].waiting))


def build_request(
    facts: VideoJobFacts,
    state: State,
    *,
    path: str,
    priority: str,
    plan: RunChoice,
    tasks_version: int,
    crop_encoder: str | None,
) -> pb.AnalyseRequest:
    """The ``Analyse`` request for the next stream: from the resume point (from 0 s for a run that has stored
    nothing of its own yet), the registered facts and the run's tasks, alone after two engine failures. An engine
    that takes a task statement (``tasks_version`` 2) is told the detector by name, its classes in the detector's
    own labels, whether faces run and, with the detector, the library's crop encoder its object tracks' vectors are
    made in (``None``: none); one that runs a fixed set (version 0) is told only the faces switch and the interval,
    as the choice is that set (:func:`pick_replica` sees to it)."""
    tasks = plan.tasks
    request = pb.AnalyseRequest(
        video_ref=to_wire(facts.image_id),
        path=path,
        start_s=0.0 if starts_from_zero(facts) else facts.analysed_to_s or 0.0,
        # the analysis copy has the rotation applied to its pixels
        rotation_deg=0 if state.route == VIDEO_PREPARED else facts.rotation_deg,
        duration_s=facts.duration_s or 0.0,
        frame_rate=facts.frame_rate or 0.0,
        sample_every_s=tasks.sample_every_s,
        max_stills=MAX_FRAMES_PER_VIDEO,
        want_faces=tasks.faces,
        priority=pb.PRIORITY_FRESH if priority == 'fresh' else pb.PRIORITY_BACKLOG,
        solo=state.in_flight_failures >= SOLO_AFTER,
    )
    if tasks_version >= engine_client.TASKS_VERSION:
        request.MergeFrom(
            pb.AnalyseRequest(
                tasks_version=engine_client.TASKS_VERSION,
                run_objects=tasks.object_model is not None,
                object_model=tasks.object_model or '',
                classes=list(plan.labels),
                crop_encoder=(crop_encoder or '') if tasks.object_model is not None else '',
            )
        )
    return request


def model_ready(status: pb.EngineStatus, model: str) -> bool:
    """Whether the engine lists the detector as built and loaded."""
    return any(m.name == model and m.engine_built for m in status.models)


def _event_wait_s(status: pb.EngineStatus) -> float:
    return window_wait_bound_s(status.slots_total)


async def _store(
    ports: Ports, facts: VideoJobFacts, state: State, assembled: Assembled, *, first: bool
) -> None:
    """Write the kept stills, the window's rows in one transaction, then delete the superseded candidates and
    the still files the run's reset dropped. ``first``: the first window of a run that starts from zero, whose
    transaction carries the reset (a flagged video) and the record of what the run is made with."""
    for key, jpeg in assembled.to_write.items():
        await asyncio.to_thread(ports.blobs.write, key, jpeg)
    write = assembled.write
    if first:
        plan = ports.plan
        write = dataclasses.replace(
            write,
            start=RunStart(
                reset=facts.reanalyse_from_zero,
                choice=plan.record,
                stages=sorted(plan.choice.stages),
                sample_every_s=plan.tasks.sample_every_s,
            ),
        )
    stored = await ports.db.write_window(facts.photo_key, write)
    state.tracks_without_vector += stored.tracks_without_vector
    # a dropped file a new still of this window took the key of is the new still
    for key in [*assembled.to_delete, *(k for k in stored.dropped if k not in assembled.to_write)]:
        with contextlib.suppress(OSError):
            await asyncio.to_thread(ports.blobs.delete, key)
    state.windows_done += 1


async def _ended(ports: Ports, tracks: Sequence[pb.TrackEnded]) -> list[EndedTrack]:
    """The window's ended tracks with the registry's spelling of each class name."""
    names = await ports.class_names(sorted({t.class_name for t in tracks}))
    return [
        EndedTrack(
            t.track_no,
            names.get(t.class_name, t.class_name),
            t.start_s,
            t.end_s,
            t.best_t_s,
            [t.best_box.x1, t.best_box.y1, t.best_box.x2, t.best_box.y2],
            t.score,
            t.n_frames,
            list(t.appearance) or None,
            t.appearance_model or None,
        )
        for t in tracks
    ]


def _tracked_faces(still: pb.Still) -> list[TrackedFace]:
    return [TrackedFace(f.track_no, (f.box.x1, f.box.y1, f.box.x2, f.box.y2)) for f in still.faces]


def _objects(still: pb.Still) -> list[StillBox]:
    return [
        StillBox(
            'object',
            o.class_name,
            (o.box.x1, o.box.y1, o.box.x2, o.box.y2),
            o.score,
            track_no=o.track_no,
        )
        for o in still.objects
    ]


def _tracked_boxes(still: pb.Still) -> list[TrackBox]:
    """The boxes of the still's objects that have a track (``0`` is the engine's no track), each with its class, its
    place among the still's objects and its score."""
    return [
        TrackBox(
            o.track_no, (o.box.x1, o.box.y1, o.box.x2, o.box.y2), o.class_name, ordinal, o.score
        )
        for ordinal, o in enumerate(still.objects)
        if o.track_no
    ]


class _Window:
    """The stills of the window being read, analysed as they arrive."""

    def __init__(self, ports: Ports, names: dict[str, str]) -> None:
        self._ports = ports
        self._names = names
        """The registry's spelling of each class name met in this stream, so a name is asked for once."""
        self.stills: list[EngineStill] = []

    async def _registry_boxes(self, found: Sequence[StillBox]) -> list[StillBox]:
        """``found`` with each class as the registry spells it (a class the registry does not know yet is created
        under the detector group, as the tracks' are)."""
        new = sorted({b.class_name for b in found} - self._names.keys())
        if new:
            self._names.update(await self._ports.class_names(new))
        return [dataclasses.replace(b, class_name=self._names[b.class_name]) for b in found]

    async def add(self, still: pb.Still) -> None:
        analysis = await self._ports.analyse_still(still.jpeg, still.t_s)
        boxes: list[StillBox] = []
        if self._ports.plan.choice.keep_stills and isinstance(analysis, StillAnalysis):
            boxes = await self._registry_boxes([*_objects(still), *analysis.pose])
        self.stills.append(
            EngineStill(
                still.t_s,
                still.jpeg,
                _tracked_faces(still),
                analysis,
                boxes,
                _tracked_boxes(still),
                still.width,
                still.height,
            )
        )

    def check(self) -> None:
        raise_if_down([s.analysis for s in self.stills])


async def _window_end(
    ports: Ports,
    facts: VideoJobFacts,
    state: State,
    window: _Window,
    end: pb.WindowEnd,
    base: int,
    *,
    first: bool,
) -> None:
    window.check()
    assembled = assemble_window(
        window.stills,
        await _ended(ports, end.tracks),
        base=base,
        carry=state.carry,
        duration_s=facts.duration_s or 0.0,
        end_s=end.end_s,
        still_key=ports.still_key,
        keep_stills=ports.plan.choice.keep_stills,
        keep_every_still=ports.plan.choice.runs('open_vocab'),
        pick_vehicles=ports.plan.choice.runs('plates'),
    )
    await _store(ports, facts, state, assembled, first=first)


def _boundary(ctx: JobContext) -> Stop | None:
    """What a window boundary asks of the job: stop for a cancel, a pause or the end of the slice."""
    if ctx.cancelled():
        return JobResult({'cancelled': True})
    if ctx.paused():
        return Paused()
    if ctx.slice_due():
        return Yield()
    return None


async def _read_stream(
    ctx: JobContext,
    ports: Ports,
    facts: VideoJobFacts,
    state: State,
    url: str,
    request: pb.AnalyseRequest,
    wait_s: float,
) -> Stop | Finished | Refused:
    """Read one ``Analyse`` stream to its end, a refusal or a boundary that stops it."""
    first = starts_from_zero(facts)
    base, state.carry.segment_no = await ports.db.resume(facts.photo_key, from_zero=first)
    names: dict[str, str] = {}
    window = _Window(ports, names)
    state.seen_events = 0
    state.carry.start_stream()
    async with contextlib.aclosing(
        ports.engine.analyse(url, request, event_wait_s=wait_s)
    ) as events:
        async for event in events:
            kind = event.WhichOneof('event')
            state.seen_events += 1
            if kind == 'still':
                await window.add(event.still)
            elif kind == 'refusal':
                logger.warning(
                    'video_refused',
                    code=REFUSALS.get(event.refusal.code, 'video_unreadable'),
                    detail=event.refusal.detail[:300],
                    route=state.route,
                )
                return Refused(REFUSALS.get(event.refusal.code, 'video_unreadable'))
            else:
                end = event.window_end
                await _window_end(ports, facts, state, window, end, base, first=first)
                first = False
                window = _Window(ports, names)
                await ctx.checkpoint(state.wire())
                await _progress(ctx, facts, end)
                if end.done:
                    return Finished(state.windows_done)
                stop = _boundary(ctx)
                if stop is not None:
                    await ports.engine.cancel(url, request.video_ref)
                    return stop
    raise engine_client.VideoEngineUnavailableError(
        'the engine ended the stream before the last window'
    )


async def _progress(ctx: JobContext, facts: VideoJobFacts, end: pb.WindowEnd) -> None:
    total = int(facts.duration_s or 0.0)
    await ctx.progress(int(end.end_s), total or None, 'analysing')


async def _wait(ctx: JobContext, ports: Ports, seconds: float) -> Stop | None:
    """Wait ``seconds`` in one second steps, stopping early for a cancel, a pause or the end of the slice."""
    waited = 0.0
    while waited < seconds:
        stop = _boundary(ctx)
        if stop is not None:
            return stop
        await ports.sleep(min(TICK_S, seconds - waited))
        waited += TICK_S
    return None


async def _stream_loading_model(
    ctx: JobContext,
    ports: Ports,
    facts: VideoJobFacts,
    state: State,
    url: str,
    request: pb.AnalyseRequest,
    status: pb.EngineStatus,
) -> Stop | Finished | Refused:
    """The stream, with the detector loaded first when the engine does not list it ready. After
    ``model_not_loaded`` (an idle unload between ``Status`` and the call) the model it names is loaded, the
    detector by the video engine and any other through :attr:`Ports.prepare`, and the call is made again. A
    second ``model_not_loaded`` for one model, or one that names none, is
    :class:`~src.clients.video_engine.VideoEngineModelNotLoadedError` to the caller, which refuses the video."""
    model = ports.plan.tasks.object_model
    stated = request.tasks_version >= engine_client.TASKS_VERSION
    held = [m.name for m in status.models if m.engine_built]
    if stated and model is not None and not model_ready(status, model):
        await _load_detector(ports, url, model, held)
    wait_s = _event_wait_s(status)
    loaded: set[str] = set()
    while True:
        try:
            return await _read_stream(ctx, ports, facts, state, url, request, wait_s)
        except engine_client.VideoEngineModelNotLoadedError as exc:
            if not stated or exc.model is None or exc.model in loaded:
                raise
            loaded.add(exc.model)
            if exc.model == model:
                await _load_detector(ports, url, model, held)
            else:
                await ports.prepare([exc.model], held)


async def _load_detector(ports: Ports, url: str, model: str, keep: Sequence[str]) -> None:
    """The detector resident (an idle model making room for it), then registered with the video engine."""
    await ports.prepare([model], keep)
    await ports.engine.load_model(url, model)


async def _attempt(
    ctx: JobContext, ports: Ports, facts: VideoJobFacts, state: State, priority: str
) -> Stop | Finished | Refused:
    """One stream on the freest engine that runs the tasks: its status, the request, the events."""
    statuses = await ports.engine.statuses()
    url, status = pick_replica(statuses, not runs_fixed_set(ports.plan))
    unloaded = engine_client.ReplicaStatus(url, status).unloaded
    if unloaded:
        await ports.prepare(unloaded, [m.name for m in status.models if m.engine_built])
    async with ports.media_path(state.route) as path:
        request = build_request(
            facts,
            state,
            path=str(path),
            priority=priority,
            plan=ports.plan,
            tasks_version=status.tasks_version,
            crop_encoder=ports.crop_encoder,
        )
        try:
            return await _stream_loading_model(ctx, ports, facts, state, url, request, status)
        except engine_client.VideoEngineAlreadyRunningError:
            # This job owns the video's one analysis (the exclusive group), so the engine's call is a stale one.
            await ports.engine.cancel(url, request.video_ref)
            raise


async def _backoff(
    ctx: JobContext, ports: Ports, state: State, error: Exception
) -> Stop | Refused | None:
    """Count an unavailable engine, a window past its bound or a photo engine that was down; ``None`` to try
    again after the wait, else the outcome that ends the job."""
    unavailable = isinstance(error, engine_client.VideoEngineUnavailableError)
    drain = (
        isinstance(error, engine_client.VideoEngineUnavailableError)
        and error.resume_at_s is not None
    )
    in_flight = isinstance(error, engine_client.VideoEngineTimeoutError) or (
        unavailable and not drain and state.seen_events > 0
    )
    if in_flight:
        state.in_flight_failures += 1
        if state.in_flight_failures >= REFUSE_AFTER:
            return Refused(ENGINE_FAILED)
    elif not drain:
        state.transient_failures += 1
    spent = state.in_flight_failures + state.transient_failures
    if spent > len(BACKOFF_S):
        raise JobFailedError(
            'video_engine_unavailable', f'the video engine did not answer: {error}'
        )
    logger.warning(
        'video_engine_retry', error=type(error).__name__, spent=spent, in_flight=in_flight
    )
    await ctx.checkpoint(state.wire())
    return await _wait(ctx, ports, BACKOFF_S[max(spent - 1, 0)])


async def _finish(ports: Ports, facts: VideoJobFacts, state: State) -> JobResult:
    """After the last window: the poster through the photo engine, the video's own vector, signals and
    ledger, then the jobs that follow an analysed video."""
    for key in state.carry.settle():
        with contextlib.suppress(OSError):
            await asyncio.to_thread(ports.blobs.delete, key)
    pick = state.carry.poster_pick()
    result: PosterResult | None = None
    if pick.key is not None:
        jpeg = await asyncio.to_thread(ports.blobs.read, pick.key)
        result = await ports.poster_call(jpeg)
    await ports.db.finish_video(
        facts.photo_key, pick.t_s, result, state.route, faces=ports.plan.tasks.faces
    )
    queued = await ports.follow_ups(True)
    return JobResult(
        {
            'windows': state.windows_done,
            'failed_stills': state.carry.failed_stills,
            'tracks_without_vector': state.tracks_without_vector,
            'poster_t_s': pick.t_s,
            'media_s': facts.duration_s or 0.0,
            'follow_ups': queued,
        },
        with_errors=state.carry.failed_stills > 0,
    )


async def _refuse(
    ports: Ports, facts: VideoJobFacts, code: str, basis: str | None = None
) -> JobResult:
    """Refuse the video. The jobs that read the file (its captions) follow only a refusal of the file itself: a
    refusal of the tasks chosen (:data:`~src.domain.video_analysis.REOPEN_REASONS`) never read it, and the video
    is opened again when the cause is gone."""
    await ports.db.refuse(facts.photo_key, code, basis=basis)
    queued = {} if code in REOPEN_REASONS else await ports.follow_ups(False)
    return JobResult(
        {'refused': code, 'words': REFUSAL_WORDS.get(code, code), 'follow_ups': queued}
    )


async def refuse_choice(db: VideoDb, facts: VideoJobFacts, code: str) -> JobResult:
    """End a job whose tasks cannot run: the ledger row is ``failed`` with the code and nothing stored is touched.
    Nothing follows the video (no job reads a file the analysis never opened)."""
    await db.refuse(facts.photo_key, code)
    return JobResult({'refused': code, 'words': REFUSAL_WORDS.get(code, code), 'follow_ups': {}})


async def _refusal_basis(ports: Ports) -> str:
    """What the engine's refusal of these tasks is made under: the plan's basis and what the ready engines run now.
    An engine that cannot be asked is an empty set, which differs from any set with an engine in it."""
    try:
        engines = engine_client.engine_fingerprint(await ports.engine.statuses())
    except engine_client.VideoEngineError:
        engines = ''
    return f'{ports.plan.basis}:{engines}'


async def _conclude(
    ctx: JobContext,
    ports: Ports,
    facts: VideoJobFacts,
    state: State,
    outcome: Stop | Finished | Refused,
) -> Stop | None:
    """What a finished stream means: the end of the video, a refusal (``None``: the analysis copy is ready,
    read it) or a stop at a boundary. A refusal the copy could cure is refused as it is when the copy job has
    just failed to make the copy: it started this run to say so, and the engine's word is the cause."""
    if isinstance(outcome, Finished):
        return await _finish(ports, facts, state)
    if not isinstance(outcome, Refused):
        return outcome
    if outcome.code in COPY_REFUSALS and state.route == VIDEO_GPU and not state.copy_failed:
        copy = await ports.db.request_analysis_copy()
        if copy == 'ready':
            state.route = VIDEO_PREPARED
            await ctx.checkpoint(state.wire())
            return None
        if copy == 'failed':
            return await _refuse(ports, facts, outcome.code)
        await ports.db.mark_waiting_for_copy(facts.photo_key)
        return JobResult({'waiting': ANALYSIS_COPY})
    return await _refuse(ports, facts, outcome.code)


async def _opening_state(ctx: JobContext, ports: Ports, copy_failed: bool) -> State:
    """The state a delivery starts from: the checkpoint's, except that a video flagged for a new analysis while the
    job was paused starts clean (the checkpoint's carry belongs to the run being replaced)."""
    state = State.load(ctx.resume_from)
    state.copy_failed = copy_failed
    opening = await ports.db.facts()
    if opening is not None and opening.reanalyse_from_zero:
        return State(route=state.route, copy_failed=copy_failed)
    return state


async def _rejection(ports: Ports, exc: engine_client.VideoEngineError) -> Refused:
    """The refusal of an engine that would not take the tasks: a model it cannot read is the model's fault (put it
    right, then the video opens again); any other is kept with what it was made under."""
    if str(exc).startswith(engine_client.MODEL_UNREADABLE):
        return Refused(MODEL_MISSING)
    return Refused(TASKS_REJECTED, await _refusal_basis(ports))


def _refused_job(error: engine_client.VideoEngineRejectedError) -> JobFailedError:
    """How the job ends on an engine that will not take the call: who is calling, or what is asked."""
    if isinstance(error, engine_client.VideoEngineSignInRefusedError):
        return EngineCredentialsRefusedError(VIDEO_REFUSED_MESSAGE)
    return JobFailedError('video_engine_rejected', str(error))


async def analyse(
    ctx: JobContext, ports: Ports, *, priority: str, copy_failed: bool = False
) -> Stop:
    """Analyse one video until it is done, refused, paused or the slice ends."""
    state = await _opening_state(ctx, ports, copy_failed)
    if await ports.db.analysis_copy_ready():
        state.route = VIDEO_PREPARED
    while True:
        facts = await ports.db.facts()
        if facts is None or facts.trashed:
            return JobResult({'skipped': 'the video is gone or in the trash'})
        if (code := pre_check(facts)) is not None:
            return await _refuse(ports, facts, code)
        outcome: Stop | Refused | None
        try:
            streamed = await _attempt(ctx, ports, facts, state, priority)
        except engine_client.VideoEngineBusyError:
            outcome = await _wait(ctx, ports, BUSY_WAIT_S)
        except engine_client.VideoEngineAlreadyRunningError as exc:
            state.takeovers += 1
            if state.takeovers <= TAKEOVER_TRIES:
                outcome = await _wait(ctx, ports, TAKEOVER_WAIT_S)
            else:
                outcome = await _backoff(ctx, ports, state, exc)
        except LacksTasksError as exc:
            logger.warning('video_engine_lacks_tasks', detail=str(exc))
            outcome = Refused(LACKS_TASKS)
        except (
            engine_client.VideoEngineTasksRejectedError,
            engine_client.VideoEngineModelNotLoadedError,
        ) as exc:
            logger.warning('video_tasks_rejected', error=type(exc).__name__, detail=str(exc)[:300])
            outcome = await _rejection(ports, exc)
        except engine_client.VideoEngineRejectedError as exc:
            raise _refused_job(exc) from None
        except (
            engine_client.VideoEngineUnavailableError,
            engine_client.VideoEngineTimeoutError,
            PhotoEngineDownError,
        ) as exc:
            outcome = await _backoff(ctx, ports, state, exc)
        else:
            outcome = await _conclude(ctx, ports, facts, state, streamed)
        if isinstance(outcome, Refused):
            outcome = await _refuse(ports, facts, outcome.code, outcome.basis)
        if outcome is not None:
            return outcome
