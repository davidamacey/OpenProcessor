"""The job ``privacy_video_burn``: make the burned copy of one video (plan 15 sections 4.10 and 4.11).

``params['copy_keys']`` names one ``outbound_copies`` row of part ``video`` (``params['image_id']`` is the job's
exclusive scope). The job

1. reads the row, the video and its boxes again (Q13) and recomputes the box revision and the ledger stamp (Q18): a
   copy whose video is gone, whose analysis is no longer settled or whose key moved is **superseded** (its row is
   deleted; nothing was written) and the next request makes a new key;
2. refuses on a worker that proved no NVENC (``failed(encoder_unavailable)``): the job has no CPU encoder;
3. probes the source, draws the boxes per frame (:func:`src.domain.video_burn.frame_boxes`) and plans
   (:func:`src.domain.video_burn.decide`): a copy, the segment path, or the full path with its reason;
4. on the segment path splits, burns each dirty run (each burned part staged in the store under ``parts/`` and
   listed in the job's checkpoint with its SHA-256, so a job delivered again reuses it), joins, probes the joined file
   and checks it (:func:`src.domain.video_burn.check_join`); a failed check throws the join away and runs the full
   path with ``join_check_failed``;
5. commits ``video.mp4`` whole (``reserve_path`` then ``commit``) only after the check, ends the row ``ready`` with
   ``method``, ``fallback`` and ``bytes``, and removes the staged parts.

No database transaction is open across an ffmpeg run. The result carries what decoded and encoded
(:func:`gpu_media.record`) and the seconds of each step; the logs carry counts and codes only.
"""

from __future__ import annotations

import asyncio
import errno
import hashlib
import logging
import shutil
import time
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Final, Protocol

from src.clients.storage.roots import build_rooted_store
from src.config.project_context import current_project_key
from src.config.queue import TaskQueues
from src.config.storage import storage_root_paths
from src.db.repos import (
    library_video_reads,
    outbound_copies as copies,
    photo_reads,
    worker_liveness,
)
from src.domain.job_failure import JobFailedError
from src.domain.outbound_keys import (
    copy_folder,
    part_key,
    parts_folder,
    video_key as video_file_key,
)
from src.domain.redaction import parse_styles
from src.domain.storage_keys import STORE_ROOT
from src.domain.video_burn import (
    CopyPlan,
    Edits,
    FullPlan,
    SegmentPlan,
    check_join,
    decide,
    frame_boxes,
    frame_order,
    output_size,
)
from src.domain.video_codec import facts_of_row
from src.domain.wire_ids import to_uuid
from src.services.jobs.bound import bound_job_project
from src.services.library.job_scratch import scratch_folder
from src.services.library.video import ffmpeg, gpu_media, job_common
from src.services.library.video.job_common import source_file
from src.services.privacy.outbound import VIDEO, video_key
from src.services.privacy.video_burn.probe import BurnRunError
from src.services.privacy.video_burn.run import FfmpegEngine, audio_copied
from src.tasks.runtime.context import JobResult


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from src.db.repos.outbound_copies import CopyRow
    from src.domain.video_burn import BurnFallback, Plan, StreamFacts, TrackRect
    from src.domain.video_codec import VideoFacts
    from src.services.privacy.outbound import VideoKey
    from src.services.privacy.video_burn.probe import Probe
    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)

KIND: Final = 'privacy_video_burn'
SOFT_LIMIT_S: Final = 2 * 60 * 60
LIMIT_MARGIN_S: Final = 120
SCRATCH_KIND: Final = 'video-burn'
_CHUNK: Final = 1024 * 1024


class Store(job_common.Store, Protocol):
    """The rooted store as the job uses it: the preparation jobs' part, and whether a staged part is there."""

    def exists(self, key: str) -> bool: ...


class Engine(Protocol):
    """The runs of the burn-in (:class:`~src.services.privacy.video_burn.run.FfmpegEngine`)."""

    def probe(self, src: Path, video: VideoFacts) -> Probe: ...

    def split(
        self, src: Path, video: VideoFacts, cut_times: Sequence[float], folder: Path
    ) -> list[Path]: ...

    def burn(self, src: Path, video: VideoFacts, stream: StreamFacts, *, start_s: float,
             boxes: Mapping[int, Sequence[TrackRect]], times: Sequence[float], folder: Path,
             name: str) -> Path: ...  # fmt: skip

    def join(
        self, parts: Sequence[Path], src: Path, video: VideoFacts, stream: StreamFacts, folder: Path
    ) -> Path: ...

    def full(self, src: Path, video: VideoFacts, stream: StreamFacts, *,
             boxes: Mapping[int, Sequence[TrackRect]], times: Sequence[float], folder: Path) -> Path: ...  # fmt: skip

    def copy(self, src: Path, video: VideoFacts, folder: Path) -> Path: ...


@dataclass
class _Made:
    method: str
    fallback: str | None
    size: int
    timings_s: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class _Copy:
    """One copy being made: its row, its video and the keys of its files."""

    row: CopyRow
    project_key: int
    image_id: str
    video: Mapping[str, Any]
    facts: VideoFacts
    key: VideoKey

    @property
    def final(self) -> str:
        return video_file_key(self.project_key, self.image_id, self.row.copy_id)

    def part(self, name: str) -> str:
        return part_key(self.project_key, self.image_id, self.row.copy_id, name)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _stage(store: Store, path: Path, key: str) -> None:
    """Write the local file ``path`` to ``key`` whole: a reader sees the whole file or none (blocking)."""
    part = f'{key}.part'
    shutil.copyfile(path, store.reserve_path(part))
    store.commit(part, key)


def _fetch(store: Store, key: str, dest: Path) -> bool:
    """Copy a staged file into ``dest``; ``False`` when it is not there (blocking)."""
    if store.remote(STORE_ROOT):
        if not store.exists(key):
            return False
        store.fetch(key, dest)
        return True
    found = store.local_path_for(key)
    if not found.is_file():
        return False
    shutil.copyfile(found, dest)
    return True


async def capabilities(ctx: JobContext) -> tuple[bool, bool]:
    """``(nvenc, nvdec)`` the ``media_transcode`` worker proved at start-up (``encoder_check``)."""
    async with ctx.session() as session:
        nvenc = await worker_liveness.live_capable(session, TaskQueues.MEDIA_TRANSCODE, 'nvenc')
        nvdec = await worker_liveness.live_capable(session, TaskQueues.MEDIA_TRANSCODE, 'nvdec')
    return nvenc, nvdec


class _Clock:
    def __init__(self, timings: dict[str, float]) -> None:
        self._timings = timings

    async def step(self, name: str, work: Callable[[], Any]) -> Any:
        started = time.monotonic()
        try:
            return await asyncio.to_thread(work)
        finally:
            self._timings[name] = round(
                self._timings.get(name, 0.0) + time.monotonic() - started, 3
            )


async def _reused(
    ctx: JobContext, store: Store, copy: _Copy, name: str, staged: Mapping[str, str], folder: Path
) -> Path | None:
    """The staged part ``name`` the checkpoint lists, fetched and checked by its hash; ``None`` to make it again."""
    want = staged.get(name)
    if want is None:
        return None
    dest = folder / f'staged_{name}'
    if not await asyncio.to_thread(_fetch, store, copy.part(name), dest):
        return None
    if await asyncio.to_thread(_sha256, dest) != want:
        logger.warning('video_burn_part_changed job_id=%s', ctx.job_id)
        return None
    return dest


async def _segments(
    ctx: JobContext,
    engine: Engine,
    store: Store,
    copy: _Copy,
    work: tuple[Path, Path, Probe, Mapping[int, list[TrackRect]]],
    plan: SegmentPlan,
    clock: _Clock,
) -> Path:
    """Split, burn the dirty runs (reusing the parts the checkpoint lists) and join; the joined file."""
    src, folder, probe, boxes = work
    tb, times = probe.facts.time_base, probe.times
    frame_of = {packet: frame for frame, packet in enumerate(frame_order(probe.video))}
    half = probe.video[0].duration * tb / 2
    cuts = [float(p.start_pts * tb - half) - probe.start_s for p in plan.parts[1:]]
    files: list[Path | None] = [None] * len(plan.parts)
    if any(not p.burn for p in plan.parts):
        split = await clock.step('split', lambda: engine.split(src, copy.facts, cuts, folder))
        files = list(split)
    resume = ctx.resume_from if isinstance(ctx.resume_from, dict) else {}
    staged: dict[str, str] = dict(resume.get('parts') or {})
    for index, part in enumerate(plan.parts):
        if not part.burn:
            continue
        name = f'{part.first}-{part.end}'
        reused = await _reused(ctx, store, copy, f'{name}.mp4', staged, folder)
        if reused is not None:
            files[index] = reused
            continue
        frames = sorted(frame_of[k] for k in range(part.first, part.end))
        local = {j: boxes[f] for j, f in enumerate(frames) if f in boxes}
        local_times = [times[f] - times[frames[0]] for f in frames]
        start_s = float(part.start_pts * tb) - probe.start_s
        burn = partial(
            engine.burn, src, copy.facts, probe.facts, start_s=start_s, boxes=local,
            times=local_times, folder=folder, name=name,
        )  # fmt: skip
        burned: Path = await clock.step('burn', burn)
        staged[f'{name}.mp4'] = await asyncio.to_thread(_sha256, burned)
        await asyncio.to_thread(_stage, store, burned, copy.part(f'{name}.mp4'))
        await ctx.checkpoint({'parts': staged})
        files[index] = burned
    parts = [f for f in files if f is not None]
    joined: Path = await clock.step(
        'join', lambda: engine.join(parts, src, copy.facts, probe.facts, folder)
    )
    return joined


async def _checked(
    engine: Engine, copy: _Copy, joined: Path, probe: Probe, plan: SegmentPlan, clock: _Clock
) -> bool:
    """Whether the joined file kept the source (a failure's codes go to the log)."""
    out = await clock.step('check', lambda: engine.probe(joined, copy.facts))
    sets = probe.facts.config.parameter_sets if probe.facts.config is not None else frozenset()
    failures = check_join(
        probe.probed(sets), out.probed(sets), plan, audio_copied=audio_copied(copy.facts)
    )
    if failures:
        logger.warning('video_burn_join_check_failed codes=%s', ','.join(failures))
    return not failures


async def _make(ctx: JobContext, engine: Engine, store: Store, copy: _Copy) -> _Made:
    """Probe, plan, run and commit the copy's file."""
    made = _Made('', None, 0)
    clock = _Clock(made.timings_s)
    async with (
        source_file(store, copy.video['path'], copy.video['source_state']) as src,
        scratch_folder(SCRATCH_KIND) as folder,
    ):
        probe: Probe = await clock.step('probe', lambda: engine.probe(src, copy.facts))
        width, height = output_size(probe.facts)
        styles = parse_styles(copy.row.styles).by_kind()
        boxes = frame_boxes(
            copy.key.tracks, styles, copy.key.interval_s, probe.times, width, height
        )
        edits = Edits(copy.video.get('start_offset_s'))
        plan: Plan = decide(probe.facts, probe.video, edits, frozenset(boxes))
        out: Path | None = None
        fallback: BurnFallback | None = plan.fallback if isinstance(plan, FullPlan) else None
        if isinstance(plan, CopyPlan):
            out = await clock.step('copy', lambda: engine.copy(src, copy.facts, folder))
            made.method = 'copy'
        elif isinstance(plan, SegmentPlan):
            joined = await _segments(
                ctx, engine, store, copy, (src, folder, probe, boxes), plan, clock
            )
            if await _checked(engine, copy, joined, probe, plan, clock):
                out, made.method = joined, 'segments'
            else:
                fallback = 'join_check_failed'
        if out is None:
            out = await clock.step(
                'full',
                lambda: engine.full(
                    src, copy.facts, probe.facts, boxes=boxes, times=probe.times, folder=folder
                ),
            )
            made.method, made.fallback = 'full', fallback
        made.size = out.stat().st_size
        await clock.step('commit', lambda: _stage(store, out, copy.final))
    return made


def _reason(exc: BaseException) -> str:
    if isinstance(exc, BurnRunError):
        return exc.reason
    if isinstance(exc, JobFailedError):
        return exc.code
    if isinstance(exc, ffmpeg.InputRefusedError):
        return exc.reason
    if isinstance(exc, ffmpeg.FfmpegUnavailableError):
        return 'encoder_unavailable'
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return 'out_of_space'
    return 'source_unreadable'


async def _read(
    ctx: JobContext, project: uuid.UUID, project_key: int
) -> tuple[CopyRow | None, _Copy | None]:
    """The pending row and, when its key still holds, the copy to make."""
    async with ctx.session() as session:
        rows = await copies.read_copies(session, project, [int(ctx.params['copy_keys'][0])])
    row = next((r for r in rows if r.state == 'pending' and r.part == VIDEO), None)
    if row is None:
        return None, None
    async with ctx.session() as session:
        photo = (await photo_reads.photo_sources_by_key(session, project, [row.photo_key])).get(
            row.photo_key
        )
        video = (
            None
            if photo is None
            else await library_video_reads.video_by_image_id(
                session, project, to_uuid(photo.image_id)
            )
        )
        key = None if photo is None or video is None else await video_key(
            session, project, photo, row.styles
        )  # fmt: skip
    if photo is None or video is None or key is None:
        return row, None
    if key.digest != row.box_digest or key.stamp != row.ledger_stamp:
        return row, None
    return row, _Copy(row, project_key, photo.image_id, video, facts_of_row(video), key)


async def _fail(ctx: JobContext, project: uuid.UUID, row: CopyRow, reason: str) -> None:
    async with ctx.session() as session:
        await copies.mark_failed(session, project, row.copy_key, reason)


async def _ready(ctx: JobContext, project: uuid.UUID, row: CopyRow, made: _Made) -> bool:
    async with ctx.session() as session:
        return await copies.mark_ready(
            session,
            project,
            row.copy_key,
            method=made.method,
            size=made.size,
            fallback=made.fallback,
        )


async def execute(
    ctx: JobContext,
    *,
    project: uuid.UUID,
    project_key: int,
    store: Store,
    make_engine: Callable[[bool], Engine],
) -> dict[str, Any]:
    """Make the copy ``ctx.params`` names (see the module docstring).

    Raises:
        STORE_ERRORS: the store could not be reached (the job is tried again).
    """
    row, copy = await _read(ctx, project, project_key)
    if row is None:
        return {'skipped': 'the copy is not pending'}
    if copy is None:
        async with ctx.session() as session:
            await copies.delete_copies(session, project, [row.copy_key])
        return {'superseded': 1}
    folder = copy_folder(project_key, copy.image_id, row.copy_id)
    nvenc, nvdec = await capabilities(ctx)
    if not nvenc:
        await _fail(ctx, project, row, 'encoder_unavailable')
        return {'failed': 'encoder_unavailable'}
    try:
        made = await _make(ctx, make_engine(nvdec), store, copy)
    except (
        BurnRunError,
        JobFailedError,
        ffmpeg.InputRefusedError,
        ffmpeg.FfmpegUnavailableError,
        OSError,
    ) as exc:
        reason = _reason(exc)
        if reason == 'cancelled':
            return {'cancelled': True}
        await asyncio.to_thread(store.delete_prefix, folder)
        await _fail(ctx, project, row, reason)
        logger.warning('video_burn_failed job_id=%s reason=%s', ctx.job_id, reason)
        return {'failed': reason}
    if not await _ready(ctx, project, row, made):
        await asyncio.to_thread(store.delete_prefix, folder)
        return {'superseded': 1}
    await asyncio.to_thread(
        store.delete_prefix, parts_folder(project_key, copy.image_id, row.copy_id)
    )
    decode = gpu_media.plan_decode(copy.facts, nvdec, frames='system')
    return {
        'method': made.method,
        'fallback': made.fallback,
        'bytes': made.size,
        'timings_s': made.timings_s,
        **gpu_media.record('burn', encoder=gpu_media.NVENC_ONLY, decode=decode),
    }


async def run_burn_job(ctx: JobContext) -> JobResult:
    """The handler of ``privacy_video_burn``.

    Raises:
        STORE_ERRORS: the store could not be reached (the job is tried again).
    """
    deadline = time.monotonic() + SOFT_LIMIT_S - LIMIT_MARGIN_S

    def engine(nvdec: bool) -> Engine:
        return FfmpegEngine(nvdec=nvdec, deadline=deadline, cancelled=ctx.cancelled)

    async with bound_job_project(ctx) as project:
        result = await execute(
            ctx,
            project=project,
            project_key=current_project_key(),
            store=build_rooted_store(storage_root_paths()),
            make_engine=engine,
        )
    logger.info(
        'privacy_video_burn job_id=%s method=%s fallback=%s failed=%s',
        ctx.job_id,
        result.get('method'),
        result.get('fallback'),
        result.get('failed'),
    )
    return JobResult(result)
