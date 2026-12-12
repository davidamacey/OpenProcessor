"""The prompt job (kind ``library_video_open_vocab``): the active SAM 3 prompt set run on a video's kept stills.

It follows the analysis of a video whose choice has the stage ``open_vocab`` (and so keeps every sampled still, up to
``MAX_FRAMES_PER_VIDEO``), never runs inline in the analysis and never per frame: a segmenter call is tens to hundreds
of milliseconds per still, against a still every 2 s of up to 16 videos at once, and ``sam3rs``'s tracking takes
clicks on frame 0 only (plan 13 section 4.7).

The pass is the photo pass's own: :func:`~src.services.curation.open_vocab_run.plan_open_vocab_image` gates, calls
:func:`~src.services.detection.segmenter_http.segment_prompts_once` once per still with every prompt, and selects
the hits (score floor, size, NMS, instance cap); the hits become boxes of source ``open_vocab`` on the still (the
target's class, as the registry spells it; the mask outline when the target
asks for masks), under the analyser of the set's revision (``open_vocab_run.open_vocab_origin``). A still's boxes
are replaced as a set, so a run again never holds two.

Stills are read in pages by a time cursor. A page is segmented in full before it is written: a segmenter outage
(``SegmenterCallError``) is tried again a bounded number of times with a backoff, then fails the job with the code
``segmenter_unavailable`` and nothing of that page written (an outage is never "no hit"; the earlier pages stay, a
run again repeats them harmlessly). The video's analysis is already done and stays done. A job with no active set,
or a set with nothing enabled, ends at once with the reason; it never guesses a set.

The boxes go to a labeling project with the send (:mod:`~src.services.library.video.send_stills`), where each is an
item. Only ``video_still_boxes`` is written, no item of the library, so the lock rule has nothing to guard here.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Protocol

from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.clients.storage.roots import build_rooted_store
from src.config.storage import storage_root_paths
from src.core.logging import get_logger
from src.db.repos import video_prompt_reads as reads
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.video_frames import video_facts
from src.db.repos.video_still_boxes import BoxAnalysers, StillBoxWrite, replace_still_boxes
from src.domain.job_failure import JobFailedError
from src.services.curation.open_vocab_run import (
    open_vocab_origin,
    plan_open_vocab_image,
    polygon_points,
    resolve_target_classes,
)
from src.services.curation.reprocess_open_vocab import current_active_set
from src.services.detection.segmenter_http import SegmenterCallError, segment_image_prompts_http
from src.services.jobs.bound import bound_job_project
from src.tasks.runtime.context import JobResult


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.services.curation.open_vocab_run import ImagePlan, SegmentImage
    from src.services.detection.open_vocab_select import Hit
    from src.services.detection.open_vocab_set import OpenVocabSet, OpenVocabTarget
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

KIND: Final = 'library_video_open_vocab'
SOURCE: Final = 'open_vocab'
"""The ``video_still_boxes.source`` of a prompt hit."""
PAGE: Final = 8
"""Stills per page: one read, one segmenter call each, one class lookup and one write."""
OUTAGE_ATTEMPTS: Final = 3
OUTAGE_BACKOFF_S: Final = 5.0
"""A still's segmenter call is tried this many times, waiting 5 s, then 10 s, before the job fails."""
STAGE: Final = 'prompts'
NO_SET: Final = 'no open-vocabulary set is active'
NO_TARGETS: Final = 'the active open-vocabulary set has no enabled target'
VIDEO_GONE: Final = 'the video is gone, in the trash or not analyzed yet'


class PromptsDb(Protocol):
    """What the pass reads and writes of the video's rows."""

    async def stills(self, after_t: float) -> list[reads.KeptStill]: ...

    async def classes_on(self, frames: Sequence[int]) -> dict[int, tuple[str, ...]]: ...

    async def write(self, boxed: Mapping[int, Sequence[StillBoxWrite]]) -> None: ...


ReadStill = Callable[[str], Awaitable[bytes]]
Sleep = Callable[[float], Awaitable[None]]


@dataclass
class PromptsResult:
    """What a pass did."""

    stills: int = 0
    boxed_stills: int = 0
    boxes: int = 0
    unreadable: int = 0
    """Kept stills whose file the store could not read: counted, never taken for "no hit"."""
    skipped_discovery_targets: int = 0
    """Enabled targets with no class: on photos a hit is a proposal a person names, and a still's box has no such
    state, so they run on photos only."""
    skipped_gate: int = 0
    """Stills no target was asked on (the gate spent no call)."""
    cancelled: bool = False
    dropped: dict[str, int] = field(default_factory=dict)

    def counts(self) -> dict[str, Any]:
        return {
            'stills': self.stills,
            'boxed_stills': self.boxed_stills,
            'boxes': self.boxes,
            'unreadable': self.unreadable,
            'skipped_gate': self.skipped_gate,
            'skipped_discovery_targets': self.skipped_discovery_targets,
            **({'cancelled': True} if self.cancelled else {}),
            **{f'dropped_{k}': v for k, v in sorted(self.dropped.items())},
        }


def _boxes(
    hits: Sequence[Hit],
    by_target: Mapping[tuple[str, str], OpenVocabTarget],
    spelled: Mapping[str, str],
) -> list[StillBoxWrite]:
    """The still's hits as boxes, best first (the order the selection keeps them in)."""
    out: list[StillBoxWrite] = []
    for ordinal, hit in enumerate(hits):
        points = (
            polygon_points(hit.candidate) if by_target[(hit.prompt, hit.class_name)].mask else None
        )
        out.append(
            StillBoxWrite(
                SOURCE,
                ordinal,
                None,
                spelled[hit.class_name],
                hit.candidate.bbox_norm,
                hit.candidate.score,
                mask_polygon=None if points is None else [c for point in points for c in point],
            )
        )
    return out


async def _segment_still(
    jpeg: bytes,
    ov: OpenVocabSet,
    targets: tuple[OpenVocabTarget, ...],
    segment: SegmentImage,
    names: Sequence[str],
    sleep: Sleep,
) -> ImagePlan:
    """The plan of one still. A segmenter outage is tried again :data:`OUTAGE_ATTEMPTS` times in all; the last one
    ends the job (nothing was written by the call)."""
    try:
        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(SegmenterCallError),
            stop=stop_after_attempt(OUTAGE_ATTEMPTS),
            wait=wait_exponential(multiplier=OUTAGE_BACKOFF_S, exp_base=2),
            sleep=sleep,
            reraise=True,
        ):
            with attempt:
                return await plan_open_vocab_image(
                    None, jpeg, ov, targets, segment=segment, subject_names=names
                )
    except SegmenterCallError as exc:
        raise JobFailedError('segmenter_unavailable', str(exc)) from exc
    raise AssertionError('unreachable')  # pragma: no cover - AsyncRetrying always yields


async def run_prompts(
    db: PromptsDb,
    read_still: ReadStill,
    ov: OpenVocabSet,
    *,
    segment: SegmentImage,
    cancelled: Callable[[], bool] = lambda: False,
    on_page: Callable[[PromptsResult], Awaitable[None]] | None = None,
    sleep: Sleep = asyncio.sleep,
) -> PromptsResult:
    """Run the enabled targets of ``ov`` on every kept still of the video, a page at a time.

    Raises:
        JobFailedError: ``segmenter_unavailable`` when a still's call failed every attempt; the page it was in is
            not written.
    """
    targets = tuple(t for t in ov.enabled_targets if t.class_name)
    by_target = {(t.prompt, t.class_name): t for t in targets}
    result = PromptsResult(skipped_discovery_targets=len(ov.enabled_targets) - len(targets))
    if not targets:
        return result
    after = reads.FIRST_STILL_AFTER_S
    while True:
        if cancelled():
            result.cancelled = True
            return result
        page = await db.stills(after)
        if not page:
            return result
        on_stills = await db.classes_on([s.video_frame_key for s in page])
        found: dict[int, list[Hit]] = {}
        for still in page:
            try:
                jpeg = await read_still(still.still_key)
            except OSError as exc:
                logger.warning('prompt_still_unreadable', still_key=still.still_key, error=str(exc))
                result.unreadable += 1
                continue
            plan = await _segment_still(
                jpeg, ov, targets, segment, on_stills.get(still.video_frame_key, ()), sleep
            )
            if not plan.ran:
                result.skipped_gate += 1
                continue
            found[still.video_frame_key] = plan.selection.kept
            for _hit, reason in plan.selection.dropped:
                result.dropped[reason] = result.dropped.get(reason, 0) + 1
        names = {h.class_name for hits in found.values() for h in hits}
        classes = await resolve_target_classes(names)
        spelled = {name: classes[name].class_name for name in names}
        boxed = {frame: _boxes(hits, by_target, spelled) for frame, hits in found.items()}
        await db.write(boxed)
        result.stills += len(page)
        result.boxed_stills += sum(1 for b in boxed.values() if b)
        result.boxes += sum(len(b) for b in boxed.values())
        after = page[-1].t_s
        if on_page is not None:
            await on_page(result)


class _Db:
    """The database port of one video in the bound project: each call is its own short transaction."""

    def __init__(self, ctx: JobContext, project: uuid.UUID, photo_key: int, analyser: int) -> None:
        self._ctx, self._project, self._photo = ctx, project, photo_key
        self._analysers = BoxAnalysers({SOURCE: analyser})

    async def stills(self, after_t: float) -> list[reads.KeptStill]:
        async with self._ctx.session() as session:
            return await reads.kept_stills_page(session, self._photo, after_t=after_t, limit=PAGE)

    async def classes_on(self, frames: Sequence[int]) -> dict[int, tuple[str, ...]]:
        async with self._ctx.session() as session:
            return await reads.classes_on_stills(session, frames)

    async def write(self, boxed: Mapping[int, Sequence[StillBoxWrite]]) -> None:
        if not boxed:
            return
        async with self._ctx.session() as session:
            await replace_still_boxes(session, self._project, self._photo, self._analysers, boxed)


async def run_job(ctx: JobContext) -> JobResult:
    """The prompt pass over the video ``params['image_id']`` names."""
    async with bound_job_project(ctx) as project:
        found = await current_active_set()
        if found is None:
            return JobResult({'skipped': NO_SET})
        ov, revision = found
        if not ov.enabled_targets:
            return JobResult({'skipped': NO_TARGETS})
        image_id = uuid.UUID(str(ctx.params['image_id']))
        async with ctx.session() as session:
            facts = await video_facts(session, project, image_id)
            if facts is None or facts.trashed or facts.analysed_at is None:
                return JobResult({'skipped': VIDEO_GONE})
            origin = open_vocab_origin(ov, revision)
            analyser = await get_or_create_analyser(
                session,
                kind='open_vocab',
                name=origin.set_name,
                version=origin.revision,
                params=origin.params,
            )
        store = build_rooted_store(storage_root_paths())

        async def read_still(key: str) -> bytes:
            def read() -> bytes:
                with store.open_read(key) as handle:
                    data: bytes = handle.read()
                return data

            return await asyncio.to_thread(read)

        async def page_done(result: PromptsResult) -> None:
            await ctx.progress(result.stills, None, STAGE, result.counts())

        result = await run_prompts(
            _Db(ctx, project, facts.photo_key, analyser),
            read_still,
            ov,
            segment=segment_image_prompts_http,
            cancelled=ctx.cancelled,
            on_page=page_done,
        )
        return JobResult(result.counts(), with_errors=bool(result.unreadable))
