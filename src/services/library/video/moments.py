"""Moments: where in a video a search matches, and why (chapter 14, ``INTERFACE.md`` D7).

Three arms read evidence, each a ranked list of videos (a video's ``photo_key``) with the span that matched:

* ``picture``: sampled frames of the ``video_frame`` vector space at or above the search floor of the library's
  model, the same text tower and floors as photo search (:func:`picture_arm`);
* ``text``: words read in the picture of a sampled frame (:func:`text_arm`);
* ``caption``: words in a caption track, subtitles and OpenTranscribe speech alike (:func:`caption_arm`).

A video is one entry per arm however many frames matched, so a page boundary never splits a video. Consecutive
sampled frames that match join into one span (:func:`spans_of_frames`). The search fuses the arms' lists with the
photo lists (:func:`src.services.library.search.rank`); :func:`pick` keeps, for each video, the span of the arm that
ranks it best. :func:`moments_in_video` lists every span of one video.

The ``object`` moments (class names matched in ``video_object_tracks``) come from the objects
lane's ``spans_of_classes``, which is not on this line yet, so no arm reads them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

from src.db.queries.item_filter.registry import FilterSql
from src.db.repos import video_moment_reads as reads
from src.domain.embedding_spaces import Target
from src.domain.video_analysis import SAMPLE_EVERY_S, shown_span
from src.domain.video_words import MOMENT_WHY_WORDS, format_duration
from src.schemas.curation.library_video_analysis import MAX_SPANS_PER_VIDEO, VideoMoment
from src.services.vector_index.search import search_space


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.vector_search import Hit
    from src.domain.embedding_spaces import ResolvedSpace

FRAME_DEPTH: Final = 2_000
"""How many nearest frames the picture arm reads. A frame, not a video: one long video can hold hundreds that match,
so the bound is wider than the search's per-photo depth (500)."""
WORDS_DEPTH: Final = 2_000
"""How many frames or cues the index may answer to the text and the caption arm."""
GAP_S: Final = SAMPLE_EVERY_S * 1.5
"""Two matching frames this far apart or less are one span: consecutive samples, with the room one missed
sample leaves."""


@dataclass(frozen=True)
class Span:
    """One stretch of a video that matched: where the player opens, its bounds, why, and a strength for
    ordering within the arm (the cosine, the number of frames, or the rank of the words)."""

    why: str
    t_s: float
    start_s: float
    end_s: float
    strength: float


@dataclass
class Arm:
    """One arm's answer: the videos best first, the best span of each, and whether the bound cut the read."""

    why: str
    keys: list[int] = field(default_factory=list)
    spans: dict[int, Span] = field(default_factory=dict)
    cosines: dict[int, float] = field(default_factory=dict)
    bounded: bool = False


def spans_of_frames(frames: Iterable[tuple[float, float]], why: str) -> list[Span]:
    """The spans of matching frames ``(t_s, strength)``: runs of frames at most :data:`GAP_S` apart. A run's
    span runs from its first frame to its last (one frame stands for the sample interval after it); its
    ``t_s`` is the frame of the highest strength (the earliest on a tie) and its strength that frame's."""
    ordered = sorted(frames)
    runs: list[list[tuple[float, float]]] = []
    for frame in ordered:
        if runs and frame[0] - runs[-1][-1][0] <= GAP_S:
            runs[-1].append(frame)
        else:
            runs.append([frame])
    spans = []
    for run in runs:
        best = max(run, key=lambda f: (f[1], -f[0]))
        start, end = shown_span(run[0][0], run[-1][0])
        spans.append(Span(why, best[0], start, end, best[1]))
    return spans


def _by_video(rows: Iterable[tuple[int, float, float]]) -> dict[int, list[tuple[float, float]]]:
    grouped: dict[int, list[tuple[float, float]]] = {}
    for photo_key, t_s, strength in rows:
        grouped.setdefault(photo_key, []).append((t_s, strength))
    return grouped


def _arm_of_frames(why: str, rows: Iterable[tuple[int, float, float]], *, bounded: bool) -> Arm:
    """Videos best first by their best span (strength, then newest key), the best span of each; the cosine of
    a picture arm is the strength of the best span."""
    best: dict[int, Span] = {}
    for key, frames in _by_video(rows).items():
        best[key] = max(spans_of_frames(frames, why), key=lambda s: (s.strength, -s.t_s))
    keys = sorted(best, key=lambda k: (-best[k].strength, -k))
    return Arm(why, keys, best, bounded=bounded)


async def picture_arm(
    session: AsyncSession,
    project_id: uuid.UUID,
    space: ResolvedSpace,
    vector: str,
    where: FilterSql,
    floor: Callable[[Sequence[Hit], ResolvedSpace], list[Hit]],
) -> Arm:
    """The videos with frames near ``vector`` at or above the floor, the filter ``where`` keeping the video
    (``ps`` is the video's ``photo_state`` row in the space's statement)."""
    found = await search_space(
        session, project_id, space, vector, where, depth=FRAME_DEPTH, count_missing=False
    )
    hits = floor(found.hits, space)
    at = await reads.frames_by_key(session, project_id, [h.item_key for h in hits])
    rows = [
        (at[h.item_key].photo_key, at[h.item_key].t_s, h.score) for h in hits if h.item_key in at
    ]
    arm = _arm_of_frames('picture', rows, bounded=len(found.hits) >= FRAME_DEPTH)
    arm.cosines = {key: span.strength for key, span in arm.spans.items()}
    return arm


async def text_arm(
    session: AsyncSession,
    project_id: uuid.UUID,
    words: str,
    where: Sequence[str],
    params: Mapping[str, object],
) -> Arm:
    """The videos with a sampled frame whose read text matches ``words``, newest first (every frame counts the
    same, so the arm has no order of its own beyond the key); the span is the earliest run."""
    frames = await reads.frames_matching(session, project_id, words, where, params, cap=WORDS_DEPTH)
    rows = [(f.photo_key, f.t_s, 1.0) for f in frames]
    return _arm_of_frames('text', rows, bounded=len(frames) >= WORDS_DEPTH)


def _cue_span(cue: reads.CueAt) -> Span:
    start_s, end_s = shown_span(cue.start_s, cue.end_s)
    return Span('caption', cue.start_s, start_s, end_s, cue.rank)


def _arm_of_cues(cues: Sequence[reads.CueAt], *, bounded: bool) -> Arm:
    best: dict[int, Span] = {}
    for cue in cues:
        have = best.get(cue.photo_key)
        if have is None or cue.rank > have.strength:
            best[cue.photo_key] = _cue_span(cue)
    keys = sorted(best, key=lambda k: (-best[k].strength, -k))
    return Arm('caption', keys, best, bounded=bounded)


async def caption_arm(
    session: AsyncSession,
    project_id: uuid.UUID,
    words: str,
    where: Sequence[str],
    params: Mapping[str, object],
) -> Arm:
    """The videos whose caption tracks hold ``words`` in a cue, the best cue of each."""
    cues = await reads.cues_matching(session, project_id, words, where, params, cap=WORDS_DEPTH)
    return _arm_of_cues(cues, bounded=len(cues) >= WORDS_DEPTH)


async def library_arms(
    session: AsyncSession,
    project_id: uuid.UUID,
    words: str,
    *,
    vector: str | None,
    space: ResolvedSpace | None,
    where: Sequence[str],
    params: Mapping[str, object],
    floor: Callable[[Sequence[Hit], ResolvedSpace], list[Hit]],
) -> list[Arm]:
    """The three arms over the videos the filter ``where`` (conjuncts over ``photo_state s``) keeps, in
    the order of the arms; the picture arm only when the library has a ``video_frame`` space and ``vector``."""
    arms: list[Arm] = []
    if vector is not None and space is not None and space.target is Target.VIDEO_FRAME:
        kept = FilterSql(reads.keeps('ps.photo_key', where), dict(params))
        arms.append(await picture_arm(session, project_id, space, vector, kept, floor))
    arms.append(await text_arm(session, project_id, words, where, params))
    arms.append(await caption_arm(session, project_id, words, where, params))
    return arms


def pick(arms: Sequence[Arm]) -> dict[int, Span]:
    """The span to show for each video: that of the arm in which the video ranks best (the first place),
    a tie going to the earlier arm of the order of the arms."""
    chosen: dict[int, tuple[int, int, Span]] = {}
    for order, arm in enumerate(arms):
        for place, key in enumerate(arm.keys):
            if key not in chosen or (place, order) < chosen[key][:2]:
                chosen[key] = (place, order, arm.spans[key])
    return {key: span for key, (_, _, span) in chosen.items()}


def wire(span: Span) -> VideoMoment:
    """A span as the wire serves it."""
    return VideoMoment(
        t_s=span.t_s,
        time_words=format_duration(span.t_s),
        start_s=span.start_s,
        end_s=span.end_s,
        why=span.why,
        why_words=MOMENT_WHY_WORDS[span.why],
    )


async def moments_in_video(
    session: AsyncSession,
    project_id: uuid.UUID,
    photo_key: int,
    words: str,
    *,
    vector: str | None,
    space: ResolvedSpace | None,
    floor: Callable[[Sequence[Hit], ResolvedSpace], list[Hit]],
) -> list[Span]:
    """Every span of the video ``photo_key`` that matches ``words``: the picture spans (best cosine first),
    then the text spans, then the caption cues (best words first), at most 200. The caller has checked that the
    video may be shown."""
    spans: list[Span] = []
    if vector is not None and space is not None and space.target is Target.VIDEO_FRAME:
        only = FilterSql('s.photo_key = :moment_video', {'moment_video': photo_key})
        found = await search_space(
            session, project_id, space, vector, only, depth=FRAME_DEPTH, count_missing=False
        )
        hits = floor(found.hits, space)
        at = await reads.frames_by_key(session, project_id, [h.item_key for h in hits])
        frames = [(at[h.item_key].t_s, h.score) for h in hits if h.item_key in at]
        spans += sorted(spans_of_frames(frames, 'picture'), key=lambda s: (-s.strength, s.t_s))
    seen = await reads.frames_with_words(session, project_id, photo_key, words, cap=WORDS_DEPTH)
    spans += spans_of_frames([(f.t_s, 1.0) for f in seen], 'text')
    cues = await reads.cues_with_words(session, project_id, photo_key, words, cap=WORDS_DEPTH)
    spans += sorted(
        (_cue_span(c) for c in cues),
        key=lambda s: (-s.strength, s.t_s),
    )
    return spans[:MAX_SPANS_PER_VIDEO]
