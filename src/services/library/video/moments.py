"""Moments: where in a video a search matches, and why (chapter 14, ``INTERFACE.md`` D7).

Four arms read evidence, each a ranked list of videos (a video's ``photo_key``) with the span that matched:

* ``object``: the tracks of the class the typed words name (its family; class identity is the name), each video
  as strong as its best track and opening where the tracker saw it best (:func:`object_arm`);
* ``picture``: sampled frames of the ``video_frame`` vector space at or above the search floor of the library's
  model, the same text tower and floors as photo search (:func:`picture_arm`);
* ``text``: words read in the picture of a sampled frame (:func:`text_arm`);
* ``caption``: words in a caption track, subtitles and OpenTranscribe speech alike (:func:`caption_arm`).

A video is one entry per arm however many frames matched, so a page boundary never splits a video. Consecutive
sampled frames that match join into one span (:func:`spans_of_frames`). The search fuses the arms' lists with the
photo lists (:func:`src.services.library.search.rank`); :func:`pick` keeps, for each video, the span of the object
arm when it holds the video, else of the words arm (text or caption) that ranks it best, else the picture's.
:func:`moments_in_video` lists every span of one video.

A video that no arm placed (a search with a class filter: the filter, not the words, names the class) gets its
``object`` span after the page's keys are known: where its best track of the classes the person asked for is seen.
The classes are the request's class filter (each name's family, read once with the request's scope) or, with no
class filter, the class that the typed words name; a class named only by a hide rule or a smart album gives none
(:func:`object_names`, :func:`object_spans`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Final

from src.config.project_context import project_api_base
from src.db.queries.item_filter.registry import FilterSql
from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import (
    library_video_reads,
    video_moment_reads as reads,
    video_object_reads as object_reads,
)
from src.domain.embedding_spaces import Target
from src.domain.video_analysis import gap_s, shown_span
from src.domain.video_words import MOMENT_WHY_WORDS, format_duration
from src.schemas.curation.library_moment import FrameTile
from src.schemas.curation.library_video_analysis import MAX_SPANS_PER_VIDEO, VideoMoment
from src.services.library.video import objects, storyboard_files
from src.services.vector_index.search import search_space


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter.scope import FilterScope
    from src.db.repos.vector_search import Hit
    from src.domain.embedding_spaces import ResolvedSpace

FRAME_DEPTH: Final = 2_000
"""How many nearest frames the picture arm reads. A frame, not a video: one long video can hold hundreds that match,
so the bound is wider than the search's per-photo depth (500)."""
EXACT_WORD_WEIGHT: Final = 4.0
"""What a rank of the text and the caption arm is worth beside a rank of a meaning list in the fusion. Words read in
a frame or in a caption match exactly; a meaning list ranks every video near the words, so a video it leads in
three lists (the words, the meaning and the picture) adds 3/61. At weight 4 a video at rank 10 of an exact arm
(4/70) is above that, and the one video that says "barley" is on the first page, not the 27th (ch14 gate)."""
WORDS_DEPTH: Final = 2_000
"""How many frames or cues the index may answer to the text and the caption arm."""
WORDS_ARMS: Final = ('text', 'caption')
"""The arms that read the request's own words: a span of these says where the words are."""
OBJECT_DEPTH: Final = 500
"""How many videos the object arm lists, as many as a photo list of the search reads (``SEARCH_DEPTH``)."""


@dataclass(frozen=True)
class Span:
    """One stretch of a video that matched: where the player opens, its bounds, why, and a strength for
    ordering within the arm (the cosine, the number of frames, or the rank of the words), and the storyboard
    tile that shows its second (``None`` until :func:`framed`, or for a video with no storyboard yet)."""

    why: str
    t_s: float
    start_s: float
    end_s: float
    strength: float
    tile: storyboard_files.Tile | None = None


@dataclass
class Arm:
    """One arm's answer: the videos best first, the best span of each, and whether the bound cut the read."""

    why: str
    keys: list[int] = field(default_factory=list)
    spans: dict[int, Span] = field(default_factory=dict)
    cosines: dict[int, float] = field(default_factory=dict)
    bounded: bool = False
    weight: float = 1.0
    """The factor of the list's reciprocal ranks in the fusion (:data:`EXACT_WORD_WEIGHT` for exact words)."""


def spans_of_frames(frames: Iterable[tuple[float, float]], why: str, step_s: float) -> list[Span]:
    """The spans of matching frames ``(t_s, strength)`` of a video sampled every ``step_s`` seconds: runs of
    frames at most ``gap_s(step_s)`` apart. A run's span runs from its first frame to its last (one frame stands
    for the sample step after it); its
    ``t_s`` is the frame of the highest strength (the earliest on a tie) and its strength that frame's."""
    ordered = sorted(frames)
    runs: list[list[tuple[float, float]]] = []
    for frame in ordered:
        if runs and frame[0] - runs[-1][-1][0] <= gap_s(step_s):
            runs[-1].append(frame)
        else:
            runs.append([frame])
    spans = []
    for run in runs:
        best = max(run, key=lambda f: (f[1], -f[0]))
        start, end = shown_span(run[0][0], run[-1][0], step_s)
        spans.append(Span(why, best[0], start, end, best[1]))
    return spans


def _by_video(
    rows: Iterable[tuple[int, float, float, float]],
) -> dict[int, tuple[float, list[tuple[float, float]]]]:
    """Each video's sample step and its frames ``(t_s, strength)`` from rows ``(photo_key, t_s, strength, step_s)``."""
    grouped: dict[int, tuple[float, list[tuple[float, float]]]] = {}
    for photo_key, t_s, strength, step_s in rows:
        grouped.setdefault(photo_key, (step_s, []))[1].append((t_s, strength))
    return grouped


def _arm_of_frames(
    why: str, rows: Iterable[tuple[int, float, float, float]], *, bounded: bool
) -> Arm:
    """Videos best first by their best span (strength, then newest key), the best span of each; the cosine of
    a picture arm is the strength of the best span."""
    best: dict[int, Span] = {}
    for key, (step_s, frames) in _by_video(rows).items():
        best[key] = max(spans_of_frames(frames, why, step_s), key=lambda s: (s.strength, -s.t_s))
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
        (at[h.item_key].photo_key, at[h.item_key].t_s, h.score, at[h.item_key].step_s)
        for h in hits
        if h.item_key in at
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
    rows = [(f.photo_key, f.t_s, 1.0, f.step_s) for f in frames]
    arm = _arm_of_frames('text', rows, bounded=len(frames) >= WORDS_DEPTH)
    arm.weight = EXACT_WORD_WEIGHT
    return arm


def _cue_span(cue: reads.CueAt) -> Span:
    start_s, end_s = shown_span(cue.start_s, cue.end_s, cue.step_s)
    return Span('caption', cue.start_s, start_s, end_s, cue.rank)


def _arm_of_cues(cues: Sequence[reads.CueAt], *, bounded: bool) -> Arm:
    best: dict[int, Span] = {}
    for cue in cues:
        have = best.get(cue.photo_key)
        if have is None or cue.rank > have.strength:
            best[cue.photo_key] = _cue_span(cue)
    keys = sorted(best, key=lambda k: (-best[k].strength, -k))
    return Arm('caption', keys, best, bounded=bounded, weight=EXACT_WORD_WEIGHT)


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


async def object_arm(
    session: AsyncSession,
    project_id: uuid.UUID,
    names: Sequence[str],
    where: Sequence[str],
    params: Mapping[str, object],
) -> Arm:
    """The videos the filter keeps that hold a track of the classes ``names``, the strongest best track first;
    the span of each is that track (:func:`object_spans`' rule). The class is matched by name, so the arm weighs
    as much as the other exact arms."""
    tracks, bounded = await object_reads.best_tracks(
        session, project_id, names, where, params, cap=OBJECT_DEPTH
    )
    spans = {t.photo_key: _object_span(t) for t in tracks}
    return Arm(
        'object',
        [t.photo_key for t in tracks],
        spans,
        bounded=bounded,
        weight=EXACT_WORD_WEIGHT,
    )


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
    """The arms over the videos the filter ``where`` (conjuncts over ``photo_state s``) keeps, in the order of the
    arms; the object arm only when the words name a class of the registry (its family, one read), the picture arm
    only when the library has a ``video_frame`` space and ``vector``."""
    arms: list[Arm] = []
    names = await object_reads.family_names_of(session, project_id, words)
    if names:
        arms.append(await object_arm(session, project_id, names, where, params))
    if vector is not None and space is not None and space.target is Target.VIDEO_FRAME:
        kept = FilterSql(reads.keeps('ps.photo_key', where), dict(params))
        arms.append(await picture_arm(session, project_id, space, vector, kept, floor))
    arms.append(await text_arm(session, project_id, words, where, params))
    arms.append(await caption_arm(session, project_id, words, where, params))
    return arms


async def object_names(
    session: AsyncSession,
    project_id: uuid.UUID,
    scope: FilterScope,
    class_filter: Sequence[str],
    words: str | None,
) -> tuple[str, ...]:
    """The registry names whose tracks are the object moments of a request: the families of the request's own
    class filter, read from the scope (never its other families: a smart album's or a hide rule's class is not
    one the person asked about), or, with no class filter, the family of the class the typed ``words`` name (one
    read). Empty when the request asks for no class."""
    if class_filter:
        families = scope.class_family_names if isinstance(scope, LibraryScope) else {}
        return tuple(sorted({n for name in class_filter for n in families.get(name, ())}))
    if words is None:
        return ()
    return await object_reads.family_names_of(session, project_id, words)


async def object_spans(
    session: AsyncSession,
    project_id: uuid.UUID,
    photo_keys: Sequence[int],
    names: Sequence[str],
) -> dict[int, Span]:
    """The object moment of each video of ``photo_keys`` that has a track of the named classes: its best track
    (the highest score, the earliest on a tie), opening at the second the tracker saw it best. One read (V27)."""
    best: dict[int, object_reads.ObjectTrack] = {}
    for track in await objects.spans_of_classes(session, project_id, photo_keys, names):
        have = best.get(track.photo_key)
        if have is None or (-track.score, track.start_s, track.track_no) < (
            -have.score,
            have.start_s,
            have.track_no,
        ):
            best[track.photo_key] = track
    return {key: _object_span(track) for key, track in best.items()}


def _object_span(track: object_reads.ObjectTrack) -> Span:
    start_s, end_s = shown_span(track.start_s, track.end_s, track.step_s)
    return Span('object', track.best_t_s, start_s, end_s, track.score)


def _evidence(why: str) -> int:
    """How directly an arm's span shows what was asked: the object the words name, then the words read or said,
    then a picture that resembles them."""
    if why == 'object':
        return 0
    return 1 if why in WORDS_ARMS else 2


def pick(arms: Sequence[Arm]) -> dict[int, Span]:
    """The span to show for each video: that of the arm in which the video ranks best (the first place), a tie
    going to the earlier arm of the order of the arms. The most direct evidence comes first: a video in the object
    arm opens where the tracker saw the class the words name; a video in the text or the caption arm opens where
    those words are read or said, because a picture that merely resembles them can sit elsewhere in the video; the
    picture span is for a video neither found."""
    chosen: dict[int, tuple[int, int, int, Span]] = {}
    for order, arm in enumerate(arms):
        for place, key in enumerate(arm.keys):
            rank = (_evidence(arm.why), place, order)
            if key not in chosen or rank < chosen[key][:3]:
                chosen[key] = (*rank, arm.spans[key])
    return {key: found[3] for key, found in chosen.items()}


async def storyboards(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, storyboard_files.Layout]:
    """The tile grid of each video of ``photo_keys`` that has a recorded storyboard. One read."""
    stored = await library_video_reads.storyboards_by_photo_keys(session, project_id, photo_keys)
    found = ((key, storyboard_files.recorded(value)) for key, value in stored.items())
    return {key: grid[0] for key, grid in found if grid is not None}


def framed(span: Span, grid: storyboard_files.Layout | None) -> Span:
    """``span`` with the storyboard tile of its second (as is for a video with no storyboard)."""
    return span if grid is None else replace(span, tile=storyboard_files.tile_of(grid, span.t_s))


async def framed_by_key(
    session: AsyncSession, project_id: uuid.UUID, spans: Mapping[int, Span]
) -> dict[int, Span]:
    """The spans of a page of videos (by photo key) with their tiles: one read for the page."""
    if not spans:
        return {}
    grids = await storyboards(session, project_id, list(spans))
    return {key: framed(span, grids.get(key)) for key, span in spans.items()}


def sheet_url(image_id: str, sheet: int) -> str:
    """Where sheet ``sheet`` of the storyboard of the video ``image_id`` is served."""
    return f'{project_api_base()}/library/videos/{image_id}/storyboard/{sheet}.jpg'


def wire(span: Span, image_id: str) -> VideoMoment:
    """A span of the video ``image_id`` as the wire serves it."""
    tile = span.tile
    return VideoMoment(
        t_s=span.t_s,
        time_words=format_duration(span.t_s),
        start_s=span.start_s,
        end_s=span.end_s,
        why=span.why,
        why_words=MOMENT_WHY_WORDS[span.why],
        frame=None
        if tile is None
        else FrameTile(
            sheet_url=sheet_url(image_id, tile.sheet),
            x=tile.x,
            y=tile.y,
            w=tile.w,
            h=tile.h,
            sheet_w=tile.sheet_w,
            sheet_h=tile.sheet_h,
        ),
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
    object_names: Sequence[str] = (),
) -> list[Span]:
    """Every span of the video ``photo_key`` that matches ``words``, the most direct evidence first (:func:`pick`'s
    order): every track of the ``object_names`` classes (best first), the picture spans (best cosine first), the
    text spans, then the caption cues (best words first), at most 200. The caller has checked that the video may be
    shown."""
    spans: list[Span] = []
    if object_names:
        tracks = await objects.spans_of_classes(session, project_id, [photo_key], object_names)
        spans += sorted((_object_span(t) for t in tracks), key=lambda s: (-s.strength, s.start_s))
    if vector is not None and space is not None and space.target is Target.VIDEO_FRAME:
        only = FilterSql('s.photo_key = :moment_video', {'moment_video': photo_key})
        found = await search_space(
            session, project_id, space, vector, only, depth=FRAME_DEPTH, count_missing=False
        )
        hits = floor(found.hits, space)
        at = await reads.frames_by_key(session, project_id, [h.item_key for h in hits])
        frames = [(at[h.item_key].t_s, h.score) for h in hits if h.item_key in at]
        step_s = next((at[h.item_key].step_s for h in hits if h.item_key in at), None)
        if step_s is not None:
            spans += sorted(
                spans_of_frames(frames, 'picture', step_s), key=lambda s: (-s.strength, s.t_s)
            )
    seen = await reads.frames_with_words(session, project_id, photo_key, words, cap=WORDS_DEPTH)
    if seen:
        spans += spans_of_frames([(f.t_s, 1.0) for f in seen], 'text', seen[0].step_s)
    cues = await reads.cues_with_words(session, project_id, photo_key, words, cap=WORDS_DEPTH)
    spans += sorted(
        (_cue_span(c) for c in cues),
        key=lambda s: (-s.strength, s.t_s),
    )
    return spans[:MAX_SPANS_PER_VIDEO]
