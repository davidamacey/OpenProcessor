"""The clips of a memory: which video plays which span, and how many clips a memory may hold.

A video is a photo row (chapter 14, D1), so it reaches a memory through the same eligibility as a photo
(``eligibility.py``: trashed, hidden, locked, unprocessed or excluded videos never enter the pool, and a
render or a served timeline drops a shot whose video stopped being eligible). What is added here:

* the **span** a video plays: the span a person kept (its trim) wins, else its highlight; a span longer than
  :data:`MAX_CLIP_S` is cut to the highlight when that lies inside it, else to its first
  :data:`MAX_CLIP_S` seconds. A video with no span (no highlight chosen yet, and no trim) is no clip and so
  is not a candidate of a memory, because a poster still of a video would read as a broken photo;
* the **share**: at most :data:`MAX_CLIPS_PER_CHAPTER` clip per chapter, and the clips' seconds at most
  :data:`CLIP_SHARE` of the slideshow's.

The span and the share are pure (:func:`span_of`, :func:`limit_clips`); :func:`spans_of` reads the facts.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

from src.db.repos import memory_clip_reads as reads
from src.domain.memory_selection import Pick, Selection
from src.domain.memory_timeline import HOLD_S, ShotClip


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

MAX_CLIP_S: Final = 15.0
"""The longest a clip plays: the longest highlight (``INTERFACE.md`` D11)."""
MAX_CLIPS_PER_CHAPTER: Final = 1
CLIP_SHARE: Final = 0.4
"""The most of a slideshow's length its clips may fill."""
CHUNK: Final = 2_000


@dataclass(frozen=True)
class ClipSpan:
    """The span of a video a shot plays, and whether the video has a sound of its own."""

    start_s: float
    end_s: float
    with_sound: bool

    @property
    def length_s(self) -> float:
        return self.end_s - self.start_s

    def of(self, image_id: str) -> ShotClip:
        """The shot's clip of the video with this wire id."""
        return ShotClip(image_id, self.start_s, self.end_s, self.with_sound)


def span_of(facts: reads.VideoClipFacts) -> ClipSpan | None:
    """The span ``facts`` play, or ``None`` when the video has neither a trim nor a highlight."""
    chosen = facts.trim or facts.highlight
    if chosen is None:
        return None
    start, end = chosen
    if end - start > MAX_CLIP_S:
        highlight = facts.highlight
        if highlight is not None and start <= highlight[0] and highlight[1] <= end:
            start, end = highlight
        end = min(end, start + MAX_CLIP_S)
    if facts.duration_s is not None:
        end = min(end, facts.duration_s)
    if end <= start:
        return None
    return ClipSpan(start, end, facts.has_audio)


async def video_spans(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> tuple[frozenset[int], dict[int, ClipSpan]]:
    """``(videos, spans)``: which of ``photo_keys`` are videos, and the span of each that has one.

    The keys are read in chunks, one statement each, never one per photo.
    """
    videos: set[int] = set()
    spans: dict[int, ClipSpan] = {}
    for at in range(0, len(photo_keys), CHUNK):
        for facts in await reads.video_facts(session, project, photo_keys[at : at + CHUNK]):
            videos.add(facts.photo_key)
            span = span_of(facts)
            if span is not None:
                spans[facts.photo_key] = span
    return frozenset(videos), spans


def _renumbered(picks: Sequence[Pick]) -> tuple[Pick, ...]:
    seen: dict[int, int] = {}
    out: list[Pick] = []
    for pick in picks:
        position = seen.get(pick.chapter, 0)
        seen[pick.chapter] = position + 1
        out.append(replace(pick, position=position))
    return tuple(out)


def limit_clips(selection: Selection, spans: Mapping[int, ClipSpan]) -> Selection:
    """``selection`` with at most one clip per chapter and the clips under their share of the length.

    Within a chapter the cover, else the video of the best quality, stays a clip. A video that is over the
    limit is left out of the memory (as a still it would be a poster of a video, which is not a photo). The
    cover and the only pick of a chapter are never left out. A photo is held :data:`~.HOLD_S` seconds
    in the share's count.
    """
    videos = [p for p in selection.picks if p.shot.photo_key in spans]
    if not videos:
        return selection
    photo_s = (len(selection.picks) - len(videos)) * HOLD_S
    room = CLIP_SHARE / (1 - CLIP_SHARE) * photo_s
    alone = {c for c in {p.chapter for p in selection.picks} if _count(selection.picks, c) == 1}
    kept: set[int] = set()
    taken: dict[int, int] = {}
    used = 0.0
    for pick in sorted(videos, key=lambda p: (p.role != 'cover', -p.shot.quality * p.shot.weight)):
        length = spans[pick.shot.photo_key].length_s
        protected = pick.role == 'cover' or pick.chapter in alone
        if not protected and (
            taken.get(pick.chapter, 0) >= MAX_CLIPS_PER_CHAPTER or used + length > room
        ):
            continue
        kept.add(pick.shot.photo_key)
        taken[pick.chapter] = taken.get(pick.chapter, 0) + 1
        used += length
    left = [p for p in selection.picks if p.shot.photo_key not in spans or p.shot.photo_key in kept]
    return Selection(_renumbered(left), selection.chapters)


def _count(picks: Sequence[Pick], chapter: int) -> int:
    return sum(1 for p in picks if p.chapter == chapter)
