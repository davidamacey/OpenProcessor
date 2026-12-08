"""The slideshow timeline of a memory (``memory_timeline/1``): its document and the pure builder.

The document is the wire model ``TimelineDocument`` of ``src/schemas/curation/library_timeline.py``;
this module builds the same keys from a list of shots, a preset and a beat grid, with no picture and
no clock. ``src/domain/framing.py`` gives each shot its pan and zoom.

Layout. The title card runs from 0 to the first item; the items abut (an item starts when the
previous one ends); the end card, when the track's licence asks for a credit, follows the last item.
A dissolve of ``transition_s`` starts at the item's ``start_s`` and blends the previous picture into
this one; the pictures of two items never overlap in time.

Cut placement (plan 30 section 5.1). The intent of the plan is a shot of about 2 to 2.5 seconds, so a
shot is held for 2, 4 or 8 beats, whichever count is closest to ``HOLD_TARGET_S`` (2.25 s) at the
track's tempo; a tie goes to the longer hold (a photo has more time to be read). That gives 4 beats
at 80, 100 and 120 BPM (3.0, 2.4 and 2.0 s) and 8 beats at 160 BPM (3.0 s), and keeps every cut on a
beat; a fixed count by a tempo threshold would hold a 109 BPM shot for 2.2 s and a 111 BPM one for
4.3 s. With no beats a shot is held ``HOLD_S`` seconds. Each cut is snapped to the nearest beat
after the shot's start, then to the frame grid (``1 / fps``). The first item of a chapter starts on a
downbeat, and the last item ends on one. A track shorter than the slideshow keeps its beat and bar
spacing going. A chapter's first item and the first item after the title card are joined by the style's chapter
transition (``motion_style``); inside a chapter the style says which joins dissolve or slide and which
are cuts. The style of the memory's mood also sets the hold target: a calm memory is held longer than an
upbeat one. The beat list carries no onset strength, so a slow section is not told apart.

Motion and shared frames are the framing's (``framing.frame_timeline``); this module only names them: a
motion has a ``Move`` (:func:`move_of`, read from its rectangles) and a shot may be one cell of a
:class:`Split` (two or three photos in one frame).
"""

from __future__ import annotations

import statistics
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Final, Literal, Self

from src.domain.motion_style import DEFAULT_STYLE, MotionStyle


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

Rect = tuple[float, float, float, float]
Preset = Literal['landscape_1080p', 'portrait_1080p', 'square_1080p']
Transition = Literal['cut', 'dissolve', 'slide']
Move = Literal['still', 'pan', 'push_in', 'pull_out']
"""The served vocabulary of a shot's motion; a shared frame is a :class:`Split`, not a move."""

VERSION: Final = 1
FPS: Final = 30
HOLD_S: Final = DEFAULT_STYLE.hold_s
"""The hold of a shot when the track has no beats, in the default style."""
HOLD_TARGET_S: Final = DEFAULT_STYLE.hold_target_s
HOLD_BEATS: Final = (2, 4, 8)
DISSOLVE_S: Final = 0.5
CARD_SHARE: Final = 0.8
"""A chapter's title stands over at most this share of its first shot."""
TITLE_CARD_S: Final = 3.0
END_CARD_S: Final = 4.0
MUSIC_GAIN_DB: Final = -3.0
MUSIC_FADE_IN_S: Final = 1.0
MUSIC_FADE_OUT_S: Final = 2.5
FULL_FRAME: Final[Rect] = (0.0, 0.0, 1.0, 1.0)
"""The whole photo, no pan or zoom."""
BEATS_PER_BAR: Final = 4
MAX_CELLS: Final = 3
"""The most photos that share one frame."""
SAME_RECT: Final = 1e-6
"""Two rectangles this close, on every side, are the same (a client may round what it saves)."""
AREA_STEP: Final = 1e-3
"""A rectangle whose area changes by less than this share over a shot is a pan, not a zoom."""
_EPS: Final = 1e-9
_NO_CREDIT: Final = frozenset(
    {'cc0', 'cc0 1.0', 'public domain', 'public_domain', 'pd', 'pdm', 'pdm 1.0'}
)


@dataclass(frozen=True)
class Motion:
    from_: Rect
    to: Rect


def move_of(motion: Motion) -> Move:
    """The move a motion makes, read from its rectangles: none, a slide of a window of one size, or a
    window that shrinks (push in) or grows (pull out)."""
    a, b = motion.from_, motion.to
    if all(abs(x - y) <= SAME_RECT for x, y in zip(a, b, strict=True)):
        return 'still'
    ratio = ((b[2] - b[0]) * (b[3] - b[1])) / ((a[2] - a[0]) * (a[3] - a[1]))
    if ratio < 1 - AREA_STEP:
        return 'push_in'
    if ratio > 1 + AREA_STEP:
        return 'pull_out'
    return 'pan'


@dataclass(frozen=True)
class Split:
    """A shot that shares its frame: cell ``slot`` (from 0, left to right) of ``of`` photos shown together.
    The photos are consecutive items; the group plays from the first one's start to the last one's end."""

    slot: int
    of: int


@dataclass(frozen=True)
class ShotClip:
    """A span of a video a shot plays instead of a still (``TimelineClip``); ``image_id`` is the video."""

    image_id: str
    start_s: float
    end_s: float
    with_sound: bool


@dataclass(frozen=True)
class Shot:
    image_id: str
    start_s: float
    duration_s: float
    transition: Transition
    transition_s: float
    motion: Motion
    chapter_title: str | None
    caption: str | None
    clip: ShotClip | None = None
    split: Split | None = None
    chapter_card_s: float | None = None
    """Set on a chapter's first shot: how long its title stands over the picture."""


@dataclass(frozen=True)
class Music:
    track_id: str
    start_s: float
    gain_db: float
    fade_in_s: float
    fade_out_s: float


@dataclass(frozen=True)
class TitleCard:
    title: str
    subtitle: str | None
    duration_s: float


@dataclass(frozen=True)
class EndCard:
    lines: tuple[str, ...]
    duration_s: float


@dataclass(frozen=True)
class Timeline:
    preset: Preset
    fps: int
    music: Music | None
    title_card: TitleCard | None
    items: tuple[Shot, ...]
    end_card: EndCard | None

    def as_document(self) -> dict[str, Any]:
        """The ``TimelineDocument`` keys, as plain JSON values."""
        return {
            'version': VERSION,
            'preset': self.preset,
            'fps': self.fps,
            'music': None
            if self.music is None
            else {
                'track_id': self.music.track_id,
                'start_s': self.music.start_s,
                'gain_db': self.music.gain_db,
                'fade_in_s': self.music.fade_in_s,
                'fade_out_s': self.music.fade_out_s,
            },
            'title_card': None
            if self.title_card is None
            else {
                'title': self.title_card.title,
                'subtitle': self.title_card.subtitle,
                'duration_s': self.title_card.duration_s,
            },
            'items': [
                {
                    'image_id': s.image_id,
                    'start_s': s.start_s,
                    'duration_s': s.duration_s,
                    'transition': s.transition,
                    'transition_s': s.transition_s,
                    'motion': {
                        'from': list(s.motion.from_),
                        'to': list(s.motion.to),
                        'kind': move_of(s.motion),
                    },
                    'chapter_title': s.chapter_title,
                    'chapter_card_s': s.chapter_card_s,
                    'caption': s.caption,
                    'split': None if s.split is None else {'slot': s.split.slot, 'of': s.split.of},
                    'clip': None
                    if s.clip is None
                    else {
                        'image_id': s.clip.image_id,
                        'start_s': s.clip.start_s,
                        'end_s': s.clip.end_s,
                        'with_sound': s.clip.with_sound,
                    },
                }
                for s in self.items
            ],
            'end_card': None
            if self.end_card is None
            else {'lines': list(self.end_card.lines), 'duration_s': self.end_card.duration_s},
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> Self:
        """The inverse of :meth:`as_document` for a document the wire model has accepted."""
        music, title, end = doc['music'], doc['title_card'], doc['end_card']
        return cls(
            preset=doc['preset'],
            fps=doc['fps'],
            music=None if music is None else Music(**music),
            title_card=None if title is None else TitleCard(**title),
            items=tuple(
                Shot(
                    **{k: v for k, v in item.items() if k not in ('motion', 'clip', 'split')},
                    motion=Motion(_rect(item['motion']['from']), _rect(item['motion']['to'])),
                    clip=None if item.get('clip') is None else ShotClip(**item['clip']),
                    split=None if item.get('split') is None else Split(**item['split']),
                )
                for item in doc['items']
            ),
            end_card=None
            if end is None
            else EndCard(lines=tuple(end['lines']), duration_s=end['duration_s']),
        )


def drop_shots(timeline: Timeline, keep: Sequence[bool]) -> Timeline:
    """``timeline`` without the shots whose ``keep`` flag is false (one flag per item).

    What follows a dropped shot moves up by the time it held, so the items still abut (a gap a person
    left on purpose is kept) and a cut that was on a beat stays on a beat. A dropped chapter start hands
    its title, and the dissolve that came with it, to the next kept shot when that shot has no title of
    its own; the first kept shot dissolves from the title card. Motions are not touched: see
    ``src.domain.framing.reframe_after_drop``.

    Raises:
        ValueError: ``keep`` does not have one flag per item.
    """
    if len(keep) != len(timeline.items):
        msg = f'keep needs one flag per item: {len(keep)} flags for {len(timeline.items)} items'
        raise ValueError(msg)
    kept: list[Shot] = []
    removed = 0.0
    owed: tuple[str, Transition, float, float | None] | None = None
    for shot, held in zip(timeline.items, keep, strict=True):
        if not held:
            removed += shot.duration_s
            if shot.chapter_title is not None:
                owed = (shot.chapter_title, shot.transition, shot.transition_s, shot.chapter_card_s)
            continue
        changes: dict[str, Any] = {'start_s': round(shot.start_s - removed, 6)}
        if owed is not None and shot.chapter_title is None:
            changes |= {
                'chapter_title': owed[0],
                'transition': owed[1] if owed[1] != 'cut' else 'dissolve',
                'transition_s': owed[2],
                'chapter_card_s': owed[3],
            }
        owed = None
        if not kept and timeline.title_card is not None and shot.transition == 'cut':
            changes |= {
                'transition': 'dissolve',
                'transition_s': min(DISSOLVE_S, round(timeline.title_card.duration_s / 2, 6)),
            }
        placed = replace(shot, **changes)
        if kept and placed.transition == 'dissolve':
            placed = replace(
                placed, transition_s=min(placed.transition_s, round(kept[-1].duration_s / 2, 6))
            )
        kept.append(placed)
    return replace(timeline, items=repair_splits(kept))


def repair_splits(items: Sequence[Shot]) -> tuple[Shot, ...]:
    """``items`` with every shared frame whole again: a run that starts at slot 0 is renumbered by what is
    left of it (two or three shots stay a group of that size), and a lone shot is a frame of its own."""
    runs: list[list[int]] = []
    for i, shot in enumerate(items):
        if shot.split is None:
            continue
        if shot.split.slot == 0 or not runs or runs[-1][-1] != i - 1:
            runs.append([])
        runs[-1].append(i)
    out = list(items)
    for run in runs:
        whole = 2 <= len(run) <= MAX_CELLS
        for slot, i in enumerate(run):
            out[i] = replace(out[i], split=Split(slot, len(run)) if whole else None)
    return tuple(out)


def _rect(values: Sequence[float]) -> Rect:
    x0, y0, x1, y1 = values
    return (x0, y0, x1, y1)


@dataclass(frozen=True)
class ShotSeed:
    """One photo of the slideshow in order; ``chapter_title`` is set on a chapter's first photo."""

    image_id: str
    chapter_title: str | None = None
    caption: str | None = None
    clip: ShotClip | None = None
    """Set for a video: the shot plays this span of it, and holds exactly as long as the span runs."""


@dataclass(frozen=True)
class MusicSeed:
    """A chosen track: its beat and downbeat times (seconds in the track), where in the track the
    slideshow starts, and the credit line its licence asks for (``music_credit``)."""

    track_id: str
    beats: tuple[float, ...] = ()
    downbeats: tuple[float, ...] = ()
    start_s: float = 0.0
    credit: str | None = None


def music_credit(title: str, artist: str, licence: str, attribution: str | None) -> str | None:
    """The end card line of a track: the attribution its uploader wrote, else
    ``Music: <title> by <artist>, <licence>`` unless the licence is public domain (CC0)."""
    if attribution and attribution.strip():
        return attribution.strip()
    if licence.strip().lower().replace('-', ' ') in _NO_CREDIT:
        return None
    return f'Music: {title} by {artist}, {licence}'


def hold_beats(step: float, target_s: float = HOLD_TARGET_S) -> int:
    """The beats a shot is held for at a beat of ``step`` seconds: the count of :data:`HOLD_BEATS`
    whose length is closest to ``target_s`` (the style's hold), the longer one on a tie."""
    return min(HOLD_BEATS, key=lambda n: (round(abs(n * step - target_s), 9), -n))


def snap_frame(t: float, fps: int = FPS) -> float:
    """``t`` on the frame grid."""
    return round(round(t * fps) / fps, 6)


def _extend(points: list[float], step: float, until: float) -> None:
    while points[-1] < until:
        points.append(round(points[-1] + step, 6))


class _Grid:
    """The beats and downbeats of the track in timeline seconds, extended past the track's end."""

    def __init__(self, music: MusicSeed, hold_target_s: float) -> None:
        self.hold_target_s = hold_target_s
        beats = sorted(b - music.start_s for b in music.beats if b - music.start_s >= 0)
        self.usable = len(beats) >= 2
        if not self.usable:
            return
        self.step = statistics.median(b - a for a, b in pairwise(beats))
        bars = sorted(b - music.start_s for b in music.downbeats if b - music.start_s >= 0)
        if len(bars) < 2:
            bars = beats[::BEATS_PER_BAR]
        self.bar_step = (
            statistics.median(b - a for a, b in pairwise(bars))
            if len(bars) >= 2
            else self.step * BEATS_PER_BAR
        )
        self.beats, self.bars = beats, bars

    def hold(self, scale: float) -> float:
        """The hold of a shot whose target is ``scale`` times the style's, on whole beats."""
        return hold_beats(self.step, self.hold_target_s * scale) * self.step

    def beat_near(self, target: float, after: float) -> float:
        return _nearest_after(self.beats, self.step, target, after)

    def downbeat_near(self, target: float, after: float) -> float:
        return _nearest_after(self.bars, self.bar_step, target, after)


def _nearest_after(points: list[float], step: float, target: float, after: float) -> float:
    """The point nearest ``target`` among those later than ``after``; ``points`` grows by ``step``."""
    _extend(points, step, max(target, after) + 2 * step)
    first = bisect_right(points, after + _EPS)
    at = bisect_left(points, target)
    near = [p for p in points[max(first, at - 1) : at + 1] if p > after + _EPS]
    return min(near or [points[first]], key=lambda p: abs(p - target))


def _end_of(
    grid: _Grid | None, start: float, style: MotionStyle, scale: float, *, on_downbeat: bool
) -> float:
    """Where a shot started at ``start`` ends: ``scale`` times the style's hold, cut on a beat (a downbeat
    for the last shot of a chapter)."""
    if grid is None or not grid.usable:
        return start + style.hold_s * scale
    target, after = start + grid.hold(scale), start + grid.step
    return grid.downbeat_near(target, after) if on_downbeat else grid.beat_near(target, after)


def _join(
    style: MotionStyle, seed: ShotSeed, i: int, since_chapter: int, titled: bool
) -> tuple[Transition, float]:
    """The transition into shot ``i`` and its length, before it is held to half of the shot before.

    The first shot after the title card dissolves from it; a chapter's first shot takes the style's
    chapter transition; inside a chapter every ``within_every``-th join takes the style's, the rest cut."""
    if i == 0:
        return ('dissolve', DISSOLVE_S) if titled else ('cut', 0.0)
    if seed.chapter_title is not None:
        return style.chapter, style.chapter_s
    if style.within_every > 0 and since_chapter % style.within_every == 0:
        return style.within, style.within_s
    return 'cut', 0.0


def build_timeline(
    seeds: Sequence[ShotSeed],
    *,
    preset: Preset,
    title: str | None,
    subtitle: str | None = None,
    music: MusicSeed | None = None,
    style: MotionStyle = DEFAULT_STYLE,
    fps: int = FPS,
) -> Timeline:
    """The timeline of ``seeds`` in order, every shot the whole frame (``FULL_FRAME``): a still photo held
    to the beat, or a video's clip held for its span. ``style`` (the memory's mood) sets the hold, the
    transitions and how long a chapter's title stands."""
    grid = _Grid(music, style.hold_target_s) if music is not None else None
    title_end = 0.0
    if title is not None:
        title_end = (
            snap_frame(grid.downbeat_near(TITLE_CARD_S, 1.0), fps)
            if grid is not None and grid.usable
            else snap_frame(TITLE_CARD_S, fps)
        )
    items: list[Shot] = []
    start, previous_s = title_end, title_end
    since_chapter = 0
    for i, seed in enumerate(seeds):
        closing = i + 1 == len(seeds) or seeds[i + 1].chapter_title is not None
        if seed.clip is None:
            scale = style.first_hold if i == 0 else style.last_hold if i + 1 == len(seeds) else 1.0
            wanted = _end_of(grid, start, style, scale, on_downbeat=closing)
        else:  # a clip plays its span to the end: no beat or downbeat cut shortens or stretches it
            wanted = start + seed.clip.end_s - seed.clip.start_s
        end = max(snap_frame(wanted, fps), start + 1 / fps)
        since_chapter = 0 if seed.chapter_title is not None else since_chapter + 1
        transition, transition_s = _join(style, seed, i, since_chapter, title is not None)
        items.append(
            Shot(
                image_id=seed.image_id,
                start_s=round(start, 6),
                duration_s=round(end - start, 6),
                transition=transition,
                transition_s=min(transition_s, round(previous_s / 2, 6)),
                motion=Motion(FULL_FRAME, FULL_FRAME),
                chapter_title=seed.chapter_title,
                caption=seed.caption,
                clip=seed.clip,
                chapter_card_s=None
                if seed.chapter_title is None
                else min(style.chapter_card_s, round((end - start) * CARD_SHARE, 6)),
            )
        )
        previous_s, start = end - start, end
    return Timeline(
        preset=preset,
        fps=fps,
        music=None
        if music is None
        else Music(music.track_id, music.start_s, MUSIC_GAIN_DB, MUSIC_FADE_IN_S, MUSIC_FADE_OUT_S),
        title_card=None if title is None else TitleCard(title, subtitle, title_end),
        items=tuple(items),
        end_card=EndCard((music.credit,), END_CARD_S) if music and music.credit else None,
    )
