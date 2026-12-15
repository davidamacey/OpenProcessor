"""The motion plan of a slideshow (plan 30 section 5.2, made varied): what each shot does and how it is joined.

Pure, on a timeline and the stored boxes of its photos; no picture is opened. ``framing`` gives the
geometry of one shot (a crop of the preset's shape, moved as a motion of the vocabulary
``memory_timeline.Move`` says); this module decides, for a whole memory:

* **Shared frames.** On the landscape preset two consecutive portrait photos of one chapter may share the
  frame (two cells), and three portrait photos of one burst always do (three cells). A cell is cropped to
  its own shape and holds still. At most ``style.max_cards_in_row`` shared frames follow one another. Whether a pair shares is the
  style's ``split_odds`` against the seeded draw; which photos are candidates is the photos' orientation,
  chapter and capture time only.
* **Motions.** Every other shot is given a motion of the vocabulary drawn from the style's weights; the
  draw is seeded by the memory's id, so a replay is the same, and a shot never moves the way the one before
  it did (a photo with no room for the drawn motion is tried with the next draw).
* **Matched cuts.** Two consecutive items of one chapter (the second has no ``chapter_title``) joined by
  ``cut``, both photos with a face and both a push, a pull or a still, are framed so that the subject's
  centre and height line up across the cut (``framing.match_cut``). A join that cannot be aligned, one that
  has a pan beside it, or one whose alignment would give both shots the same motion becomes the style's
  ``demote`` transition.

Planning depends on the order of the items, their chapters and clips, the subjects, the style and the seed,
never on the motions or transitions already on the items, so planning a planned timeline again gives the
same timeline. A timeline served with shots left out (a photo a rule now covers) is planned again by
:func:`reframe_after_drop`, for the shots a person has not set only: a motion that differs from what the
plan gives its shot is the person's and wins.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Final

from src.domain.framing import (
    Framed,
    PhotoSubject,
    aligned,
    cell_crop,
    face_union,
    frame_point,
    frame_shot,
    match_cut,
)
from src.domain.memory_timeline import (
    SAME_RECT,
    Motion,
    Move,
    Preset,
    Rect,
    Shot,
    Split,
    Timeline,
    drop_shots,
    move_of,
    repair_splits,
)
from src.domain.motion_style import DEFAULT_STYLE, MotionStyle


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

SPLIT_PRESET: Final = 'landscape_1080p'
"""The one preset whose frame is wide enough to share: a portrait or square frame holds one photo."""
BURST_GAP_S: Final = 4.0
"""Photos taken this close together, one after the other, are one burst."""
_SPLIT_UNIT: Final = 'split'


@dataclass(frozen=True)
class _Cell:
    split: Split
    crop: Rect


def _weighted_order(weights: Mapping[Move, float], rng: random.Random) -> list[Move]:
    """The moves of ``weights`` in a random order that favours the heavier ones (a weighted draw without
    replacement: each is keyed by ``u ** (1 / weight)``, largest first), one draw per move."""
    keys = {m: rng.random() ** (1.0 / w) for m, w in sorted(weights.items()) if w > 0}
    return sorted(keys, key=lambda m: -keys[m])


def _burst(subjects: Sequence[PhotoSubject]) -> bool:
    """Whether the photos are one burst: one camera burst id, or each taken within ``BURST_GAP_S`` of the
    one before."""
    ids = {s.burst_id for s in subjects}
    if len(ids) == 1 and None not in ids:
        return True
    times = [s.taken_s for s in subjects if s.taken_s is not None]
    return len(times) == len(subjects) and all(
        abs(b - a) <= BURST_GAP_S for a, b in pairwise(times)
    )


def _cells(
    items: Sequence[Shot],
    subjects: Mapping[str, PhotoSubject],
    preset: str,
    style: MotionStyle,
    rng: random.Random,
) -> dict[int, _Cell]:
    """The shots that share a frame, by index, and the crop of each one's cell."""
    if preset != SPLIT_PRESET or style.split_odds <= 0:
        return {}

    def portrait(j: int) -> bool:
        subject = subjects.get(items[j].image_id)
        return items[j].clip is None and subject is not None and subject.aspect < 1

    def crops(run: Sequence[int]) -> list[Rect] | None:
        found = [cell_crop(subjects[items[j].image_id], preset, len(run)) for j in run]
        rects = [c for c in found if c is not None]
        return rects if len(rects) == len(found) else None

    out: dict[int, _Cell] = {}
    i, in_row = 0, 0
    while i < len(items):
        if in_row >= style.max_cards_in_row or not portrait(i):
            i, in_row = i + 1, 0
            continue
        run = [i]
        while len(run) < 3 and i + len(run) < len(items):
            j = i + len(run)
            if not portrait(j) or items[j].chapter_title is not None:
                break
            run.append(j)
        take = 1
        if len(run) == 3 and _burst([subjects[items[j].image_id] for j in run]):
            take = 3
        elif len(run) >= 2 and rng.random() < style.split_odds:
            take = 2
        if take > 1 and (found := crops(run[:take])) is not None:
            for slot, (j, crop) in enumerate(zip(run[:take], found, strict=True)):
                out[j] = _Cell(Split(slot, take), crop)
            i, in_row = i + take, in_row + 1
        else:
            i, in_row = i + 1, 0
    return out


def _same_motion(a: Motion, b: Motion) -> bool:
    return all(
        abs(x - y) <= SAME_RECT
        for ra, rb in ((a.from_, b.from_), (a.to, b.to))
        for x, y in zip(ra, rb, strict=True)
    )


def _plan_shots(
    items: Sequence[Shot],
    subjects: Mapping[str, PhotoSubject],
    cells: Mapping[int, _Cell],
    preset: str,
    style: MotionStyle,
    rng: random.Random,
) -> tuple[list[Framed | None], list[str | None]]:
    """A framing per shot (``None``: no known subject) and the unit it counts as for variety: its move, or
    ``split`` for a cell, or ``None`` for a shot that is not a still photo and so does not limit the next."""
    framed: list[Framed | None] = []
    kinds: list[str | None] = []
    previous: str | None = None
    for i, shot in enumerate(items):
        subject = subjects.get(shot.image_id)
        if (cell := cells.get(i)) is not None and subject is not None:
            framed.append(Framed(cell.crop, face_union(subject), Motion(cell.crop, cell.crop)))
            kinds.append(_SPLIT_UNIT)
            previous = _SPLIT_UNIT
            continue
        if subject is None:
            framed.append(None)
            kinds.append(None)
            previous = None
            continue
        chosen: Framed | None = None
        for move in _weighted_order(style.weights, rng):
            if move == previous:
                continue
            candidate = frame_shot(subject, preset, move=move, zoom_min_area=style.zoom_min_area)
            if move_of(candidate.motion) == move:
                chosen = candidate
                break
        if chosen is None:
            chosen = frame_shot(subject, preset, move='still')
        framed.append(chosen)
        previous = move_of(chosen.motion)
        kinds.append(previous)
    return framed, kinds


def _demote(shot: Shot, previous_s: float, style: MotionStyle) -> Shot:
    return replace(
        shot,
        transition=style.demote,
        transition_s=min(style.demote_s, round(previous_s / 2, 6)),
    )


def frame_timeline(
    timeline: Timeline,
    subjects: Mapping[str, PhotoSubject],
    style: MotionStyle = DEFAULT_STYLE,
    seed: str = '',
) -> Timeline:
    """``timeline`` with every shot planned from its photo's stored boxes (``subjects`` by ``image_id``),
    in ``style`` and seeded by ``seed`` (the memory's id).

    A shot with no known subject keeps the motion it has. Joins that cannot be matched become the style's
    ``demote`` transition; a shot that shares a frame is joined to the one before it by a cut. Its
    ``start_s`` is kept. Planning a planned timeline again gives the same timeline.
    """
    preset: Preset = timeline.preset
    rng = random.Random(seed)
    src = timeline.items
    cells = _cells(src, subjects, preset, style, rng)
    framed, kinds = _plan_shots(src, subjects, cells, preset, style, rng)
    items = [
        replace(s, split=None)
        if f is None
        else replace(s, motion=f.motion, split=cells[i].split if i in cells else None)
        for i, (s, f) in enumerate(zip(src, framed, strict=True))
    ]
    for i in range(1, len(items)):
        cell = cells.get(i)
        if cell is not None and cell.split.slot > 0:
            items[i] = replace(items[i], transition='cut', transition_s=0.0)
            continue
        fa, fb = framed[i - 1], framed[i]
        if (
            items[i].chapter_title is not None
            or items[i].transition != 'cut'
            or fa is None
            or fb is None
            or fa.face is None
            or fb.face is None
            or (i - 1) in cells
            or i in cells
        ):
            continue
        ends = None if 'pan' in (kinds[i - 1], kinds[i]) else match_cut(fa, fb, preset)
        before = ends and Motion(items[i - 1].motion.from_, ends[0])
        after = ends and Motion(ends[1], items[i].motion.to)
        if before and after:
            behind = move_of(items[i - 2].motion) if i >= 2 and (i - 2) not in cells else None
            ahead = kinds[i + 1] if i + 1 < len(items) else None
            if move_of(before) == behind or move_of(after) in (move_of(before), ahead):
                before = after = None
        if not (before and after):
            items[i] = _demote(items[i], src[i - 1].duration_s, style)
            continue
        items[i - 1] = replace(items[i - 1], motion=before)
        items[i] = replace(items[i], motion=after)
    return replace(timeline, items=repair_splits(items))


def set_by_person(
    timeline: Timeline,
    subjects: Mapping[str, PhotoSubject],
    style: MotionStyle = DEFAULT_STYLE,
    seed: str = '',
) -> list[bool]:
    """Per item: whether its motion is not the one the plan gives it, so a person set it. A timeline the
    plan made, or one whose motions a person left alone, has no such item."""
    machine = frame_timeline(timeline, subjects, style, seed)
    return [
        not _same_motion(s.motion, m.motion)
        for s, m in zip(timeline.items, machine.items, strict=True)
    ]


def _matched(a: Shot, b: Shot, subjects: Mapping[str, PhotoSubject]) -> tuple[Rect, Rect] | None:
    """The grown faces of two photos that are joined by a matched cut, else ``None``."""
    sa, sb = subjects.get(a.image_id), subjects.get(b.image_id)
    if b.chapter_title is not None or b.transition != 'cut' or sa is None or sb is None:
        return None
    if a.split is not None or b.split is not None:
        return None
    fa, fb = face_union(sa), face_union(sb)
    return None if fa is None or fb is None else (fa, fb)


def reframe_after_drop(
    timeline: Timeline,
    keep: Sequence[bool],
    subjects: Mapping[str, PhotoSubject],
    style: MotionStyle = DEFAULT_STYLE,
    seed: str = '',
) -> Timeline:
    """``timeline`` without the shots ``keep`` flags false, planned again where the person has not decided.

    A shot whose motion a person set (:func:`set_by_person`) keeps it: a person's motion wins. Every
    other shot is planned as :func:`frame_timeline` plans the shorter timeline. A join that touches a
    shot the person set and that is a matched cut (see the module docstring) must still line up with the
    motions as they now stand; one that does not becomes the style's ``demote`` transition.
    """
    preset: Preset = timeline.preset
    by_person = set_by_person(timeline, subjects, style, seed)
    reduced = drop_shots(timeline, keep)
    at = [i for i, held in enumerate(keep) if held]
    fresh = frame_timeline(reduced, subjects, style, seed)
    items = [
        shot if by_person[i] else planned
        for i, shot, planned in zip(at, reduced.items, fresh.items, strict=True)
    ]
    for j in range(1, len(items)):
        if not (by_person[at[j - 1]] or by_person[at[j]]):
            continue
        faces = _matched(items[j - 1], items[j], subjects)
        if faces is None:
            continue
        moved = any(not _same_motion(items[k].motion, reduced.items[k].motion) for k in (j - 1, j))
        if at[j] == at[j - 1] + 1 and not moved:
            continue
        a = frame_point(faces[0], items[j - 1].motion.to, preset)
        b = frame_point(faces[1], items[j].motion.from_, preset)
        if not aligned(a, b):
            items[j] = _demote(items[j], items[j - 1].duration_s, style)
    return replace(reduced, items=repair_splits(items))
