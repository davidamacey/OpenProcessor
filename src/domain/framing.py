"""Subject-aware framing of a slideshow shot (plan 30 section 5.2): crop, pan and zoom, matched cuts.

Pure arithmetic on normalised rectangles ``(x0, y0, x1, y1)`` of the oriented photo; no picture is
opened. A photo's subject comes from its stored boxes (``PhotoSubject``): the union of its face boxes
grown to cover hair and chin, else its person boxes, else its animal and object boxes, else the whole
frame. There is no saliency model. A crop of a given aspect must hold every grown face; it also holds the
person boxes (a masked or turned-away person has no face box) and the animal boxes (a pet has no face box
either) largest first as far as it can, never at the cost of a face.

The wire carries no field for "the whole photo on a blurred fill", so it is an encoding of the motion
rectangles. A rectangle of a shot is a crop of the preset's aspect, so its pixel aspect (width times the
photo's aspect, over height) equals the preset's. A shot whose rectangles are ``FULL_FRAME`` on a photo
whose aspect differs from the preset's by more than ``ASPECT_TOLERANCE`` is the whole photo,
letterboxed on a blurred fill of itself; ``fits_preset`` is the one test of it, and the renderer reads it
through the same constant.

A matched cut is not marked either: two consecutive items of one chapter (the second has no
``chapter_title``) joined by ``cut``, both photos with a face. ``frame_timeline`` frames every such join
so that the subject's centre and height line up across it (the thresholds of the evaluation, lane L-C5,
``scripts/bench/library_eval_framing.py``), and turns a join that cannot be aligned into a dissolve.

A timeline served with shots left out (a photo a rule now covers) is framed again by
``reframe_after_drop``, for the shots a person has not set only: a motion that differs from what the
framing gives its shot is the person's and wins.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise, product
from typing import TYPE_CHECKING, Final

from src.domain.memory_timeline import (
    DISSOLVE_S,
    FULL_FRAME,
    Motion,
    Preset,
    Rect,
    Shot,
    Timeline,
    drop_shots,
)


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


PRESET_ASPECT: Final[dict[str, float]] = {
    'landscape_1080p': 16 / 9,
    'portrait_1080p': 9 / 16,
    'square_1080p': 1.0,
}
ASPECT_TOLERANCE: Final = 0.02
"""A rectangle whose pixel aspect differs from the preset's by more than this fraction is not a crop."""
MAX_ZOOM: Final = 1.12
FACE_MARGIN: Final = 0.05
"""Room kept around the grown faces, as a fraction of the rectangle's side."""
GROW_UP: Final = 0.4
GROW_SIDE: Final = 0.2
HEAD_HEIGHT: Final = 0.25
"""The share of a person box's height that is the head."""
HEAD_INSET: Final = 0.25
"""The share of a person box's width left out on each side of the head."""
CENTRE_MAX: Final = 0.05
"""Across a matched cut the subject centre moves at most this much of the frame width."""
HEIGHT_RATIO: Final = (0.85, 1.18)
"""... and the subject's height in the frame changes by a ratio inside this range."""
OBJECT_SHARE: Final = 0.5
"""An object box counts as one of the largest when its area is at least this share of the largest."""
SAME_RECT: Final = 1e-6
"""Two rectangles this close, on every side, are the same (a client may round what it saves)."""
ANIMAL_MIN_AREA: Final = 0.01
"""An animal box smaller than this share of the photo (a bird far off) does not steer the crop."""
EDGE_TOUCH: Final = 0.005
"""A box with a side this close to the photo's edge is cut by the photo's own frame: a detector clips its
boxes to the photo, so a subject the frame cuts has a box that runs to the edge (a guess; the chapter 12
gate counts the pages whose cut face is the original frame's)."""
EDGE_SNAP: Final = 0.01
"""A crop that would start or end within this share of the photo of an edge a face reaches runs to that edge."""
SHOWN_SHARE: Final = 0.02
"""A box with no more than this share inside a crop is not shown by it (a sliver is not a face)."""
DROP_SCALES: Final = (1.0, 0.95, 0.9, 0.85, 0.8)
"""The sizes, as shares of the largest crop of the aspect, a print crop may shrink to so as to leave out a
background face or animal the photo's own frame cuts. A guess: the floor loses 36% of the area and a fifth
of the pixels of each side, which the page programme prices through the crop's waste and ppi; the chapter 12
gate counts the pages whose cut face is the original frame's."""
MAX_DROPPED: Final = 3
"""The most cut boxes one crop is asked to leave out; the rest stay as the plain rule leaves them."""
_EPS: Final = 1e-9
_PRECISION: Final = 9


@dataclass(frozen=True)
class PhotoSubject:
    """The stored boxes of one photo, normalised, and its stored pixel size."""

    width: int
    height: int
    faces: tuple[Rect, ...] = ()
    persons: tuple[Rect, ...] = ()
    objects: tuple[Rect, ...] = ()
    animals: tuple[Rect, ...] = ()

    @property
    def aspect(self) -> float:
        return self.width / self.height


@dataclass(frozen=True)
class Framed:
    """A shot's framing: its crop (``None``: the whole photo on a blurred fill), the union of its
    grown faces and its motion."""

    crop: Rect | None
    face: Rect | None
    motion: Motion
    zoom_max: float = 1.0


def grow_face(box: Sequence[float]) -> Rect:
    """A face box grown ``GROW_UP`` of its height upward and ``GROW_SIDE`` of its width to each side,
    within the photo."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    return (
        max(x0 - GROW_SIDE * w, 0.0),
        max(y0 - GROW_UP * h, 0.0),
        min(x1 + GROW_SIDE * w, 1.0),
        y1,
    )


def _union(rects: Sequence[Sequence[float]]) -> Rect:
    return (
        min(r[0] for r in rects),
        min(r[1] for r in rects),
        max(r[2] for r in rects),
        max(r[3] for r in rects),
    )


def _area(r: Sequence[float]) -> float:
    return (r[2] - r[0]) * (r[3] - r[1])


def face_union(subject: PhotoSubject) -> Rect | None:
    """The union of the grown face boxes, or ``None`` for a photo with no face."""
    return _union([grow_face(f) for f in subject.faces]) if subject.faces else None


def subject_box(subject: PhotoSubject) -> Rect:
    """The faces, else the persons, else the largest objects, else the whole frame."""
    if subject.faces:
        return face_union(subject) or FULL_FRAME
    if subject.persons:
        return _union(subject.persons)
    things = (*subject.animals, *subject.objects)
    if things:
        top = max(_area(o) for o in things)
        return _union([o for o in things if _area(o) >= OBJECT_SHARE * top])
    return FULL_FRAME


def rect_pixel_aspect(rect: Sequence[float], photo_aspect: float) -> float:
    """Width over height, in pixels, of a normalised rectangle of a photo of ``photo_aspect``."""
    return (rect[2] - rect[0]) / (rect[3] - rect[1]) * photo_aspect


def fits_preset(rect: Sequence[float], photo_aspect: float, preset: str) -> bool:
    """Whether ``rect`` is a crop of the preset's aspect; a ``FULL_FRAME`` that is not one is the
    whole photo on a blurred fill."""
    target = PRESET_ASPECT[preset]
    return abs(rect_pixel_aspect(rect, photo_aspect) - target) <= ASPECT_TOLERANCE * target


def _crop_size(photo_aspect: float, target: float) -> tuple[float, float]:
    """The largest rectangle of the preset's aspect in the photo, normalised."""
    return (1.0, photo_aspect / target) if target >= photo_aspect else (target / photo_aspect, 1.0)


def _origins(
    lo_edge: float,
    hi_edge: float,
    size: float,
    must: tuple[float, float] | None,
    keep: tuple[float, float] = (0.0, 1.0),
) -> tuple[float, float] | None:
    """The origins of a ``size`` interval in ``[lo_edge, hi_edge]`` that hold ``must`` with the margin
    (the margin is dropped where the photo ends first) inside the ``keep`` part of the interval (a pair of
    fractions of ``size``); ``None`` when none does."""
    if must is None:
        return lo_edge, hi_edge - size
    room = FACE_MARGIN * size
    lo = max(lo_edge, min(hi_edge, must[1] + room) - keep[1] * size)
    hi = min(hi_edge - size, max(lo_edge, must[0] - room) - keep[0] * size)
    return (lo, hi) if lo <= hi + _EPS else None


def person_head(person: Sequence[float]) -> Rect:
    """Where the head of a person box is: its top ``HEAD_HEIGHT`` and its middle half, for a person the
    detector found and no face box stands on (masked, turned away, or too soft to be stored)."""
    x0, y0, x1, y1 = person
    inset = HEAD_INSET * (x1 - x0)
    return (x0 + inset, y0, x1 - inset, y0 + HEAD_HEIGHT * (y1 - y0))


def _place(
    lo: float,
    hi: float,
    size: float,
    subject: tuple[float, float],
    avoid: Sequence[tuple[float, float]] = (),
) -> float:
    """The origin in ``[lo, hi]`` that cuts through the fewest ``avoid`` intervals (the heads no crop
    holds), then holds most of ``subject``; ties go to the one that puts the subject's centre nearest a
    third line of the rectangle, then to the lower origin."""
    centre = (subject[0] + subject[1]) / 2
    edges = [e for a in avoid for e in (a[1], a[0] - size)]
    guesses = (
        lo,
        hi,
        subject[0],
        subject[1] - size,
        centre - size / 3,
        centre - 2 * size / 3,
        *edges,
    )

    def cut(o: float) -> int:
        return sum(
            1
            for a in avoid
            if o + _EPS < a[1] and a[0] < o + size - _EPS and not (o <= a[0] and a[1] <= o + size)
        )

    def score(o: float) -> tuple[int, float, float, float]:
        covered = max(0.0, min(o + size, subject[1]) - max(o, subject[0]))
        third = min(abs((centre - o) / size - 1 / 3), abs((centre - o) / size - 2 / 3))
        return (cut(o), -round(covered, 9), round(third, 9), o)

    return min((min(max(g, lo), hi) for g in guesses), key=score)


def _snap_to_edge(
    origin: float, bounds: tuple[float, float], size: float, reach: tuple[float, float] | None
) -> float:
    """``origin`` moved onto the photo's edge when a crop that ends a sliver short of it would trim a face the
    photo already cuts there: the held faces (``reach``, along this axis) come within ``EDGE_SNAP`` plus the
    face margin of the edge, and the edge is a legal origin."""
    if reach is None:
        return origin
    slack = EDGE_SNAP + FACE_MARGIN * size
    if origin <= EDGE_SNAP and bounds[0] <= _EPS and reach[0] <= slack:
        return 0.0
    if (
        1.0 - (origin + size) <= EDGE_SNAP
        and bounds[1] >= 1.0 - size - _EPS
        and 1.0 - reach[1] <= slack
    ):
        return 1.0 - size
    return origin


def _tidy(rect: Rect) -> Rect:
    x0, y0, x1, y1 = (min(max(round(v, _PRECISION), 0.0), 1.0) for v in rect)
    return (x0, y0, x1, y1)


def _zoom_limit(face: Rect | None, crop: Rect) -> float:
    """The most a rectangle may shrink toward the subject and still hold the grown faces with their margin."""
    if face is None:
        return MAX_ZOOM
    room = 1 - 2 * FACE_MARGIN
    w, h = face[2] - face[0], face[3] - face[1]
    limit = min((crop[2] - crop[0]) * room / w, (crop[3] - crop[1]) * room / h)
    return min(MAX_ZOOM, limit) if limit >= 1.005 else 1.0


def _rect_in(crop: Rect, zoom: float, face: Rect | None, subject: Rect) -> Rect:
    w, h = (crop[2] - crop[0]) / zoom, (crop[3] - crop[1]) / zoom
    xs = _origins(crop[0], crop[2], w, None if face is None else (face[0], face[2]))
    ys = _origins(crop[1], crop[3], h, None if face is None else (face[1], face[3]))
    if xs is None or ys is None:
        return crop
    x0 = _place(*xs, w, (subject[0], subject[2]))
    y0 = _place(*ys, h, (subject[1], subject[3]))
    return _tidy((x0, y0, x0 + w, y0 + h))


def _with_others(
    face: Rect | None,
    persons: Sequence[Rect],
    animals: Sequence[Rect],
    cw: float,
    ch: float,
    keep: Rect,
) -> Rect | None:
    """The faces' grown union widened, first by the head of every person (largest first), then by every
    animal box (largest first: a pet's head is anywhere in its box), then by every person box, largest
    first, that a crop of ``cw`` by ``ch`` can still hold together with it (a person the detector found
    without a face box: masked, turned away). What does not fit with what is already held is left cut; a
    face is never given up for one."""
    held = face

    def try_hold(rect: Rect) -> None:
        nonlocal held
        wider = rect if held is None else _union([held, rect])
        xs = _origins(0.0, 1.0, cw, (wider[0], wider[2]), (keep[0], keep[2]))
        ys = _origins(0.0, 1.0, ch, (wider[1], wider[3]), (keep[1], keep[3]))
        if xs is not None and ys is not None:
            held = wider

    for person in sorted(persons, key=lambda p: _area(person_head(p)), reverse=True):
        try_hold(person_head(person))
    for animal in sorted(animals, key=_area, reverse=True):
        try_hold(animal)
    for person in sorted(persons, key=_area, reverse=True):
        try_hold(person)
    return held


def _away(
    xs: tuple[float, float],
    ys: tuple[float, float],
    size: tuple[float, float],
    boxes: Sequence[Rect],
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """The origins of a ``size`` crop that stay inside ``xs`` and ``ys`` and clear every one of ``boxes`` on
    one axis (the crop starts past the box, or ends before it, with ``EDGE_SNAP`` to spare). A box is left
    through the side of the photo it touches first, then through the others; ``None`` when no way clears them
    all."""
    bounds = (xs, ys)
    ways: list[list[tuple[int, float, float]]] = []
    for box in boxes:
        options = []
        for axis in (0, 1):
            past = (axis, box[axis + 2] + EDGE_SNAP, float('inf'))
            before = (axis, float('-inf'), box[axis] - EDGE_SNAP - size[axis])
            options.append((box[axis] > EDGE_TOUCH, past))
            options.append((box[axis + 2] < 1.0 - EDGE_TOUCH, before))
        ways.append([o for _far, o in sorted(options, key=lambda t: t[0])])
    for choice in product(*ways):
        lo, hi = [bounds[0][0], bounds[1][0]], [bounds[0][1], bounds[1][1]]
        for axis, low, high in choice:
            lo[axis], hi[axis] = max(lo[axis], low), min(hi[axis], high)
        if lo[0] <= hi[0] + _EPS and lo[1] <= hi[1] + _EPS:
            return (lo[0], hi[0]), (lo[1], hi[1])
    return None


def shown_share(box: Sequence[float], crop: Sequence[float]) -> float:
    """The share of ``box`` that lies inside ``crop``."""
    w = max(0.0, min(crop[2], box[2]) - max(crop[0], box[0]))
    h = max(0.0, min(crop[3], box[3]) - max(crop[1], box[1]))
    return w * h / _area(box)


def person_cut(person: Sequence[float]) -> bool:
    """Whether the photo's own frame cuts a person box at a side or the top. The bottom is left out: a
    standing person is cut there in nearly every portrait, with the head whole."""
    return min(person[0], person[1], 1.0 - person[2]) <= EDGE_TOUCH


def _person_on_a_face(person: Sequence[float], faces: Sequence[Rect]) -> bool:
    return any(
        person[0] <= (f[0] + f[2]) / 2 <= person[2] and person[1] <= (f[1] + f[3]) / 2 <= person[3]
        for f in faces
    )


def background_cuts(subject: PhotoSubject) -> tuple[Rect, ...]:
    """The faces, animals (of ``ANIMAL_MIN_AREA`` and up) and heads of persons that the photo's own frame cuts
    and that are background: the photo also holds a face, an animal or a head that its frame does not cut
    and that is at least as large. A cut subject with none such beside it is the photo's subject, and no
    crop drops it. A person stands for her head (``person_head``) when no face box stands on her (masked,
    turned away), and only a person ``person_cut`` cuts counts."""
    animals = [a for a in subject.animals if _area(a) >= ANIMAL_MIN_AREA]
    things = [*subject.faces, *animals]
    lone = [p for p in subject.persons if not _person_on_a_face(p, subject.faces)]
    cut_heads = [person_head(p) for p in lone if person_cut(p)]
    whole = [_area(b) for b in things if not touches_edge(b)]
    whole += [_area(person_head(p)) for p in lone if not person_cut(p)]
    if not whole:
        return ()
    cut = [*(b for b in things if touches_edge(b)), *cut_heads]
    return tuple(b for b in cut if _area(b) <= max(whole))


def _without(subject: PhotoSubject, cuts: Sequence[Rect]) -> PhotoSubject:
    """``subject`` without the ``cuts`` and the person boxes those faces and heads stand in."""
    heads = [((c[0] + c[2]) / 2, (c[1] + c[3]) / 2) for c in cuts if c in subject.faces]
    return replace(
        subject,
        faces=tuple(f for f in subject.faces if f not in cuts),
        animals=tuple(a for a in subject.animals if a not in cuts),
        persons=tuple(
            p
            for p in subject.persons
            if person_head(p) not in cuts
            and not any(p[0] <= x <= p[2] and p[1] <= y <= p[3] for x, y in heads)
        ),
    )


def _frame(
    subject: PhotoSubject,
    aspect: float,
    keep: Rect,
    scale: float = 1.0,
    away: Sequence[Rect] = (),
) -> Rect | None:
    face = face_union(subject)
    cw, ch = (side * scale for side in _crop_size(subject.aspect, aspect))
    xs = _origins(0.0, 1.0, cw, None if face is None else (face[0], face[2]), (keep[0], keep[2]))
    ys = _origins(0.0, 1.0, ch, None if face is None else (face[1], face[3]), (keep[1], keep[3]))
    if xs is None or ys is None:
        return None
    animals = [a for a in subject.animals if _area(a) >= ANIMAL_MIN_AREA]
    held = _with_others(face, subject.persons, animals, cw, ch, keep)
    if held != face and held is not None:
        xs = _origins(0.0, 1.0, cw, (held[0], held[2]), (keep[0], keep[2])) or xs
        ys = _origins(0.0, 1.0, ch, (held[1], held[3]), (keep[1], keep[3])) or ys
    if away:
        clear = _away(xs, ys, (cw, ch), away)
        if clear is None:
            return None
        xs, ys = clear
    aim = subject_box(subject)
    avoid = [*(person_head(p) for p in subject.persons), *animals]
    x0 = _place(*xs, cw, (aim[0], aim[2]), [(h[0], h[2]) for h in avoid])
    y0 = _place(*ys, ch, (aim[1], aim[3]), [(h[1], h[3]) for h in avoid])
    if held is not None:
        x0 = _snap_to_edge(x0, xs, cw, (held[0], held[2]))
        y0 = _snap_to_edge(y0, ys, ch, (held[1], held[3]))
    return _tidy((x0, y0, x0 + cw, y0 + ch))


def frame_to_aspect(
    subject: PhotoSubject,
    aspect: float,
    *,
    keep: Rect = FULL_FRAME,
    drop_cuts: bool = False,
    crop_limit: float | None = None,
) -> Rect | None:
    """The largest crop of ``aspect`` (width over height, in pixels) that holds every grown face with its
    margin inside the ``keep`` part of the crop (a rectangle of fractions of the crop: the visible, safe
    part of a slot that runs into the bleed), placed as ``_place`` aims it at the subject; ``None`` when no
    crop of that aspect holds the faces. The person boxes are a softer guard: the crop also holds as many
    of them, largest first, as it can without giving up a face.

    ``drop_cuts`` (a printed page, which shows a photo large and still) first tries a crop that leaves out
    the background faces, animals and unfaced people the photo's own frame cuts (``background_cuts``): the plain crop at
    each of ``DROP_SCALES``, largest first, with the main subjects held and no cut box shown (a cut face is
    cleared with its hair and ears, as ``grow_face`` grows it). When none
    does, the plain crop stands. ``crop_limit`` (a collage's ``MAX_CROP``) is the most of the photo a crop
    may leave out: a drop crop that takes more is not used."""
    if drop_cuts and (cuts := background_cuts(subject)):
        kept = _without(subject, cuts)
        clear = [grow_face(c) if c in subject.faces else c for c in cuts]
        for scale in DROP_SCALES:
            crop = _frame(kept, aspect, keep, scale, clear[:MAX_DROPPED])
            if crop is None or any(shown_share(c, crop) > SHOWN_SHARE for c in clear):
                continue
            if crop_limit is not None and 1.0 - _area(crop) > crop_limit + _EPS:
                continue
            return crop
    return _frame(subject, aspect, keep)


def animal_losses(subject: PhotoSubject, crop: Rect) -> tuple[float, ...]:
    """For each animal box (of ``ANIMAL_MIN_AREA`` and up) that ``crop`` does not hold whole, the share of
    that box the crop leaves out (1 for a box it misses entirely)."""
    out = []
    for a in subject.animals:
        if _area(a) < ANIMAL_MIN_AREA:
            continue
        w = max(0.0, min(crop[2], a[2]) - max(crop[0], a[0]))
        h = max(0.0, min(crop[3], a[3]) - max(crop[1], a[1]))
        lost = 1.0 - w * h / _area(a)
        if lost > _EPS:
            out.append(lost)
    return tuple(out)


def animals_clipped(
    subject: PhotoSubject, crop: Rect, limit: float, cut_limit: float
) -> int | None:
    """How many animal boxes ``crop`` clips, or ``None`` when it leaves out more of one than allowed: ``limit``
    of a box, ``cut_limit`` of a box the photo's own frame already cuts (it runs to the photo's edge). A
    background animal the frame cuts (``background_cuts``) that ``crop`` leaves out altogether is not clipped
    but dropped."""
    dropped = background_cuts(subject)
    cut = tuple(
        a
        for a in subject.animals
        if touches_edge(a) and not (a in dropped and shown_share(a, crop) <= SHOWN_SHARE)
    )
    free = tuple(a for a in subject.animals if not touches_edge(a))
    tight = animal_losses(replace(subject, animals=cut), crop)
    loose = animal_losses(replace(subject, animals=free), crop)
    if max(tight, default=0.0) > cut_limit or max(loose, default=0.0) > limit:
        return None
    return len(tight) + len(loose)


def touches_edge(box: Sequence[float]) -> bool:
    """Whether a box runs to a side of the photo."""
    return min(box[0], box[1], 1.0 - box[2], 1.0 - box[3]) <= EDGE_TOUCH


def frame_cut(subject: PhotoSubject, crop: Rect = FULL_FRAME) -> bool:
    """Whether the photo's own frame cuts a face or an animal (of ``ANIMAL_MIN_AREA`` and up) that ``crop``
    shows: no crop of it can show that subject whole, so a page does not give the photo a big slot, unless
    the crop leaves the cut subject out."""
    animals = (a for a in subject.animals if _area(a) >= ANIMAL_MIN_AREA)
    return any(
        touches_edge(b) and shown_share(b, crop) > SHOWN_SHARE for b in (*subject.faces, *animals)
    )


def frame_shot(subject: PhotoSubject, preset: str, *, zoom_in: bool) -> Framed:
    """Crop of the preset's aspect that holds every grown face with its margin and as much of the subject
    as it can; a pan and zoom of at most ``MAX_ZOOM`` inside it, toward the subject (``zoom_in``) or out
    from it. When no crop can hold the faces: the whole photo on a blurred fill."""
    face = face_union(subject)
    crop = frame_to_aspect(subject, PRESET_ASPECT[preset])
    if crop is None:
        return Framed(None, face, Motion(FULL_FRAME, FULL_FRAME))
    zoom = _zoom_limit(face, crop)
    inner = _rect_in(crop, zoom, face, subject_box(subject)) if zoom > 1.0 else crop
    motion = Motion(crop, inner) if zoom_in else Motion(inner, crop)
    return Framed(crop, face, motion, zoom)


def _frame_point(face: Rect, rect: Rect, preset: str) -> tuple[float, float, float]:
    """Centre x and y (both in frame widths) and height (frame heights) of the grown faces in ``rect``."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    cx = ((face[0] + face[2]) / 2 - rect[0]) / w
    cy = ((face[1] + face[3]) / 2 - rect[1]) / h
    return cx, cy / PRESET_ASPECT[preset], (face[3] - face[1]) / h


def aligned(a: tuple[float, float, float], b: tuple[float, float, float]) -> bool:
    """Whether two ``_frame_point`` values are a matched cut."""
    centre = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
    ratio = b[2] / a[2] if a[2] else 0.0
    return centre <= CENTRE_MAX and HEIGHT_RATIO[0] <= ratio <= HEIGHT_RATIO[1]


def _fraction_range(
    face: Rect, crop: Rect, size: tuple[float, float]
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Where the face centre can stand in a frame of ``size`` inside ``crop``, per axis, as a fraction."""
    out = []
    for axis, extent in ((0, size[0]), (1, size[1])):
        origins = _origins(crop[axis], crop[axis + 2], extent, (face[axis], face[axis + 2]))
        if origins is None:
            return None
        centre = (face[axis] + face[axis + 2]) / 2
        out.append(((centre - origins[1]) / extent, (centre - origins[0]) / extent))
    return out[0], out[1]


def _agree(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    """One fraction per shot, as close together as the two ranges allow, nearest the middle."""
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    if lo <= hi:
        mid = min(max(0.5, lo), hi)
        return mid, mid
    return (a[1], b[0]) if a[1] < b[0] else (a[0], b[1])


def match_cut(a: Framed, b: Framed, preset: str) -> tuple[Rect, Rect] | None:
    """The end rectangle of ``a`` and the start rectangle of ``b`` that put the subject's centre and
    height in line across a cut, or ``None`` when no choice inside both crops does."""
    if a.crop is None or b.crop is None or a.face is None or b.face is None:
        return None
    base = (b.face[3] - b.face[1]) / (b.crop[3] - b.crop[1])
    base /= (a.face[3] - a.face[1]) / (a.crop[3] - a.crop[1])
    want = min(max(1 / base, 1 / a.zoom_max), b.zoom_max)  # shot a's size over shot b's size
    k_a, k_b = (1.0, 1 / want) if want >= 1 else (want, 1.0)
    size_a = ((a.crop[2] - a.crop[0]) * k_a, (a.crop[3] - a.crop[1]) * k_a)
    size_b = ((b.crop[2] - b.crop[0]) * k_b, (b.crop[3] - b.crop[1]) * k_b)
    ra, rb = _fraction_range(a.face, a.crop, size_a), _fraction_range(b.face, b.crop, size_b)
    if ra is None or rb is None:
        return None
    fx = _agree(ra[0], rb[0])
    fy = _agree(ra[1], rb[1])
    ends = []
    for face, size, frac in ((a.face, size_a, 0), (b.face, size_b, 1)):
        cx, cy = (face[0] + face[2]) / 2, (face[1] + face[3]) / 2
        x0, y0 = cx - fx[frac] * size[0], cy - fy[frac] * size[1]
        ends.append(_tidy((x0, y0, x0 + size[0], y0 + size[1])))
    end_a, start_b = ends
    ok = aligned(_frame_point(a.face, end_a, preset), _frame_point(b.face, start_b, preset))
    return (end_a, start_b) if ok else None


def _demote(shot: Shot, previous_s: float) -> Shot:
    return replace(
        shot, transition='dissolve', transition_s=min(DISSOLVE_S, round(previous_s / 2, 6))
    )


def _same_motion(a: Motion, b: Motion) -> bool:
    return all(
        abs(x - y) <= SAME_RECT
        for ra, rb in ((a.from_, b.from_), (a.to, b.to))
        for x, y in zip(ra, rb, strict=True)
    )


def set_by_person(timeline: Timeline, subjects: Mapping[str, PhotoSubject]) -> list[bool]:
    """Per item: whether its motion is not the one the framing gives it, so a person set it. A
    timeline the framing made, or one whose motions a person left alone, has no such item."""
    machine = frame_timeline(timeline, subjects)
    return [
        not _same_motion(s.motion, m.motion)
        for s, m in zip(timeline.items, machine.items, strict=True)
    ]


def _matched(a: Shot, b: Shot, subjects: Mapping[str, PhotoSubject]) -> tuple[Rect, Rect] | None:
    """The grown faces of two photos that are joined by a matched cut, else ``None``."""
    sa, sb = subjects.get(a.image_id), subjects.get(b.image_id)
    if b.chapter_title is not None or b.transition != 'cut' or sa is None or sb is None:
        return None
    fa, fb = face_union(sa), face_union(sb)
    return None if fa is None or fb is None else (fa, fb)


def reframe_after_drop(
    timeline: Timeline, keep: Sequence[bool], subjects: Mapping[str, PhotoSubject]
) -> Timeline:
    """``timeline`` without the shots ``keep`` flags false, framed again where the person has not
    decided.

    A shot whose motion a person set (:func:`set_by_person`) keeps it: a person's motion wins. Every
    other shot is framed as :func:`frame_timeline` frames the shorter timeline. A join that a drop made
    (two shots that were not neighbours), or one next to a shot whose motion changed, and that is a
    matched cut (see the module docstring), must still line up with the motions as they now stand; one
    that does not becomes a dissolve, as in :func:`frame_timeline`.
    """
    preset: Preset = timeline.preset
    by_person = set_by_person(timeline, subjects)
    reduced = drop_shots(timeline, keep)
    at = [i for i, held in enumerate(keep) if held]
    fresh = frame_timeline(reduced, subjects)
    items = [
        shot if by_person[i] else replace(shot, motion=framed.motion)
        for i, shot, framed in zip(at, reduced.items, fresh.items, strict=True)
    ]
    for j in range(1, len(items)):
        faces = _matched(items[j - 1], items[j], subjects)
        if faces is None:
            continue
        moved = any(not _same_motion(items[k].motion, reduced.items[k].motion) for k in (j - 1, j))
        if at[j] == at[j - 1] + 1 and not moved:
            continue
        a = _frame_point(faces[0], items[j - 1].motion.to, preset)
        b = _frame_point(faces[1], items[j].motion.from_, preset)
        if not aligned(a, b):
            items[j] = _demote(items[j], items[j - 1].duration_s)
    return replace(reduced, items=tuple(items))


def frame_timeline(timeline: Timeline, subjects: Mapping[str, PhotoSubject]) -> Timeline:
    """``timeline`` with every shot framed from its photo's stored boxes (``subjects`` by ``image_id``).

    A shot with no known subject keeps the whole frame. Every join that is a matched cut (see the module
    docstring) is aligned, and one that cannot be is turned into a dissolve; its ``start_s`` is kept.
    Framing a framed timeline again gives the same timeline.
    """
    preset: Preset = timeline.preset
    framed: list[Framed | None] = [
        None
        if (subject := subjects.get(s.image_id)) is None
        else frame_shot(subject, preset, zoom_in=i % 2 == 0)
        for i, s in enumerate(timeline.items)
    ]
    items = [
        s if f is None else replace(s, motion=f.motion)
        for s, f in zip(timeline.items, framed, strict=True)
    ]
    for i, ((prev, nxt), (fa, fb)) in enumerate(
        zip(pairwise(timeline.items), pairwise(framed), strict=True), start=1
    ):
        if nxt.chapter_title is not None or nxt.transition != 'cut' or fa is None or fb is None:
            continue
        if fa.face is None or fb.face is None:
            continue
        ends = match_cut(fa, fb, preset)
        if ends is None:
            items[i] = _demote(items[i], prev.duration_s)
            continue
        items[i - 1] = replace(items[i - 1], motion=Motion(items[i - 1].motion.from_, ends[0]))
        items[i] = replace(items[i], motion=Motion(ends[1], items[i].motion.to))
    return replace(timeline, items=tuple(items))
