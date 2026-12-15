"""Subject-aware framing: the crop keeps every grown face, the blurred-fill encoding, matched cuts.

The matched-cut and cut-face checks call the formulas of ``scripts/bench/library_eval_framing.py``
(lane L-C5), so the thresholds are the evaluation's and are not restated here.
"""

from __future__ import annotations

import random
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import cast

import pytest

from scripts.bench import library_eval_framing as ev
from src.domain import framing, motion_plan
from src.domain.framing import PhotoSubject, grow_face, subject_box
from src.domain.memory_timeline import (
    FULL_FRAME,
    Motion,
    MusicSeed,
    Preset,
    Rect,
    ShotSeed,
    Timeline,
    build_timeline,
    drop_shots,
)
from src.domain.motion_plan import frame_timeline
from src.domain.motion_style import DEFAULT_STYLE


PRESETS = cast('tuple[Preset, ...]', tuple(framing.PRESET_ASPECT))
ZOOMS = replace(
    DEFAULT_STYLE,
    weights={'push_in': 1.0, 'pull_out': 1.0},
    within_every=0,
    split_odds=0.0,
    zoom_min_area=0.0,
)
"""The zooms the framing was first evaluated with: a push and a pull in turn, every join inside a chapter a cut, no shared frames."""
# a photo of each common shape: 3:2 landscape, 2:3 portrait, 4:3, 1:1, 16:9
SIZES = ((6000, 4000), (4000, 6000), (4000, 3000), (3000, 3000), (3840, 2160))


def _face(rng: random.Random, sides: tuple[float, float], near: bool) -> Rect:
    side = rng.uniform(*sides)
    if near:  # a portrait-like place in the frame: the centres of two such faces are close
        x0, y0 = rng.uniform(0.42, 0.5), rng.uniform(0.25, 0.35)
    else:
        x0, y0 = rng.uniform(0.0, 1 - side), rng.uniform(0.0, 1 - side)
    return (x0, y0, x0 + side, y0 + side)


def _subject(
    rng: random.Random,
    n_faces: int,
    size: tuple[int, int] | None = None,
    sides: tuple[float, float] = (0.04, 0.22),
    near: bool = False,
) -> PhotoSubject:
    w, h = size or rng.choice(SIZES)
    faces = tuple(_face(rng, sides, near) for _ in range(n_faces))
    return PhotoSubject(width=w, height=h, faces=faces)


def _inside(inner: list[float], outer: list[float], eps: float = 1e-6) -> bool:
    return (
        inner[0] >= outer[0] - eps
        and inner[1] >= outer[1] - eps
        and inner[2] <= outer[2] + eps
        and inner[3] <= outer[3] + eps
    )


def test_a_face_box_is_grown_forty_percent_up_and_twenty_percent_sideways_within_the_photo() -> (
    None
):
    assert grow_face((0.4, 0.4, 0.5, 0.6)) == pytest.approx((0.38, 0.32, 0.52, 0.6))
    assert grow_face((0.0, 0.05, 0.1, 0.15)) == pytest.approx((0.0, 0.01, 0.12, 0.15))


def test_the_subject_is_the_faces_else_the_persons_else_the_largest_objects_else_the_frame() -> (
    None
):
    faces = ((0.1, 0.4, 0.2, 0.5),)
    persons = ((0.5, 0.1, 0.9, 0.9),)
    objects = ((0.0, 0.0, 0.5, 0.5), (0.6, 0.6, 0.65, 0.65))
    assert subject_box(PhotoSubject(100, 100, faces, persons, objects)) == pytest.approx(
        grow_face(faces[0])
    )
    assert subject_box(PhotoSubject(100, 100, (), persons, objects)) == persons[0]
    assert subject_box(PhotoSubject(100, 100, (), (), objects)) == objects[0]
    assert subject_box(PhotoSubject(100, 100)) == FULL_FRAME


def _margin_kept(grown: list[list[float]], crop: list[float]) -> None:
    """Each grown box is 5 percent of the crop's side from its edge, unless the photo ends there."""
    w, h = crop[2] - crop[0], crop[3] - crop[1]
    for g in grown:
        gaps = (
            (g[0] - crop[0], w, crop[0] <= 1e-6),
            (g[1] - crop[1], h, crop[1] <= 1e-6),
            (crop[2] - g[2], w, crop[2] >= 1 - 1e-6),
            (crop[3] - g[3], h, crop[3] >= 1 - 1e-6),
        )
        for gap, side, at_photo_edge in gaps:
            assert at_photo_edge or gap >= framing.FACE_MARGIN * side - 1e-6, (g, crop)


@pytest.mark.parametrize('preset', PRESETS)
def test_every_crop_and_pan_keeps_every_grown_face_or_the_photo_goes_whole(preset: str) -> None:
    rng = random.Random(7)
    whole = crops = 0
    for i in range(400):
        subject = _subject(rng, rng.randint(1, 4))
        framed = framing.frame_shot(subject, preset, move='push_in' if i % 2 == 0 else 'pull_out')
        grown = [list(grow_face(f)) for f in subject.faces]
        a_from, a_to = list(framed.motion.from_), list(framed.motion.to)
        if framed.crop is None:
            whole += 1
            assert (a_from, a_to) == (list(FULL_FRAME), list(FULL_FRAME))
            continue
        crops += 1
        _margin_kept(grown, list(framed.crop))
        for rect in (a_from, a_to):
            assert all(_inside(g, rect) for g in grown), (subject, rect)
            assert framing.fits_preset(tuple(rect), subject.width / subject.height, preset)
            assert all(0.0 <= v <= 1.0 for v in rect)
            assert rect[0] < rect[2]
            assert rect[1] < rect[3]
        zoom = (a_from[2] - a_from[0]) / (a_to[2] - a_to[0])
        assert max(zoom, 1 / zoom) <= framing.MAX_ZOOM + 1e-6
    assert crops > 100
    assert whole >= 1 or preset == 'landscape_1080p'


def test_faces_that_no_crop_of_the_aspect_can_hold_put_the_whole_photo_on_a_blurred_fill() -> None:
    wide = PhotoSubject(6000, 4000, faces=((0.05, 0.3, 0.2, 0.5), (0.8, 0.3, 0.95, 0.5)))
    framed = framing.frame_shot(wide, 'portrait_1080p', move='push_in')
    assert framed.crop is None
    assert framed.motion.from_ == framed.motion.to == FULL_FRAME
    assert not framing.fits_preset(FULL_FRAME, 6000 / 4000, 'portrait_1080p')


def test_a_photo_of_the_presets_aspect_is_not_a_fill_and_may_be_the_whole_frame() -> None:
    assert framing.fits_preset(FULL_FRAME, 16 / 9, 'landscape_1080p')
    assert framing.fits_preset((0.0, 0.0, 0.5, 0.5 * 1.7778), 1.0, 'landscape_1080p') is False


def test_the_zoom_goes_in_on_one_shot_and_out_on_the_next() -> None:
    subject = PhotoSubject(6000, 4000, faces=((0.45, 0.3, 0.5, 0.4),))
    zin = framing.frame_shot(subject, 'landscape_1080p', move='push_in')
    zout = framing.frame_shot(subject, 'landscape_1080p', move='pull_out')
    assert zin.motion.from_ == zout.motion.to
    assert zin.motion.to == zout.motion.from_
    assert zin.motion.to != zin.motion.from_


def test_a_photo_with_no_face_or_object_still_gets_a_crop_of_the_aspect() -> None:
    framed = framing.frame_shot(PhotoSubject(6000, 4000), 'square_1080p', move='push_in')
    assert framed.crop is not None
    assert framing.fits_preset(framed.crop, 1.5, 'square_1080p')


def _chapter(
    rng: random.Random,
    n: int,
    preset: Preset,
    sides: tuple[float, float] = (0.04, 0.22),
    near: bool = False,
) -> tuple[Timeline, dict[str, PhotoSubject]]:
    camera = rng.choice(SIZES)  # one chapter, one camera: the photos share a shape
    subjects = {
        f'p{i}': _subject(
            rng,
            1 if near else rng.randint(1, 3),
            camera if near else rng.choice(SIZES),
            sides,
            near,
        )
        for i in range(n)
    }
    seeds = [ShotSeed(f'p{i}', 'Day 1' if i == 0 else None) for i in range(n)]
    return build_timeline(seeds, preset=preset, title='t', style=ZOOMS), subjects


@pytest.mark.parametrize('preset', PRESETS)
def test_every_cut_between_two_face_shots_of_one_chapter_is_a_matched_cut(preset: Preset) -> None:
    rng = random.Random(11)
    judged = demoted = 0
    for _ in range(40):
        timeline, subjects = _chapter(rng, 12, preset, sides=(0.10, 0.12), near=True)
        framed = frame_timeline(timeline, subjects, ZOOMS)
        items = framed.items
        for prev, nxt in pairwise(items):
            if nxt.chapter_title is not None:
                continue
            faces_a, faces_b = subjects[prev.image_id].faces, subjects[nxt.image_id].faces
            if nxt.transition != 'cut':
                assert nxt.transition == 'dissolve'
                assert nxt.transition_s > 0
                demoted += 1
                continue
            a = ev.subject_in_frame([list(f) for f in faces_a], list(prev.motion.to), preset)
            b = ev.subject_in_frame([list(f) for f in faces_b], list(nxt.motion.from_), preset)
            assert ev.pair_matches(a, b), (a, b)
            judged += 1
    assert judged > demoted  # faces of a size and place alike mostly align


def test_no_grown_face_is_cut_by_any_frame_of_a_framed_timeline() -> None:
    rng = random.Random(5)
    for preset in PRESETS:
        timeline, subjects = _chapter(rng, 20, preset)
        framed = frame_timeline(timeline, subjects, ZOOMS)
        for item in framed.items:
            boxes = [list(f) for f in subjects[item.image_id].faces]
            motion = {'from': list(item.motion.from_), 'to': list(item.motion.to)}
            _judged, cut = ev.shot_faces(boxes, motion, preset)
            assert cut == 0, (preset, item, boxes)


def test_a_join_that_cannot_align_becomes_a_dissolve_and_keeps_its_start() -> None:
    big = PhotoSubject(6000, 4000, faces=((0.1, 0.1, 0.9, 0.95),))  # a face that fills the frame
    small = PhotoSubject(6000, 4000, faces=((0.45, 0.4, 0.5, 0.48),))
    seeds = [ShotSeed('a', 'c'), ShotSeed('b')]
    timeline = build_timeline(seeds, preset='landscape_1080p', title=None, music=MusicSeed('t'))
    framed = frame_timeline(timeline, {'a': big, 'b': small}, ZOOMS)
    assert framed.items[1].transition == 'dissolve'
    assert framed.items[1].start_s == timeline.items[1].start_s


def test_a_photo_without_a_known_subject_is_left_whole_and_its_cut_stays() -> None:
    timeline = build_timeline(
        [ShotSeed('a', 'c'), ShotSeed('b')], preset='landscape_1080p', title=None
    )
    framed = frame_timeline(timeline, {}, ZOOMS)
    assert [i.motion.from_ for i in framed.items] == [FULL_FRAME, FULL_FRAME]
    assert framed.items[1].transition == timeline.items[1].transition


def test_framing_twice_changes_nothing() -> None:
    rng = random.Random(3)
    timeline, subjects = _chapter(rng, 10, 'landscape_1080p')
    once = frame_timeline(timeline, subjects, ZOOMS)
    assert frame_timeline(once, subjects, ZOOMS) == once


def _without(timeline: Timeline, *dropped: int) -> list[bool]:
    return [i not in dropped for i in range(len(timeline.items))]


def test_dropping_shots_of_an_unedited_timeline_frames_the_rest_as_a_fresh_timeline() -> None:
    rng = random.Random(21)
    timeline, subjects = _chapter(rng, 12, 'landscape_1080p', sides=(0.10, 0.12), near=True)
    stored = frame_timeline(timeline, subjects, ZOOMS)
    keep = _without(stored, 3, 7)
    out = motion_plan.reframe_after_drop(stored, keep, subjects, ZOOMS)
    assert out == frame_timeline(drop_shots(stored, keep), subjects, ZOOMS)
    judged = 0
    for prev, nxt in pairwise(out.items):
        if nxt.chapter_title is None and nxt.transition == 'cut':
            a = ev.subject_in_frame(
                [list(f) for f in subjects[prev.image_id].faces],
                list(prev.motion.to),
                'landscape_1080p',
            )
            b = ev.subject_in_frame(
                [list(f) for f in subjects[nxt.image_id].faces],
                list(nxt.motion.from_),
                'landscape_1080p',
            )
            assert ev.pair_matches(a, b), (a, b)
            judged += 1
    assert judged > 0


def test_a_motion_the_person_set_survives_dropping_other_shots() -> None:
    rng = random.Random(22)
    timeline, subjects = _chapter(rng, 10, 'landscape_1080p', sides=(0.10, 0.12), near=True)
    stored = frame_timeline(timeline, subjects, ZOOMS)
    edited = Motion((0.0, 0.0, 0.9, 0.9), (0.05, 0.05, 0.95, 0.95))
    assert stored.items[5].motion != edited
    items = list(stored.items)
    items[5] = replace(items[5], motion=edited)
    stored = replace(stored, items=tuple(items))
    out = motion_plan.reframe_after_drop(stored, _without(stored, 2), subjects, ZOOMS)
    assert [i.image_id for i in out.items][4] == 'p5'
    assert out.items[4].motion == edited
    fresh = frame_timeline(drop_shots(stored, _without(stored, 2)), subjects, ZOOMS)
    others = [(a, b) for a, b in zip(out.items, fresh.items, strict=True) if a.image_id != 'p5']
    assert all(a.motion == b.motion for a, b in others if a.transition == b.transition)


def test_the_join_a_drop_creates_between_shots_that_cannot_align_becomes_a_dissolve() -> None:
    big = PhotoSubject(6000, 4000, faces=((0.1, 0.1, 0.9, 0.95),))
    small = PhotoSubject(6000, 4000, faces=((0.45, 0.4, 0.5, 0.48),))
    subjects = {'a': big, 'b': small, 'c': small}
    seeds = [ShotSeed('a', 'c'), ShotSeed('b'), ShotSeed('c')]
    stored = build_timeline(seeds, preset='landscape_1080p', title=None, music=MusicSeed('t'))
    mine = Motion((0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0))
    items = list(stored.items)
    items[0] = replace(items[0], motion=mine)
    items[1] = replace(items[1], transition='cut')
    items[2] = replace(items[2], transition='cut')
    stored = replace(stored, items=tuple(items))
    out = motion_plan.reframe_after_drop(stored, [True, False, True], subjects, ZOOMS)
    assert [i.image_id for i in out.items] == ['a', 'c']
    assert out.items[0].motion == mine
    assert out.items[1].transition == 'dissolve'
    assert out.items[1].start_s == stored.items[1].start_s


def test_the_framing_modules_read_no_picture() -> None:
    root = Path(__file__).resolve().parents[2] / 'src' / 'domain'
    for name in ('framing.py', 'memory_timeline.py', 'motion_plan.py', 'motion_style.py'):
        text = (root / name).read_text()
        for needle in ('PIL', 'Image.open', 'imread', 'cv2', 'numpy'):
            assert needle not in text, (name, needle)


def _cuts(crop: tuple[float, float, float, float], box: tuple[float, float, float, float]) -> bool:
    """Whether ``crop`` holds part of ``box`` but not all of it."""
    inside = crop[0] <= box[0] and box[2] <= crop[2] and crop[1] <= box[1] and box[3] <= crop[3]
    apart = box[2] <= crop[0] or crop[2] <= box[0] or box[3] <= crop[1] or crop[3] <= box[1]
    return not inside and not apart


def test_a_person_box_the_faces_do_not_cover_is_kept_whole_when_the_crop_can_hold_it() -> None:
    # a face on the left and a masked man, with no face box, on the right of a 3:2 photo; a square
    # crop aimed at the face alone would end inside the man
    face = (0.34, 0.2, 0.41, 0.34)
    man = (0.62, 0.15, 0.9, 0.95)
    subject = PhotoSubject(6000, 4000, faces=(face,), persons=(man,))
    crop = framing.frame_to_aspect(subject, 1.0)
    assert crop is not None
    assert not _cuts(crop, man)
    assert not _cuts(crop, grow_face(face))
    bare = framing.frame_to_aspect(PhotoSubject(6000, 4000, faces=(face,)), 1.0)
    assert bare is not None
    assert _cuts(bare, man)


def test_a_person_the_crop_cannot_hold_with_the_faces_never_costs_a_face() -> None:
    face = (0.05, 0.2, 0.12, 0.34)
    far = (0.8, 0.1, 0.97, 0.9)
    subject = PhotoSubject(6000, 4000, faces=(face,), persons=(far,))
    crop = framing.frame_to_aspect(subject, 1.0)
    assert crop is not None
    assert not _cuts(crop, grow_face(face))


def test_the_larger_person_is_kept_before_a_smaller_one() -> None:
    big = (0.1, 0.1, 0.45, 0.95)
    small = (0.8, 0.5, 0.95, 0.9)
    subject = PhotoSubject(6000, 4000, persons=(small, big))
    crop = framing.frame_to_aspect(subject, 1.0)
    assert crop is not None
    assert not _cuts(crop, big)


@pytest.mark.parametrize(
    ('face', 'side'),
    [((0.0466, 0.1047, 0.194, 0.1862), 0), ((0.806, 0.1047, 0.9534, 0.1862), 2)],
)
def test_a_crop_never_nibbles_the_edge_beside_a_face_that_touches_it(
    face: tuple[float, float, float, float], side: int
) -> None:
    subject = PhotoSubject(6000, 4000, faces=(face,))
    crop = framing.frame_to_aspect(subject, 0.4)
    assert crop is not None
    edge = 0.0 if side == 0 else 1.0
    assert crop[side] == edge
    assert not _cuts(crop, grow_face(face))


def test_a_crop_may_still_leave_an_edge_that_no_face_touches() -> None:
    face = (0.3, 0.3, 0.34, 0.4)
    crop = framing.frame_to_aspect(PhotoSubject(6000, 4000, faces=(face,)), 0.4)
    assert crop is not None
    assert crop[0] > 0.0


def test_every_stored_face_box_is_protected_whatever_its_size_or_place() -> None:
    tiny_at_the_edge = (0.965, 0.42, 0.985, 0.47)
    main = (0.4, 0.2, 0.55, 0.5)
    subject = PhotoSubject(6000, 4000, faces=(main, tiny_at_the_edge))
    crop = framing.frame_to_aspect(subject, 0.75)
    assert crop is None or not _cuts(crop, grow_face(tiny_at_the_edge))


@pytest.mark.parametrize(('face_x', 'person_x'), [(0.62, 0.30), (0.70, 0.36), (0.55, 0.20)])
def test_a_person_the_crop_cannot_hold_is_not_cut_through_the_head_when_the_crop_can_avoid_it(
    face_x: float, person_x: float
) -> None:
    face = (face_x, 0.2, face_x + 0.08, 0.35)
    behind = (person_x - 0.04, 0.1, person_x + 0.12, 0.9)  # no face box: turned away or too soft
    subject = PhotoSubject(6000, 4000, faces=(face,), persons=(behind,))
    crop = framing.frame_to_aspect(subject, 0.75)
    assert crop is not None
    head = (behind[0] + 0.25 * 0.16, behind[1], behind[2] - 0.25 * 0.16, behind[1] + 0.2)
    assert not _cuts(crop, grow_face(face))
    assert not _cuts(crop, head)


def test_an_animal_box_is_kept_whole_when_the_crop_can_hold_it_with_the_faces() -> None:
    # a person's face on the left and a cat on the right of a 3:2 photo: a square crop aimed at the
    # face alone would end inside the cat's head
    face = (0.34, 0.2, 0.41, 0.34)
    cat = (0.62, 0.4, 0.9, 0.95)
    subject = PhotoSubject(6000, 4000, faces=(face,), animals=(cat,))
    crop = framing.frame_to_aspect(subject, 1.0)
    assert crop is not None
    assert not _cuts(crop, cat)
    assert not _cuts(crop, grow_face(face))
    bare = framing.frame_to_aspect(PhotoSubject(6000, 4000, faces=(face,)), 1.0)
    assert bare is not None
    assert _cuts(bare, cat)


def test_an_animal_the_crop_cannot_hold_with_the_faces_never_costs_a_face() -> None:
    face = (0.05, 0.2, 0.12, 0.34)
    cat = (0.6, 0.1, 0.97, 0.9)
    crop = framing.frame_to_aspect(PhotoSubject(6000, 4000, faces=(face,), animals=(cat,)), 1.0)
    assert crop is not None
    assert not _cuts(crop, grow_face(face))


def test_a_far_off_animal_does_not_steer_the_crop() -> None:
    face = (0.34, 0.2, 0.41, 0.34)
    speck = (0.62, 0.4, 0.66, 0.5)
    with_speck = framing.frame_to_aspect(
        PhotoSubject(6000, 4000, faces=(face,), animals=(speck,)), 1.0
    )
    without = framing.frame_to_aspect(PhotoSubject(6000, 4000, faces=(face,)), 1.0)
    assert with_speck == without


def test_a_photo_of_an_animal_alone_is_aimed_at_the_animal() -> None:
    cat = (0.1, 0.3, 0.3, 0.8)
    assert subject_box(PhotoSubject(100, 100, animals=(cat,))) == cat


def test_a_face_or_a_big_animal_on_the_photos_own_edge_is_cut_by_its_frame() -> None:
    assert framing.frame_cut(PhotoSubject(6000, 4000, faces=((0.0, 0.2, 0.1, 0.4),)))
    assert framing.frame_cut(PhotoSubject(6000, 4000, faces=((0.9, 0.2, 1.0, 0.4),)))
    assert framing.frame_cut(PhotoSubject(6000, 4000, animals=((0.3, 0.4, 0.8, 1.0),)))
    assert not framing.frame_cut(PhotoSubject(6000, 4000, faces=((0.3, 0.2, 0.4, 0.4),)))
    assert not framing.frame_cut(PhotoSubject(6000, 4000, animals=((0.0, 0.0, 0.05, 0.05),)))
    assert not framing.frame_cut(PhotoSubject(6000, 4000, persons=((0.0, 0.0, 0.5, 1.0),)))


def test_animals_clipped_allows_less_of_a_box_the_frame_already_cuts() -> None:
    crop = (0.0, 0.0, 1.0, 0.95)
    cut = PhotoSubject(4000, 3000, animals=((0.0, 0.0, 1.0, 1.0),))
    inside = PhotoSubject(4000, 3000, animals=((0.1, 0.1, 0.9, 1.0 - 0.0001 - 0.01),))
    assert framing.animals_clipped(cut, crop, 0.1, 0.02) is None
    assert framing.animals_clipped(cut, crop, 0.1, 0.06) == 1
    assert framing.animals_clipped(inside, crop, 0.1, 0.02) == 1
    assert framing.animals_clipped(inside, (0.0, 0.0, 1.0, 1.0), 0.1, 0.02) == 0


MAIN_FACE = (0.15, 0.3, 0.3, 0.55)
EDGE_FACE = (0.0, 0.4, 0.04, 0.5)
"""A background face the photo's own left edge cuts, smaller than ``MAIN_FACE``."""


def _shows(crop: tuple[float, float, float, float], box: tuple[float, float, float, float]) -> bool:
    return framing.shown_share(box, crop) > framing.SHOWN_SHARE


def test_a_print_crop_leaves_out_a_background_face_the_frame_cuts_when_it_can() -> None:
    subject = PhotoSubject(6000, 4000, faces=(MAIN_FACE, EDGE_FACE))
    kept = framing.frame_to_aspect(subject, 1.0)
    dropped = framing.frame_to_aspect(subject, 1.0, drop_cuts=True)
    assert kept is not None
    assert _shows(kept, EDGE_FACE)  # the plain rule reaches the photo's edge beside the main face
    assert dropped is not None
    assert not _shows(dropped, EDGE_FACE)
    assert _shows(dropped, grow_face(MAIN_FACE))
    assert framing.shown_share(grow_face(MAIN_FACE), dropped) == pytest.approx(1.0)
    assert dropped[2] - dropped[0] == pytest.approx(kept[2] - kept[0])  # no zoom needed here


def test_a_crop_that_spans_the_photo_zooms_in_to_leave_the_cut_face_out() -> None:
    main = (0.4, 0.3, 0.55, 0.6)
    edge = (0.0, 0.5, 0.05, 0.65)
    subject = PhotoSubject(6000, 4000, faces=(main, edge))
    plain = framing.frame_to_aspect(subject, 1.5)
    assert plain == (0.0, 0.0, 1.0, 1.0)
    crop = framing.frame_to_aspect(subject, 1.5, drop_cuts=True)
    assert crop is not None
    assert not _shows(crop, edge)
    assert framing.shown_share(grow_face(main), crop) == pytest.approx(1.0)
    width, height = crop[2] - crop[0], crop[3] - crop[1]
    assert width * 1.5 / height == pytest.approx(1.5)
    assert width >= framing.DROP_SCALES[-1]


def test_a_cut_face_is_kept_when_dropping_it_would_zoom_past_the_floor() -> None:
    main = (0.4, 0.3, 0.55, 0.6)
    edge = (0.0, 0.5, 0.3, 0.65)  # reaches in too far: no crop above the floor leaves it out
    subject = PhotoSubject(6000, 4000, faces=(main, edge))
    assert framing.frame_to_aspect(subject, 1.5, drop_cuts=True) == (0.0, 0.0, 1.0, 1.0)


def test_a_face_the_frame_cuts_is_never_dropped_when_it_is_the_main_subject() -> None:
    big_cut = (0.0, 0.2, 0.3, 0.6)
    small_whole = (0.35, 0.3, 0.4, 0.4)
    alone = PhotoSubject(6000, 4000, faces=(big_cut,))
    assert framing.frame_to_aspect(alone, 1.0, drop_cuts=True) == framing.frame_to_aspect(
        alone, 1.0
    )
    beside = PhotoSubject(6000, 4000, faces=(big_cut, small_whole))
    crop = framing.frame_to_aspect(beside, 1.0, drop_cuts=True)
    assert crop is not None
    assert _shows(crop, big_cut)


def test_a_person_box_around_a_dropped_face_does_not_pull_it_back_into_the_crop() -> None:
    person = (0.0, 0.3, 0.12, 0.9)
    subject = PhotoSubject(6000, 4000, faces=(MAIN_FACE, EDGE_FACE), persons=(person,))
    crop = framing.frame_to_aspect(subject, 1.0, drop_cuts=True)
    assert crop is not None
    assert not _shows(crop, EDGE_FACE)


def test_a_background_animal_the_frame_cuts_is_left_out_and_not_counted_as_clipped() -> None:
    cut_animal = (0.0, 0.5, 0.1, 0.7)
    main = (0.35, 0.3, 0.5, 0.55)
    subject = PhotoSubject(6000, 4000, faces=(main,), animals=(cut_animal,))
    assert _shows(framing.frame_to_aspect(subject, 1.0) or FULL_FRAME, cut_animal)
    crop = framing.frame_to_aspect(subject, 1.0, drop_cuts=True)
    assert crop is not None
    assert not _shows(crop, cut_animal)
    assert framing.animals_clipped(subject, crop, 0.1, 0.02) == 0


def test_frame_cut_counts_only_the_cut_subjects_the_crop_shows() -> None:
    subject = PhotoSubject(6000, 4000, faces=(MAIN_FACE, EDGE_FACE))
    assert framing.frame_cut(subject)
    assert framing.frame_cut(subject, (0.0, 0.0, 0.7, 1.0))
    assert not framing.frame_cut(subject, (0.1, 0.0, 0.8, 1.0))


def test_a_crop_limit_keeps_the_cut_face_when_dropping_it_would_crop_more_than_allowed() -> None:
    """A collage may crop at most ``MAX_CROP`` (8%) of a photo; leaving out an edge face that needs a 10% crop
    breaks that limit, so the plain crop stands (w20 gate: a collage cell cropped 10% to drop an edge face)."""
    main = (0.4, 0.3, 0.55, 0.6)
    edge = (0.0, 0.5, 0.05, 0.65)
    subject = PhotoSubject(6000, 4000, faces=(main, edge))
    free = framing.frame_to_aspect(subject, 1.5, drop_cuts=True)
    assert free is not None
    assert (free[2] - free[0]) * (free[3] - free[1]) < 0.92  # the drop crops > 8%
    capped = framing.frame_to_aspect(subject, 1.5, drop_cuts=True, crop_limit=0.08)
    assert capped == framing.frame_to_aspect(subject, 1.5)


def test_a_crop_limit_still_allows_a_drop_that_stays_within_it() -> None:
    subject = PhotoSubject(6000, 4000, faces=(MAIN_FACE, EDGE_FACE))
    unlimited = framing.frame_to_aspect(subject, 1.0, drop_cuts=True)
    assert framing.frame_to_aspect(subject, 1.0, drop_cuts=True, crop_limit=1.0) == unlimited


def test_a_person_the_frame_cuts_with_no_face_box_is_left_out_like_a_cut_face() -> None:
    """A masked or turned-away background person has a person box and no face box; one that runs to the photo's
    side is a subject the frame cut (w20 vision: edge people still shown at the crop)."""
    main = (0.4, 0.3, 0.55, 0.6)
    edge_person = (0.9, 0.3, 1.0, 0.9)
    subject = PhotoSubject(6000, 4000, faces=(main,), persons=(edge_person,))
    assert _shows(framing.frame_to_aspect(subject, 1.5) or FULL_FRAME, edge_person)
    crop = framing.frame_to_aspect(subject, 1.5, drop_cuts=True)
    assert crop is not None
    assert not _shows(crop, framing.person_head(edge_person))
    assert framing.shown_share(grow_face(main), crop) == pytest.approx(1.0)


def test_a_person_cut_only_at_the_bottom_is_not_a_cut_subject() -> None:
    """A standing person is cut at the bottom of nearly every portrait; that is not a cut head."""
    standing = (0.6, 0.2, 0.8, 1.0)
    subject = PhotoSubject(6000, 4000, faces=(MAIN_FACE,), persons=(standing,))
    assert framing.background_cuts(subject) == ()


def test_a_cut_person_larger_than_the_whole_subjects_is_the_subject_not_background() -> None:
    big_cut = (0.0, 0.1, 0.4, 1.0)
    small_face = (0.6, 0.3, 0.64, 0.38)
    subject = PhotoSubject(6000, 4000, faces=(small_face,), persons=(big_cut,))
    assert framing.background_cuts(subject) == ()


def test_a_cut_person_standing_on_a_face_is_left_to_the_face_rule() -> None:
    person = (0.9, 0.25, 1.0, 0.9)
    whole_face = (0.9, 0.3, 0.98, 0.36)
    subject = PhotoSubject(6000, 4000, faces=(MAIN_FACE, whole_face), persons=(person,))
    assert framing.background_cuts(subject) == ()


def test_a_cut_person_is_left_in_when_dropping_it_would_zoom_past_the_floor() -> None:
    main = (0.4, 0.3, 0.55, 0.6)
    wide_person = (0.7, 0.2, 1.0, 0.9)  # its head reaches in too far for any crop above the floor
    subject = PhotoSubject(6000, 4000, faces=(main,), persons=(wide_person,))
    assert framing.frame_to_aspect(subject, 1.5, drop_cuts=True) == (0.0, 0.0, 1.0, 1.0)


def test_a_dropped_face_leaves_none_of_its_hair_or_ears_in_the_crop() -> None:
    """The crop clears the grown face, not its tight box: an ear outside the box would show as a sliver at the
    crop's edge (w20 calendar: an ear trimmed at the edge)."""
    main = (0.4, 0.3, 0.55, 0.6)
    edge = (0.91, 0.5, 1.0, 0.65)
    subject = PhotoSubject(6000, 4000, faces=(main, edge))
    crop = framing.frame_to_aspect(subject, 1.5, drop_cuts=True)
    assert crop is not None
    assert not _shows(crop, edge)
    assert framing.shown_share(grow_face(edge), crop) <= framing.SHOWN_SHARE
