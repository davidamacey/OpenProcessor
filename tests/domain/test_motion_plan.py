"""The motion plan of a memory: a served motion per shot, split frames, per-mood transitions and holds.

The plan is pure and seeded by the memory's id, so a replay is the same; the frontend only renders it.
"""

from __future__ import annotations

import random
from dataclasses import replace
from itertools import pairwise

import pytest

from src.domain import framing
from src.domain.framing import PhotoSubject
from src.domain.memory_timeline import (
    FULL_FRAME,
    MusicSeed,
    ShotSeed,
    Timeline,
    Transition,
    build_timeline,
    drop_shots,
    move_of,
)
from src.domain.motion_plan import frame_timeline
from src.domain.motion_style import DEFAULT_STYLE, STYLES, style_of
from src.schemas.curation.library_timeline import TimelineDocument


MOVES = {'still', 'pan', 'push_in', 'pull_out'}
LANDSCAPE = (6000, 4000)
PORTRAIT = (4000, 6000)


def _scene(rng: random.Random, size: tuple[int, int] = LANDSCAPE) -> PhotoSubject:
    """A photo with one small face, or none (a view)."""
    if rng.random() < 0.4:
        return PhotoSubject(*size)
    x0, y0 = rng.uniform(0.1, 0.8), rng.uniform(0.2, 0.6)
    return PhotoSubject(*size, faces=((x0, y0, x0 + 0.06, y0 + 0.08),))


def _memory(
    n: int, size: tuple[int, int] = LANDSCAPE, seed: int = 1, preset: str = 'landscape_1080p'
) -> tuple[Timeline, dict[str, PhotoSubject]]:
    rng = random.Random(seed)
    subjects = {f'p{i}': _scene(rng, size) for i in range(n)}
    seeds = [ShotSeed(f'p{i}', 'Day 1' if i % 10 == 0 else None) for i in range(n)]
    return build_timeline(seeds, preset=preset, title='t'), subjects  # type: ignore[arg-type]


def _units(timeline: Timeline) -> list[str]:
    """One entry per frame the viewer sees: the motion of a single shot, ``split`` for a shared frame."""
    out: list[str] = []
    for shot in timeline.items:
        if shot.split is not None:
            if shot.split.slot == 0:
                out.append('split')
        else:
            out.append(move_of(shot.motion))
    return out


@pytest.mark.parametrize('mood', ['calm', 'warm', 'upbeat'])
def test_no_two_frames_in_a_row_move_the_same_way(mood: str) -> None:
    timeline, subjects = _memory(40)
    framed = frame_timeline(timeline, subjects, style_of(mood), 'memory-1')
    units = _units(framed)
    assert all(a != b for a, b in pairwise(units)), units


def test_a_long_memory_uses_every_motion_of_the_vocabulary() -> None:
    timeline, subjects = _memory(60)
    framed = frame_timeline(timeline, subjects, DEFAULT_STYLE, 'memory-1')
    assert {move_of(s.motion) for s in framed.items} == MOVES


def test_about_two_zooms_to_each_pan_and_no_rotation() -> None:
    timeline, subjects = _memory(120, seed=9)
    framed = frame_timeline(timeline, subjects, DEFAULT_STYLE, 'memory-1')
    kinds = [move_of(s.motion) for s in framed.items]
    zooms = kinds.count('push_in') + kinds.count('pull_out')
    assert 1.5 <= zooms / kinds.count('pan') <= 2.8
    assert set(kinds) <= MOVES  # the vocabulary has no rotation, and a rectangle cannot turn


def test_a_crop_that_is_already_a_small_part_of_the_photo_is_not_zoomed() -> None:
    portrait = PhotoSubject(*PORTRAIT, faces=((0.4, 0.4, 0.55, 0.5),))
    framed = framing.frame_shot(portrait, 'landscape_1080p', move='push_in', zoom_min_area=0.5)
    assert framed.crop is not None
    assert (framed.crop[2] - framed.crop[0]) * (framed.crop[3] - framed.crop[1]) < 0.5
    assert move_of(framed.motion) == 'still'


def test_every_served_motion_of_a_frame_stays_inside_the_photo_and_in_the_presets_shape() -> None:
    timeline, subjects = _memory(40)
    framed = frame_timeline(timeline, subjects, DEFAULT_STYLE, 'memory-1')
    for shot in framed.items:
        aspect = subjects[shot.image_id].aspect
        for rect in (shot.motion.from_, shot.motion.to):
            assert 0.0 <= rect[0] < rect[2] <= 1.0
            assert 0.0 <= rect[1] < rect[3] <= 1.0
            assert framing.fits_preset(rect, aspect, 'landscape_1080p')


def test_the_same_memory_is_planned_the_same_way_every_time_and_another_one_differently() -> None:
    timeline, subjects = _memory(30)
    once = frame_timeline(timeline, subjects, DEFAULT_STYLE, 'memory-1')
    assert frame_timeline(timeline, subjects, DEFAULT_STYLE, 'memory-1') == once
    others = {
        tuple(
            map(
                move_of,
                (
                    s.motion
                    for s in frame_timeline(timeline, subjects, DEFAULT_STYLE, f'm{k}').items
                ),
            )
        )
        for k in range(6)
    }
    assert len(others) > 1


def test_planning_a_planned_timeline_again_changes_nothing() -> None:
    timeline, subjects = _memory(40, seed=4)
    once = frame_timeline(timeline, subjects, style_of('upbeat'), 'memory-1')
    assert frame_timeline(once, subjects, style_of('upbeat'), 'memory-1') == once


@pytest.mark.parametrize(('x0', 'moves_right'), [(0.78, True), (0.1, False)])
def test_a_pan_moves_toward_the_subject(x0: float, moves_right: bool) -> None:
    subject = PhotoSubject(*LANDSCAPE, faces=((x0, 0.4, x0 + 0.06, 0.5),))
    framed = framing.frame_shot(subject, 'portrait_1080p', move='pan')
    assert move_of(framed.motion) == 'pan'
    shift = framed.motion.to[0] - framed.motion.from_[0]
    assert (shift > 0) is moves_right
    face = framing.grow_face(subject.faces[0])
    for rect in (framed.motion.from_, framed.motion.to):
        assert rect[0] <= face[0]
        assert face[2] <= rect[2]


@pytest.mark.parametrize(('y0', 'moves_down'), [(0.62, True), (0.25, False)])
def test_a_pan_toward_a_subject_above_or_below_moves_along_the_free_axis(
    y0: float, moves_down: bool
) -> None:
    subject = PhotoSubject(*LANDSCAPE, faces=((0.45, y0, 0.5, y0 + 0.1),))
    framed = framing.frame_shot(subject, 'landscape_1080p', move='pan')
    assert move_of(framed.motion) == 'pan'
    assert framed.motion.to[0] == framed.motion.from_[0]
    assert (framed.motion.to[1] > framed.motion.from_[1]) is moves_down


def test_a_photo_with_no_room_to_move_is_not_given_the_motion_it_cannot_play() -> None:
    boxed = PhotoSubject(*LANDSCAPE, faces=((0.1, 0.1, 0.9, 0.95),))
    assert move_of(framing.frame_shot(boxed, 'landscape_1080p', move='pan').motion) != 'pan'
    assert move_of(framing.frame_shot(boxed, 'landscape_1080p', move='push_in').motion) == 'still'


def test_a_still_does_not_move() -> None:
    framed = framing.frame_shot(PhotoSubject(*LANDSCAPE), 'landscape_1080p', move='still')
    assert framed.motion.from_ == framed.motion.to
    assert framed.motion.from_ != FULL_FRAME or framed.crop == FULL_FRAME


def _portraits(n: int, *, spacing_s: float | None = None) -> dict[str, PhotoSubject]:
    return {
        f'p{i}': PhotoSubject(
            *PORTRAIT,
            faces=((0.4, 0.2, 0.55, 0.3),),
            taken_s=None if spacing_s is None else 1000.0 + i * spacing_s,
        )
        for i in range(n)
    }


def _split_timeline(subjects: dict[str, PhotoSubject], preset: str = 'landscape_1080p') -> Timeline:
    seeds = [ShotSeed(k, 'Day 1' if i == 0 else None) for i, k in enumerate(subjects)]
    return build_timeline(seeds, preset=preset, title='t')  # type: ignore[arg-type]


def test_portrait_pairs_share_the_frame_and_nothing_else_does() -> None:
    mixed = {**_portraits(6)}
    mixed['p2'] = PhotoSubject(*LANDSCAPE)
    mixed['p3'] = PhotoSubject(*LANDSCAPE)
    framed = frame_timeline(
        _split_timeline(mixed), mixed, replace(DEFAULT_STYLE, split_odds=1.0), 's'
    )
    split = [s for s in framed.items if s.split is not None]
    assert split, 'a run of portraits is paired'
    for shot in split:
        assert mixed[shot.image_id].aspect < 1
    for slot in (s.split.slot for s in split if s.split):
        assert slot in (0, 1)
    assert all(s.split is None for s in framed.items if mixed[s.image_id].aspect >= 1)


def test_a_group_is_a_run_of_consecutive_shots_numbered_from_zero_and_cut_together() -> None:
    subjects = _portraits(9)
    framed = frame_timeline(
        _split_timeline(subjects), subjects, replace(DEFAULT_STYLE, split_odds=1.0), 's'
    )
    runs: list[list[int]] = []
    for shot in framed.items:
        if shot.split is None:
            continue
        if shot.split.slot == 0:
            runs.append([])
        runs[-1].append(shot.split.slot)
        assert shot.split.of in (2, 3)
        if shot.split.slot > 0:
            assert shot.transition == 'cut'
    assert runs
    for run in runs:
        assert run == list(range(len(run)))
    TimelineDocument.model_validate(framed.as_document())


def test_no_more_than_the_styles_shared_frames_follow_one_another() -> None:
    subjects = _portraits(30)
    style = replace(DEFAULT_STYLE, split_odds=1.0)
    framed = frame_timeline(_split_timeline(subjects), subjects, style, 's')
    run = longest = 0
    for unit in _units(framed):
        run = run + 1 if unit == 'split' else 0
        longest = max(longest, run)
    assert longest == style.max_cards_in_row == 2


def test_a_trio_needs_a_burst_and_a_pair_does_not() -> None:
    style = replace(DEFAULT_STYLE, split_odds=1.0)
    slow = _portraits(6, spacing_s=60.0)
    framed = frame_timeline(_split_timeline(slow), slow, style, 's')
    assert {s.split.of for s in framed.items if s.split} == {2}
    burst = _portraits(6, spacing_s=1.0)
    framed = frame_timeline(_split_timeline(burst), burst, style, 's')
    assert 3 in {s.split.of for s in framed.items if s.split}


def test_a_shared_frame_is_only_for_the_landscape_preset() -> None:
    subjects = _portraits(8)
    for preset in ('portrait_1080p', 'square_1080p'):
        timeline = _split_timeline(subjects, preset)
        framed = frame_timeline(timeline, subjects, replace(DEFAULT_STYLE, split_odds=1.0), 's')
        assert all(s.split is None for s in framed.items)


def test_a_cell_is_cropped_to_the_shape_of_its_cell() -> None:
    subjects = _portraits(4)
    framed = frame_timeline(
        _split_timeline(subjects), subjects, replace(DEFAULT_STYLE, split_odds=1.0), 's'
    )
    for shot in framed.items:
        if shot.split is None:
            continue
        cell = framing.PRESET_ASPECT['landscape_1080p'] / shot.split.of
        shape = framing.rect_pixel_aspect(shot.motion.from_, subjects[shot.image_id].aspect)
        assert shape == pytest.approx(cell, rel=framing.ASPECT_TOLERANCE)
        assert shot.motion.from_ == shot.motion.to


def test_dropping_a_member_of_a_group_leaves_valid_groups() -> None:
    subjects = _portraits(8)
    framed = frame_timeline(
        _split_timeline(subjects), subjects, replace(DEFAULT_STYLE, split_odds=1.0), 's'
    )
    first = next(i for i, s in enumerate(framed.items) if s.split and s.split.slot == 0)
    keep = [i != first for i in range(len(framed.items))]
    after = drop_shots(framed, keep)
    TimelineDocument.model_validate(after.as_document())
    for shot in after.items:
        if shot.split is not None:
            assert shot.split.of >= 2


def test_a_mood_holds_a_shot_for_its_own_time_without_a_beat_grid() -> None:
    def holds(mood: str) -> list[float]:
        seeds = [ShotSeed(f'p{i}') for i in range(4)]
        tl = build_timeline(seeds, preset='landscape_1080p', title=None, style=style_of(mood))
        return [s.duration_s for s in tl.items]

    middle = {mood: holds(mood)[1] for mood in STYLES}
    assert middle['calm'] > middle['warm'] > middle['upbeat']
    assert middle['warm'] == pytest.approx(2.1, abs=0.1)  # about 2 s at the medium pace


def test_the_first_shot_is_held_half_as_long_again_and_the_last_twice_as_long() -> None:
    style = DEFAULT_STYLE
    tl = build_timeline(
        [ShotSeed(f'p{i}') for i in range(5)], preset='landscape_1080p', title=None, style=style
    )
    middle = tl.items[2].duration_s
    assert tl.items[0].duration_s == pytest.approx(middle * style.first_hold, abs=1 / 30)
    assert tl.items[-1].duration_s == pytest.approx(middle * style.last_hold, abs=1 / 30)


def test_the_first_and_last_shot_are_longer_on_a_beat_grid_too() -> None:
    beats = tuple(round(i * 0.5, 6) for i in range(600))
    music = MusicSeed('trk', beats=beats, downbeats=beats[::4])
    tl = build_timeline(
        [ShotSeed(f'p{i}') for i in range(6)],
        preset='landscape_1080p',
        title=None,
        music=music,
        style=DEFAULT_STYLE,
    )
    held = [s.duration_s for s in tl.items]
    assert held[0] > held[2]
    assert held[-1] > held[2]


def test_the_outro_is_about_four_seconds() -> None:
    tl = build_timeline(
        [ShotSeed('a')],
        preset='landscape_1080p',
        title=None,
        music=MusicSeed('t', credit='Music: Dawn'),
    )
    assert tl.end_card is not None
    assert tl.end_card.duration_s == pytest.approx(4.0)


def _joins(mood: str) -> tuple[list[Transition], list[tuple[Transition, float]]]:
    seeds = [ShotSeed(f'p{i}', 'c1' if i == 0 else 'c2' if i == 8 else None) for i in range(16)]
    tl = build_timeline(seeds, preset='landscape_1080p', title='t', style=style_of(mood))
    inside = [s.transition for i, s in enumerate(tl.items) if i not in (0, 8)]
    chapters = [(tl.items[i].transition, tl.items[i].transition_s) for i in (0, 8)]
    return inside, chapters


def test_cuts_inside_a_chapter_and_a_fade_between_chapters_more_cuts_when_upbeat() -> None:
    fades = {}
    lengths = {}
    for mood in STYLES:
        inside, chapters = _joins(mood)
        assert set(inside) <= {'cut', 'dissolve'}
        assert inside.count('cut') > inside.count('dissolve') or mood == 'calm'
        assert all(kind == 'dissolve' for kind, _ in chapters)
        fades[mood] = inside.count('dissolve')
        lengths[mood] = chapters[1][1]
    assert fades['upbeat'] == 0
    assert fades['calm'] > fades['warm'] > fades['upbeat']
    assert lengths['calm'] > lengths['warm'] > lengths['upbeat']


def test_a_dissolve_never_outlasts_half_of_the_shot_before_it() -> None:
    for mood in STYLES:
        seeds = [ShotSeed(f'p{i}', 'c' if i % 5 == 0 else None) for i in range(15)]
        tl = build_timeline(seeds, preset='landscape_1080p', title='t', style=style_of(mood))
        for prev, nxt in pairwise(tl.items):
            if nxt.transition != 'cut':
                assert nxt.transition_s <= prev.duration_s / 2 + 1e-6


def test_each_chapter_start_carries_a_title_card_time_and_no_other_shot_does() -> None:
    seeds = [ShotSeed(f'p{i}', 'Day' if i % 4 == 0 else None) for i in range(8)]
    for mood, style in STYLES.items():
        tl = build_timeline(seeds, preset='landscape_1080p', title='t', style=style)
        for shot in tl.items:
            if shot.chapter_title is None:
                assert shot.chapter_card_s is None
            else:
                assert shot.chapter_card_s is not None
                assert 0 < shot.chapter_card_s <= min(style.chapter_card_s, shot.duration_s)
        assert mood == style.name


def test_the_plan_round_trips_through_the_wire_document() -> None:
    timeline, subjects = _memory(20)
    framed = frame_timeline(timeline, subjects, DEFAULT_STYLE, 'memory-1')
    doc = TimelineDocument.model_validate(framed.as_document())
    assert Timeline.from_document(doc.model_dump(mode='json', by_alias=True)) == framed
    assert {s.motion.kind for s in doc.items} <= MOVES
    assert [s.motion.kind for s in doc.items] == [move_of(s.motion) for s in framed.items]
