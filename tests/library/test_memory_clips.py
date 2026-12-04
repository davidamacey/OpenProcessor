"""A memory holds clips of videos beside its photos (chapter 14, lane L-MV).

The timeline builder gives a clip shot the length of its span; the clip rule picks at most one clip per
chapter and keeps clips under their share of the slideshow; the span of a clip is a person's trim, else the
video's highlight, cut to the longest a clip may run.
"""

from __future__ import annotations

import pytest

from src.domain import memory_timeline as mt
from src.domain.memory_timeline import ShotClip, ShotSeed, Timeline, build_timeline, drop_shots
from src.schemas.curation.library_timeline import TimelineDocument


FRAME = 1 / mt.FPS


def _clip(image_id: str, start: float = 71.0, end: float = 79.0, *, sound: bool = True) -> ShotClip:
    return ShotClip(image_id, start, end, sound)


def _seeds_with_a_clip() -> list[ShotSeed]:
    return [
        ShotSeed('img-0', chapter_title='Day one'),
        ShotSeed('vid-1', clip=_clip('vid-1')),
        ShotSeed('img-2'),
    ]


def test_a_clip_shot_holds_exactly_the_length_of_its_span() -> None:
    tl = build_timeline(_seeds_with_a_clip(), preset='landscape_1080p', title=None)
    clip_shot = tl.items[1]
    assert clip_shot.clip == _clip('vid-1')
    assert abs(clip_shot.duration_s - 8.0) <= FRAME
    assert tl.items[0].clip is None


def test_a_clip_shot_ignores_the_beat_grid_but_the_next_still_follows_it() -> None:
    step = 60.0 / 100.0
    beats = tuple(round(i * step, 6) for i in range(400))
    music = mt.MusicSeed(track_id='trk', beats=beats, downbeats=beats[::4])
    tl = build_timeline(_seeds_with_a_clip(), preset='landscape_1080p', title='Trip', music=music)
    clip_shot, after = tl.items[1], tl.items[2]
    assert abs(clip_shot.duration_s - 8.0) <= FRAME
    assert abs(after.start_s - (clip_shot.start_s + clip_shot.duration_s)) <= FRAME
    assert after.duration_s > 0


def test_a_clip_shot_takes_the_timelines_transition_rules() -> None:
    seeds = [ShotSeed('vid-0', chapter_title='Day one', clip=_clip('vid-0')), ShotSeed('img-1')]
    tl = build_timeline(seeds, preset='square_1080p', title='Trip')
    assert tl.items[0].transition == 'dissolve'  # the first item dissolves from the title card
    assert tl.items[0].transition_s > 0
    assert tl.items[1].transition == 'cut'


def test_a_clip_shot_has_the_whole_frame_and_no_motion() -> None:
    tl = build_timeline(_seeds_with_a_clip(), preset='landscape_1080p', title=None)
    shot = tl.items[1]
    assert shot.motion.from_ == mt.FULL_FRAME
    assert shot.motion.to == mt.FULL_FRAME


def test_the_document_carries_the_clip_and_validates_as_the_wire_model() -> None:
    tl = build_timeline(_seeds_with_a_clip(), preset='landscape_1080p', title='Trip')
    doc = tl.as_document()
    assert doc['items'][1]['clip'] == {
        'image_id': 'vid-1',
        'start_s': 71.0,
        'end_s': 79.0,
        'with_sound': True,
    }
    assert doc['items'][0]['clip'] is None
    TimelineDocument.model_validate(doc)
    assert Timeline.from_document(doc) == tl


def test_dropping_a_clip_closes_the_gap_by_its_length() -> None:
    tl = build_timeline(_seeds_with_a_clip(), preset='landscape_1080p', title=None)
    kept = drop_shots(tl, [True, False, True])
    assert [s.image_id for s in kept.items] == ['img-0', 'img-2']
    assert kept.items[1].start_s == pytest.approx(tl.items[1].start_s)
