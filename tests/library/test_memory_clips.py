"""A memory holds clips of videos beside its photos (chapter 14, lane L-MV).

The timeline builder gives a clip shot the length of its span; the clip rule picks at most one clip per
chapter and keeps clips under their share of the slideshow; the span of a clip is a person's trim, else the
video's highlight, cut to the longest a clip may run.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from src.db.repos.memory_clip_reads import VideoClipFacts
from src.domain import memory_timeline as mt
from src.domain.memory_selection import Shot, select
from src.domain.memory_timeline import ShotClip, ShotSeed, Timeline, build_timeline, drop_shots
from src.schemas.curation.library_timeline import TimelineDocument
from src.services.library.memories import clips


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


# --- the span a video plays, and how many clips a memory holds ---------------------------------


def _facts(
    key: int = 1,
    *,
    duration: float | None = 120.0,
    audio: bool = True,
    trim: tuple[float, float] | None = None,
    highlight: tuple[float, float] | None = None,
) -> VideoClipFacts:
    return VideoClipFacts(key, duration, audio, trim, highlight)


def test_a_video_plays_its_highlight_with_its_own_sound() -> None:
    span = clips.span_of(_facts(highlight=(71.0, 79.0)))
    assert span == clips.ClipSpan(71.0, 79.0, True)


def test_a_trim_a_person_set_wins_over_the_highlight() -> None:
    span = clips.span_of(_facts(trim=(10.0, 16.0), highlight=(71.0, 79.0)))
    assert span == clips.ClipSpan(10.0, 16.0, True)


def test_a_video_with_neither_a_trim_nor_a_highlight_plays_no_clip() -> None:
    assert clips.span_of(_facts()) is None


def test_a_video_with_no_sound_stream_plays_without_sound() -> None:
    span = clips.span_of(_facts(highlight=(1.0, 6.0), audio=False))
    assert span is not None
    assert span.with_sound is False


def test_a_long_trim_plays_the_highlight_inside_it_else_its_first_fifteen_seconds() -> None:
    inside = clips.span_of(_facts(trim=(0.0, 600.0), highlight=(71.0, 79.0)))
    assert inside == clips.ClipSpan(71.0, 79.0, True)
    outside = clips.span_of(_facts(trim=(100.0, 600.0), highlight=(10.0, 18.0)))
    assert outside == clips.ClipSpan(100.0, 100.0 + clips.MAX_CLIP_S, True)
    none = clips.span_of(_facts(trim=(100.0, 600.0)))
    assert none == clips.ClipSpan(100.0, 100.0 + clips.MAX_CLIP_S, True)


def test_a_span_past_the_end_of_the_file_is_cut_to_it_and_one_that_is_gone_plays_nothing() -> None:
    assert clips.span_of(_facts(duration=75.0, highlight=(71.0, 79.0))) == clips.ClipSpan(
        71.0, 75.0, True
    )
    assert clips.span_of(_facts(duration=60.0, highlight=(71.0, 79.0))) is None


def _shot(key: int, minute: int, quality: float = 0.5, dim: int = 8) -> Shot:
    vec = np.zeros(dim, dtype=np.float32)
    vec[key % dim] = 1.0
    return Shot(
        key,
        dt.datetime(2026, 6, 1, 10, tzinfo=dt.UTC) + dt.timedelta(minutes=minute),
        quality,
        vector=vec,
        landscape=True,
    )


def _pool(videos: set[int], *, dim: int = 8) -> list[Shot]:
    """Twenty photos in two chapters (an hour apart), the given ones of them videos of high quality."""
    return [_shot(k, k if k < 10 else 300 + k, 0.9 if k in videos else 0.4, dim) for k in range(20)]


def _chosen(videos: set[int], *, dim: int = 8):
    return select(_pool(videos, dim=dim), total=16, diversity=0.3, max_chapters=2)


def test_a_memory_with_two_videos_holds_one_clip_for_each_at_its_highlight() -> None:
    spans = {3: clips.ClipSpan(5.0, 9.0, True), 14: clips.ClipSpan(1.0, 5.0, True)}
    chosen = clips.limit_clips(_chosen(set(spans)), spans)
    held = {p.shot.photo_key for p in chosen.picks}
    assert {3, 14} <= held
    assert len({p.chapter for p in chosen.picks if p.shot.photo_key in spans}) == 2


@pytest.mark.parametrize('dim', [512, 1024])
def test_both_encoders_vector_sizes_pick_clips_the_same_way(dim: int) -> None:
    spans = {3: clips.ClipSpan(5.0, 9.0, True), 14: clips.ClipSpan(1.0, 5.0, True)}
    chosen = clips.limit_clips(_chosen(set(spans), dim=dim), spans)
    assert {3, 14} <= {p.shot.photo_key for p in chosen.picks}


def test_a_chapter_holds_at_most_one_clip_the_cover_stays() -> None:
    spans = {k: clips.ClipSpan(0.0, 3.0, True) for k in (2, 4, 6)}  # all three in the first chapter
    base = _chosen(set(spans))
    assert sum(1 for p in base.picks if p.shot.photo_key in spans) == 3  # red: the choice holds all
    chosen = clips.limit_clips(base, spans)
    left = [p for p in chosen.picks if p.shot.photo_key in spans]
    assert [p.shot.photo_key for p in left] == [base.cover.shot.photo_key]
    assert len(chosen.picks) == len(base.picks) - 2


def test_clips_stay_under_their_share_of_the_slideshow() -> None:
    spans = {2: clips.ClipSpan(0.0, 14.0, True), 14: clips.ClipSpan(0.0, 14.0, True)}
    base = _chosen(
        set(spans)
    )  # 14 photos and two 14 s clips: 28 s of clips against 33.6 s of photos
    assert [p.role for p in base.picks if p.shot.photo_key == 14] != ['cover']
    chosen = clips.limit_clips(base, spans)
    kept = [p for p in chosen.picks if p.shot.photo_key in spans]
    photos = len(chosen.picks) - len(kept)
    room = clips.CLIP_SHARE / (1 - clips.CLIP_SHARE) * photos * mt.HOLD_S
    assert [p.shot.photo_key for p in kept] == [
        2
    ]  # the cover stays, the second would pass the share
    assert sum(spans[p.shot.photo_key].length_s for p in kept) <= room + spans[2].length_s


def test_the_cover_is_never_left_out_and_positions_stay_in_order() -> None:
    spans = {k: clips.ClipSpan(0.0, 3.0, True) for k in (2, 4, 6)}
    base = _chosen(set(spans))
    chosen = clips.limit_clips(base, spans)
    assert chosen.cover.shot.photo_key == base.cover.shot.photo_key
    for chapter in {p.chapter for p in chosen.picks}:
        positions = [p.position for p in chosen.picks if p.chapter == chapter]
        assert positions == list(range(len(positions)))


def test_a_selection_with_no_video_is_returned_as_it_was() -> None:
    base = _chosen(set())
    assert clips.limit_clips(base, {}) is base
