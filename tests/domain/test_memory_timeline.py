"""The slideshow timeline builder: cuts on beats, chapters on downbeats, the end on a downbeat, the credit."""

from __future__ import annotations

import bisect

import pytest

from src.domain import memory_timeline as mt
from src.domain.memory_timeline import MusicSeed, ShotSeed, build_timeline, music_credit
from src.domain.motion_style import DEFAULT_STYLE
from src.schemas.curation.library_timeline import TimelineDocument


FRAME = 1 / mt.FPS


def _grid(
    bpm: float, seconds: float = 200.0, bar: int = 4
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    step = 60.0 / bpm
    beats = tuple(round(i * step, 6) for i in range(int(seconds / step)))
    return beats, beats[::bar]


def _seeds(n: int, *, chapter_every: int = 4) -> list[ShotSeed]:
    return [
        ShotSeed(
            image_id=f'img-{i}',
            chapter_title=f'Part {i // chapter_every}' if i % chapter_every == 0 else None,
        )
        for i in range(n)
    ]


def _music(bpm: float, bar: int = 3, **kw) -> MusicSeed:
    beats, downbeats = _grid(bpm, bar=bar)
    return MusicSeed(track_id='trk', beats=beats, downbeats=downbeats, **kw)


def _near(points: tuple[float, ...], t: float) -> float:
    i = bisect.bisect_left(points, t)
    return min(abs(p - t) for p in points[max(0, i - 1) : i + 1])


def test_every_cut_lands_on_a_beat_within_one_frame() -> None:
    music = _music(100.0)
    tl = build_timeline(_seeds(12), preset='landscape_1080p', title='Trip', music=music)
    starts = [i.start_s for i in tl.items]
    assert len(starts) == 12
    assert all(_near(music.beats, s) <= FRAME for s in starts)


def test_a_chapter_starts_on_a_downbeat_and_the_slideshow_ends_on_one() -> None:
    music = _music(100.0)
    tl = build_timeline(_seeds(12), preset='landscape_1080p', title='Trip', music=music)
    chapter_starts = [i.start_s for i in tl.items if i.chapter_title is not None]
    assert len(chapter_starts) == 3
    assert all(_near(music.downbeats, s) <= FRAME for s in chapter_starts)
    last = tl.items[-1]
    assert _near(music.downbeats, last.start_s + last.duration_s) <= FRAME


@pytest.mark.parametrize(
    ('bpm', 'beats', 'seconds'),
    [
        (80.0, 2, 1.5),  # 2 beats 1.5 s is 0.5 s from 2 s, 4 beats 3.0 s is 1.0 s
        (100.0, 4, 2.4),
        (120.0, 4, 2.0),
        (160.0, 4, 1.5),
    ],
)
def test_the_hold_is_the_beat_count_nearest_to_two_seconds(
    bpm: float, beats: int, seconds: float
) -> None:
    assert mt.hold_beats(60.0 / bpm) == beats
    tl = build_timeline(
        _seeds(4, chapter_every=99), preset='square_1080p', title=None, music=_music(bpm)
    )
    assert tl.items[1].duration_s == pytest.approx(seconds, abs=FRAME)


def test_the_hold_beats_are_two_four_or_eight() -> None:
    held = {mt.hold_beats(60.0 / bpm) for bpm in range(40, 241)}
    assert held == {2, 4, 8}


def test_items_follow_the_title_card_without_gaps() -> None:
    tl = build_timeline(_seeds(6), preset='landscape_1080p', title='Trip', music=_music(100.0))
    assert tl.title_card is not None
    assert tl.items[0].start_s == pytest.approx(tl.title_card.duration_s)
    for a, b in zip(tl.items, tl.items[1:], strict=False):
        assert b.start_s == pytest.approx(a.start_s + a.duration_s)


def test_without_beats_the_middle_cuts_follow_the_default_hold_on_the_frame_grid() -> None:
    tl = build_timeline(_seeds(5), preset='landscape_1080p', title='Trip')
    assert tl.music is None
    hold = round(round(mt.HOLD_S * mt.FPS) / mt.FPS, 6)
    assert {i.duration_s for i in tl.items[1:-1]} == {hold}
    assert all(abs(i.start_s * mt.FPS - round(i.start_s * mt.FPS)) < 1e-4 for i in tl.items)


def test_a_track_shorter_than_the_slideshow_keeps_the_beat_grid_going() -> None:
    beats, downbeats = _grid(100.0, seconds=10.0)
    music = MusicSeed(track_id='t', beats=beats, downbeats=downbeats)
    tl = build_timeline(_seeds(30), preset='landscape_1080p', title='Trip', music=music)
    assert tl.items[-1].start_s > 10.0
    assert all(i.duration_s > 0 for i in tl.items)


def test_the_first_item_of_a_chapter_dissolves_and_the_others_cut_but_for_the_styles_dissolves() -> (
    None
):
    style = DEFAULT_STYLE
    tl = build_timeline(
        _seeds(8), preset='landscape_1080p', title='Trip', music=_music(100.0), style=style
    )
    for i, item in enumerate(tl.items):
        if i == 0:  # the title card dissolves into the first shot
            assert (item.transition, item.transition_s) == ('dissolve', mt.DISSOLVE_S)
        elif item.chapter_title is not None:
            assert (item.transition, item.transition_s) == ('dissolve', style.chapter_s)
        elif i % 4 % style.within_every == 0:
            assert item.transition == style.within
        else:
            assert (item.transition, item.transition_s) == ('cut', 0.0)


def test_a_cc_by_track_puts_its_credit_on_the_end_card_and_a_cc0_track_none() -> None:
    credited = build_timeline(
        _seeds(3),
        preset='landscape_1080p',
        title='Trip',
        music=_music(100.0, credit='Music: Dawn by A. Artist, CC-BY 4.0'),
    )
    assert credited.end_card is not None
    assert credited.end_card.lines == ('Music: Dawn by A. Artist, CC-BY 4.0',)
    plain = build_timeline(_seeds(3), preset='landscape_1080p', title='Trip', music=_music(100.0))
    assert plain.end_card is None


def test_music_credit_asks_for_everything_but_a_public_domain_licence() -> None:
    assert music_credit('Dawn', 'A. Artist', 'CC0', None) is None
    assert music_credit('Dawn', 'A. Artist', 'Public Domain', None) is None
    assert (
        music_credit('Dawn', 'A. Artist', 'CC-BY 4.0', None)
        == 'Music: Dawn by A. Artist, CC-BY 4.0'
    )
    assert music_credit('Dawn', 'A. Artist', 'CC0', 'Dawn (c) A') == 'Dawn (c) A'


def test_the_licence_enum_values_are_read_as_the_wire_serves_them() -> None:
    """``own|public_domain|cc0|cc_by|other`` (the music upload's licence values)."""
    assert music_credit('Dawn', 'A. Artist', 'public_domain', None) is None
    assert music_credit('Dawn', 'A. Artist', 'cc0', None) is None
    assert music_credit('Dawn', 'A. Artist', 'cc_by', None) == 'Music: Dawn by A. Artist, cc_by'


def test_the_document_is_the_wire_model() -> None:
    tl = build_timeline(
        _seeds(6),
        preset='portrait_1080p',
        title='Trip',
        subtitle='5 days',
        music=_music(100.0, credit='Music: x'),
    )
    doc = TimelineDocument.model_validate(tl.as_document())
    assert doc.preset == 'portrait_1080p'
    assert doc.title_card is not None
    assert doc.title_card.subtitle == '5 days'
    assert doc.music is not None
    assert doc.music.track_id == 'trk'
    assert [i.image_id for i in doc.items] == [f'img-{i}' for i in range(6)]
    assert tl.as_document() == TimelineDocument.model_validate(tl.as_document()).model_dump(
        by_alias=True
    )


def test_a_document_round_trips_through_the_dataclasses() -> None:
    tl = build_timeline(_seeds(6), preset='square_1080p', title='Trip', music=_music(100.0))
    assert mt.Timeline.from_document(tl.as_document()) == tl


def _six() -> mt.Timeline:
    return build_timeline(
        _seeds(6, chapter_every=3), preset='landscape_1080p', title='Trip', music=_music(100.0)
    )


def test_dropping_a_shot_closes_the_gap_and_keeps_the_rest_as_they_were() -> None:
    tl = _six()
    out = mt.drop_shots(tl, [True, True, False, True, True, True])
    assert [i.image_id for i in out.items] == ['img-0', 'img-1', 'img-3', 'img-4', 'img-5']
    gap = tl.items[2].duration_s
    for before, after in zip(tl.items[3:], out.items[2:], strict=True):
        assert after.start_s == pytest.approx(before.start_s - gap)
        assert after.duration_s == before.duration_s
    assert out.items[:2] == tl.items[:2]
    for a, b in zip(out.items, out.items[1:], strict=False):
        assert b.start_s == pytest.approx(a.start_s + a.duration_s)


def test_a_dropped_chapter_start_hands_its_title_to_the_next_shot_of_the_chapter() -> None:
    tl = _six()
    assert tl.items[3].chapter_title == 'Part 1'
    out = mt.drop_shots(tl, [True, True, True, False, True, True])
    assert out.items[3].image_id == 'img-4'
    assert out.items[3].chapter_title == 'Part 1'
    assert out.items[3].transition == 'dissolve'
    assert out.items[3].transition_s == pytest.approx(DEFAULT_STYLE.chapter_s)


def test_a_dropped_first_shot_leaves_a_dissolve_from_the_title_card() -> None:
    out = mt.drop_shots(_six(), [False, True, True, True, True, True])
    assert out.items[0].image_id == 'img-1'
    assert out.items[0].transition == 'dissolve'
    assert out.title_card is not None
    assert out.items[0].start_s == pytest.approx(out.title_card.duration_s)
    assert out.items[0].chapter_title == 'Part 0'


def test_dropping_nothing_changes_nothing_and_a_wrong_length_is_refused() -> None:
    tl = _six()
    assert mt.drop_shots(tl, [True] * 6) == tl
    with pytest.raises(ValueError, match='keep'):
        mt.drop_shots(tl, [True] * 5)
