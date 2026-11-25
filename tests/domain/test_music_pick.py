"""``pick_track``: the default track of a memory (INTERFACE.md section 13)."""

from __future__ import annotations

import pytest

from src.domain.memory_timeline import (
    END_CARD_S,
    MUSIC_FADE_IN_S,
    MUSIC_FADE_OUT_S,
    MUSIC_GAIN_DB,
    EndCard,
    Music,
    Timeline,
)
from src.domain.music_pick import (
    LENGTH_S,
    MAX_END_CARD_LINES,
    TrackChoice,
    pick_track,
    with_credit,
    with_default_music,
)


def _t(key: int, mood: str | None, duration_s: float) -> TrackChoice:
    return TrackChoice(music_track_key=key, mood=mood, duration_s=duration_s)


def test_same_mood_wins_over_a_closer_length() -> None:
    tracks = [_t(1, 'warm', 60.0), _t(2, 'calm', 300.0)]
    assert pick_track(tracks, 'calm', 60.0) == tracks[1]


def test_closest_length_breaks_a_tie_of_mood() -> None:
    tracks = [_t(1, 'calm', 120.0), _t(2, 'calm', 70.0), _t(3, 'calm', 20.0)]
    assert pick_track(tracks, 'calm', 60.0) == tracks[1]


def test_a_shorter_and_a_longer_track_are_compared_by_distance() -> None:
    tracks = [_t(1, 'calm', 40.0), _t(2, 'calm', 75.0)]
    assert pick_track(tracks, 'calm', 60.0) == tracks[1]


def test_equal_distance_takes_the_lowest_key() -> None:
    tracks = [_t(9, 'calm', 70.0), _t(4, 'calm', 50.0), _t(7, 'calm', 70.0)]
    assert pick_track(tracks, 'calm', 60.0) == tracks[1]


def test_no_track_of_the_mood_falls_to_tracks_with_no_mood() -> None:
    tracks = [_t(1, 'warm', 60.0), _t(2, None, 200.0), _t(3, None, 90.0)]
    assert pick_track(tracks, 'upbeat', 60.0) == tracks[2]


def test_a_mood_with_tracks_ignores_the_tracks_with_no_mood() -> None:
    tracks = [_t(1, None, 60.0), _t(2, 'upbeat', 300.0)]
    assert pick_track(tracks, 'upbeat', 60.0) == tracks[1]


def test_a_memory_with_no_mood_takes_a_track_with_no_mood() -> None:
    tracks = [_t(1, 'calm', 60.0), _t(2, None, 300.0)]
    assert pick_track(tracks, None, 60.0) == tracks[1]


def test_no_tracks_gives_none() -> None:
    assert pick_track([], 'calm', 60.0) is None


def test_only_tracks_of_other_moods_give_none() -> None:
    assert pick_track([_t(1, 'warm', 60.0)], 'calm', 60.0) is None


def _timeline(music: Music | None = None, end: EndCard | None = None) -> Timeline:
    return Timeline(
        preset='landscape_1080p',
        fps=30,
        music=music,
        title_card=None,
        items=(),
        end_card=end,
    )


def test_a_default_track_is_added_with_the_default_level_and_fades() -> None:
    placed = with_default_music(_timeline(), 'track-1')
    assert placed.music == Music('track-1', 0.0, MUSIC_GAIN_DB, MUSIC_FADE_IN_S, MUSIC_FADE_OUT_S)


def test_a_track_the_person_chose_is_kept() -> None:
    chosen = Music('mine', 3.0, -6.0, 0.5, 1.0)
    assert with_default_music(_timeline(chosen), 'track-1').music == chosen


def test_a_credit_makes_an_end_card_when_there_is_none() -> None:
    card = with_credit(_timeline(), 'Music: Dawn by A, CC BY 4.0').end_card
    assert card == EndCard(('Music: Dawn by A, CC BY 4.0',), END_CARD_S)


def test_a_credit_joins_the_lines_of_an_end_card_once() -> None:
    once = with_credit(_timeline(end=EndCard(('Lisbon',), 4.0)), 'Music: Dawn')
    assert once.end_card == EndCard(('Lisbon', 'Music: Dawn'), 4.0)
    assert with_credit(once, 'Music: Dawn') == once


@pytest.mark.parametrize('credit', [None, ''])
def test_no_credit_leaves_the_timeline_as_it_is(credit: str | None) -> None:
    timeline = _timeline()
    assert with_credit(timeline, credit) is timeline


def test_a_full_end_card_is_not_grown_past_the_wire_bound() -> None:
    full = _timeline(end=EndCard(tuple(f'line {i}' for i in range(MAX_END_CARD_LINES)), 3.0))
    assert with_credit(full, 'Music: Dawn') is full


def test_the_length_presets_match_the_memories_lengths() -> None:
    assert LENGTH_S == {'short': 30.0, 'standard': 60.0, 'long': 120.0}
