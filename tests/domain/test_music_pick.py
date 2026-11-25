"""``pick_track``: the default track of a memory (INTERFACE.md section 13)."""

from __future__ import annotations

from src.domain.music_pick import TrackChoice, pick_track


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
