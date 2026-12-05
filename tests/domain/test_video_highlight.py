"""The highlight's score and its best span (``src/domain/video_highlight.py``), on recorded signals.

A video is a list of sampled frames (one a second) and a loudness curve (one value every 100 ms); the planted
signals say where the best span is, and the rubric of the evaluation kit says what a good one is: a subject in
view, not blurred, never across a cut, never beginning or ending in the middle of speech.
"""

from __future__ import annotations

from src.domain.video_highlight import (
    MAX_SPAN_S,
    MIN_SPAN_S,
    SILENCE_LUFS,
    SPEECH_MIN_LUFS,
    Frame,
    choose_span,
    parse_momentary,
)


def frame(
    t_s: float,
    *,
    segment: int = 0,
    quality: float | None = 1.0,
    motion: float | None = 0.0,
    face: float | None = None,
    eyes: float | None = None,
    obj: bool = False,
) -> Frame:
    return Frame(t_s, segment, quality, motion, face, eyes, obj)


def video(seconds: int, good: range, *, segments: dict[int, int] | None = None) -> list[Frame]:
    """A frame a second; the frames in ``good`` are sharp with a large face in view, the rest are blurred and
    empty. ``segments`` maps a second to its segment number from that second on."""
    frames = []
    segment = 0
    for t in range(seconds):
        segment = (segments or {}).get(t, segment)
        if t in good:
            frames.append(frame(float(t), segment=segment, quality=10.0, face=0.2, eyes=1.0))
        else:
            frames.append(frame(float(t), segment=segment, quality=1.0))
    return frames


def curve(
    seconds: float, *, level: float, quiet: tuple[float, float] | None = None
) -> list[tuple[float, float]]:
    """A momentary loudness every 100 ms: ``level`` throughout, silence inside ``quiet``."""
    points = []
    for i in range(round(seconds * 10)):
        t = i / 10
        silent = quiet is not None and quiet[0] <= t <= quiet[1]
        points.append((t, SILENCE_LUFS if silent else level))
    return points


# --- the best span -----------------------------------------------------------------------------


def test_the_planted_best_stretch_is_chosen() -> None:
    span = choose_span(video(60, range(20, 31)), 60.0)
    assert span is not None
    assert (span.start_s, span.end_s) == (20.0, 30.0)
    assert MIN_SPAN_S <= span.end_s - span.start_s <= MAX_SPAN_S


def test_a_span_is_never_longer_than_fifteen_seconds_however_long_the_good_stretch() -> None:
    span = choose_span(video(120, range(10, 100)), 120.0)
    assert span is not None
    assert span.end_s - span.start_s == MAX_SPAN_S


def test_a_span_never_crosses_a_cut() -> None:
    frames = video(60, range(25, 36), segments={30: 1})
    span = choose_span(frames, 60.0)
    assert span is not None
    segment_of = {f.t_s: f.segment_no for f in frames}
    assert segment_of[span.start_s] == segment_of[span.end_s]
    assert span.end_s - span.start_s >= MIN_SPAN_S


def test_with_no_segment_long_enough_the_cuts_are_ignored() -> None:
    frames = [
        frame(float(t), segment=t // 2, quality=10.0 if 10 <= t <= 16 else 1.0, face=0.2)
        for t in range(30)
    ]
    span = choose_span(frames, 30.0)
    assert span is not None
    assert span.end_s - span.start_s >= MIN_SPAN_S


def test_a_video_shorter_than_the_minimum_is_its_own_highlight() -> None:
    span = choose_span([frame(0.0), frame(1.0)], 2.0)
    assert span is not None
    assert (span.start_s, span.end_s) == (0.0, 2.0)


def test_a_video_with_no_sampled_frame_has_no_highlight() -> None:
    assert choose_span([], 60.0) is None


def test_blurred_empty_frames_lose_to_sharp_ones_with_a_face_whatever_the_order() -> None:
    early = choose_span(video(60, range(5, 15)), 60.0)
    late = choose_span(video(60, range(45, 55)), 60.0)
    assert early is not None
    assert late is not None
    assert early.start_s == 5.0
    assert late.start_s == 45.0


def test_open_eyes_are_preferred_to_closed_ones() -> None:
    frames = video(40, range(40))
    frames = [
        frame(f.t_s, quality=10.0, face=0.2, eyes=0.0 if 5 <= f.t_s <= 15 else 1.0) for f in frames
    ]
    span = choose_span(frames, 40.0)
    assert span is not None
    assert span.start_s >= 15.0 or span.end_s <= 5.0


def test_a_tracked_object_in_view_draws_the_span() -> None:
    frames = [frame(float(t), quality=1.0, obj=20 <= t <= 28) for t in range(50)]
    span = choose_span(frames, 50.0)
    assert span is not None
    assert (span.start_s, span.end_s) == (20.0, 28.0)
    assert 'objects' in span.reasons


# --- the sound ---------------------------------------------------------------------------------


def test_the_sound_draws_the_span_to_where_it_is_loud() -> None:
    frames = [frame(float(t), quality=1.0) for t in range(60)]
    loud = [(t / 10, -18.0 if 30 <= t / 10 <= 42 else -60.0) for t in range(600)]
    span = choose_span(frames, 60.0, loud)
    assert span is not None
    assert (
        28.0 <= span.start_s <= 30.0
    )  # an end in speech may move to a quiet moment within two seconds
    assert 42.0 <= span.end_s <= 44.0
    assert 'sound' in span.reasons


def test_a_span_that_begins_in_speech_starts_at_the_quiet_moment_before_it() -> None:
    sound = curve(60, level=-25.0, quiet=(18.6, 18.9))
    span = choose_span(video(60, range(20, 31)), 60.0, sound)
    assert span is not None
    assert (
        span.start_s == 18.9
    )  # the quietest moment within two seconds, the nearest of equally quiet ones
    assert sound[round(span.start_s * 10)][1] <= SPEECH_MIN_LUFS


def test_a_span_that_ends_in_speech_ends_at_the_quiet_moment_near_it() -> None:
    sound = curve(60, level=-25.0, quiet=(31.0, 31.4))
    span = choose_span(video(60, range(20, 31)), 60.0, sound)
    assert span is not None
    assert span.end_s == 31.0
    assert dict(sound)[span.end_s] <= SPEECH_MIN_LUFS


def test_where_the_sound_is_silent_at_the_ends_the_span_stays_on_the_frames() -> None:
    sound = curve(60, level=-25.0, quiet=(19.0, 31.0))
    span = choose_span(video(60, range(20, 31)), 60.0, sound)
    assert span is not None
    assert (span.start_s, span.end_s) == (20.0, 30.0)


def test_a_quiet_moment_that_would_make_the_span_too_long_is_not_taken() -> None:
    sound = curve(60, level=-25.0, quiet=(19.5, 19.6))
    span = choose_span(video(60, range(20, 36)), 60.0, sound)  # sixteen good seconds: fifteen fit
    assert span is not None
    assert span.end_s - span.start_s <= MAX_SPAN_S
    assert span.start_s != 19.5 or span.end_s - span.start_s <= MAX_SPAN_S


def test_a_quiet_moment_outside_the_segment_is_not_taken() -> None:
    frames = video(60, range(20, 31), segments={20: 1})
    sound = curve(60, level=-25.0, quiet=(19.0, 19.4))
    span = choose_span(frames, 60.0, sound)
    assert span is not None
    assert span.start_s >= 20.0


def test_a_video_with_no_sound_is_scored_on_its_pictures_alone() -> None:
    span = choose_span(video(60, range(20, 31)), 60.0, [])
    assert span is not None
    assert (span.start_s, span.end_s) == (20.0, 30.0)
    assert 'sound' not in span.reasons


# --- natural boundaries ------------------------------------------------------------------------


def _inside_a_cue(t_s: float, cues: list[tuple[float, float]]) -> bool:
    return any(start < t_s < end for start, end in cues)


def test_a_span_never_begins_or_ends_inside_a_caption_cue() -> None:
    cues = [(15.0, 21.5), (22.0, 28.0), (29.0, 31.5), (32.0, 40.0)]
    span = choose_span(video(60, range(20, 31)), 60.0, cues=cues)
    assert span is not None
    assert not _inside_a_cue(span.start_s, cues)
    assert not _inside_a_cue(span.end_s, cues)
    assert MIN_SPAN_S <= span.end_s - span.start_s <= MAX_SPAN_S


def test_a_cue_gap_is_preferred_to_the_nearest_frame_when_both_ends_would_cut_a_cue() -> None:
    cues = [(10.0, 20.4), (21.0, 30.4), (31.0, 45.0)]
    span = choose_span(video(60, range(20, 31)), 60.0, cues=cues)
    assert span is not None
    assert 20.4 <= span.start_s <= 21.0
    assert 30.4 <= span.end_s <= 31.0


def test_a_video_that_never_falls_quiet_ends_its_highlight_at_the_end_of_the_video() -> None:
    sound = curve(9.6, level=-25.0)
    span = choose_span(video(9, range(9)), 9.6, sound)
    assert span is not None
    assert (span.start_s, span.end_s) == (0.0, 9.6)


def test_natural_ends_beat_a_slightly_better_stretch_cut_in_the_middle_of_the_sound() -> None:
    frames = [
        frame(
            float(t),
            quality=10.0 if 10 <= t <= 20 else 9.0 if 40 <= t <= 50 else 1.0,
            face=0.2,
            eyes=1.0,
        )
        for t in range(60)
    ]
    sound = [
        (t / 10, SILENCE_LUFS if 38.0 <= t / 10 <= 39.5 or 50.5 <= t / 10 <= 52.0 else -25.0)
        for t in range(600)
    ]
    span = choose_span(frames, 60.0, sound)
    assert span is not None
    assert span.start_s >= 38.0
    assert span.end_s <= 52.0
    assert dict(sound)[span.start_s] <= SPEECH_MIN_LUFS
    assert dict(sound)[span.end_s] <= SPEECH_MIN_LUFS


def test_the_first_frame_of_a_shot_is_a_natural_start_in_sound_that_never_stops() -> None:
    frames = video(60, range(25, 40), segments={25: 1})
    sound = curve(60, level=-25.0)
    span = choose_span(frames, 60.0, sound)
    assert span is not None
    assert span.start_s == 25.0


# --- sharp enough, with a subject --------------------------------------------------------------


def _two_stretches(first_quality: float, second_quality: float, second_face: float) -> list[Frame]:
    """Sharp, large-faced frames at 10 to 20 s and a second stretch at 40 to 50 s, over blurred empty frames."""
    frames = []
    for t in range(60):
        if 10 <= t <= 20:
            frames.append(frame(float(t), quality=first_quality, face=0.2, eyes=1.0))
        elif 40 <= t <= 50:
            frames.append(frame(float(t), quality=second_quality, face=second_face, eyes=1.0))
        else:
            frames.append(frame(float(t), quality=1.0))
    return frames


def test_a_window_softer_than_the_blur_limit_is_rejected_for_a_sharp_one() -> None:
    frames = _two_stretches(20.0, 25.0, 0.02)
    ungated = choose_span(frames, 60.0)
    gated = choose_span(frames, 60.0, blur_limit=22.0)
    assert ungated is not None
    assert gated is not None
    assert ungated.start_s < 20.0  # the larger face wins when blur is not asked about
    assert gated.start_s >= 40.0


def test_a_window_with_no_subject_is_rejected_for_one_with_a_face() -> None:
    frames = _two_stretches(10.0, 5.0, 0.2)
    frames = [frame(f.t_s, quality=10.0, motion=0.35) if 10 <= f.t_s <= 20 else f for f in frames]
    span = choose_span(frames, 60.0)
    assert span is not None
    assert span.start_s >= 40.0
    assert 'faces' in span.reasons


def test_when_no_window_passes_the_best_one_is_still_the_highlight() -> None:
    frames = [frame(float(t), quality=5.0 if 10 <= t <= 20 else 1.0) for t in range(40)]
    span = choose_span(frames, 40.0, blur_limit=100.0)
    assert span is not None
    assert (span.start_s, span.end_s) == (10.0, 20.0)


# --- the reasons -------------------------------------------------------------------------------


def test_the_reasons_name_what_the_span_has_best_first() -> None:
    span = choose_span(video(60, range(20, 31)), 60.0)
    assert span is not None
    assert span.reasons[:2] == ('sharp', 'faces')
    assert 'motion' not in span.reasons


# --- the loudness file -------------------------------------------------------------------------


def test_the_ametadata_file_reads_as_a_curve_and_silence_is_the_floor() -> None:
    text = (
        'frame:0    pts:0       pts_time:0\n'
        'lavfi.r128.M=-inf\n'
        'frame:1    pts:4800    pts_time:0.1\n'
        'lavfi.r128.M=-33.250\n'
        'frame:2    pts:9600    pts_time:0.2\n'
        'lavfi.r128.M=-99.000\n'
    )
    assert parse_momentary(text) == [(0.0, SILENCE_LUFS), (0.1, -33.25), (0.2, SILENCE_LUFS)]
