"""A video's highlight: the one span of 3 to 15 seconds that shows it best (chapter 14, D11).

Pure. The inputs are what the analysis already stored for each sampled frame (its sharpness, how far it moved from
the frame before, the faces in it with their size and open eyes, whether a tracked object is in view) and the
loudness of the sound every 100 ms (ffmpeg's ``ebur128`` momentary value). The rubric is the one the evaluation kit
judges (``scripts/bench/_video_rubrics.py``): a subject in view, not blurred, not cut in the middle of speech.

* Each frame gets a score between 0 and 1 from five parts (:data:`WEIGHTS`). A video with no sound is scored on
  the other four, with their weights scaled to sum to 1.
* A span starts and ends on sampled frames, lies inside one segment (a shot: no span crosses a cut) and is
  :data:`MIN_SPAN_S` to :data:`MAX_SPAN_S` long. Its score is the mean of its frames plus a small bonus for length,
  so a long good stretch beats a short peak of the same quality. When no segment is long enough the segments are
  ignored, and a video shorter than the minimum is its own highlight.
* Where the sound at an end of the span is speech, the end moves to the quietest moment within
  :data:`SNAP_S` of it that keeps the span's length and its segment, so the clip does not begin or end mid-word.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.domain.video_analysis import SEGMENT_COSINE_DISTANCE


if TYPE_CHECKING:
    from collections.abc import Sequence

METHOD: Final = 'rubric_v1'
"""``video_highlights.method``: bump it when the scoring changes, so highlights are chosen again."""
MIN_SPAN_S: Final = 3.0
MAX_SPAN_S: Final = 15.0
SNAP_S: Final = 2.0
SPEECH_MIN_LUFS: Final = -45.0
"""A momentary loudness above this is sound to cut through (the kit's rubric uses the same number)."""
SILENCE_LUFS: Final = -70.0
"""ebur128's absolute gate: below it nothing is audible, and ``-inf`` is read as this."""
LOUD_FULL_LUFS: Final = -20.0
"""A momentary loudness at or above this scores the full sound part."""
FACE_FULL_AREA: Final = 0.1
"""A face this share of the frame (or more) scores the full face part."""
LENGTH_BONUS: Final = 0.05
"""Added to the mean of a span of :data:`MAX_SPAN_S`, in proportion to the span's length."""
REASON_MIN: Final = 0.5
"""A part whose mean over the span is at least this is named as a reason."""
WEIGHTS: Final[dict[str, float]] = {
    'sharp': 0.35,
    'faces': 0.30,
    'motion': 0.15,
    'objects': 0.10,
    'sound': 0.10,
}
"""The parts of a frame's score; the keys are the reason codes (``video_words.HIGHLIGHT_REASON_WORDS``)."""
_NO_EYES_PENALTY: Final = 0.3
_PTS_TIME = re.compile(r'pts_time:(?P<t>\d+(?:\.\d+)?)')
_R128_M = re.compile(r'lavfi\.r128\.M=(?P<v>-?\d+(?:\.\d+)?|-?inf)')


@dataclass(frozen=True)
class Frame:
    """One sampled frame of a video and what the analysis stored of it."""

    t_s: float
    segment_no: int
    quality: float | None
    motion: float | None
    face_area: float | None
    """The largest face's share of the frame (its box area); ``None``: no face."""
    eyes_open: float | None
    """The share of this frame's faces whose eyes are open, among those the detector judged; ``None``: unknown."""
    object_seen: bool


@dataclass(frozen=True)
class Span:
    """The chosen span: seconds from the start of the video, the score and the reason codes, best first."""

    start_s: float
    end_s: float
    score: float
    reasons: tuple[str, ...]


def parse_momentary(text: str) -> list[tuple[float, float]]:
    """``(pts_time, momentary LUFS)`` pairs of an ``ametadata=mode=print`` file of ``ebur128=metadata=1``; a value
    below :data:`SILENCE_LUFS` (and ``-inf``) is read as :data:`SILENCE_LUFS`."""
    curve: list[tuple[float, float]] = []
    at = 0.0
    for line in text.splitlines():
        found = _PTS_TIME.search(line)
        if found:
            at = float(found.group('t'))
            continue
        value = _R128_M.search(line)
        if value:
            curve.append((at, max(float(value.group('v')), SILENCE_LUFS)))
    return curve


class _Sound:
    """The loudness curve, read by time."""

    def __init__(self, curve: Sequence[tuple[float, float]]) -> None:
        ordered = sorted(curve)
        self.times = [t for t, _ in ordered]
        self.values = [v for _, v in ordered]

    def __bool__(self) -> bool:
        return bool(self.times)

    def at(self, t_s: float) -> float:
        """The value at or just before ``t_s`` (the momentary window ends at its time)."""
        i = bisect.bisect_right(self.times, t_s) - 1
        return self.values[max(i, 0)]

    def window(self, lo_s: float, hi_s: float) -> list[tuple[float, float]]:
        i, j = bisect.bisect_left(self.times, lo_s), bisect.bisect_right(self.times, hi_s)
        return list(zip(self.times[i:j], self.values[i:j], strict=True))


def _unit(value: float) -> float:
    return min(1.0, max(0.0, value))


def _sharpness_scale(frames: Sequence[Frame]) -> tuple[float, float]:
    """The lowest and highest stored quality of the video: ``quality`` has no fixed range, only comparisons
    within one video mean anything."""
    values = [f.quality for f in frames if f.quality is not None]
    return (min(values), max(values)) if values else (0.0, 0.0)


def _parts(frame: Frame, scale: tuple[float, float], sound: _Sound) -> dict[str, float]:
    low, high = scale
    sharp = 0.0
    if frame.quality is not None:
        sharp = 1.0 if high <= low else _unit((frame.quality - low) / (high - low))
    faces = 0.0
    if frame.face_area is not None:
        faces = 0.5 + 0.5 * _unit(frame.face_area / FACE_FULL_AREA)
        if frame.eyes_open is not None:
            faces *= 1.0 - _NO_EYES_PENALTY * (1.0 - frame.eyes_open)
    parts = {
        'sharp': sharp,
        'faces': faces,
        'motion': 0.0 if frame.motion is None else _unit(frame.motion / SEGMENT_COSINE_DISTANCE),
        'objects': 1.0 if frame.object_seen else 0.0,
    }
    if sound:
        loud = (sound.at(frame.t_s) - SPEECH_MIN_LUFS) / (LOUD_FULL_LUFS - SPEECH_MIN_LUFS)
        parts['sound'] = _unit(loud)
    return parts


def _frame_scores(
    frames: Sequence[Frame], sound: _Sound
) -> tuple[list[float], dict[str, list[float]]]:
    """Each frame's score, and each part's values per frame (for the reasons)."""
    weights = {k: w for k, w in WEIGHTS.items() if k != 'sound' or sound}
    total = sum(weights.values())
    scale = _sharpness_scale(frames)
    per_frame = [_parts(f, scale, sound) for f in frames]
    scores = [sum(weights[k] * p[k] for k in weights) / total for p in per_frame]
    return scores, {k: [p[k] for p in per_frame] for k in weights}


def _segments(frames: Sequence[Frame]) -> list[tuple[int, int]]:
    """``(first, last)`` frame indexes of each run of one segment number, in time order."""
    runs: list[tuple[int, int]] = []
    first = 0
    for i in range(1, len(frames) + 1):
        if i == len(frames) or frames[i].segment_no != frames[first].segment_no:
            runs.append((first, i - 1))
            first = i
    return runs


def _best_in(
    frames: Sequence[Frame], prefix: Sequence[float], runs: Sequence[tuple[int, int]]
) -> tuple[float, int, int] | None:
    """``(score, first, last)`` of the best span of 3 to 15 seconds inside any run, earliest on a tie."""
    best: tuple[float, int, int] | None = None
    for lo, hi in runs:
        for i in range(lo, hi + 1):
            for j in range(i + 1, hi + 1):
                length = frames[j].t_s - frames[i].t_s
                if length > MAX_SPAN_S:
                    break
                if length < MIN_SPAN_S:
                    continue
                mean = (prefix[j + 1] - prefix[i]) / (j - i + 1)
                score = mean + LENGTH_BONUS * length / MAX_SPAN_S
                if best is None or score > best[0]:
                    best = (score, i, j)
    return best


def _quiet_moment(sound: _Sound, edge_s: float, lo_s: float, hi_s: float) -> float:
    """The quietest moment of the curve within ``SNAP_S`` of ``edge_s`` and inside ``[lo_s, hi_s]``; the nearest
    one when several are equally quiet; ``edge_s`` when the curve has nothing there."""
    found = sound.window(max(lo_s, edge_s - SNAP_S), min(hi_s, edge_s + SNAP_S))
    if not found:
        return edge_s
    return min(found, key=lambda tv: (tv[1], abs(tv[0] - edge_s)))[0]


def _snapped(
    start_s: float, end_s: float, sound: _Sound, bounds: tuple[float, float]
) -> tuple[float, float]:
    """The span with each end that lies in speech moved to a quiet moment, while the length stays 3 to 15 s and
    the span stays inside ``bounds`` (its segment)."""
    lo, hi = bounds
    if sound.at(start_s) > SPEECH_MIN_LUFS:
        moved = _quiet_moment(sound, start_s, lo, hi)
        if MIN_SPAN_S <= end_s - moved <= MAX_SPAN_S:
            start_s = moved
    if sound.at(end_s) > SPEECH_MIN_LUFS:
        moved = _quiet_moment(sound, end_s, lo, hi)
        if MIN_SPAN_S <= moved - start_s <= MAX_SPAN_S:
            end_s = moved
    return start_s, end_s


def _reasons(parts: dict[str, list[float]], first: int, last: int) -> tuple[str, ...]:
    means = {k: sum(v[first : last + 1]) / (last - first + 1) for k, v in parts.items()}
    named = [k for k in WEIGHTS if k in means and means[k] >= REASON_MIN]
    return tuple(sorted(named, key=lambda k: -WEIGHTS[k] * means[k]))


def choose_span(
    frames: Sequence[Frame],
    duration_s: float,
    loudness: Sequence[tuple[float, float]] = (),
) -> Span | None:
    """The highlight of a video, or ``None`` when no frame was sampled.

    ``frames`` are in time order. ``loudness`` is the momentary curve (:func:`parse_momentary`); empty for a video
    with no sound.
    """
    if not frames:
        return None
    sound = _Sound(loudness)
    scores, parts = _frame_scores(frames, sound)
    prefix = [0.0]
    for s in scores:
        prefix.append(prefix[-1] + s)
    if duration_s < MIN_SPAN_S:
        mean = prefix[-1] / len(scores)
        return Span(0.0, max(duration_s, 0.0), mean, _reasons(parts, 0, len(frames) - 1))
    runs = _segments(frames)
    found = _best_in(frames, prefix, runs)
    if found is None:
        runs = [(0, len(frames) - 1)]
        found = _best_in(frames, prefix, runs)
    if (
        found is None
    ):  # the sampled frames cover less than the minimum: the start of the video is the best guess
        mean = prefix[-1] / len(scores)
        return Span(0.0, min(duration_s, MAX_SPAN_S), mean, _reasons(parts, 0, len(frames) - 1))
    score, first, last = found
    start_s, end_s = frames[first].t_s, frames[last].t_s
    if sound:
        run = next(r for r in runs if r[0] <= first <= r[1])
        bounds = (frames[run[0]].t_s, frames[run[1]].t_s)
        start_s, end_s = _snapped(start_s, end_s, sound, bounds)
    return Span(start_s, end_s, score, _reasons(parts, first, last))
