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
* A window is *rejected* when more than :data:`MAX_SOFT_SHARE` of its frames are softer than the library's blur
  limit (the Laplacian variance the culling profile draws its line at) or fewer than :data:`MIN_SUBJECT_SHARE` of
  them hold a face or a tracked object; when no window passes, the best window of the video is taken as it is.
* Each end of the span moves to a natural boundary near it (``video_highlight_cuts``): outside every caption cue,
  at the start or end of the video or of a shot, or in quiet sound, so the clip does not begin or end mid-word.
  A span whose ends are natural boundaries gains :data:`BOUNDARY_BONUS` for each, so it beats a slightly better
  stretch that would be cut mid-speech.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.domain.video_analysis import SEGMENT_COSINE_DISTANCE
from src.domain.video_highlight_cuts import (
    MAX_SPAN_S,
    MIN_SPAN_S,
    SILENCE_LUFS,
    SPEECH_MIN_LUFS,
    Bounds,
    Cuts,
    Sound,
    shot_edges,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

METHOD: Final = 'rubric_v2'
"""``video_highlights.method``: bump it when the scoring changes, so highlights are chosen again."""
LOUD_FULL_LUFS: Final = -20.0
"""A momentary loudness at or above this scores the full sound part."""
FACE_FULL_AREA: Final = 0.1
"""A face this share of the frame (or more) scores the full face part."""
LENGTH_BONUS: Final = 0.05
"""Added to the mean of a span of :data:`MAX_SPAN_S`, in proportion to the span's length."""
BOUNDARY_BONUS: Final = 0.1
"""Added to a span's rank for each of its two ends that lies on a natural boundary."""
MAX_SOFT_SHARE: Final = 0.25
"""A window with more than this share of its frames below the blur limit is rejected (the rubric's "blurred in more
than one of the frames")."""
MIN_SUBJECT_SHARE: Final = 0.5
"""A window with fewer than this share of its frames holding a face or a tracked object is rejected."""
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
    open_share: float | None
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


def _unit(value: float) -> float:
    return min(1.0, max(0.0, value))


def _sharpness_scale(frames: Sequence[Frame]) -> tuple[float, float]:
    """The lowest and highest stored quality of the video: ``quality`` has no fixed range, only comparisons
    within one video mean anything."""
    values = [f.quality for f in frames if f.quality is not None]
    return (min(values), max(values)) if values else (0.0, 0.0)


def _parts(frame: Frame, scale: tuple[float, float], sound: Sound) -> dict[str, float]:
    low, high = scale
    sharp = 0.0
    if frame.quality is not None:
        sharp = 1.0 if high <= low else _unit((frame.quality - low) / (high - low))
    faces = 0.0
    if frame.face_area is not None:
        faces = 0.5 + 0.5 * _unit(frame.face_area / FACE_FULL_AREA)
        if frame.open_share is not None:
            faces *= 1.0 - _NO_EYES_PENALTY * (1.0 - frame.open_share)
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
    frames: Sequence[Frame], sound: Sound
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


@dataclass(frozen=True)
class _Window:
    """What the span search reads of the video: the frames and the running sums over them."""

    frames: Sequence[Frame]
    score: Sequence[float]
    """Prefix sums of the frame scores."""
    soft: Sequence[float]
    """Prefix counts of frames below the blur limit."""
    subject: Sequence[float]
    """Prefix counts of frames holding a face or a tracked object."""
    cuts: Cuts

    def passes(self, i: int, j: int) -> bool:
        """Whether the frames ``i`` to ``j`` are sharp enough and hold a subject."""
        n = j - i + 1
        return (
            self.soft[j + 1] - self.soft[i] <= MAX_SOFT_SHARE * n
            and self.subject[j + 1] - self.subject[i] >= MIN_SUBJECT_SHARE * n
        )


def _best_in(
    window: _Window, runs: Sequence[tuple[int, int]], bounds: Sequence[Bounds], *, gated: bool
) -> tuple[float, int, int, float, float] | None:
    """``(score, first, last, start_s, end_s)`` of the best span of 3 to 15 seconds inside any run, earliest on a
    tie. The span's ends are the frames' times moved to natural boundaries; it is ranked by its mean score, a
    length bonus and a bonus for each natural end, but ``score`` is the quality alone (what is stored and ranked
    across videos). ``gated`` skips the windows that are blurred or hold no subject."""
    frames = window.frames
    best: tuple[float, float, int, int, float, float] | None = None
    for (lo, hi), limits in zip(runs, bounds, strict=True):
        for i in range(lo, hi + 1):
            for j in range(i + 1, hi + 1):
                length = frames[j].t_s - frames[i].t_s
                if length > MAX_SPAN_S:
                    break
                if length < MIN_SPAN_S or (gated and not window.passes(i, j)):
                    continue
                start_s, end_s, natural = window.cuts.snapped(frames[i].t_s, frames[j].t_s, limits)
                mean = (window.score[j + 1] - window.score[i]) / (j - i + 1)
                quality = mean + LENGTH_BONUS * length / MAX_SPAN_S
                rank = quality + BOUNDARY_BONUS * natural
                if best is None or rank > best[0]:
                    best = (rank, quality, i, j, start_s, end_s)
    return None if best is None else best[1:]


def _reasons(parts: dict[str, list[float]], first: int, last: int) -> tuple[str, ...]:
    means = {k: sum(v[first : last + 1]) / (last - first + 1) for k, v in parts.items()}
    named = [k for k in WEIGHTS if k in means and means[k] >= REASON_MIN]
    return tuple(sorted(named, key=lambda k: -WEIGHTS[k] * means[k]))


def _is_soft(frame: Frame, blur_limit: float | None) -> float:
    """1 for a frame whose quality is below the library's blur limit, else 0 (an unmeasured frame is not soft)."""
    return float(
        blur_limit is not None and frame.quality is not None and frame.quality < blur_limit
    )


def _prefix(values: Sequence[float]) -> list[float]:
    out = [0.0]
    for v in values:
        out.append(out[-1] + v)
    return out


def _bounds(
    frames: Sequence[Frame], runs: Sequence[tuple[int, int]], duration_s: float
) -> list[Bounds]:
    """The stretch of each run: from its first sampled frame to its last, the first run from the start of the
    video and the last run to its end."""
    last = len(runs) - 1
    return [
        Bounds(
            0.0 if n == 0 else frames[lo].t_s,
            max(duration_s, frames[hi].t_s) if n == last else frames[hi].t_s,
        )
        for n, (lo, hi) in enumerate(runs)
    ]


def choose_span(
    frames: Sequence[Frame],
    duration_s: float,
    loudness: Sequence[tuple[float, float]] = (),
    cues: Sequence[tuple[float, float]] = (),
    blur_limit: float | None = None,
) -> Span | None:
    """The highlight of a video, or ``None`` when no frame was sampled.

    ``frames`` are in time order. ``loudness`` is the momentary curve (:func:`parse_momentary`); empty for a video
    with no sound. ``cues`` are the ``(start_s, end_s)`` of the video's caption cues (none: no cue is known).
    ``blur_limit`` is the library's blur limit; ``None`` turns off the check against it.
    """
    if not frames:
        return None
    sound = Sound(loudness)
    scores, parts = _frame_scores(frames, sound)
    if duration_s < MIN_SPAN_S:
        mean = sum(scores) / len(scores)
        return Span(0.0, max(duration_s, 0.0), mean, _reasons(parts, 0, len(frames) - 1))
    runs = _segments(frames)
    window = _Window(
        frames,
        _prefix(scores),
        _prefix([_is_soft(f, blur_limit) for f in frames]),
        _prefix([float(f.face_area is not None or f.object_seen) for f in frames]),
        Cuts(
            sound,
            cues,
            shot_edges([(frames[lo].t_s, frames[hi].t_s) for lo, hi in runs], duration_s),
        ),
    )
    found = None
    for tried in (runs, [(0, len(frames) - 1)]):  # no cut is crossed unless no shot is long enough
        limits = _bounds(frames, tried, duration_s)
        found = _best_in(window, tried, limits, gated=True) or _best_in(
            window, tried, limits, gated=False
        )
        if found is not None:
            break
    if (
        found is None
    ):  # the sampled frames cover less than the minimum: the start of the video is the best guess
        mean = sum(scores) / len(scores)
        return Span(0.0, min(duration_s, MAX_SPAN_S), mean, _reasons(parts, 0, len(frames) - 1))
    quality, first, last, start_s, end_s = found
    return Span(start_s, end_s, quality, _reasons(parts, first, last))
