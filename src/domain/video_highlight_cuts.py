"""Where a highlight may begin and end: the natural boundaries of a video (chapter 14, D11).

Pure. A clip that starts or stops in the middle of a word or a sound feels wrong, so each end of a chosen span is
moved to the best nearby moment that keeps the span's length (3 to 15 seconds) and its shot. A moment is a
*natural boundary* (``well``) when it

* lies in no caption cue (a cue's span widened by :data:`CUE_PAD_S` on each side: the breath around a word), and
* is the start or the end of the video or of a shot, or has a quiet sound (at most :data:`SPEECH_MIN_LUFS`).

Among the natural boundaries within :data:`SNAP_S` of an end the quietest wins, the nearest of equally quiet ones;
when the sound is unknown the nearest wins. Where no natural boundary is near (a sound that never stops), a moment
outside every cue wins, then the quietest, so the end falls between words and on a dip rather than a peak.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

MIN_SPAN_S: Final = 3.0
MAX_SPAN_S: Final = 15.0
SNAP_S: Final = 2.0
"""An end moves at most this far from the sampled frame it was chosen on (frames are two seconds apart)."""
CUE_PAD_S: Final = 0.15
"""A cut this close to a caption cue is taken as inside it."""
EDGE_TOLERANCE_S: Final = 0.05
SPEECH_MIN_LUFS: Final = -45.0
"""A momentary loudness above this is sound to cut through (the kit's rubric uses the same number)."""
SILENCE_LUFS: Final = -70.0
"""ebur128's absolute gate: below it nothing is audible, and ``-inf`` is read as this."""


class Sound:
    """The momentary loudness curve, read by time."""

    def __init__(self, curve: Iterable[tuple[float, float]]) -> None:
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


@dataclass(frozen=True)
class Bounds:
    """The stretch a span must stay in: its shot (or the whole video when no shot is long enough)."""

    lo_s: float
    hi_s: float


def _merged(cues: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """The cues widened by :data:`CUE_PAD_S`, overlapping ones joined, in time order."""
    merged: list[tuple[float, float]] = []
    for start, end in sorted(cues):
        lo, hi = start - CUE_PAD_S, max(end, start) + CUE_PAD_S
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


class Cuts:
    """The sound, the caption cues and the shot and video edges of one video: where an end may be cut."""

    def __init__(
        self,
        sound: Sound,
        cues: Iterable[tuple[float, float]] = (),
        edges: Iterable[float] = (),
    ) -> None:
        self.sound = sound
        self._cues = _merged(cues)
        self._cue_starts = [lo for lo, _ in self._cues]
        self._edges = sorted(set(edges))

    def in_speech(self, t_s: float) -> bool:
        """``t_s`` lies strictly inside a (widened) cue: a cue's own boundary is a good place to cut."""
        i = bisect.bisect_left(self._cue_starts, t_s) - 1
        return i >= 0 and self._cues[i][0] < t_s < self._cues[i][1]

    def _at_edge(self, t_s: float) -> bool:
        i = bisect.bisect_left(self._edges, t_s - EDGE_TOLERANCE_S)
        return i < len(self._edges) and self._edges[i] <= t_s + EDGE_TOLERANCE_S

    def well(self, t_s: float) -> bool:
        """Whether ``t_s`` is a natural boundary: in no cue, and at an edge or in quiet."""
        if self.in_speech(t_s):
            return False
        return self._at_edge(t_s) or not self.sound or self.sound.at(t_s) <= SPEECH_MIN_LUFS

    def _loudness(self, t_s: float) -> float:
        return self.sound.at(t_s) if self.sound else 0.0

    def _candidates(self, raw_s: float, lo_s: float, hi_s: float) -> list[float]:
        """The moments worth testing between ``lo_s`` and ``hi_s`` near ``raw_s``: every loudness reading, the
        borders of the cues, the edges, and ``raw_s`` itself."""
        lo, hi = max(lo_s, raw_s - SNAP_S), min(hi_s, raw_s + SNAP_S)
        found = {raw_s} if lo <= raw_s <= hi else set()
        found.update(t for t, _ in self.sound.window(lo, hi))
        i = bisect.bisect_left(self._edges, lo)
        found.update(t for t in self._edges[i : bisect.bisect_right(self._edges, hi)])
        for cue_lo, cue_hi in self._cues[max(bisect.bisect_left(self._cue_starts, lo) - 1, 0) :]:
            if cue_lo > hi:
                break
            found.update(t for t in (cue_lo, cue_hi) if lo <= t <= hi)
        return sorted(found)

    def snap(self, raw_s: float, lo_s: float, hi_s: float) -> tuple[float, bool]:
        """The moment to cut at instead of ``raw_s`` and whether it is natural; ``(raw_s, True)`` when ``raw_s``
        already is. Only moments in ``[lo_s, hi_s]`` are taken (the caller's bounds keep the span legal)."""
        if self.well(raw_s):
            return raw_s, True
        found = self._candidates(raw_s, lo_s, hi_s)
        if not found:
            return raw_s, False
        best = min(
            found,
            key=lambda t: (
                not self.well(t),
                self.in_speech(t),
                self._loudness(t),
                abs(t - raw_s),
            ),
        )
        return best, self.well(best)

    def snapped(self, start_s: float, end_s: float, bounds: Bounds) -> tuple[float, float, int]:
        """The span with each end on a natural boundary where one is near, and how many of its two ends are
        natural. The start moves first, inside what keeps ``end_s`` 3 to 15 seconds after it; the end then moves
        inside what keeps it that far from the new start. An end with no natural boundary near stays at its
        quietest moment."""
        start, start_well = self.snap(
            start_s,
            max(bounds.lo_s, end_s - MAX_SPAN_S),
            min(bounds.hi_s, end_s - MIN_SPAN_S),
        )
        end, end_well = self.snap(
            end_s,
            max(bounds.lo_s, start + MIN_SPAN_S),
            min(bounds.hi_s, start + MAX_SPAN_S),
        )
        return start, end, int(start_well) + int(end_well)


def shot_edges(runs: Sequence[tuple[float, float]], duration_s: float) -> list[float]:
    """The edges a cut is natural at: the start and the end of the video, and the sampled frames on either side of
    each cut between shots (``runs`` holds each shot's first and last sampled time, in time order)."""
    edges = [0.0, duration_s]
    for n, (first, last) in enumerate(runs):
        if n > 0:
            edges.append(first)
        if n < len(runs) - 1:
            edges.append(last)
    return edges
