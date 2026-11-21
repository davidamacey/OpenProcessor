"""The best single frame and the confidence-weighted vote over the readings of one vehicle.

Method: UFPR-ALPR (https://arxiv.org/abs/1802.09567) reports the gain of a vote over several frames of one
vehicle. The vote here is the "medoid alignment vote": every reading is aligned to the medoid reading with
Levenshtein opcodes (RapidFuzz, https://rapidfuzz.github.io/RapidFuzz/Usage/distance/Levenshtein.html),
each slot of the medoid is decided by the summed confidence of the characters aligned to it, and a slot
that most of the weight leaves empty is dropped. A tie is decided by the best single frame. Pure
functions: no I/O, so a product lane can port them.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein


@dataclass(frozen=True)
class Reading:
    """One reading of a plate: its normalized text and how sure the reader was.

    ``char_probs`` (one per character) is optional; a reader that gives only a line score sets
    ``conf_min`` and ``conf_mean`` to it and every character then weighs the same.
    """

    text: str
    conf_min: float
    conf_mean: float
    char_probs: tuple[float, ...] | None = None

    def weight(self, index: int) -> float:
        if self.char_probs is not None and index < len(self.char_probs):
            return self.char_probs[index]
        return self.conf_mean


@dataclass(frozen=True)
class VoteResult:
    text: str
    n_readings: int
    used_fallback: bool


def best_single_frame(readings: list[Reading]) -> Reading:
    """The reading with the highest character minimum (ties: highest mean, then the first)."""
    if not readings:
        raise ValueError('no readings')
    best = readings[0]
    for r in readings[1:]:
        if (r.conf_min, r.conf_mean) > (best.conf_min, best.conf_mean):
            best = r
    return best


def medoid(readings: list[Reading]) -> int:
    """Index of the reading with the least summed edit distance to the others (ties: the best frame)."""
    best_i = 0
    best_key: tuple[int, float, float] | None = None
    for i, a in enumerate(readings):
        total = sum(Levenshtein.distance(a.text, b.text) for j, b in enumerate(readings) if j != i)
        key = (total, -a.conf_min, -a.conf_mean)
        if best_key is None or key < best_key:
            best_i, best_key = i, key
    return best_i


def _slots(
    center: Reading, readings: list[Reading]
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """Votes per medoid slot (``cells``) and per gap before each slot and after the last (``gaps``)."""
    n = len(center.text)
    cells: list[dict[str, float]] = [defaultdict(float) for _ in range(n)]
    gaps: list[dict[str, float]] = [defaultdict(float) for _ in range(n + 1)]
    for r in readings:
        for op in Levenshtein.opcodes(center.text, r.text):
            if op.tag in ('equal', 'replace'):
                width = min(op.src_end - op.src_start, op.dest_end - op.dest_start)
                for k in range(width):
                    cells[op.src_start + k][r.text[op.dest_start + k]] += r.weight(
                        op.dest_start + k
                    )
                for k in range(width, op.src_end - op.src_start):  # medoid slots this reading lacks
                    cells[op.src_start + k][''] += r.conf_mean
                for k in range(
                    width, op.dest_end - op.dest_start
                ):  # extra characters of the reading
                    gaps[op.src_end][r.text[op.dest_start + k]] += r.weight(op.dest_start + k)
            elif op.tag == 'delete':
                for k in range(op.src_start, op.src_end):
                    cells[k][''] += r.conf_mean
            else:  # insert
                for k in range(op.dest_start, op.dest_end):
                    gaps[op.src_start][r.text[k]] += r.weight(k)
    return cells, gaps


def _winner(votes: dict[str, float]) -> tuple[str, bool]:
    """The character with the most weight and whether the top two were tied."""
    ranked = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))
    tied = len(ranked) > 1 and ranked[0][1] == ranked[1][1]
    return ranked[0][0], tied


def confidence_weighted_vote(readings: list[Reading]) -> VoteResult:
    """One reading for the group; the best single frame when one reading is given or a slot is tied."""
    if not readings:
        raise ValueError('no readings')
    best = best_single_frame(readings)
    if len(readings) == 1:
        return VoteResult(best.text, 1, True)
    center = readings[medoid(readings)]
    cells, gaps = _slots(center, readings)
    total = sum(r.conf_mean for r in readings)
    out: list[str] = []
    for i in range(len(center.text) + 1):
        gap = gaps[i]
        if gap:
            # an extra character is kept only when more than half of the weight supports it
            top, weight = max(gap.items(), key=lambda kv: (kv[1], kv[0]))
            if weight > total / 2:
                out.append(top)
        if i < len(center.text):
            char, tied = _winner(cells[i])
            if tied:
                return VoteResult(best.text, len(readings), True)
            out.append(char)
    return VoteResult(''.join(out), len(readings), False)
