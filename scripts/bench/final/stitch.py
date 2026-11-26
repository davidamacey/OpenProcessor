"""How one rate is made from many holds (final benchmark, chapter 6 run B1).

A long ingest (100,000 or 500,000 photos) does not fit one 10-minute window of the host lock. Each
hold starts or resumes the ingest, runs it for at most ``MAX_HOLD_S`` seconds while the lock is
held, cancels, and writes one record (``ingest_holds.py``). This module turns the records into the
numbers of the table:

* **whole-run rate** = photos processed in all kept holds / seconds inside all kept holds (the
  waiting between holds is not counted), with the rate of each hold and their spread, and the
  words "stitched from N holds";
* a hold in which another process used the card is **discarded** (``discarded: true``) and
  left out of every sum; the report lists it;
* **GPU hours per million photos** = card-seconds inside the holds / photos * 1,000,000 / 3,600 (a
  figure computed from the run, not a claim that a million photos were ingested, and no price);
* photos per second per card and per CPU core of the services the sampler watched.

Pure functions on plain dicts; no network, no clock, no file system.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

MAX_HOLD_S: Final = 540.0
"""A hold runs at most 9 minutes under the lock; the lock itself is never held past 10."""


class StitchError(ValueError):
    """The holds cannot be combined into one rate; the message says which one and why."""


@dataclass(frozen=True)
class Hold:
    """One hold, as ``ingest_holds.py`` writes it. ``photos`` counts photos newly stored in the
    hold (``ingested``); byte copies (``duplicates``) and files already stored (``skipped``) are
    not photos of the hold."""

    index: int
    photos: int
    seconds: float
    failed: int
    duplicates: int = 0
    cards: int = 1
    cpu_cores: float | None = None
    load_avg: float | None = None
    discarded: bool = False
    discard_reason: str = ''

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> Hold:
        """Read a hold record; one without a failed count is refused (a row needs "0 failed")."""
        index = record.get('index', -1)
        for key in ('photos', 'seconds', 'failed'):
            if record.get(key) is None:
                raise StitchError(f'hold {index} has no {key!r}')
        return cls(
            index=int(index),
            photos=int(record['photos']),
            seconds=float(record['seconds']),
            failed=int(record['failed']),
            duplicates=int(record.get('duplicates') or 0),
            cards=int(record.get('cards') or 1),
            cpu_cores=_optional_float(record.get('cpu_cores')),
            load_avg=_optional_float(record.get('load_avg')),
            discarded=bool(record.get('discarded', False)),
            discard_reason=str(record.get('discard_reason') or ''),
        )

    @property
    def rate(self) -> float:
        return self.photos / self.seconds if self.seconds > 0 else 0.0


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


@dataclass(frozen=True)
class Stitched:
    """The whole run made from its kept holds."""

    holds_used: int
    holds_discarded: tuple[Hold, ...]
    photos: int
    seconds: float
    rate: float
    hold_rates: tuple[float, ...]
    rate_min: float
    rate_max: float
    rate_median: float
    failed: int
    duplicates: int
    cards: int
    card_seconds: float
    cpu_cores: float | None
    load_avg_max: float | None

    @property
    def spread_pct(self) -> float:
        """Highest minus lowest hold rate, as a share of the median hold rate."""
        if self.rate_median <= 0:
            return 0.0
        return 100.0 * (self.rate_max - self.rate_min) / self.rate_median

    @property
    def per_card(self) -> float:
        return self.rate / self.cards

    @property
    def per_core(self) -> float | None:
        if not self.cpu_cores or self.cpu_cores <= 0:
            return None
        return self.rate / self.cpu_cores

    @property
    def gpu_hours_per_million(self) -> float:
        return gpu_hours_per_million(self.photos, self.card_seconds)

    @property
    def sentence(self) -> str:
        noun = 'hold' if self.holds_used == 1 else 'holds'
        text = f'stitched from {self.holds_used} {noun}'
        if self.holds_discarded:
            text += f' ({len(self.holds_discarded)} discarded and run again)'
        return text


def gpu_hours_per_million(photos: int, card_seconds: float) -> float:
    """Card-seconds per photo, scaled to a million photos, in hours."""
    if photos <= 0:
        raise StitchError('no photos: GPU hours per million cannot be computed')
    return card_seconds / photos * 1_000_000 / 3_600


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def stitch(records: Iterable[Mapping[str, Any]]) -> Stitched:
    """One rate from many hold records (discarded holds excluded)."""
    holds = [Hold.from_record(r) for r in records]
    kept = [h for h in holds if not h.discarded]
    if not kept:
        raise StitchError('no kept hold: nothing to stitch')
    for hold in kept:
        if not math.isfinite(hold.seconds) or hold.seconds <= 0:
            raise StitchError(f'hold {hold.index} has {hold.seconds} seconds')
        if hold.seconds > MAX_HOLD_S + 60:
            raise StitchError(
                f'hold {hold.index} ran {hold.seconds:.0f} s, over the {MAX_HOLD_S:.0f} s limit'
            )
    cards = {h.cards for h in kept}
    if len(cards) != 1:
        raise StitchError(f'holds used different card counts: {sorted(cards)}')
    photos = sum(h.photos for h in kept)
    seconds = sum(h.seconds for h in kept)
    rates = tuple(h.rate for h in kept)
    return Stitched(
        holds_used=len(kept),
        holds_discarded=tuple(h for h in holds if h.discarded),
        photos=photos,
        seconds=seconds,
        rate=photos / seconds,
        hold_rates=rates,
        rate_min=min(rates),
        rate_max=max(rates),
        rate_median=_median(rates),
        failed=sum(h.failed for h in kept),
        duplicates=sum(h.duplicates for h in kept),
        cards=cards.pop(),
        card_seconds=sum(h.seconds * h.cards for h in kept),
        cpu_cores=_weighted_cores(kept),
        load_avg_max=max((h.load_avg for h in kept if h.load_avg is not None), default=None),
    )


def _weighted_cores(kept: Sequence[Hold]) -> float | None:
    """Mean busy cores over the kept holds, each weighted by its seconds; None if any hold lacks it."""
    if any(h.cpu_cores is None for h in kept):
        return None
    total = sum(h.seconds for h in kept)
    return sum(h.seconds * (h.cpu_cores or 0.0) for h in kept) / total


def parse_percent(text: str) -> float:
    """``'123.45%'`` (a docker stats CPU cell) as 123.45; ``'--'`` or nothing as 0."""
    cleaned = text.strip().rstrip('%')
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def mean_cores(samples: Sequence[Mapping[str, Any]], services: Sequence[str]) -> float | None:
    """Mean number of busy cores of the containers whose name holds any of ``services``.

    docker reports CPU as a percentage of one core, so 350 % is 3.5 cores. A sample adds up all
    matching containers; the mean is over the samples. None when there is no sample.
    """
    if not samples:
        return None
    totals = []
    for sample in samples:
        busy = 0.0
        for name, cell in (sample.get('containers') or {}).items():
            if any(part in name for part in services):
                busy += parse_percent(str(cell.get('cpu') or ''))
        totals.append(busy / 100.0)
    return sum(totals) / len(totals)
