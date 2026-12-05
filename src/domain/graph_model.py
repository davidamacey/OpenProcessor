"""The fixed vocabulary of the memories knowledge graph (``docs/design/photo_library/knowledge_graph_plan.md``).

The graph is derived data: typed entity-to-entity edges (``entity_relations``) written by the build stages, each row
with the analyser that made it. Every stage and every reader names relations, bases and place kinds from here, so a
name is spelt once. This module is pure (standard library only) and later stages never change it.

``RELATIONS`` is the closed list of ``entity_relations.relation``. A symmetric relation (``SYMMETRIC``) is stored
in both directions, so every read is a prefix scan of one index.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from datetime import datetime


RELATIONS: Final = (
    'present_at',
    'with',
    'at',
    'within',
    'member',
    'gathered_at',
    'celebrates',
    'birthday_of',
    'about',
)
SYMMETRIC: Final = frozenset({'with'})
BASES: Final = ('located', 'estimated', 'timezone', 'inferred', 'setting')
"""How a place or home fact was known."""
PLACE_KINDS: Final = ('locality', 'admin1', 'country', 'home', 'work', 'frequent')
AWAY_EVIDENCE: Final = ('located', 'estimated', 'timezone')
"""Why an event counts as away (``event_details.away_evidence``); null when it is not away."""


_CENTRE_DECIMALS: Final = 6
"""Decimals of a residence centre in the fingerprint: about 0.1 m, so float noise is not a move of house."""


@dataclass(frozen=True)
class Relation:
    """One wanted row of ``entity_relations``: what a stage computed, before the diff against the stored rows."""

    src_key: int
    relation: str
    dst_key: int
    weight: float
    basis: str | None = None
    n_events: int = 0
    n_days: int = 0
    n_photos: int = 0
    first_at: datetime | None = None
    last_at: datetime | None = None
    support: tuple[int, ...] = ()


@dataclass(frozen=True)
class Residence:
    """A place the library's owner lived: its centre and the days it was home (``None``: open on that side)."""

    centre: tuple[float, float]
    active_from: date | None
    active_to: date | None

    def holds(self, day: date) -> bool:
        return (self.active_from is None or self.active_from <= day) and (
            self.active_to is None or day <= self.active_to
        )


@dataclass(frozen=True)
class HomeModel:
    """Where home is, handed to the events job: the residences, the home time zone name and country code."""

    residences: tuple[Residence, ...]
    time_zone: str | None
    country_code: str | None

    def at(self, day: date) -> tuple[float, float] | None:
        """The centre of the residence valid on ``day``; the one that started last when several are
        (a residence with no start has been home from the beginning); ``None`` when none is."""
        valid = [r for r in self.residences if r.holds(day)]
        if not valid:
            return None
        latest = max(valid, key=lambda r: r.active_from or date.min)
        return latest.centre

    def fingerprint(self) -> str:
        """A stable hash of the residences (not of the zone or country): it changes when a residence is
        added, moved or re-ranged, and the events are cut again with the new home."""
        parts = sorted(
            (
                f'{lat:.{_CENTRE_DECIMALS}f},{lon:.{_CENTRE_DECIMALS}f},'
                f'{"" if r.active_from is None else r.active_from.isoformat()},'
                f'{"" if r.active_to is None else r.active_to.isoformat()}'
            )
            for r in self.residences
            for lat, lon in (r.centre,)
        )
        return hashlib.sha256('|'.join(parts).encode('ascii')).hexdigest()


@dataclass(frozen=True)
class StageResult:
    """What a stage's diff did: rows written (new or changed), rows deleted, rows left as they were."""

    written: int
    deleted: int
    unchanged: int
