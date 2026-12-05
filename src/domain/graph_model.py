"""The fixed vocabulary of the memories knowledge graph (``docs/design/photo_library/knowledge_graph_plan.md``).

The graph is derived data: typed entity-to-entity edges (``entity_relations``) written by the build stages, each row
with the analyser that made it. Every stage and every reader names relations, bases and place kinds from here, so a
name is spelt once. This module is pure (standard library only) and later stages never change it.

``RELATIONS`` is the closed list of ``entity_relations.relation``. A symmetric relation (``SYMMETRIC``) is stored
in both directions, so every read is a prefix scan of one index.
"""

from __future__ import annotations

from dataclasses import dataclass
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
class StageResult:
    """What a stage's diff did: rows written (new or changed), rows deleted, rows left as they were."""

    written: int
    deleted: int
    unchanged: int
