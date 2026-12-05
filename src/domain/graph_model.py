"""The fixed vocabulary of the memories knowledge graph (``docs/design/photo_library/knowledge_graph_plan.md``).

The graph is derived data: typed entity-to-entity edges (``entity_relations``) written by the build stages, each row
with the analyser that made it. Every stage and every reader names relations, bases and place kinds from here, so a
name is spelt once. This module is pure (standard library only) and later stages never change it.

``RELATIONS`` is the closed list of ``entity_relations.relation``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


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
BASES: Final = ('located', 'estimated', 'timezone', 'inferred', 'setting')
"""How a place or home fact was known."""
PLACE_KINDS: Final = ('locality', 'admin1', 'country', 'home', 'work', 'frequent')
AWAY_EVIDENCE: Final = ('located', 'estimated', 'timezone')
"""Why an event counts as away (``event_details.away_evidence``); null when it is not away."""


@dataclass(frozen=True)
class StageResult:
    """What a stage's diff did: rows written (new or changed), rows deleted, rows left as they were."""

    written: int
    deleted: int
    unchanged: int
