"""The folds of chapter 5's exclusion claims and memory timelines.

Pure. A person's ``exclusion_forced`` / ``exclusion_released`` claim on a photo names a rule by its wire id;
per (photo, rule) the deciding live claim (:func:`~src.domain.claim_layers.deciding`) gives the
``photo_exclusions`` decision, and a withdrawn claim does not count. A claim of a rule the writer found no
key for is ignored; the lookup runs at fold time, so a rule created again with the same ``rule_id`` (the undo of
a rule delete) resolves on the next fold of the photo. A memory's ``memory_timeline_set`` claims fold to the newest live
timeline with its ``revision``: the number of the entity's timeline claims plus the withdraws naming them, so
it only grows and a rebuild reproduces it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.domain.claim_kinds import ClaimKind
from src.domain.claim_layers import deciding, split_claims
from src.domain.claim_payloads import ExclusionDecision, MemoryTimelineSet


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Mapping, Sequence

    from src.domain.claims import Claim

FORCED, RELEASED = 'forced', 'released'
"""``photo_exclusions.decision`` values."""
EXCLUSION_KINDS = frozenset({ClaimKind.EXCLUSION_FORCED, ClaimKind.EXCLUSION_RELEASED})


@dataclass(frozen=True)
class MemoryTimelineRow:
    """One ``memory_timelines`` row's values; the writer keys it by the entity it folded."""

    timeline: dict[str, Any]
    revision: int


def _decisions(claims: Iterable[Claim]) -> dict[uuid.UUID, list[Claim]]:
    """The live exclusion claims of a photo, per rule wire id."""
    found: dict[uuid.UUID, list[Claim]] = {}
    for c in split_claims(claims).live:
        if c.kind in EXCLUSION_KINDS and isinstance(c.payload, ExclusionDecision):
            found.setdefault(c.payload.rule_id, []).append(c)
    return found


def exclusion_rule_ids(claims: Iterable[Claim]) -> set[uuid.UUID]:
    """The wire ids of the rules the live exclusion claims name: what the writer resolves to keys."""
    return set(_decisions(claims))


def fold_exclusions(claims: Sequence[Claim], rule_keys: Mapping[uuid.UUID, int]) -> dict[int, str]:
    """The ``photo_exclusions`` decisions of one photo, ``rule_key`` to ``forced`` or ``released``, from
    its claims (withdraws included, as :func:`src.db.repos.claims.load_photo_claims` loads them) and the
    keys of the rules that exist (``rule_keys``, by wire id)."""
    decided: dict[int, str] = {}
    for rule_id, group in _decisions(claims).items():
        newest = deciding(group)
        if newest is not None and rule_id in rule_keys:
            decided[rule_keys[rule_id]] = (
                FORCED if newest.kind is ClaimKind.EXCLUSION_FORCED else RELEASED
            )
    return decided


def fold_memory_timeline(claims: Sequence[Claim]) -> MemoryTimelineRow | None:
    """The person's timeline of a memory from its claims (withdraws included): the newest live
    ``memory_timeline_set``, else ``None`` (no row). ``revision`` counts the timeline claims and the
    withdraws naming them."""
    split = split_claims(claims)
    ids = {c.claim_id for c in claims if c.kind is ClaimKind.MEMORY_TIMELINE_SET}
    revision = len(ids) + sum(1 for c in claims if c.withdraws_claim_id in ids)
    newest = deciding(c for c in split.live if c.kind is ClaimKind.MEMORY_TIMELINE_SET)
    if newest is None or not isinstance(newest.payload, MemoryTimelineSet):
        return None
    return MemoryTimelineRow(newest.payload.timeline, revision)
