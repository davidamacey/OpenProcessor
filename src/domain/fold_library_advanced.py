"""The fold of chapter 5's exclusion claims: a person's decision per photo and rule.

Pure. A person's ``exclusion_forced`` / ``exclusion_released`` claim on a photo names a rule by its wire id;
per (photo, rule) the deciding live claim (:func:`~src.domain.claim_layers.deciding`) gives the
``photo_exclusions`` decision, and a withdrawn claim does not count. A claim of a rule the writer found no
key for is ignored; the lookup runs at fold time, so a rule created again with the same ``rule_id`` (the undo of
a rule delete) resolves on the next fold of the photo.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain.claim_kinds import ClaimKind
from src.domain.claim_layers import deciding, split_claims
from src.domain.claim_payloads import ExclusionDecision


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Mapping, Sequence

    from src.domain.claims import Claim

FORCED, RELEASED = 'forced', 'released'
"""``photo_exclusions.decision`` values."""
EXCLUSION_KINDS = frozenset({ClaimKind.EXCLUSION_FORCED, ClaimKind.EXCLUSION_RELEASED})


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
