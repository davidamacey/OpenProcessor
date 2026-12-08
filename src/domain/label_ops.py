"""The pure rules of a label operation: its id, its kinds, and the per-item outcome an undo reports.

An operation is one act of a person (or of the label loop on a person's behalf) that wrote claims
or machine opinions carrying its id. Undoing it withdraws every live claim it made (15a section
3.5); the outcome of an item says what the person will see, and is decided from the item's own
claims. Imports only ``src.domain`` and ``src.utils``.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import TYPE_CHECKING, Literal

from src.domain.claim_kinds import KINDS, ClaimKind, Layer


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.claims import Claim

LabelOpKind = Literal[
    'label',
    'move',
    'assist_loop_propagate',
    'assist_loop_review',
    'adopt_detector',
    'accept_machine',
    'exclude',
    'unexclude',
]
"""The kinds the label-history list serves: a person's bulk labelling acts (class decisions, and
leaving items out or putting them back). The other kinds of ``label_operations.kind`` group the
claims of a single act and are never listed."""

FLAG_ACT_KINDS: frozenset[str] = frozenset({'exclude', 'unexclude'})
"""The kinds that decide no class: no item's class is decided by them, so the history counts the
items they wrote that were not undone instead."""

LABEL_OP_ID_RE = re.compile(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}')
"""A label operation id is the lowercase uuid of its ``label_operations`` row; matched with
``fullmatch`` before any query is built from an id."""


class UndoOutcome(StrEnum):
    """What an undo does for one item, first matching rule wins (15a section 3.5)."""

    RESTORED = 'restored'
    ALREADY_UNDONE = 'already_undone'
    KEPT_CHANGED = 'kept_changed'
    KEPT_HOLDOUT = 'kept_holdout'
    KEPT_STALE_CLASS = 'kept_stale_class'


_FLAG_PAIRS: tuple[frozenset[ClaimKind], ...] = (
    frozenset({ClaimKind.EXCLUDED, ClaimKind.RESTORED}),
    frozenset({ClaimKind.REVIEW_DISMISSED, ClaimKind.REVIEW_RESTORED}),
)


def competing_kinds(kind: ClaimKind) -> frozenset[ClaimKind]:
    """The kinds that decide the same thing as ``kind``: a newer one of them replaces it.

    A layer is too coarse for the flags (a dismissal and an exclusion do not compete), so the flag
    layer is split into the pairs that undo one another and each other kind alone."""
    layer = KINDS[kind].layer
    if layer is Layer.FLAG:
        return next((pair for pair in _FLAG_PAIRS if kind in pair), frozenset({kind}))
    return frozenset(k for k, info in KINDS.items() if info.layer is layer)


def _live(claims: Sequence[Claim]) -> list[Claim]:
    withdrawn = {c.withdraws_claim_id for c in claims if c.kind is ClaimKind.WITHDRAW}
    return [c for c in claims if c.kind is not ClaimKind.WITHDRAW and c.claim_id not in withdrawn]


def live_claims_of(claims: Sequence[Claim], op_id: str) -> list[Claim]:
    """The operation's claims on the item that no withdraw names yet, oldest first."""
    return [c for c in _live(claims) if c.op_id == op_id]


def live_claims_beside(claims: Sequence[Claim], op_id: str) -> list[Claim]:
    """The live claims on the item that belong to another operation (or to none)."""
    return [c for c in _live(claims) if c.op_id != op_id]


def undo_outcome(claims: Sequence[Claim], op_id: str, *, unresolved_without: bool) -> UndoOutcome:
    """What an undo of ``op_id`` does for the item whose every claim (withdraws included) is
    ``claims``. ``unresolved_without`` says the item's fold without the operation's claims gives a
    class that no longer resolves (renamed away or deleted)."""
    mine = live_claims_of(claims, op_id)
    if not mine:
        return UndoOutcome.ALREADY_UNDONE
    others = [c for c in _live(claims) if c.op_id != op_id]
    class_claims = [c for c in mine if KINDS[c.kind].layer is Layer.CLASS]
    if class_claims and any(
        c.kind is ClaimKind.HOLDOUT_FROZEN and c.claim_id > class_claims[0].claim_id for c in others
    ):
        return UndoOutcome.KEPT_HOLDOUT
    for claim in mine:
        competing = competing_kinds(claim.kind)
        if any(
            o.kind in competing
            and o.kind is not ClaimKind.HOLDOUT_FROZEN
            and o.claim_id > claim.claim_id
            and o.rank >= claim.rank
            for o in others
        ):
            return UndoOutcome.KEPT_CHANGED
    if class_claims and unresolved_without:
        return UndoOutcome.KEPT_STALE_CLASS
    return UndoOutcome.RESTORED


def opinion_undo_outcome(claims: Sequence[Claim]) -> UndoOutcome:
    """What undoing an operation of machine opinion rows (adoption, a loop's propagation) does for
    the item whose every claim (withdraws included) is ``claims``.

    The opinion rows are always deleted. A live class decision of a person or an import outranks
    every opinion, so the item keeps the class it has: ``KEPT_CHANGED``, or ``KEPT_HOLDOUT`` when a
    holdout freeze pinned it (a freeze is a class-layer claim and is checked first)."""
    class_claims = [c for c in _live(claims) if KINDS[c.kind].layer is Layer.CLASS]
    if any(c.kind is ClaimKind.HOLDOUT_FROZEN for c in class_claims):
        return UndoOutcome.KEPT_HOLDOUT
    return UndoOutcome.KEPT_CHANGED if class_claims else UndoOutcome.RESTORED


__all__ = [
    'FLAG_ACT_KINDS',
    'LABEL_OP_ID_RE',
    'LabelOpKind',
    'UndoOutcome',
    'competing_kinds',
    'live_claims_beside',
    'live_claims_of',
    'opinion_undo_outcome',
    'undo_outcome',
]
