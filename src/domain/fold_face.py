"""The face fold: a face's claims and machine edges, as its ``face_state``.

Pure. A live ``face_confirmed`` gives ``confirmed`` and its person, at the end of the person's
merge chain; a live ``face_rejected`` removes that person from the face's candidates for good; else
the best edge of the analyser ``face_grouping`` gives ``assigned`` and of ``face_review``
``suggested``. Any other analyser (a prototype included) assigns nothing; else ``unassigned``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.domain.claim_kinds import ClaimKind
from src.domain.claim_layers import deciding, split_claims
from src.domain.fold_gallery_state import FaceStateRow


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.domain.claims import Claim
    from src.domain.fold_gallery_state import EdgeView, FaceRef

GROUPING, REVIEW = 'face_grouping', 'face_review'
"""The two analysers whose edges place a face: an assignment and a suggestion."""
CONFIRMED, ASSIGNED, SUGGESTED = 'confirmed', 'assigned', 'suggested'
HUMAN_SOURCE = 'human'
_STATE_OF = {GROUPING: ASSIGNED, REVIEW: SUGGESTED}
_DECISIONS = (ClaimKind.FACE_CONFIRMED, ClaimKind.FACE_REJECTED)


def chain_end(person: int, merged: Mapping[int, int]) -> int:
    """The live end of a person's merge chain (``merged``: a person to the one it was merged
    into); a cycle stops where it closes."""
    seen = {person}
    while person in merged and merged[person] not in seen:
        person = merged[person]
        seen.add(person)
    return person


@dataclass(frozen=True)
class FaceDecisions:
    """A person's live decisions on one face, at merge-chain ends: the confirmed person, if any,
    and the persons the face was rejected from (a later confirm of a person lifts its reject)."""

    confirmed: int | None
    rejected: frozenset[int]


def face_decisions(claims: Sequence[Claim], merged: Mapping[int, int]) -> FaceDecisions:
    """The decisions of a face's claims (withdraws included): per person, at its chain end, the
    newest live confirm or reject decides. The one rule the fold and the people service read."""
    newest: dict[int, Claim] = {}
    for claim in split_claims(claims).live:
        person = claim.subject.entity_key
        if claim.kind in _DECISIONS and person is not None:
            end = chain_end(person, merged)
            current = newest.get(end)
            if current is None or claim.order > current.order:
                newest[end] = claim
    confirmed = deciding(c for c in newest.values() if c.kind is ClaimKind.FACE_CONFIRMED)
    person = None
    if confirmed is not None and confirmed.subject.entity_key is not None:
        person = chain_end(confirmed.subject.entity_key, merged)
    rejected = frozenset(p for p, c in newest.items() if c.kind is ClaimKind.FACE_REJECTED)
    return FaceDecisions(person, rejected)


def fold_face(
    face: FaceRef, claims: Sequence[Claim], edges: Sequence[EdgeView], merged: Mapping[int, int]
) -> FaceStateRow:
    """The ``face_state`` values of one face from its claims (withdraws included, as
    :func:`src.db.repos.claims.load_face_claims` loads them), its edges with their analyser names
    and ``merged`` (a merged person's key to the key it was merged into)."""
    del face  # the claims and edges are the face's already; the reference names it to the reader
    decisions = face_decisions(claims, merged)
    if decisions.confirmed is not None:
        return FaceStateRow(CONFIRMED, decisions.confirmed, assign_source=HUMAN_SOURCE)
    for analyser in (GROUPING, REVIEW):
        candidates = [
            e
            for e in edges
            if e.analyser_name == analyser
            and chain_end(e.entity_key, merged) not in decisions.rejected
        ]
        if candidates:
            best = max(candidates, key=lambda e: (e.weight or 0.0, -e.entity_key))
            return FaceStateRow(
                _STATE_OF[analyser], chain_end(best.entity_key, merged), best.weight, analyser
            )
    return FaceStateRow()
