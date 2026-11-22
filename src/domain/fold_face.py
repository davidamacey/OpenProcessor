"""The face fold: a face's claims and machine edges, as its ``face_state``.

Pure. A live ``face_confirmed`` gives ``confirmed`` and its person, at the end of the person's
merge chain; a live ``face_rejected`` removes that person from the face's candidates for good; else
the best edge of the analyser ``face_grouping`` gives ``assigned`` and of ``face_review``
``suggested``. Any other analyser (a prototype included) assigns nothing; else ``unassigned``.
"""

from __future__ import annotations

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


def _end(person: int, merged: Mapping[int, int]) -> int:
    seen = {person}
    while person in merged and merged[person] not in seen:
        person = merged[person]
        seen.add(person)
    return person


def fold_face(
    face: FaceRef, claims: Sequence[Claim], edges: Sequence[EdgeView], merged: Mapping[int, int]
) -> FaceStateRow:
    """The ``face_state`` values of one face from its claims (withdraws included, as
    :func:`src.db.repos.claims.load_face_claims` loads them), its edges with their analyser names
    and ``merged`` (a merged person's key to the key it was merged into)."""
    del face  # the claims and edges are the face's already; the reference names it to the reader
    newest: dict[int, Claim] = {}
    for claim in split_claims(claims).live:
        person = claim.subject.entity_key
        if claim.kind in _DECISIONS and person is not None:
            end = _end(person, merged)
            current = newest.get(end)
            if current is None or claim.order > current.order:
                newest[end] = claim
    confirmed = deciding(c for c in newest.values() if c.kind is ClaimKind.FACE_CONFIRMED)
    if confirmed is not None and confirmed.subject.entity_key is not None:
        person = _end(confirmed.subject.entity_key, merged)
        return FaceStateRow(CONFIRMED, person, assign_source=HUMAN_SOURCE)
    rejected = {p for p, c in newest.items() if c.kind is ClaimKind.FACE_REJECTED}
    for analyser in (GROUPING, REVIEW):
        candidates = [
            e
            for e in edges
            if e.analyser_name == analyser and _end(e.entity_key, merged) not in rejected
        ]
        if candidates:
            best = max(candidates, key=lambda e: (e.weight or 0.0, -e.entity_key))
            return FaceStateRow(
                _STATE_OF[analyser], _end(best.entity_key, merged), best.weight, analyser
            )
    return FaceStateRow()
