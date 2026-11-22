"""The face fold: a person's confirm beats every edge, a reject is for good, two analysers place a face.

``face_grouping`` edges assign, ``face_review`` edges suggest; any other analyser (a prototype) assigns
nothing. A person merged into another is followed to the end of the chain.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from src.domain import claim_builders_face as b
from src.domain.claim_builders import withdraw_claim
from src.domain.claims import Claim, ClaimDraft, commit
from src.domain.fold_face import fold_face
from src.domain.fold_gallery_state import EdgeView, FaceRef, FaceStateRow


OP = str(uuid.UUID('00000000-0000-4000-8000-0000000000aa'))
T0 = datetime(2026, 1, 1, tzinfo=UTC)
FACE = FaceRef('cd' * 16, photo_key=7)
ANA, BEA, CAL = 3, 4, 5


def _id(key: int) -> uuid.UUID:
    return uuid.UUID(int=key)


class History:
    def __init__(self) -> None:
        self.claims: list[Claim] = []

    def add(self, draft: ClaimDraft) -> int:
        n = len(self.claims) + 1
        self.claims.append(commit(draft, claim_id=n, at=T0 + timedelta(minutes=n)))
        return n

    def confirm(self, person: int) -> int:
        return self.add(
            b.face_confirmed(FACE, person_key=person, person_entity_id=_id(person), op_id=OP)
        )

    def reject(self, person: int) -> int:
        return self.add(
            b.face_rejected(FACE, person_key=person, person_entity_id=_id(person), op_id=OP)
        )

    def withdraw(self, claim_id: int) -> None:
        self.add(withdraw_claim(claim_id, op_id=OP))


GROUP_BEA = EdgeView(BEA, 'face_grouping', 0.8)
REVIEW_CAL = EdgeView(CAL, 'face_review', 0.5)


def test_a_new_face_with_nothing_is_unassigned() -> None:
    assert fold_face(FACE, [], [], {}) == FaceStateRow('unassigned')


def test_the_two_analysers_map_to_assigned_and_suggested_and_grouping_comes_first() -> None:
    assert fold_face(FACE, [], [REVIEW_CAL], {}) == FaceStateRow(
        'suggested', CAL, 0.5, 'face_review'
    )
    assert fold_face(FACE, [], [REVIEW_CAL, GROUP_BEA], {}) == FaceStateRow(
        'assigned', BEA, 0.8, 'face_grouping'
    )
    best = fold_face(FACE, [], [GROUP_BEA, EdgeView(ANA, 'face_grouping', 0.9)], {})
    assert best.person_entity_key == ANA


def test_a_prototype_edge_assigns_nothing() -> None:
    assert (
        fold_face(FACE, [], [EdgeView(ANA, 'face_prototype', 1.0)], {}).person_state == 'unassigned'
    )


def test_a_confirm_beats_every_edge_and_its_withdraw_brings_the_edge_back() -> None:
    h = History()
    confirm = h.confirm(ANA)
    assert fold_face(FACE, h.claims, [GROUP_BEA], {}) == FaceStateRow(
        'confirmed', ANA, None, 'human'
    )
    h.withdraw(confirm)
    assert fold_face(FACE, h.claims, [GROUP_BEA], {}).person_state == 'assigned'


def test_a_reject_removes_that_person_from_the_candidates_for_good() -> None:
    h = History()
    h.reject(BEA)
    row = fold_face(FACE, h.claims, [GROUP_BEA, REVIEW_CAL], {})
    assert (row.person_state, row.person_entity_key) == ('suggested', CAL)
    h.reject(CAL)
    assert fold_face(FACE, h.claims, [GROUP_BEA, REVIEW_CAL], {}).person_state == 'unassigned'


def test_the_newest_decision_about_a_person_wins() -> None:
    h = History()
    h.confirm(ANA)
    h.reject(ANA)
    assert fold_face(FACE, h.claims, [], {}).person_state == 'unassigned'
    h.confirm(BEA)
    assert fold_face(FACE, h.claims, [], {}).person_entity_key == BEA


def test_a_confirm_of_a_merged_person_lands_on_the_end_of_the_chain() -> None:
    h = History()
    h.confirm(ANA)
    merged = {ANA: BEA, BEA: CAL}
    assert fold_face(FACE, h.claims, [], merged).person_entity_key == CAL
    edge_row = fold_face(FACE, [], [EdgeView(ANA, 'face_grouping', 0.7)], merged)
    assert edge_row.person_entity_key == CAL
    rejected = History()
    rejected.reject(CAL)
    assert fold_face(
        FACE, rejected.claims, [EdgeView(ANA, 'face_grouping', 0.7)], merged
    ).person_state == ('unassigned')
