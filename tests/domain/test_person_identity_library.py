"""The library's people rules of src/domain/person_identity.py against run R1's note."""

from __future__ import annotations

import random
import re
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.config.faces import FACE_SPACE_ENCODER
from src.db.repos.analysers import FACE_GROUPING_PARAMS
from src.domain import claim_builders_face as b, person_identity as pid
from src.domain.claim_builders import withdraw_claim
from src.domain.claims import Claim, commit
from src.domain.fold_face import chain_end, fold_face
from src.domain.fold_gallery_state import EdgeView, FaceRef


NOTE = Path(__file__).resolve().parents[2] / 'docs' / 'research' / 'face_identity_eval.md'


def test_the_constants_are_the_numbers_of_the_r1_note():
    note = NOTE.read_text(encoding='utf-8')
    decision = note[note.index('## Decision (against the bar)') :]
    assert '`arcface_w600k_r50`, 0.45 / 0.30, and a reference-face limit of 10' in re.sub(
        r'\s+', ' ', decision
    )
    assert 'detector score at least 0.7, longest box side at least 40 px' in re.sub(
        r'\s+', ' ', note
    )
    assert pid.FACE_MODEL == 'arcface_w600k_r50'
    assert (pid.AUTO_COSINE, pid.REVIEW_COSINE, pid.GROUPING_FLOOR) == (0.45, 0.30, 0.45)
    assert pid.REFERENCE_FACE_LIMIT == 10
    assert pid.MIN_PERSON_FACES == 3
    assert (pid.GATE_MIN_DET_SCORE, pid.GATE_MIN_SIDE_PX) == (0.7, 40)


def test_the_constants_match_the_grouping_analyser_identity_g0b_registers():
    assert FACE_SPACE_ENCODER[0] == pid.FACE_MODEL
    assert FACE_GROUPING_PARAMS == {
        'auto_cosine': pid.AUTO_COSINE,
        'review_cosine': pid.REVIEW_COSINE,
        'person_merge_cosine': pid.PERSON_MERGE_COSINE,
    }


def test_the_centroid_floor_is_the_number_of_the_notes_follow_up():
    note = re.sub(r'\s+', ' ', NOTE.read_text(encoding='utf-8'))
    follow_up = note[note.index('## Follow-up: a centroid pass over the persons') :]
    assert 'The floor is 0.50' in follow_up
    assert pid.PERSON_MERGE_COSINE == 0.50


@pytest.mark.parametrize(
    ('score', 'side', 'passes'),
    [
        (0.7, 40, True),
        (0.95, 300, True),
        (0.6999, 40, False),
        (0.7, 39, False),
        (0.99, None, False),
    ],
)
def test_the_gate_is_score_at_least_07_and_side_at_least_40(score, side, passes):
    assert pid.passes_gate(score, side) is passes


@pytest.mark.parametrize(
    ('score', 'expected'),
    [
        (0.45, 'accept'),
        (0.9, 'accept'),
        (0.4499, 'review'),
        (0.30, 'review'),
        (0.2999, 'none'),
        (-0.2, 'none'),
    ],
)
def test_band_edges_at_030_and_045_with_no_margin_band(score, expected):
    assert pid.band(score) == expected


def test_an_anchored_group_is_its_anchors_person_whatever_the_overlap():
    groups = {0: [1, 2, 3, 4], 1: [5, 6, 7]}
    previous = {1: 100, 2: 100, 3: 100, 4: 100, 5: 200}
    keys = pid.stable_person_keys(groups, previous, anchors={5: 100})
    assert keys == {0: None, 1: 100}


def test_two_persons_anchored_in_one_group_is_refused():
    with pytest.raises(ValueError, match='two persons'):
        pid.stable_person_keys({0: [1, 2]}, {}, anchors={1: 10, 2: 11})


def test_jaccard_one_half_keeps_the_key():
    # group {1,2,3,4}, previous person {3,4,5,6}: overlap 2, union 6 -> 1/3 (mints);
    # group {1,2,3}, previous {2,3,4}: overlap 2, union 4 -> exactly 1/2 (keeps)
    assert pid.stable_person_keys({0: [1, 2, 3]}, {2: 9, 3: 9, 4: 9}, {}) == {0: 9}
    assert pid.stable_person_keys({0: [1, 2, 3, 4]}, {3: 9, 4: 9, 5: 9, 6: 9}, {}) == {0: None}


def test_jaccard_049_mints_a_new_person():
    # overlap 49 of union 100: group of 50 with 49 previous members, person of 98
    group = list(range(50))
    previous = dict.fromkeys(range(1, 99), 7)
    assert pid.stable_person_keys({0: group}, previous, {}) == {0: None}
    previous = dict.fromkeys(range(1, 97), 7)  # overlap 49, union 97 -> 0.505
    assert pid.stable_person_keys({0: group}, previous, {}) == {0: 7}


def test_the_largest_overlap_claims_a_key_first_and_a_key_is_taken_once():
    previous = dict.fromkeys(range(1, 7), 5)
    groups = {0: [1, 2, 3, 4, 5], 1: [6]}
    assert pid.stable_person_keys(groups, previous, {}) == {0: 5, 1: None}


def test_a_key_an_anchor_holds_is_never_taken_by_overlap():
    previous = dict.fromkeys(range(1, 5), 5)
    groups = {0: [1, 2, 3, 4], 1: [9]}
    assert pid.stable_person_keys(groups, previous, {9: 5}) == {0: None, 1: 5}


def test_group_members_lists_rows_by_label():
    assert pid.group_members([2, 0, 2, 1]) == {2: [0, 2], 0: [1], 1: [3]}


# --- the refusals the people service reads are the fold's -------------------------------------------

_OP = str(uuid.UUID('00000000-0000-4000-8000-0000000000bb'))
_FACE = FaceRef('ab' * 16, photo_key=9)
_PEOPLE = (3, 4, 5, 6)


def _random_history(rng: random.Random) -> tuple[list[Claim], dict[int, int]]:
    """Confirms, rejects and withdraws of random persons, and random merges (no cycle)."""
    claims: list[Claim] = []
    for n in range(1, rng.randint(1, 9) + 1):
        person = rng.choice(_PEOPLE)
        roll = rng.random()
        if roll < 0.2 and claims:
            draft = withdraw_claim(rng.randint(1, len(claims)), op_id=_OP)
        else:
            build = b.face_confirmed if roll < 0.55 else b.face_rejected
            draft = build(
                _FACE, person_key=person, person_entity_id=uuid.UUID(int=person), op_id=_OP
            )
        claims.append(
            commit(draft, claim_id=n, at=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=n))
        )
    merged = {p: q for p in _PEOPLE for q in _PEOPLE if p < q and rng.random() < 0.15}
    merged = {p: max(q for q in _PEOPLE if (p, q) in merged.items()) for p in merged}
    return claims, merged


def test_the_refused_persons_are_the_persons_the_fold_will_not_place_the_face_in() -> None:
    rng = random.Random(22)
    for _ in range(2000):
        claims, merged = _random_history(rng)
        refused = pid.refused_persons(claims, merged)
        state = fold_face(_FACE, claims, [], merged)
        if state.person_state == 'confirmed':
            assert state.person_entity_key not in refused, (claims, merged)
            continue
        not_placed = {
            chain_end(p, merged)
            for p in _PEOPLE
            if fold_face(_FACE, claims, [EdgeView(p, 'face_grouping', 0.9)], merged).person_state
            == 'unassigned'
        }
        assert refused == not_placed, (claims, merged)
