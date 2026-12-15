"""A region re-run keeps the ids of boxes that are still there (15a section 7, T3).

The planner is pure: it is given the stored machine boxes, what claims name and the new boxes, and
returns one id per new box. The database part (``replace_region_boxes``) is covered by
``tests/db/test_region_writes.py``.
"""

from __future__ import annotations

from datetime import UTC, datetime

from src.db.repos.region_results import claimed_boxes, plan_box_ids
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import BoxCreated, BoxMoved, Empty, Payload
from src.domain.claims import ClaimDraft, Subject, commit
from src.domain.region_boxes import box_seq_floor
from tests._fake_args import fake_as


WHOLE = (0.0, 0.0, 1.0, 1.0)
LEFT = (0.0, 0.0, 0.5, 0.5)
RIGHT = (0.5, 0.5, 1.0, 1.0)


def _claim(claim_id: int, kind: ClaimKind, payload: object, box_id: str, bbox):
    draft = ClaimDraft(
        ActorKind.HUMAN,
        'person',
        None,
        kind,
        Subject(SubjectKind.BOX, photo_key=1, crop_id='c', box_id=box_id, bbox=bbox, frame=0),
        fake_as(Payload, payload),
    )
    return commit(draft, claim_id=claim_id, at=datetime(2026, 1, 1, tzinfo=UTC))


def test_a_box_that_is_still_there_keeps_its_id() -> None:
    plan = plan_box_ids({'b1': LEFT, 'b2': RIGHT}, {}, [RIGHT, LEFT], box_seq=2)
    assert plan.ids == ('b2', 'b1')
    assert plan.stale == ()
    assert plan.box_seq == 2


def test_a_new_box_gets_the_next_id_and_a_vanished_one_is_stale() -> None:
    plan = plan_box_ids({'b1': LEFT}, {}, [RIGHT], box_seq=5)
    assert plan.ids == ('b6',)
    assert plan.stale == ('b1',)
    assert plan.box_seq == 6


def test_a_split_keeps_the_claimed_box_id() -> None:
    claimed = {'b1': [WHOLE, None]}
    two = [(0.0, 0.0, 1.0, 0.95), (0.0, 0.7, 1.0, 1.0)]
    plan = plan_box_ids({'b1': WHOLE}, claimed, two, box_seq=1)
    assert plan.ids[0] == 'b1'
    assert plan.ids[1] == 'b2'
    assert len(set(plan.ids)) == 2


def test_a_claimed_id_whose_machine_row_is_gone_is_kept_when_the_box_comes_back() -> None:
    plan = plan_box_ids({}, {'b3': [LEFT, None]}, [LEFT], box_seq=3)
    assert plan.ids == ('b3',)


def test_an_imported_id_is_never_minted_again() -> None:
    plan = plan_box_ids({}, {}, [LEFT], box_seq=0, taken=['b4'])
    assert plan.ids == ('b5',)


def test_a_claim_on_an_imported_box_does_not_give_its_id_to_a_machine_box() -> None:
    """A person accepted an import's suggestion: the claim names the import's id and the box. A
    detector box at the same place is a new box, never the id of the import's row, which the
    region write would overwrite (the import's stored box must stay what the person accepted)."""
    plan = plan_box_ids({}, {'b1': [LEFT, None]}, [LEFT], box_seq=1, taken=['b1'])
    assert plan.ids == ('b2',)
    assert plan.box_seq == 2


def test_claimed_boxes_lists_machine_boxes_only_and_skips_withdrawn_claims() -> None:
    moved = _claim(
        1,
        ClaimKind.BOX_MOVED,
        BoxMoved(item_bbox=WHOLE, bbox=RIGHT, region_seq=0),
        'b1',
        LEFT,
    )
    made = _claim(
        2,
        ClaimKind.BOX_CREATED,
        BoxCreated(item_bbox=WHOLE, bbox=LEFT, state='accepted', region_seq=0),
        'b2',
        LEFT,
    )
    assert claimed_boxes([moved, made]) == {'b1': [LEFT, RIGHT]}


def test_a_box_a_person_made_is_never_reused_by_a_machine_box() -> None:
    # A person's edit does not write items.box_seq: the floor reads every box id of the claim log.
    made = _claim(
        1,
        ClaimKind.BOX_CREATED,
        BoxCreated(item_bbox=WHOLE, bbox=LEFT, state='accepted', region_seq=0),
        'b1',
        LEFT,
    )
    floor = box_seq_floor(0, [made])
    plan = plan_box_ids({}, claimed_boxes([made]), [RIGHT], box_seq=floor)
    assert floor == 1
    assert plan.ids == ('b2',)


def test_the_floor_counts_a_withdrawn_box_and_keeps_the_item_sequence() -> None:
    made = _claim(
        3,
        ClaimKind.BOX_CREATED,
        BoxCreated(item_bbox=WHOLE, bbox=LEFT, state='accepted', region_seq=0),
        'b9',
        LEFT,
    )
    withdraw = commit(
        ClaimDraft(
            ActorKind.HUMAN,
            'person',
            None,
            ClaimKind.WITHDRAW,
            Subject(SubjectKind.CLAIM),
            Empty(),
            withdraws_claim_id=3,
        ),
        claim_id=4,
        at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert box_seq_floor(2, [made, withdraw]) == 9
    assert box_seq_floor(12, [made, withdraw]) == 12
