"""Which operation a region step-back takes (``newest_region_write``): a move that dropped boxes is
not a region write, and nothing older behind it is stepped back instead."""

from __future__ import annotations

import itertools
from datetime import UTC, datetime
from typing import Any

from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import BoxCreated, BoxDeleted, GeometrySet
from src.domain.claims import Claim, Subject
from src.services.curation.label_undo import REGION_CLAIM_KINDS, newest_region_write


ITEM_BOX = (0.1, 0.1, 0.5, 0.5)
_IDS = itertools.count(1)
_ITEM = Subject(SubjectKind.ITEM, photo_key=1, crop_id='a' * 32, bbox=ITEM_BOX, frame=0)
_BOX = Subject(SubjectKind.BOX, photo_key=1, crop_id='a' * 32, box_id='b1', bbox=ITEM_BOX, frame=0)


def _claim(kind: ClaimKind, payload: Any, subject: Subject, op: str) -> Claim:
    return Claim(
        next(_IDS),
        datetime(2026, 3, 1, tzinfo=UTC),
        ActorKind.HUMAN,
        'api',
        op,
        kind,
        subject,
        payload,
        None,
    )


def _box_created(op: str) -> Claim:
    payload = BoxCreated(
        item_bbox=ITEM_BOX, bbox=(0.2, 0.2, 0.4, 0.4), state='accepted', region_seq=1
    )
    return _claim(ClaimKind.BOX_CREATED, payload, _BOX, op)


def _move_dropping_a_box(op: str) -> list[Claim]:
    return [
        _claim(ClaimKind.GEOMETRY_SET, GeometrySet(bbox=(0.2, 0.2, 0.6, 0.6)), _ITEM, op),
        _claim(ClaimKind.BOX_DELETED, BoxDeleted(item_bbox=ITEM_BOX, region_seq=1), _BOX, op),
    ]


def test_a_region_write_is_the_newest_operation_with_box_claims() -> None:
    claims = [_box_created('edit-1')]
    found = newest_region_write(claims, REGION_CLAIM_KINDS)
    assert found is not None
    assert found[0] == 'edit-1'


def test_a_move_that_dropped_boxes_is_not_withdrawn_by_a_region_undo() -> None:
    claims = [_box_created('edit-1'), *_move_dropping_a_box('move-1')]
    assert newest_region_write(claims, REGION_CLAIM_KINDS) is None


def test_the_region_edit_before_a_move_is_not_stepped_back_behind_the_move() -> None:
    claims = [*_move_dropping_a_box('move-1'), _box_created('edit-2')]
    found = newest_region_write(claims, REGION_CLAIM_KINDS)
    assert found is not None
    assert found[0] == 'edit-2'
