"""The subject of a gallery claim: which fields each kind needs, allows and refuses, and its row.

A photo claim names only its photo; a media claim exactly one of a photo and a video (the check
``media_subject``); an entity claim its entity and, for a member or a cover, the photo; a face claim its
face and photo and the person it names. The operation key follows ``uq_claims_op_subject`` column by
column, and a row round-trips the three new columns.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.db.models.claims import Claim as ClaimRow
from src.db.repos.claim_rows import CLAIM_COLUMNS, claim_from_row, draft_row
from src.domain import claim_builders_entity as entity, claim_builders_face as face
from src.domain.claim_builders import withdraw_claim
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import Empty, FlagSet, TextSet
from src.domain.claims import (
    ClaimDraft,
    ClaimError,
    Subject,
    commit,
    operation_key,
    without_replays,
)
from src.domain.fold_gallery_state import FaceRef


if TYPE_CHECKING:
    from sqlalchemy import Table

PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')
OP = str(uuid.UUID('00000000-0000-4000-8000-0000000000aa'))
IMAGE = 'ab' * 16
FACE_ID = 'cd' * 16
PERSON = uuid.UUID('00000000-0000-4000-8000-000000000123')
T0 = datetime(2026, 1, 1, tzinfo=UTC)
BOX = (0.1, 0.1, 0.5, 0.5)

EXTRA: dict[str, Any] = {
    'photo_key': 5,
    'crop_id': 'ef' * 16,
    'box_id': 'b1',
    'bbox': BOX,
    'machine_bbox': BOX,
    'frame': 1,
    'pair_id': '12' * 16,
    'video_key': 9,
    'entity_key': 3,
    'face_id': FACE_ID,
}
# INTERFACE 3.1 and the card's subject table: kind -> (required, allowed besides)
RULES: dict[SubjectKind, tuple[dict[str, Any], set[str]]] = {
    SubjectKind.PHOTO: ({'photo_key': 5}, set()),
    SubjectKind.ENTITY: ({'entity_key': 3}, {'photo_key'}),
    SubjectKind.FACE: ({'face_id': FACE_ID, 'photo_key': 5}, {'entity_key'}),
}


@pytest.mark.parametrize('kind', sorted(RULES))
def test_a_gallery_subject_needs_its_fields(kind: SubjectKind) -> None:
    required, _allowed = RULES[kind]
    Subject(kind, **required)
    for name in required:
        with pytest.raises(ClaimError, match='needs'):
            Subject(kind, **{k: v for k, v in required.items() if k != name})


@pytest.mark.parametrize(
    ('kind', 'field'),
    [(k, f) for k, (req, allowed) in sorted(RULES.items()) for f in EXTRA if f not in req],
)
def test_a_gallery_subject_refuses_every_field_it_does_not_allow(
    kind: SubjectKind, field: str
) -> None:
    required, allowed = RULES[kind]
    subject = {**required, field: EXTRA[field]}
    if field in allowed:
        assert getattr(Subject(kind, **subject), field) == EXTRA[field]
    else:
        with pytest.raises(ClaimError, match='takes no'):
            Subject(kind, **subject)


def test_a_media_subject_is_exactly_one_of_a_photo_and_a_video() -> None:
    assert Subject(SubjectKind.MEDIA, photo_key=5).photo_key == 5
    assert Subject(SubjectKind.MEDIA, video_key=9).video_key == 9
    with pytest.raises(ClaimError, match='exactly one'):
        Subject(SubjectKind.MEDIA)
    with pytest.raises(ClaimError, match='exactly one'):
        Subject(SubjectKind.MEDIA, photo_key=5, video_key=9)
    with pytest.raises(ClaimError, match='takes no'):
        Subject(SubjectKind.MEDIA, photo_key=5, entity_key=3)


@pytest.mark.parametrize('field', ['video_key', 'entity_key', 'face_id'])
def test_an_item_subject_takes_none_of_the_gallery_fields(field: str) -> None:
    item: dict[str, Any] = {'photo_key': 5, 'crop_id': 'ef' * 16, 'bbox': BOX, 'frame': 1}
    with pytest.raises(ClaimError, match='takes no'):
        Subject(SubjectKind.ITEM, **item, **{field: EXTRA[field]})


def _favourite(photo_key: int) -> ClaimDraft:
    return ClaimDraft(
        ActorKind.HUMAN,
        'api',
        OP,
        ClaimKind.FAVOURITE_SET,
        Subject(SubjectKind.PHOTO, photo_key=photo_key),
        FlagSet(value=True),
    )


def test_the_operation_key_is_the_unique_index_column_by_column() -> None:
    table = cast('Table', ClaimRow.__table__)
    index = next(i for i in table.indexes if i.name == 'uq_claims_op_subject')
    columns = [c.name for c in index.columns]
    draft = face.face_confirmed(
        FaceRef(FACE_ID, 5), person_key=3, person_entity_id=PERSON, op_id=OP
    )
    row = draft_row(PROJECT, draft)
    expected = tuple(row[c] for c in columns)
    key = operation_key(draft)
    assert key[:2] == (OP, ClaimKind.FACE_CONFIRMED)
    assert key[2:] == (5, None, None, FACE_ID, None, None, 3)
    assert [k is None for k in key[2:]] == [v is None for v in expected[2:]]


def test_two_members_of_one_entity_on_two_photos_are_two_claims_and_a_replay_none() -> None:
    first = entity.member_added(3, photo_key=5, photo_id=IMAGE, op_id=OP)
    second = entity.member_added(3, photo_key=6, photo_id=IMAGE, op_id=OP)
    assert operation_key(first) != operation_key(second)
    other_album = entity.member_added(4, photo_key=5, photo_id=IMAGE, op_id=OP)
    assert operation_key(first) != operation_key(other_album)
    stored = [commit(first, claim_id=1, at=T0)]
    assert without_replays(stored, [first, second]) == [second]


def _round_trip(draft: ClaimDraft) -> ClaimDraft:
    row = {**draft_row(PROJECT, draft), 'claim_id': 1, 'at': T0}
    assert set(CLAIM_COLUMNS) <= {*row, 'claim_id', 'at'}
    loaded = claim_from_row(row)
    assert loaded.subject == draft.subject
    assert loaded.payload == draft.payload
    return draft


def test_a_face_row_stores_the_uuid_of_the_face_and_reads_back_its_wire_id() -> None:
    draft = face.face_rejected(FaceRef(FACE_ID, 5), person_key=3, person_entity_id=PERSON, op_id=OP)
    row = draft_row(PROJECT, draft)
    assert row['subject_face_id'] == uuid.UUID(hex=FACE_ID)
    assert (row['photo_key'], row['subject_entity_key'], row['subject_video_key']) == (5, 3, None)
    _round_trip(draft)


@pytest.mark.parametrize(
    'draft',
    [
        entity.entity_cover_set(3, photo_key=5, photo_id=IMAGE, op_id=OP),
        entity.member_added(3, photo_key=5, photo_id=IMAGE, position=1.5, op_id=OP),
        entity.member_removed(3, photo_key=5, photo_id=IMAGE, op_id=OP),
    ],
)
def test_a_cover_or_member_row_carries_the_photo_so_erasing_it_deletes_the_claim(
    draft: ClaimDraft,
) -> None:
    row = draft_row(PROJECT, draft)
    assert (row['photo_key'], row['subject_entity_key']) == (5, 3)
    _round_trip(draft)


def test_a_video_media_row_and_a_photo_row_round_trip() -> None:
    video = ClaimDraft(
        ActorKind.HUMAN,
        'api',
        OP,
        ClaimKind.TEXT_SET,
        Subject(SubjectKind.MEDIA, video_key=9),
        TextSet(title='Beach'),
    )
    row = draft_row(PROJECT, video)
    assert (row['photo_key'], row['subject_video_key']) == (None, 9)
    _round_trip(video)
    trashed = ClaimDraft(
        ActorKind.HUMAN,
        'api',
        OP,
        ClaimKind.TRASHED,
        Subject(SubjectKind.PHOTO, photo_key=5),
        Empty(),
    )
    _round_trip(trashed)
    _round_trip(_favourite(5))
    assert draft_row(PROJECT, _favourite(5))['subject_entity_key'] is None


def test_the_undo_of_a_gallery_claim_is_the_claim_withdraw() -> None:
    draft = withdraw_claim(42, op_id=OP)
    row = draft_row(PROJECT, draft)
    assert (row['subject_kind'], row['photo_key'], row['subject_entity_key']) == (
        'claim',
        None,
        None,
    )
    assert row['withdraws_claim_id'] == 42
