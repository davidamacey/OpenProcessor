"""The gallery's claim kinds (INTERFACE 3.1): catalogue rows, payloads and builders.

Every kind has a payload model, a layer, a subject kind and a ``RANK_EFFECT`` entry; ``BUILDERS`` maps
each kind to the builder that makes it. Lanes L-A1 (photo kinds) and L-M2 (media kinds) move their kinds
from ``OWNED_ELSEWHERE`` into ``BUILDERS`` in their first commits.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from src.domain import claim_builders_entity as entity, claim_builders_face as face
from src.domain.claim_kinds import (
    KINDS,
    RANK_CHANGING_KINDS,
    RANK_EFFECT,
    ClaimKind,
    Layer,
    SubjectKind,
)
from src.domain.claim_payloads import PAYLOAD_MODELS, CaptureCorrected, MemberChange, TextSet
from src.domain.fold_gallery_state import FaceRef


if TYPE_CHECKING:
    from src.domain.claims import ClaimDraft


OP = str(uuid.UUID('00000000-0000-4000-8000-0000000000aa'))
IMAGE = 'ab' * 16
PERSON = uuid.UUID('00000000-0000-4000-8000-000000000123')
FACE = FaceRef('cd' * 16, photo_key=7)

# INTERFACE 3.1: kind -> (subject, layer)
GALLERY: dict[ClaimKind, tuple[SubjectKind, Layer]] = {
    ClaimKind.FAVOURITE_SET: (SubjectKind.PHOTO, Layer.PHOTO),
    ClaimKind.HIDDEN_SET: (SubjectKind.PHOTO, Layer.PHOTO),
    ClaimKind.ARCHIVED_SET: (SubjectKind.PHOTO, Layer.PHOTO),
    ClaimKind.PICK_SET: (SubjectKind.PHOTO, Layer.PHOTO),
    ClaimKind.TRASHED: (SubjectKind.PHOTO, Layer.PHOTO),
    ClaimKind.UNTRASHED: (SubjectKind.PHOTO, Layer.PHOTO),
    ClaimKind.CAPTURE_CORRECTED: (SubjectKind.MEDIA, Layer.PHOTO),
    ClaimKind.TEXT_SET: (SubjectKind.MEDIA, Layer.PHOTO),
    ClaimKind.ENTITY_CREATED: (SubjectKind.ENTITY, Layer.ENTITY),
    ClaimKind.ENTITY_NAMED: (SubjectKind.ENTITY, Layer.ENTITY),
    ClaimKind.ENTITY_MERGED: (SubjectKind.ENTITY, Layer.ENTITY),
    ClaimKind.ENTITY_HIDDEN: (SubjectKind.ENTITY, Layer.ENTITY),
    ClaimKind.ENTITY_DESCRIBED: (SubjectKind.ENTITY, Layer.ENTITY),
    ClaimKind.ENTITY_COVER_SET: (SubjectKind.ENTITY, Layer.ENTITY),
    ClaimKind.ENTITY_SORT_SET: (SubjectKind.ENTITY, Layer.ENTITY),
    ClaimKind.MEMBER_ADDED: (SubjectKind.ENTITY, Layer.ENTITY),
    ClaimKind.MEMBER_REMOVED: (SubjectKind.ENTITY, Layer.ENTITY),
    ClaimKind.FACE_CONFIRMED: (SubjectKind.FACE, Layer.FACE),
    ClaimKind.FACE_REJECTED: (SubjectKind.FACE, Layer.FACE),
}

BUILDERS: dict[ClaimKind, Callable[[], ClaimDraft]] = {
    ClaimKind.ENTITY_CREATED: lambda: entity.entity_created(
        3, kind='album', name='Lisbon', op_id=OP
    ),
    ClaimKind.ENTITY_NAMED: lambda: entity.entity_named(3, name='Lisbon', op_id=OP),
    ClaimKind.ENTITY_MERGED: lambda: entity.entity_merged(3, into_entity_id=PERSON, op_id=OP),
    ClaimKind.ENTITY_HIDDEN: lambda: entity.entity_hidden(3, hidden=True, op_id=OP),
    ClaimKind.ENTITY_DESCRIBED: lambda: entity.entity_described(3, description='x', op_id=OP),
    ClaimKind.ENTITY_COVER_SET: lambda: entity.entity_cover_set(
        3, photo_key=7, photo_id=IMAGE, op_id=OP
    ),
    ClaimKind.ENTITY_SORT_SET: lambda: entity.entity_sort_set(3, sort='taken_asc', op_id=OP),
    ClaimKind.MEMBER_ADDED: lambda: entity.member_added(3, photo_key=7, photo_id=IMAGE, op_id=OP),
    ClaimKind.MEMBER_REMOVED: lambda: entity.member_removed(
        3, photo_key=7, photo_id=IMAGE, op_id=OP
    ),
    ClaimKind.FACE_CONFIRMED: lambda: face.face_confirmed(
        FACE, person_key=3, person_entity_id=PERSON, op_id=OP
    ),
    ClaimKind.FACE_REJECTED: lambda: face.face_rejected(
        FACE, person_key=3, person_entity_id=PERSON, op_id=OP
    ),
}

OWNED_ELSEWHERE: dict[ClaimKind, str] = {
    ClaimKind.FAVOURITE_SET: 'L-A1',
    ClaimKind.HIDDEN_SET: 'L-A1',
    ClaimKind.ARCHIVED_SET: 'L-A1',
    ClaimKind.PICK_SET: 'L-A1',
    ClaimKind.TRASHED: 'L-A1',
    ClaimKind.UNTRASHED: 'L-A1',
    ClaimKind.CAPTURE_CORRECTED: 'L-M2',
    ClaimKind.TEXT_SET: 'L-M2',
}


@pytest.mark.parametrize('kind', sorted(GALLERY))
def test_every_gallery_kind_is_in_the_catalogue_with_its_subject_layer_and_payload(
    kind: ClaimKind,
) -> None:
    subject, layer = GALLERY[kind]
    info = KINDS[kind]
    assert (info.subject_kind, info.layer) == (subject, layer)
    assert not info.pins_geometry
    assert not info.asserts_object
    assert kind in PAYLOAD_MODELS
    assert RANK_EFFECT[kind] is False
    assert kind not in RANK_CHANGING_KINDS


def test_every_gallery_kind_has_one_builder_owner() -> None:
    assert set(BUILDERS).isdisjoint(OWNED_ELSEWHERE)
    assert set(BUILDERS) | set(OWNED_ELSEWHERE) == set(GALLERY)


@pytest.mark.parametrize('kind', sorted(BUILDERS))
def test_each_builder_makes_a_human_claim_of_its_kind(kind: ClaimKind) -> None:
    draft = BUILDERS[kind]()
    assert draft.kind is kind
    assert draft.subject.kind is GALLERY[kind][0]
    assert draft.op_id == OP
    assert isinstance(draft.payload, PAYLOAD_MODELS[kind])


def test_a_corrected_position_names_both_coordinates_and_a_correction_sets_something() -> None:
    assert CaptureCorrected(lat=38.7, lon=-9.1, location_source='user').lat == 38.7
    with pytest.raises(ValidationError, match='both lat and lon'):
        CaptureCorrected(lat=38.7, location_source='user')
    with pytest.raises(ValidationError, match='sets a time or a position'):
        CaptureCorrected(location_source='user')
    # photo_state keeps no altitude: alone it would fold to nothing yet bump the revision
    with pytest.raises(ValidationError, match='an altitude rides with a position'):
        CaptureCorrected(altitude_m=12.0, location_source='user')
    assert CaptureCorrected(lat=1.0, lon=2.0, altitude_m=12.0, location_source='user').altitude_m
    with pytest.raises(ValidationError, match='name taken_local'):
        CaptureCorrected(offset_minutes=60, location_source='user')
    with pytest.raises(ValidationError):
        CaptureCorrected(lat=91.0, lon=0.0, location_source='user')
    with pytest.raises(ValidationError):
        CaptureCorrected.model_validate({'lat': 1.0, 'lon': 1.0, 'location_source': 'exif'})
    wall = datetime(2019, 5, 1, 12, tzinfo=UTC).replace(tzinfo=None)
    assert CaptureCorrected(taken_local=wall, location_source='user').taken_local == wall
    with pytest.raises(ValidationError, match='no time zone'):
        CaptureCorrected(taken_local=datetime(2019, 5, 1, tzinfo=UTC), location_source='user')


def test_a_text_claim_sets_a_title_or_a_caption_and_an_empty_string_is_a_clear() -> None:
    assert TextSet(caption='').caption == ''
    with pytest.raises(ValidationError, match='a title or a caption'):
        TextSet()


def test_a_member_names_its_photo_by_a_wire_id_and_extra_fields_are_refused() -> None:
    with pytest.raises(ValidationError, match='not a wire id'):
        MemberChange(subject_kind='photo', subject_id='not-an-id')
    with pytest.raises(ValidationError):
        MemberChange.model_validate({'subject_kind': 'photo', 'subject_id': IMAGE, 'x': 1})
    with pytest.raises(ValidationError):
        MemberChange.model_validate({'subject_kind': 'video', 'subject_id': IMAGE})
