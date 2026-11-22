"""What a person decided about a face, as the claims to append.

Pure (15a section 3.2, INTERFACE 3.1). The subject is the face (its wire id) on the photo that
holds it, with the person the claim names: erasing the photo or forgetting the person deletes the
claim. The undo of either is :func:`src.domain.claim_builders.withdraw_claim`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain.claim_builders import HUMAN_ACTOR
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import FaceDecision
from src.domain.claims import ClaimDraft, Subject


if TYPE_CHECKING:
    import uuid

    from src.domain.fold_gallery_state import FaceRef


def _draft(
    kind: ClaimKind,
    face: FaceRef,
    *,
    person_key: int,
    person_entity_id: uuid.UUID,
    op_id: str | None,
) -> ClaimDraft:
    subject = Subject(
        SubjectKind.FACE, photo_key=face.photo_key, face_id=face.face_id, entity_key=person_key
    )
    payload = FaceDecision(person_entity_id=person_entity_id)
    return ClaimDraft(ActorKind.HUMAN, HUMAN_ACTOR, op_id, kind, subject, payload)


def face_confirmed(
    face: FaceRef, *, person_key: int, person_entity_id: uuid.UUID, op_id: str | None
) -> ClaimDraft:
    """The face is this person."""
    return _draft(
        ClaimKind.FACE_CONFIRMED,
        face,
        person_key=person_key,
        person_entity_id=person_entity_id,
        op_id=op_id,
    )


def face_rejected(
    face: FaceRef, *, person_key: int, person_entity_id: uuid.UUID, op_id: str | None
) -> ClaimDraft:
    """The face is not this person, for good."""
    return _draft(
        ClaimKind.FACE_REJECTED,
        face,
        person_key=person_key,
        person_entity_id=person_entity_id,
        op_id=op_id,
    )
