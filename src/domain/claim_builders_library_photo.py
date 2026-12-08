"""What a person decided about a photo's own marks, as the claims to append.

Pure, one function per claim kind (15a section 3.2, INTERFACE 3.1): the favourite, hidden and
archived and locked flags, the pick mark, and the trash. The subject is the photo's key. The undo of any of
them is :func:`src.domain.claim_builders.withdraw_claim`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain.claim_builders import HUMAN_ACTOR
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import Empty, FlagSet, Payload, PickSet
from src.domain.claims import ClaimDraft, Subject


if TYPE_CHECKING:
    from typing import Literal


def _draft(kind: ClaimKind, photo_key: int, payload: Payload, op_id: str | None) -> ClaimDraft:
    subject = Subject(SubjectKind.PHOTO, photo_key=photo_key)
    return ClaimDraft(ActorKind.HUMAN, HUMAN_ACTOR, op_id, kind, subject, payload)


def favourite_set(photo_key: int, *, value: bool, op_id: str | None) -> ClaimDraft:
    return _draft(ClaimKind.FAVOURITE_SET, photo_key, FlagSet(value=value), op_id)


def hidden_set(photo_key: int, *, value: bool, op_id: str | None) -> ClaimDraft:
    return _draft(ClaimKind.HIDDEN_SET, photo_key, FlagSet(value=value), op_id)


def archived_set(photo_key: int, *, value: bool, op_id: str | None) -> ClaimDraft:
    return _draft(ClaimKind.ARCHIVED_SET, photo_key, FlagSet(value=value), op_id)


def locked_set(photo_key: int, *, value: bool, op_id: str | None) -> ClaimDraft:
    """A person moved the photo into (``True``) or out of (``False``) their locked folder."""
    return _draft(ClaimKind.LOCKED_SET, photo_key, FlagSet(value=value), op_id)


def pick_set(
    photo_key: int, *, value: Literal['pick', 'reject', 'none'], op_id: str | None
) -> ClaimDraft:
    return _draft(ClaimKind.PICK_SET, photo_key, PickSet(value=value), op_id)


def trashed(photo_key: int, *, op_id: str | None) -> ClaimDraft:
    """A person moved the photo to the trash; its time is the claim's, ``trashed_at`` follows."""
    return _draft(ClaimKind.TRASHED, photo_key, Empty(), op_id)


def untrashed(photo_key: int, *, op_id: str | None) -> ClaimDraft:
    """A person restored the photo from the trash."""
    return _draft(ClaimKind.UNTRASHED, photo_key, Empty(), op_id)
