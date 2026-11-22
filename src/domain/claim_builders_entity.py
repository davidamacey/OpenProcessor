"""What a person decided about an album, a keyword or a person, as the claims to append.

Pure, one function per entity kind (15a section 3.2, INTERFACE 3.1). The subject is the entity's
key; a claim that names a photo (a member, the cover) carries the photo's key too, so erasing the
photo deletes the claim. The undo of any of them is
:func:`src.domain.claim_builders.withdraw_claim`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain.claim_builders import HUMAN_ACTOR
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import (
    EntityCoverSet,
    EntityCreated,
    EntityDescribed,
    EntityHidden,
    EntityMerged,
    EntityNamed,
    EntitySortSet,
    MemberChange,
    Payload,
)
from src.domain.claims import ClaimDraft, Subject


if TYPE_CHECKING:
    import uuid

    from src.domain.claim_payloads import AlbumSort, EntityKind


def _draft(
    kind: ClaimKind,
    entity_key: int,
    payload: Payload,
    *,
    op_id: str | None,
    photo_key: int | None = None,
) -> ClaimDraft:
    subject = Subject(SubjectKind.ENTITY, photo_key=photo_key, entity_key=entity_key)
    return ClaimDraft(ActorKind.HUMAN, HUMAN_ACTOR, op_id, kind, subject, payload)


def entity_created(
    entity_key: int, *, kind: EntityKind, name: str | None = None, op_id: str | None
) -> ClaimDraft:
    """A person made the entity (an album, a keyword, a person split off); its row exists."""
    return _draft(
        ClaimKind.ENTITY_CREATED, entity_key, EntityCreated(kind=kind, name=name), op_id=op_id
    )


def entity_named(
    entity_key: int, *, name: str, parent_entity_id: uuid.UUID | None = None, op_id: str | None
) -> ClaimDraft:
    """A name, and for a keyword its parent (``None``: the top level)."""
    payload = EntityNamed(name=name, parent_entity_id=parent_entity_id)
    return _draft(ClaimKind.ENTITY_NAMED, entity_key, payload, op_id=op_id)


def entity_merged(entity_key: int, *, into_entity_id: uuid.UUID, op_id: str | None) -> ClaimDraft:
    payload = EntityMerged(into_entity_id=into_entity_id)
    return _draft(ClaimKind.ENTITY_MERGED, entity_key, payload, op_id=op_id)


def entity_hidden(entity_key: int, *, hidden: bool, op_id: str | None) -> ClaimDraft:
    return _draft(ClaimKind.ENTITY_HIDDEN, entity_key, EntityHidden(hidden=hidden), op_id=op_id)


def entity_described(entity_key: int, *, description: str, op_id: str | None) -> ClaimDraft:
    payload = EntityDescribed(description=description)
    return _draft(ClaimKind.ENTITY_DESCRIBED, entity_key, payload, op_id=op_id)


def entity_cover_set(
    entity_key: int, *, photo_key: int, photo_id: str, op_id: str | None
) -> ClaimDraft:
    """The cover photo, named by its key on the row and its ``image_id`` in the payload."""
    payload = EntityCoverSet(photo_id=photo_id)
    return _draft(ClaimKind.ENTITY_COVER_SET, entity_key, payload, op_id=op_id, photo_key=photo_key)


def entity_sort_set(entity_key: int, *, sort: AlbumSort, op_id: str | None) -> ClaimDraft:
    payload = EntitySortSet(sort=sort)
    return _draft(ClaimKind.ENTITY_SORT_SET, entity_key, payload, op_id=op_id)


def member_added(
    entity_key: int,
    *,
    photo_key: int,
    photo_id: str,
    position: float | None = None,
    op_id: str | None,
) -> ClaimDraft:
    """A photo put in the album, keyword or memory by a person."""
    payload = MemberChange(subject_kind='photo', subject_id=photo_id, position=position)
    return _draft(ClaimKind.MEMBER_ADDED, entity_key, payload, op_id=op_id, photo_key=photo_key)


def member_removed(
    entity_key: int, *, photo_key: int, photo_id: str, op_id: str | None
) -> ClaimDraft:
    """A photo taken out by a person: it beats a machine edge of the same pair."""
    payload = MemberChange(subject_kind='photo', subject_id=photo_id)
    return _draft(ClaimKind.MEMBER_REMOVED, entity_key, payload, op_id=op_id, photo_key=photo_key)
