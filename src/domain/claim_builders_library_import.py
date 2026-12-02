"""The claims a library import writes (Google Takeout, Immich), as the drafts to append.

Pure (INTERFACE 3.1). They are claims of the ``import`` actor, one actor per source (``import:takeout``):
below a person's own decision (rank 1 against 2) and above the file's values, so the library serves them,
a person's later edit beats them, and the undo of the batch's operation withdraws them. The actor also tells
a re-run whose claim a field holds (:func:`src.domain.import_fields.owner_of`).

One photo gets at most one ``capture_corrected`` claim per operation (``uq_claims_op_subject``): its time and
position travel in the same claim, either one left out when the batch does not write it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import (
    CaptureCorrected,
    EntityCreated,
    EntityDescribed,
    EntityNamed,
    FlagSet,
    MemberChange,
    Payload,
    TextSet,
)
from src.domain.claims import ClaimDraft, Subject


if TYPE_CHECKING:
    import datetime as dt

ACTOR_PREFIX: Final = 'import:'


def import_actor(source_kind: str) -> str:
    """The ``actor`` of every claim an import of ``source_kind`` writes."""
    return f'{ACTOR_PREFIX}{source_kind}'


def _photo_draft(
    kind: ClaimKind,
    subject_kind: SubjectKind,
    photo_key: int,
    payload: Payload,
    actor: str,
    op_id: str,
) -> ClaimDraft:
    return ClaimDraft(
        ActorKind.IMPORT, actor, op_id, kind, Subject(subject_kind, photo_key=photo_key), payload
    )


def _entity_draft(
    kind: ClaimKind,
    entity_key: int,
    payload: Payload,
    actor: str,
    op_id: str,
    photo_key: int | None = None,
) -> ClaimDraft:
    subject = Subject(SubjectKind.ENTITY, photo_key=photo_key, entity_key=entity_key)
    return ClaimDraft(ActorKind.IMPORT, actor, op_id, kind, subject, payload)


def capture(
    photo_key: int,
    *,
    taken_local: dt.datetime | None,
    offset_minutes: int | None,
    position: tuple[float, float, float | None] | None,
    actor: str,
    op_id: str,
) -> ClaimDraft:
    """The time and/or position of a photo; ``None`` leaves that part to the file or an older claim."""
    lat, lon, altitude = (None, None, None) if position is None else position
    payload = CaptureCorrected(
        taken_local=taken_local,
        offset_minutes=offset_minutes if taken_local is not None else None,
        lat=lat,
        lon=lon,
        altitude_m=altitude,
        location_source='user',
    )
    return _photo_draft(
        ClaimKind.CAPTURE_CORRECTED, SubjectKind.MEDIA, photo_key, payload, actor, op_id
    )


def caption(photo_key: int, *, text: str, actor: str, op_id: str) -> ClaimDraft:
    return _photo_draft(
        ClaimKind.TEXT_SET, SubjectKind.MEDIA, photo_key, TextSet(caption=text), actor, op_id
    )


def favourite(photo_key: int, *, value: bool, actor: str, op_id: str) -> ClaimDraft:
    return _photo_draft(
        ClaimKind.FAVOURITE_SET, SubjectKind.PHOTO, photo_key, FlagSet(value=value), actor, op_id
    )


def archived(photo_key: int, *, value: bool, actor: str, op_id: str) -> ClaimDraft:
    return _photo_draft(
        ClaimKind.ARCHIVED_SET, SubjectKind.PHOTO, photo_key, FlagSet(value=value), actor, op_id
    )


def album_created(
    entity_key: int, *, title: str, description: str | None, actor: str, op_id: str
) -> list[ClaimDraft]:
    """A new album: made, named and, when the source has one, described."""
    drafts = [
        _entity_draft(
            ClaimKind.ENTITY_CREATED,
            entity_key,
            EntityCreated(kind='album', name=title),
            actor,
            op_id,
        ),
        album_named(entity_key, title=title, actor=actor, op_id=op_id),
    ]
    if description:
        drafts.append(
            album_described(entity_key, description=description, actor=actor, op_id=op_id)
        )
    return drafts


def album_named(entity_key: int, *, title: str, actor: str, op_id: str) -> ClaimDraft:
    return _entity_draft(ClaimKind.ENTITY_NAMED, entity_key, EntityNamed(name=title), actor, op_id)


def album_described(entity_key: int, *, description: str, actor: str, op_id: str) -> ClaimDraft:
    return _entity_draft(
        ClaimKind.ENTITY_DESCRIBED,
        entity_key,
        EntityDescribed(description=description),
        actor,
        op_id,
    )


def album_member(
    entity_key: int, *, photo_key: int, photo_id: str, actor: str, op_id: str
) -> ClaimDraft:
    """A photo put in an album by an import (no position: the album's own order applies)."""
    payload = MemberChange(subject_kind='photo', subject_id=photo_id)
    return _entity_draft(ClaimKind.MEMBER_ADDED, entity_key, payload, actor, op_id, photo_key)
