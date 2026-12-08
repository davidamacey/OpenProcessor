"""What a person decided about exclusions, stacks and memories, as the claims to append.

Pure, one function per claim kind (INTERFACE section 6 of chapter 5; section 4 of chapter 8 for the note and
the birth date). The exclusion and stack claims are
about a photo (the subject is its key); the memory claims are about the memory's entity. The undo of any of
them is :func:`src.domain.claim_builders.withdraw_claim`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain.claim_builders import HUMAN_ACTOR
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import (
    EntityNoteSet,
    ExclusionDecision,
    MemoryReadySet,
    MemoryStateSet,
    MemoryTimelineSet,
    Payload,
    PersonBirthDateSet,
    PersonPinnedSet,
    StackPickSet,
    VideoTrimSet,
)
from src.domain.claims import ClaimDraft, Subject


if TYPE_CHECKING:
    import uuid
    from typing import Any

    from src.domain.claim_payloads import MemoryState


NOTE_ENTITY_KINDS = ('event', 'trip', 'memory')
"""The entity kinds that take a note (an album keeps its ``description``)."""
BIRTH_DATE_ENTITY_KIND = 'person'


def _refuse_kind(claim: str, entity_kind: str, allowed: tuple[str, ...]) -> None:
    if entity_kind not in allowed:
        msg = f'{claim} is about an entity of kind {" or ".join(allowed)}, not {entity_kind!r}'
        raise ValueError(msg)


def _photo_draft(
    kind: ClaimKind, photo_key: int, payload: Payload, op_id: str | None
) -> ClaimDraft:
    subject = Subject(SubjectKind.PHOTO, photo_key=photo_key)
    return ClaimDraft(ActorKind.HUMAN, HUMAN_ACTOR, op_id, kind, subject, payload)


def _entity_draft(
    kind: ClaimKind, entity_key: int, payload: Payload, op_id: str | None
) -> ClaimDraft:
    subject = Subject(SubjectKind.ENTITY, entity_key=entity_key)
    return ClaimDraft(ActorKind.HUMAN, HUMAN_ACTOR, op_id, kind, subject, payload)


def exclusion_forced(photo_key: int, *, rule_id: uuid.UUID, op_id: str | None) -> ClaimDraft:
    """A person says the rule covers this photo whatever the sweep found."""
    return _photo_draft(
        ClaimKind.EXCLUSION_FORCED, photo_key, ExclusionDecision(rule_id=rule_id), op_id
    )


def exclusion_released(photo_key: int, *, rule_id: uuid.UUID, op_id: str | None) -> ClaimDraft:
    """A person says the rule does not cover this photo, whatever the sweep found."""
    return _photo_draft(
        ClaimKind.EXCLUSION_RELEASED, photo_key, ExclusionDecision(rule_id=rule_id), op_id
    )


def stack_pick_set(photo_key: int, *, group_id: uuid.UUID, op_id: str | None) -> ClaimDraft:
    """A person chose this photo as the top of the stack (``group_id`` is the group's lineage id)."""
    return _photo_draft(ClaimKind.STACK_PICK_SET, photo_key, StackPickSet(group_id=group_id), op_id)


def stack_pick_cleared(photo_key: int, *, op_id: str | None) -> ClaimDraft:
    """A person chose another photo as the top of the stack: this one, picked before, is not any
    more. Withdrawing the claim (the undo of the pick) makes the earlier pick stand again."""
    return _photo_draft(ClaimKind.STACK_PICK_SET, photo_key, StackPickSet(group_id=None), op_id)


def video_trim_set(
    photo_key: int, *, start_s: float, end_s: float, op_id: str | None
) -> ClaimDraft:
    """A person keeps this span of a video; the file is never changed. The newest live claim wins."""
    return _photo_draft(
        ClaimKind.VIDEO_TRIM, photo_key, VideoTrimSet(start_s=start_s, end_s=end_s), op_id
    )


def memory_state_set(entity_key: int, *, state: MemoryState, op_id: str | None) -> ClaimDraft:
    """A person saved or dismissed a memory, or put it back to suggested."""
    return _entity_draft(ClaimKind.MEMORY_STATE_SET, entity_key, MemoryStateSet(state=state), op_id)


def memory_ready_set(entity_key: int, *, op_id: str | None) -> ClaimDraft:
    """A person's "Finish now": the memory is ready at once, by the person's decision."""
    return _entity_draft(ClaimKind.MEMORY_READY_SET, entity_key, MemoryReadySet(), op_id)


def entity_note_set(
    entity_key: int, *, entity_kind: str, note: str | None, op_id: str | None
) -> ClaimDraft:
    """A person's note on an event, trip or memory; ``None`` clears it.

    Raises:
        ValueError: ``entity_kind`` takes no note, or the text is empty or longer than 2,000 characters.
    """
    _refuse_kind('a note', entity_kind, NOTE_ENTITY_KINDS)
    return _entity_draft(ClaimKind.ENTITY_NOTE_SET, entity_key, EntityNoteSet(note=note), op_id)


def person_birth_date_set(
    entity_key: int,
    *,
    entity_kind: str,
    month: int | None,
    day: int | None,
    year: int | None,
    op_id: str | None,
) -> ClaimDraft:
    """A person's birth date; month, day and year all ``None`` clears it.

    Raises:
        ValueError: the entity is not a person, or the date is not a date.
    """
    _refuse_kind('a birth date', entity_kind, (BIRTH_DATE_ENTITY_KIND,))
    payload = PersonBirthDateSet(month=month, day=day, year=year)
    return _entity_draft(ClaimKind.PERSON_BIRTH_DATE_SET, entity_key, payload, op_id)


def person_pinned_set(
    entity_key: int, *, entity_kind: str, pinned: bool, op_id: str | None
) -> ClaimDraft:
    """A person pins a person (``pinned`` true) or lets the pin go (false).

    Raises:
        ValueError: the entity is not a person.
    """
    _refuse_kind('a pin', entity_kind, (BIRTH_DATE_ENTITY_KIND,))
    return _entity_draft(
        ClaimKind.PERSON_PINNED_SET, entity_key, PersonPinnedSet(pinned=pinned), op_id
    )


def memory_timeline_set(
    entity_key: int, *, timeline: dict[str, Any], op_id: str | None
) -> ClaimDraft:
    """A person's edited timeline of a memory."""
    return _entity_draft(
        ClaimKind.MEMORY_TIMELINE_SET, entity_key, MemoryTimelineSet(timeline=timeline), op_id
    )
