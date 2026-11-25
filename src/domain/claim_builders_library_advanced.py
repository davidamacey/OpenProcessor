"""What a person decided about exclusions, stacks and memories, as the claims to append.

Pure, one function per claim kind (INTERFACE section 6 of chapter 5). The exclusion and stack claims are
about a photo (the subject is its key); the memory claims are about the memory's entity. The undo of any of
them is :func:`src.domain.claim_builders.withdraw_claim`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain.claim_builders import HUMAN_ACTOR
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import (
    ExclusionDecision,
    MemoryStateSet,
    MemoryTimelineSet,
    Payload,
    StackPickSet,
)
from src.domain.claims import ClaimDraft, Subject


if TYPE_CHECKING:
    import uuid
    from typing import Any

    from src.domain.claim_payloads import MemoryState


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


def memory_state_set(entity_key: int, *, state: MemoryState, op_id: str | None) -> ClaimDraft:
    """A person saved or dismissed a memory, or put it back to suggested."""
    return _entity_draft(ClaimKind.MEMORY_STATE_SET, entity_key, MemoryStateSet(state=state), op_id)


def memory_timeline_set(
    entity_key: int, *, timeline: dict[str, Any], op_id: str | None
) -> ClaimDraft:
    """A person's edited timeline of a memory."""
    return _entity_draft(
        ClaimKind.MEMORY_TIMELINE_SET, entity_key, MemoryTimelineSet(timeline=timeline), op_id
    )
