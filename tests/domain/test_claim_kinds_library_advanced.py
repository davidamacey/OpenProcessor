"""The five claim kinds of chapter 5 (INTERFACE section 6): catalogue rows, payloads and builders.

Every kind has a payload model that refuses extra fields, a layer, a subject kind, a ``RANK_EFFECT``
entry and a builder; the seed of ``claim_kinds`` equals the code's catalogue.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from src.domain import claim_builders_library_advanced as built
from src.domain.claim_kinds import (
    KINDS,
    RANK_CHANGING_KINDS,
    RANK_EFFECT,
    ClaimKind,
    Layer,
    SubjectKind,
)
from src.domain.claim_payloads import (
    PAYLOAD_MODELS,
    ExclusionDecision,
    MemoryStateSet,
    MemoryTimelineSet,
    StackPickSet,
    parse_payload,
    payload_json,
)


if TYPE_CHECKING:
    from src.domain.claims import ClaimDraft


OP = str(uuid.UUID('00000000-0000-4000-8000-0000000000aa'))
RULE = uuid.UUID('00000000-0000-4000-8000-000000000123')
GROUP = uuid.UUID('00000000-0000-4000-8000-000000000456')

# INTERFACE section 6: kind -> (subject, layer)
KINDS_0020: dict[ClaimKind, tuple[SubjectKind, Layer]] = {
    ClaimKind.EXCLUSION_FORCED: (SubjectKind.PHOTO, Layer.PHOTO),
    ClaimKind.EXCLUSION_RELEASED: (SubjectKind.PHOTO, Layer.PHOTO),
    ClaimKind.STACK_PICK_SET: (SubjectKind.PHOTO, Layer.PHOTO),
    ClaimKind.MEMORY_STATE_SET: (SubjectKind.ENTITY, Layer.ENTITY),
    ClaimKind.MEMORY_TIMELINE_SET: (SubjectKind.ENTITY, Layer.ENTITY),
}
BUILDERS: dict[ClaimKind, Callable[[], ClaimDraft]] = {
    ClaimKind.EXCLUSION_FORCED: lambda: built.exclusion_forced(7, rule_id=RULE, op_id=OP),
    ClaimKind.EXCLUSION_RELEASED: lambda: built.exclusion_released(7, rule_id=RULE, op_id=OP),
    ClaimKind.STACK_PICK_SET: lambda: built.stack_pick_set(7, group_id=GROUP, op_id=OP),
    ClaimKind.MEMORY_STATE_SET: lambda: built.memory_state_set(3, state='saved', op_id=OP),
    ClaimKind.MEMORY_TIMELINE_SET: lambda: built.memory_timeline_set(
        3, timeline={'version': 1}, op_id=OP
    ),
}


def test_the_five_kinds_are_the_ones_the_migration_seeds() -> None:
    from src.db.migrations.schema_0020.changes import NEW_CLAIM_KINDS

    assert {k.value for k in KINDS_0020} == set(NEW_CLAIM_KINDS)
    assert len(KINDS_0020) == 5


@pytest.mark.parametrize('kind', sorted(KINDS_0020))
def test_every_kind_is_in_the_catalogue_with_its_subject_layer_and_payload(kind: ClaimKind) -> None:
    subject, layer = KINDS_0020[kind]
    info = KINDS[kind]
    assert (info.subject_kind, info.layer) == (subject, layer)
    assert not info.pins_geometry
    assert not info.asserts_object
    assert kind in PAYLOAD_MODELS
    assert RANK_EFFECT[kind] is False
    assert kind not in RANK_CHANGING_KINDS


def test_every_kind_has_a_builder() -> None:
    assert set(BUILDERS) == set(KINDS_0020)


@pytest.mark.parametrize('kind', sorted(BUILDERS))
def test_each_builder_makes_a_human_claim_of_its_kind_that_round_trips(kind: ClaimKind) -> None:
    draft = BUILDERS[kind]()
    assert draft.kind is kind
    assert draft.subject.kind is KINDS_0020[kind][0]
    assert draft.op_id == OP
    assert isinstance(draft.payload, PAYLOAD_MODELS[kind])
    assert parse_payload(kind, payload_json(draft.payload)) == draft.payload


def test_a_cleared_pick_is_a_stack_pick_claim_with_no_stack_that_round_trips() -> None:
    draft = built.stack_pick_cleared(7, op_id=OP)
    assert (draft.kind, draft.subject.photo_key, draft.op_id) == (ClaimKind.STACK_PICK_SET, 7, OP)
    assert draft.payload == StackPickSet(group_id=None)
    assert parse_payload(draft.kind, payload_json(draft.payload)) == draft.payload


def test_the_subject_of_each_builder_is_the_key_it_was_given() -> None:
    assert BUILDERS[ClaimKind.EXCLUSION_FORCED]().subject.photo_key == 7
    assert BUILDERS[ClaimKind.STACK_PICK_SET]().subject.photo_key == 7
    assert BUILDERS[ClaimKind.MEMORY_STATE_SET]().subject.entity_key == 3


def test_the_payloads_refuse_extra_fields_and_values_outside_their_lists() -> None:
    with pytest.raises(ValidationError):
        ExclusionDecision.model_validate({'rule_id': str(RULE), 'x': 1})
    with pytest.raises(ValidationError):
        StackPickSet.model_validate({'group_id': str(GROUP), 'x': 1})
    with pytest.raises(ValidationError):
        MemoryTimelineSet.model_validate({'timeline': {}, 'x': 1})
    with pytest.raises(ValidationError):
        MemoryStateSet.model_validate({'state': 'archived'})
    with pytest.raises(ValidationError):
        ExclusionDecision.model_validate({'rule_id': 'not-a-uuid'})
    assert {s: MemoryStateSet(state=s).state for s in ('suggested', 'saved', 'dismissed')}


def test_an_entity_kind_meaning_is_a_known_entity_kind() -> None:
    from src.domain.claim_payloads import EntityCreated

    assert EntityCreated(kind='meaning').kind == 'meaning'
    with pytest.raises(ValidationError):
        EntityCreated.model_validate({'kind': 'tag'})
