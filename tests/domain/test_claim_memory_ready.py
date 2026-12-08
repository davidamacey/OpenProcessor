"""The claim kind ``memory_ready_set`` (a person's "Finish now"): an entity kind that changes no rank, has
an empty payload and is the one row revision ``0028_memory_ready_claim`` seeds."""

from __future__ import annotations

import importlib

from src.domain.claim_builders_library_advanced import memory_ready_set
from src.domain.claim_kinds import KINDS, RANK_EFFECT, ClaimKind, Layer, SubjectKind
from src.domain.claim_payloads import PAYLOAD_MODELS, MemoryReadySet


def test_finish_now_is_an_entity_claim_that_changes_no_rank() -> None:
    info = KINDS[ClaimKind.MEMORY_READY_SET]
    assert (info.subject_kind, info.layer) == (SubjectKind.ENTITY, Layer.ENTITY)
    assert RANK_EFFECT[ClaimKind.MEMORY_READY_SET] is False
    assert PAYLOAD_MODELS[ClaimKind.MEMORY_READY_SET] is MemoryReadySet


def test_the_builder_names_the_memory_and_the_operation() -> None:
    draft = memory_ready_set(42, op_id='op-1')
    assert draft.kind is ClaimKind.MEMORY_READY_SET
    assert draft.subject.entity_key == 42
    assert draft.op_id == 'op-1'


def test_the_revision_seeds_exactly_this_kind() -> None:
    module = importlib.import_module('src.db.migrations.versions.0028_memory_ready_claim')
    assert (ClaimKind.MEMORY_READY_SET.value,) == module.NEW_CLAIM_KINDS
