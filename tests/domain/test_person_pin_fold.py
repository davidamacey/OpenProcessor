"""The claim kind ``person_pinned_set`` (chapter 9): its catalogue row, payload, builder and fold.

The newest live claim decides: a ``pinned: true`` claim gives the time of that claim, a later ``false`` lets the
pin go, a withdrawn claim brings back the one before it. A pin belongs to a person; the builder refuses any other
kind of entity.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from src.domain import claim_builders_library_advanced as b
from src.domain.claim_builders import withdraw_claim
from src.domain.claim_kinds import (
    KINDS,
    RANK_CHANGING_KINDS,
    RANK_EFFECT,
    ClaimKind,
    Layer,
    SubjectKind,
)
from src.domain.claim_payloads import PAYLOAD_MODELS, PersonPinnedSet, parse_payload, payload_json
from src.domain.claims import Claim, ClaimDraft, commit
from src.domain.fold_entity import fold_entity, fold_pinned_at
from src.domain.fold_gallery_state import EntityView


if TYPE_CHECKING:
    from collections.abc import Sequence

OP = str(uuid.UUID('00000000-0000-4000-8000-0000000000bb'))
T0 = datetime(2026, 1, 1, tzinfo=UTC)


class History:
    def __init__(self) -> None:
        self.claims: list[Claim] = []

    def add(self, draft: ClaimDraft) -> int:
        n = len(self.claims) + 1
        self.claims.append(commit(draft, claim_id=n, at=T0 + timedelta(minutes=n)))
        return n

    def at(self, claim_id: int) -> datetime:
        return T0 + timedelta(minutes=claim_id)

    def withdraw(self, claim_id: int) -> None:
        self.add(withdraw_claim(claim_id, op_id=OP))


def _view(kind: str = 'person') -> EntityView:
    return EntityView(7, str(uuid.uuid4()), kind, None, None)


def _pin(pinned: bool = True) -> ClaimDraft:
    return b.person_pinned_set(7, entity_kind='person', pinned=pinned, op_id=OP)


def _folded(claims: Sequence[Claim], kind: str = 'person') -> datetime | None:
    return fold_pinned_at(_view(kind), claims)


def test_the_kind_is_an_entity_kind_that_changes_no_rank_and_has_a_payload() -> None:
    info = KINDS[ClaimKind.PERSON_PINNED_SET]
    assert (info.subject_kind, info.layer) == (SubjectKind.ENTITY, Layer.ENTITY)
    assert not info.pins_geometry
    assert not info.asserts_object
    assert ClaimKind.PERSON_PINNED_SET in PAYLOAD_MODELS
    assert RANK_EFFECT[ClaimKind.PERSON_PINNED_SET] is False
    assert ClaimKind.PERSON_PINNED_SET not in RANK_CHANGING_KINDS


def test_the_kind_is_the_one_the_migration_seeds() -> None:
    from src.db.migrations.schema_0031.changes import NEW_CLAIM_KINDS

    assert NEW_CLAIM_KINDS == (ClaimKind.PERSON_PINNED_SET.value,) == ('person_pinned_set',)


def test_the_payload_is_one_flag_that_refuses_extras_and_round_trips() -> None:
    for pinned in (True, False):
        payload = PersonPinnedSet(pinned=pinned)
        assert parse_payload(ClaimKind.PERSON_PINNED_SET, payload_json(payload)) == payload
    with pytest.raises(ValidationError):
        PersonPinnedSet.model_validate({'pinned': True, 'extra': 1})
    with pytest.raises(ValidationError):
        PersonPinnedSet.model_validate({})


def test_the_builder_makes_a_human_entity_claim() -> None:
    draft = _pin()
    assert draft.kind is ClaimKind.PERSON_PINNED_SET
    assert draft.subject.kind is SubjectKind.ENTITY
    assert draft.subject.entity_key == 7
    assert draft.op_id == OP
    assert draft.payload == PersonPinnedSet(pinned=True)


@pytest.mark.parametrize(
    'kind', ['event', 'trip', 'memory', 'album', 'keyword', 'place', 'meaning']
)
def test_a_pin_on_anything_but_a_person_is_refused(kind: str) -> None:
    with pytest.raises(ValueError, match='a pin is about an entity of kind person'):
        b.person_pinned_set(7, entity_kind=kind, pinned=True, op_id=OP)


def test_a_person_with_no_pin_claim_is_not_pinned() -> None:
    assert _folded([]) is None


def test_a_pin_gives_the_time_of_its_claim_and_a_later_pin_the_later_time() -> None:
    h = History()
    first = h.add(_pin())
    assert _folded(h.claims) == h.at(first)
    second = h.add(_pin())
    assert _folded(h.claims) == h.at(second)


def test_a_later_claim_that_lets_the_pin_go_clears_it() -> None:
    h = History()
    h.add(_pin())
    h.add(_pin(False))
    assert _folded(h.claims) is None


def test_a_withdrawn_claim_brings_back_the_one_before_it() -> None:
    h = History()
    first = h.add(_pin())
    second = h.add(_pin())
    h.withdraw(second)
    assert _folded(h.claims) == h.at(first)
    release = h.add(_pin(False))
    assert _folded(h.claims) is None
    h.withdraw(release)
    assert _folded(h.claims) == h.at(first)


def test_a_lone_pin_that_is_withdrawn_leaves_the_person_unpinned() -> None:
    h = History()
    only = h.add(_pin())
    h.withdraw(only)
    assert _folded(h.claims) is None


def test_a_pin_claim_on_another_kind_of_entity_folds_to_nothing() -> None:
    h = History()
    h.add(_pin())
    for kind in ('event', 'album', 'memory', 'keyword'):
        assert _folded(h.claims, kind) is None


def test_a_pin_claim_counts_in_the_revision_and_changes_no_other_field() -> None:
    h = History()
    h.add(_pin())
    row = fold_entity(_view(), h.claims, None, None)
    assert (row.revision, row.name, row.hidden, row.description, row.note) == (
        1,
        None,
        False,
        None,
        None,
    )
