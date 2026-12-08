"""The note and birth-date folds over histories of claims, and the two builders' refusals.

The newest live claim wins, a withdrawn claim brings back the one before it, a null note or an empty date
clears. A note belongs to an event, trip or memory and a birth date to a person; the builders refuse any other
kind of entity.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from src.domain import claim_builders_library_advanced as b
from src.domain.claim_builders import HUMAN_ACTOR, withdraw_claim
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import EntityNoteSet
from src.domain.claims import Claim, ClaimDraft, Subject, commit
from src.domain.fold_entity import fold_birth_date, fold_entity
from src.domain.fold_gallery_state import BirthDateRow, EntityView


if TYPE_CHECKING:
    from collections.abc import Sequence

OP = str(uuid.UUID('00000000-0000-4000-8000-0000000000aa'))
T0 = datetime(2026, 1, 1, tzinfo=UTC)


class History:
    def __init__(self) -> None:
        self.claims: list[Claim] = []

    def add(self, draft: ClaimDraft) -> int:
        n = len(self.claims) + 1
        self.claims.append(commit(draft, claim_id=n, at=T0 + timedelta(minutes=n)))
        return n

    def withdraw(self, claim_id: int) -> None:
        self.add(withdraw_claim(claim_id, op_id=OP))


def _view(kind: str, key: int = 7) -> EntityView:
    return EntityView(key, str(uuid.uuid4()), kind, None, None)


def _note(kind: str, text: str | None) -> ClaimDraft:
    return b.entity_note_set(7, entity_kind=kind, note=text, op_id=OP)


def _born(month: int | None, day: int | None, year: int | None) -> ClaimDraft:
    return b.person_birth_date_set(
        7, entity_kind='person', month=month, day=day, year=year, op_id=OP
    )


def _folded_note(kind: str, claims: Sequence[Claim]) -> str | None:
    return fold_entity(_view(kind), claims, None, None).note


@pytest.mark.parametrize('kind', ['event', 'trip', 'memory'])
def test_an_entity_with_no_note_claim_has_no_note(kind: str) -> None:
    assert _folded_note(kind, []) is None


@pytest.mark.parametrize('kind', ['event', 'trip', 'memory'])
def test_the_newest_live_note_wins(kind: str) -> None:
    h = History()
    h.add(_note(kind, 'first'))
    assert _folded_note(kind, h.claims) == 'first'
    h.add(_note(kind, 'second'))
    assert _folded_note(kind, h.claims) == 'second'


def test_a_withdrawn_note_brings_back_the_one_before_and_a_lone_one_leaves_none() -> None:
    h = History()
    h.add(_note('event', 'first'))
    second = h.add(_note('event', 'second'))
    h.withdraw(second)
    assert _folded_note('event', h.claims) == 'first'
    lone = History()
    only = lone.add(_note('memory', 'only'))
    lone.withdraw(only)
    assert _folded_note('memory', lone.claims) is None


def test_a_null_note_clears_and_a_withdrawn_clear_brings_the_text_back() -> None:
    h = History()
    h.add(_note('trip', 'Lisbon'))
    clear = h.add(_note('trip', None))
    assert _folded_note('trip', h.claims) is None
    h.withdraw(clear)
    assert _folded_note('trip', h.claims) == 'Lisbon'


def test_a_note_claim_counts_in_the_revision_and_does_not_touch_the_description() -> None:
    h = History()
    h.add(_note('event', 'a note'))
    row = fold_entity(_view('event'), h.claims, None, None)
    assert (row.revision, row.description, row.note) == (1, None, 'a note')


def test_a_note_claim_on_an_album_or_a_person_sets_no_note() -> None:
    draft = ClaimDraft(
        ActorKind.HUMAN,
        HUMAN_ACTOR,
        OP,
        ClaimKind.ENTITY_NOTE_SET,
        Subject(SubjectKind.ENTITY, entity_key=7),
        EntityNoteSet(note='x'),
    )
    claim = commit(draft, claim_id=1, at=T0)
    for kind in ('album', 'person', 'keyword'):
        assert _folded_note(kind, [claim]) is None


def test_a_person_with_no_birth_date_claim_has_no_date() -> None:
    assert fold_birth_date(_view('person'), []) is None


def test_the_newest_live_birth_date_wins_with_or_without_a_year() -> None:
    h = History()
    h.add(_born(3, 14, 2019))
    assert fold_birth_date(_view('person'), h.claims) == BirthDateRow(3, 14, 2019)
    h.add(_born(3, 15, None))
    assert fold_birth_date(_view('person'), h.claims) == BirthDateRow(3, 15, None)


def test_a_withdrawn_birth_date_brings_back_the_one_before_and_an_empty_date_clears() -> None:
    h = History()
    h.add(_born(3, 14, 2019))
    second = h.add(_born(4, 1, None))
    h.withdraw(second)
    assert fold_birth_date(_view('person'), h.claims) == BirthDateRow(3, 14, 2019)
    clear = h.add(_born(None, None, None))
    assert fold_birth_date(_view('person'), h.claims) is None
    h.withdraw(clear)
    assert fold_birth_date(_view('person'), h.claims) == BirthDateRow(3, 14, 2019)


def test_no_entity_but_a_person_has_a_birth_date() -> None:
    h = History()
    h.add(_born(3, 14, 2019))
    assert fold_birth_date(_view('album'), h.claims) is None
