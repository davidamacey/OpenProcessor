"""The two claim kinds of chapter 8 (INTERFACE section 4): catalogue rows, payloads and builders.

Both are entity kinds that change no rank, have a payload model that refuses extra fields, and are the kinds
the migration seeds. A builder refuses an entity of a kind the claim is not about.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from src.domain import claim_builders_library_advanced as b
from src.domain.claim_kinds import (
    KINDS,
    RANK_CHANGING_KINDS,
    RANK_EFFECT,
    ClaimKind,
    Layer,
    SubjectKind,
)
from src.domain.claim_payloads import (
    NOTE_MAX_CHARS,
    PAYLOAD_MODELS,
    EntityNoteSet,
    PersonBirthDateSet,
    parse_payload,
    payload_json,
)


if TYPE_CHECKING:
    from src.domain.claims import ClaimDraft

OP = str(uuid.UUID('00000000-0000-4000-8000-0000000000aa'))
NEW_KINDS = (ClaimKind.ENTITY_NOTE_SET, ClaimKind.PERSON_BIRTH_DATE_SET)


def test_the_two_kinds_are_the_ones_the_migration_seeds() -> None:
    from src.db.migrations.schema_0026.changes import NEW_CLAIM_KINDS

    assert (
        {k.value for k in NEW_KINDS}
        == set(NEW_CLAIM_KINDS)
        == {'entity_note_set', 'person_birth_date_set'}
    )


@pytest.mark.parametrize('kind', NEW_KINDS)
def test_each_kind_is_an_entity_kind_that_changes_no_rank_and_has_a_payload(
    kind: ClaimKind,
) -> None:
    info = KINDS[kind]
    assert (info.subject_kind, info.layer) == (SubjectKind.ENTITY, Layer.ENTITY)
    assert not info.pins_geometry
    assert not info.asserts_object
    assert kind in PAYLOAD_MODELS
    assert RANK_EFFECT[kind] is False
    assert kind not in RANK_CHANGING_KINDS


def test_a_note_is_trimmed_and_holds_one_to_two_thousand_characters() -> None:
    assert EntityNoteSet(note='  A week in Lisbon \n').note == 'A week in Lisbon'
    assert EntityNoteSet(note='x' * NOTE_MAX_CHARS).note == 'x' * 2000
    assert EntityNoteSet(note=None).note is None
    for bad in ('', '   \n', 'x' * (NOTE_MAX_CHARS + 1)):
        with pytest.raises(ValidationError):
            EntityNoteSet(note=bad)
    with pytest.raises(ValidationError):
        EntityNoteSet.model_validate({'note': 'x', 'extra': 1})
    with pytest.raises(ValidationError):
        EntityNoteSet.model_validate({})


def test_a_note_payload_round_trips_through_its_stored_json() -> None:
    for note in ('Our first trip', None):
        payload = EntityNoteSet(note=note)
        assert parse_payload(ClaimKind.ENTITY_NOTE_SET, payload_json(payload)) == payload


@pytest.mark.parametrize(
    ('month', 'day', 'year'),
    [
        (3, 14, 2019),
        (3, 14, None),
        (2, 29, None),
        (2, 29, 1850),
        (12, 31, 2200),
        (None, None, None),
    ],
)
def test_a_birth_date_with_or_without_a_year_and_an_empty_one_are_payloads(
    month, day, year
) -> None:
    payload = PersonBirthDateSet(month=month, day=day, year=year)
    assert (payload.month, payload.day, payload.year) == (month, day, year)
    assert parse_payload(ClaimKind.PERSON_BIRTH_DATE_SET, payload_json(payload)) == payload


@pytest.mark.parametrize(
    ('month', 'day', 'year'),
    [
        (13, 1, None), (0, 1, None), (1, 32, None), (1, 0, None),
        (None, 5, None), (5, None, None), (None, None, 2019), (None, 5, 2019),
        (2, 30, None), (4, 31, None), (11, 31, 2000),
        (1, 1, 1849), (1, 1, 2201),
    ],
)  # fmt: skip
def test_a_date_that_is_not_a_date_is_refused(month, day, year) -> None:
    with pytest.raises(ValidationError):
        PersonBirthDateSet(month=month, day=day, year=year)


def test_a_birth_date_refuses_extra_fields() -> None:
    with pytest.raises(ValidationError):
        PersonBirthDateSet.model_validate({'month': 1, 'day': 1, 'year': None, 'age': 3})


def _note(kind: str, text: str | None) -> ClaimDraft:
    return b.entity_note_set(7, entity_kind=kind, note=text, op_id=OP)


def _born(month: int | None, day: int | None, year: int | None) -> ClaimDraft:
    return b.person_birth_date_set(
        7, entity_kind='person', month=month, day=day, year=year, op_id=OP
    )


@pytest.mark.parametrize('kind', ['person', 'album', 'keyword', 'place', 'meaning'])
def test_a_note_on_an_entity_that_takes_none_is_refused_by_the_builder(kind: str) -> None:
    with pytest.raises(
        ValueError, match='a note is about an entity of kind event or trip or memory'
    ):
        _note(kind, 'x')


@pytest.mark.parametrize('kind', ['event', 'trip', 'memory', 'album', 'keyword'])
def test_a_birth_date_on_anything_but_a_person_is_refused_by_the_builder(kind: str) -> None:
    with pytest.raises(ValueError, match='a birth date is about an entity of kind person'):
        b.person_birth_date_set(7, entity_kind=kind, month=1, day=1, year=None, op_id=OP)


@pytest.mark.parametrize('text', ['', '   ', 'x' * 2001])
def test_the_note_builder_refuses_an_empty_or_too_long_text(text: str) -> None:
    with pytest.raises(ValueError, match='note'):
        _note('event', text)


def test_the_birth_date_builder_refuses_a_date_that_is_not_one() -> None:
    with pytest.raises(ValueError, match='no day 30'):
        _born(2, 30, None)
    with pytest.raises(ValueError, match='together'):
        _born(2, None, None)


def test_each_builder_makes_a_human_entity_claim_that_round_trips() -> None:
    for draft, kind in (
        (_note('event', 'a note'), ClaimKind.ENTITY_NOTE_SET),
        (_note('memory', None), ClaimKind.ENTITY_NOTE_SET),
        (_born(3, 14, 2019), ClaimKind.PERSON_BIRTH_DATE_SET),
        (_born(None, None, None), ClaimKind.PERSON_BIRTH_DATE_SET),
    ):
        assert draft.kind is kind
        assert draft.subject.kind is SubjectKind.ENTITY
        assert draft.subject.entity_key == 7
        assert draft.op_id == OP
        assert isinstance(draft.payload, PAYLOAD_MODELS[kind])
        assert parse_payload(kind, payload_json(draft.payload)) == draft.payload
