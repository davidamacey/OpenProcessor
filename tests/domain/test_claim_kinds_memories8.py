"""The two claim kinds of chapter 8 (INTERFACE section 4): catalogue rows and payloads.

Both are entity kinds that change no rank, have a payload model that refuses extra fields, and are the kinds
the migration seeds.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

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


NEW_KINDS = (ClaimKind.ENTITY_NOTE_SET, ClaimKind.PERSON_BIRTH_DATE_SET)


def test_the_two_kinds_are_the_ones_the_migration_seeds() -> None:
    from src.db.migrations.schema_0024.changes import NEW_CLAIM_KINDS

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
