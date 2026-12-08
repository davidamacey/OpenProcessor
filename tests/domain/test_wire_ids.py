"""A wire id is 32 lowercase hex digits and is stored as a uuid; the round trip is the identity."""

from __future__ import annotations

import uuid

import pytest

from src.domain.wire_ids import (
    WireIdError,
    parse_dashed,
    parse_dashed_set,
    parse_wire,
    to_dashed,
    to_uuid,
    to_wire,
)


def test_a_wire_id_round_trips_through_its_stored_form() -> None:
    wire = 'a' * 8 + '0123' * 6
    assert to_wire(to_uuid(wire)) == wire
    assert to_uuid(wire) == uuid.UUID(wire)


@pytest.mark.parametrize(
    'bad',
    [
        '',
        'A' * 32,
        'a' * 31,
        'a' * 33,
        'g' * 32,
        '0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d',  # the hyphenated form
        ' ' + 'a' * 31,
    ],
)
def test_anything_else_is_refused_not_guessed_at(bad: str) -> None:
    with pytest.raises(WireIdError):
        to_uuid(bad)


def test_the_rendering_is_lowercase_without_hyphens() -> None:
    value = uuid.UUID('ABCDEF01-2345-6789-ABCD-EF0123456789')
    assert to_wire(value) == 'abcdef0123456789abcdef0123456789'


_DASHED = '0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d'


def test_a_canonical_dashed_id_parses_and_renders_back_unchanged() -> None:
    assert parse_dashed(_DASHED) == uuid.UUID(_DASHED)
    assert to_dashed(uuid.UUID(_DASHED)) == _DASHED


@pytest.mark.parametrize(
    'bad',
    [
        '',
        _DASHED.upper(),
        '{' + _DASHED + '}',
        'urn:uuid:' + _DASHED,
        _DASHED.replace('-', ''),
        _DASHED[:-1],
        _DASHED + '0',
        ' ' + _DASHED,
        _DASHED + '\n',
    ],
)
def test_parse_dashed_accepts_nothing_but_the_canonical_form(bad: str) -> None:
    assert parse_dashed(bad) is None


def test_parse_wire_is_the_none_returning_sibling_of_to_uuid() -> None:
    wire = 'a' * 8 + '0123' * 6
    assert parse_wire(wire) == to_uuid(wire)
    assert parse_wire(_DASHED) is None
    assert parse_wire(wire.upper()) is None


def test_parse_dashed_set_is_all_or_nothing() -> None:
    other = '1c3e5a7b-9d0f-4a24-8b6c-2d4f6a8c0e67'
    assert parse_dashed_set([_DASHED, other, _DASHED]) == {uuid.UUID(_DASHED), uuid.UUID(other)}
    assert parse_dashed_set([_DASHED, _DASHED.upper()]) is None
    assert parse_dashed_set([]) == set()
