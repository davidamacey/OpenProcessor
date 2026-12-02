"""Chapter 9's pin fold against a real PostgreSQL (pending the wave run).

A pin is a claim folded into ``person_details.pinned_at`` by the same writer as the birth date, in the transaction
of the claim: an undo and a redo move the stored row each time, a refold from the claims alone gives the same
row, a birth date stays as it is beside a pin (and the other way round), a merged person keeps no row and a
person with neither a date nor a pin has none.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest
from _library_gf_seed import library_project
from test_note_birth_date_folds import _act, _entity, _refold, _rows, _undo

from src.domain import claim_builders_entity, claim_builders_library_advanced as adv


if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _stored(pg: Any, key: int) -> list[Any]:
    return _rows(
        pg,
        'SELECT birth_month, birth_day, birth_year, pinned_at IS NOT NULL FROM person_details '
        'WHERE entity_key = %s',
        key,
    )


def _pinned_time(pg: Any, key: int) -> Any:
    rows = _rows(pg, 'SELECT pinned_at FROM person_details WHERE entity_key = %s', key)
    return rows[0][0] if rows else None


def _claim_time(pg: Any, claim_id: uuid.UUID | None, key: int, nth_from_last: int = 0) -> Any:
    return _rows(
        pg,
        "SELECT at FROM claims WHERE subject_entity_key = %s AND kind = 'person_pinned_set' "
        'ORDER BY claim_id DESC OFFSET %s LIMIT 1',
        key,
        nth_from_last,
    )[0][0]


def _pin(key: int, pinned: bool = True) -> Callable[[str], Any]:
    return lambda op: adv.person_pinned_set(key, entity_kind='person', pinned=pinned, op_id=op)


def _born(key: int, month: int | None, day: int | None, year: int | None) -> Callable[[str], Any]:
    return lambda op: adv.person_birth_date_set(
        key, entity_kind='person', month=month, day=day, year=year, op_id=op
    )


def test_a_pin_follows_its_claims_an_undo_a_redo_and_a_refold(pg) -> None:
    project = library_project(pg, 'pin')
    person = _entity(pg, project, 'person')
    assert _stored(pg, person) == []
    first = _act(project, person, _pin(person))
    assert _stored(pg, person) == [(None, None, None, True)]
    assert _pinned_time(pg, person) == _claim_time(pg, None, person)
    second = _act(project, person, _pin(person))
    assert _pinned_time(pg, person) == _claim_time(pg, None, person)  # the newest claim's time
    _undo(project, second.op_id)
    assert _pinned_time(pg, person) == _claim_time(pg, None, person, 1)  # the earlier claim again
    _refold(project, person)
    assert _stored(pg, person) == [(None, None, None, True)]
    _act(project, person, _pin(person))  # the redo
    assert _pinned_time(pg, person) == _claim_time(pg, None, person)
    released = _act(project, person, _pin(person, False))
    assert _stored(pg, person) == []
    _undo(project, released.op_id)
    assert _stored(pg, person)[0][3] is True
    _undo(project, first.op_id)
    assert _stored(pg, person)[0][3] is True  # the redo's claim is still live
    assert _pinned_time(pg, person) == _claim_time(pg, None, person, 1)


def test_a_pin_and_a_birth_date_share_one_row_and_neither_changes_the_other(pg) -> None:
    project = library_project(pg, 'pin-born')
    person = _entity(pg, project, 'person')
    _act(project, person, _born(person, 3, 14, 2019))
    assert _stored(pg, person) == [(3, 14, 2019, False)]
    pin = _act(project, person, _pin(person))
    assert _stored(pg, person) == [(3, 14, 2019, True)]
    _act(project, person, _born(person, None, None, None))
    assert _stored(pg, person) == [
        (None, None, None, True)
    ]  # the date cleared, the row kept by the pin
    _act(project, person, _born(person, 5, 9, None))
    _undo(project, pin.op_id)
    assert _stored(pg, person) == [(5, 9, None, False)]  # the pin gone, the date kept
    _act(project, person, _born(person, None, None, None))
    assert _stored(pg, person) == []


def test_a_merged_person_keeps_no_pin_and_an_undo_brings_it_back(pg) -> None:
    project = library_project(pg, 'pin-merge')
    survivor, merged = _entity(pg, project, 'person'), _entity(pg, project, 'person')
    _act(project, merged, _pin(merged))
    survivor_id = _rows(pg, 'SELECT entity_id FROM entities WHERE entity_key = %s', survivor)[0][0]
    merge = _act(
        project,
        merged,
        lambda op: claim_builders_entity.entity_merged(
            merged, into_entity_id=survivor_id, op_id=op
        ),
    )
    assert _stored(pg, merged) == []
    assert _stored(pg, survivor) == []
    _undo(project, merge.op_id)
    assert _stored(pg, merged) == [(None, None, None, True)]
