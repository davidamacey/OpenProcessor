"""The library filter registry: every field is answered by a family or refused as pending."""

from __future__ import annotations

import uuid

import pytest

from src.db.queries.item_filter.registry import FilterNotMovedError
from src.db.queries.item_filter.scope import FilterScope
from src.db.queries.library_filter import FAMILIES, ORDERS, PENDING, known_fields, media
from src.domain.library_filter import FILTER_FIELDS, LibraryFilterSpec
from src.schemas.curation.library_organise import LibraryFilter
from src.services.library.query import ListSpec, build


SCOPE = FilterScope(project_id=uuid.uuid4())


def test_the_domain_filter_has_the_fields_of_the_wire_filter() -> None:
    assert frozenset(LibraryFilter.model_fields) == FILTER_FIELDS - media.FIELDS


def test_every_wire_field_is_registered_or_pending() -> None:
    assert frozenset(LibraryFilter.model_fields) == known_fields() - media.FIELDS


def test_no_field_has_two_answers() -> None:
    answered = [name for fam in FAMILIES.values() for name in fam.fields]
    pending = [name for fields in PENDING.values() for name in fields]
    every = answered + pending
    assert len(every) == len(set(every))


def test_no_rule_field_is_served_twice() -> None:
    served = [r.field for fam in FAMILIES.values() for r in fam.rule_fields]
    assert len(served) == len(set(served))


def test_the_people_fields_are_answered_by_the_people_family() -> None:
    assert FAMILIES['people'].fields == frozenset({'person', 'person_any'})


def test_the_stack_and_quality_fields_are_pending_until_lane_l_b3() -> None:
    assert dict(PENDING) == {'stacks': ('collapse_stacks',), 'quality': ('quality',)}
    for spec in (LibraryFilterSpec(collapse_stacks=True), LibraryFilterSpec(quality='low')):
        with pytest.raises(FilterNotMovedError):
            build(SCOPE, ListSpec(spec))


def test_a_list_that_sends_neither_stack_nor_quality_never_refuses() -> None:
    build(SCOPE, ListSpec(LibraryFilterSpec()))


def test_an_empty_filter_builds_the_shown_list_of_the_project() -> None:
    built = build(SCOPE, ListSpec(LibraryFilterSpec()))
    assert built.where[0] == 's.project_id = CAST(:flt0 AS uuid)'
    assert built.params['flt0'] == SCOPE.project_id
    assert built.where[1] == 's.trashed_at IS NULL AND NOT s.hidden AND NOT s.archived'
    assert built.segments == ('v', 'n')


def test_the_orders_and_their_indexes() -> None:
    assert {name: o.index for name, o in ORDERS.items()} == {
        'taken': 'ix_photo_state_taken',
        'added': 'ix_photo_state_added',
        'trashed': 'ix_photo_state_trashed',
        'taken_asc': 'ix_photo_state_taken',
        'album_position': 'ix_membership_state_position',
    }
    assert build(SCOPE, ListSpec(LibraryFilterSpec(), 'added')).segments == ('v',)


def test_an_unknown_order_is_refused() -> None:
    with pytest.raises(ValueError, match='order'):
        build(SCOPE, ListSpec(LibraryFilterSpec(), 'position'))
