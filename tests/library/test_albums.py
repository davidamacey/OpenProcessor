"""Albums: the two orders an album page reads (offline), then the album acts (database tier, pending the
wave run) in the sections below."""

from __future__ import annotations

import decimal
import uuid
from typing import TYPE_CHECKING

import pytest

from src.db.queries.keyset import SortKey, sort_spec
from src.db.queries.library_filter import LibraryScope
from src.domain.library_filter import LibraryFilterSpec
from src.services.curation.list_cursor import CursorError, decode_cursor_state, encode_cursor
from src.services.library import query


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import FilterScope


PROJECT = uuid.uuid4()


def _scope() -> FilterScope:
    return LibraryScope(project_id=PROJECT, location_policy='store')


# --- the orders ----------------------------------------------------------------------------------


def test_album_position_reads_the_members_through_the_position_index_order() -> None:
    spec = query.ListSpec(LibraryFilterSpec(), 'album_position', album_key=42)
    built = query.build(_scope(), spec)
    sql, params = built.statement('v', None, 201)
    assert 'FROM photo_state s JOIN membership_state m ON m.entity_key = CAST(:flt' in sql
    assert "m.subject_kind = 'photo'" in sql
    assert 'ORDER BY m.position ASC NULLS LAST, m.subject_key ASC' in sql
    assert 42 in params.values()
    assert built.segments == ('v', 'n')


def test_album_position_pages_after_a_numeric_cursor_without_losing_precision() -> None:
    built = query.build(
        _scope(), query.ListSpec(LibraryFilterSpec(), 'album_position', album_key=1)
    )
    position = decimal.Decimal('1.00000000000000000000000000001')
    cursor = encode_cursor(built.sort.sort_id, [str(position), 7], seg='v')
    state = decode_cursor_state(cursor, built.sort)
    assert state.after == [position, 7]
    sql, params = built.statement('v', state.after, 201)
    assert '(m.position, m.subject_key) > (CAST(:ks0 AS numeric), CAST(:ks1 AS bigint))' in sql
    assert params['ks0'] == position


def test_a_numeric_cursor_value_that_is_not_a_finite_number_is_refused() -> None:
    sort = sort_spec(
        'n',
        [SortKey('m.position', 'numeric', 'asc')],
        tiebreak='m.subject_key',
        tiebreak_kind='bigint',
    )
    for bad in ('abc', 'NaN', 'Infinity', 5, [1]):
        with pytest.raises(CursorError):
            decode_cursor_state(encode_cursor('n', [bad, 1]), sort)


def test_an_album_order_needs_its_album_and_no_other_order_takes_one() -> None:
    with pytest.raises(ValueError, match='album_key'):
        query.build(_scope(), query.ListSpec(LibraryFilterSpec(), 'album_position'))
    with pytest.raises(ValueError, match='album_key'):
        query.build(_scope(), query.ListSpec(LibraryFilterSpec(), 'taken', album_key=1))


def test_taken_asc_reads_the_timeline_index_backwards_and_the_row_before_reads_it_forwards() -> (
    None
):
    from src.db.queries.library_filter import ORDERS, segment_order

    sort = ORDERS['taken_asc'].sort
    assert segment_order(sort, 'v') == 's.taken_local ASC NULLS FIRST, s.photo_key ASC'
    assert (
        segment_order(sort, 'v', reverse=True) == 's.taken_local DESC NULLS LAST, s.photo_key DESC'
    )
    assert segment_order(sort, 'n') == 's.photo_key ASC'
    # the order every other list reads keeps its words
    taken = ORDERS['taken'].sort
    assert segment_order(taken, 'v') == 's.taken_local DESC NULLS LAST, s.photo_key DESC'


def test_a_count_through_an_album_order_carries_the_join() -> None:
    from src.db.queries.library_filter import capped_count_sql

    built = query.build(
        _scope(), query.ListSpec(LibraryFilterSpec(), 'album_position', album_key=3)
    )
    sql = capped_count_sql(built.where, cap_param='cap', joins=built.joins)
    assert 'JOIN membership_state m' in sql
