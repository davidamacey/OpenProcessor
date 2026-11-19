"""The one opaque `search_after` cursor every cursored list route uses."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

import pytest

from src.db.queries.keyset import (
    CursorState,
    Segment,
    SortKey,
    SortSpec,
    before_clause,
    keyset_clause,
    order_by,
    sort_spec,
)
from src.services.curation.list_cursor import (
    CursorError,
    cursor_carry,
    cursor_for_row,
    decode_cursor,
    decode_cursor_state,
    encode_cursor,
    page_body,
    split_page,
    split_rows,
)


def test_round_trip_keeps_the_sort_values() -> None:
    cursor = encode_cursor('score:desc', [0.5, 'crop-1', None])
    assert decode_cursor(cursor, sort_id='score:desc') == [0.5, 'crop-1', None]


@pytest.mark.parametrize('garbage', ['', 'bm9wZQ==', '!!!', 'e30=', 'eyJzb3J0IjoieCJ9'])
def test_garbage_is_refused(garbage: str) -> None:
    with pytest.raises(CursorError):
        decode_cursor(garbage, sort_id='x')


def test_a_cursor_of_another_sort_is_refused() -> None:
    cursor = encode_cursor('score:desc', [1])
    with pytest.raises(CursorError, match='different sort'):
        decode_cursor(cursor, sort_id='score:asc')


def test_page_body_asks_for_one_extra_and_ends_on_the_tiebreak() -> None:
    body = page_body(
        {'query': {'match_all': {}}},
        sort=[{'score': {'order': 'desc'}}],
        tiebreak='crop_id',
        cursor=None,
        sort_id='score:desc',
        limit=2,
    )
    assert body['size'] == 3
    assert body['sort'] == [{'score': {'order': 'desc'}}, {'crop_id': {'order': 'asc'}}]
    assert 'search_after' not in body
    assert body['query'] == {'match_all': {}}


def test_page_body_resumes_after_the_cursor() -> None:
    cursor = encode_cursor('s', [3, 'c9'])
    body = page_body({}, sort=[], tiebreak='crop_id', cursor=cursor, sort_id='s', limit=5)
    assert body['search_after'] == [3, 'c9']


def test_split_page_gives_a_cursor_only_when_more_remain() -> None:
    hits = [{'sort': [i, f'c{i}']} for i in range(3)]
    kept, nxt = split_page(hits, sort_id='s', limit=2)
    assert kept == hits[:2]
    assert nxt is not None
    assert decode_cursor(nxt, sort_id='s') == [1, 'c1']
    assert split_page(hits[:2], sort_id='s', limit=2) == (hits[:2], None)
    assert split_page([], sort_id='s', limit=2) == ([], None)


def test_page_body_keeps_a_sort_that_already_ends_on_the_tiebreak() -> None:
    sort = [{'score': {'order': 'desc'}}, {'crop_id': {'order': 'asc'}}]
    body = page_body({}, sort=sort, tiebreak='crop_id', cursor=None, sort_id='s', limit=1)
    assert body['sort'] == sort


# --- keyset form of a SQL page (15b section 4 and 7) ---

UPDATED = sort_spec(
    'updated_at:desc',
    [SortKey('s.updated_at', 'timestamptz', 'desc')],
    tiebreak='s.crop_id',
    tiebreak_kind='uuid',
)
CONFIDENCE_DESC = sort_spec(
    'confidence:desc',
    [SortKey('s.class_confidence', 'real', 'desc', nullable=True)],
    tiebreak='s.crop_id',
    tiebreak_kind='uuid',
)
MIXED = sort_spec(
    'detector_disagreement_default',
    [
        SortKey('vlm_rank', 'bigint', 'asc'),
        SortKey('s.class_confidence', 'real', 'desc', nullable=True),
    ],
    tiebreak='s.crop_id',
    tiebreak_kind='uuid',
)
# Every sort of 15b section 7: (sort id, keys, tiebreak, kind, direction when it has no key).
SECTION_7 = [
    ('updated_at:asc', [SortKey('s.updated_at', 'timestamptz', 'asc')], 's.crop_id', 'uuid', None),
    (
        'created_at:desc',
        [SortKey('i.created_at', 'timestamptz', 'desc')],
        's.crop_id',
        'uuid',
        None,
    ),
    ('crop_area_norm:asc', [SortKey('i.sort_area', 'real', 'asc')], 's.crop_id', 'uuid', None),
    (
        'crop_rank_in_image:desc',
        [SortKey('i.sort_rank', 'bigint', 'desc')],
        's.crop_id',
        'uuid',
        None,
    ),
    (
        'confidence:asc',
        [SortKey('s.class_confidence', 'real', 'asc', nullable=True)],
        's.crop_id',
        'uuid',
        None,
    ),
    (
        'validated:desc',
        [SortKey('s.class_validated', 'boolean', 'desc')],
        's.crop_id',
        'uuid',
        None,
    ),
    (
        'class_name:asc',
        [SortKey('array_position(:ids, s.class_id)', 'bigint', 'asc', nullable=True)],
        's.crop_id',
        'uuid',
        None,
    ),
    (
        'detector_confidence:desc',
        [SortKey('s.detector_confidence', 'real', 'desc', nullable=True)],
        's.item_key',
        'bigint',
        None,
    ),
    (
        'blur_lap_ratio:asc',
        [SortKey('d.blur_lap_ratio', 'real', 'asc', nullable=True)],
        's.item_key',
        'bigint',
        None,
    ),
    (
        'detector_class_name:asc',
        [SortKey('s.detector_class_name', 'text', 'asc', nullable=True)],
        's.item_key',
        'bigint',
        None,
    ),
    (
        'cluster_score:desc',
        [SortKey('m.score', 'real', 'desc', nullable=True)],
        'm.subject_key',
        'bigint',
        None,
    ),
    (
        'mistakenness_score:desc',
        [SortKey('sc.score', 'real', 'desc')],
        'sc.item_key',
        'bigint',
        None,
    ),
    (
        'uncertainty_entropy:desc',
        [SortKey('p.entropy', 'real', 'desc')],
        'p.item_key',
        'bigint',
        None,
    ),
    (
        'region_score:desc',
        [SortKey('s.region_max_score', 'real', 'desc', nullable=True)],
        's.crop_id',
        'uuid',
        None,
    ),
    ('crop_id:asc', [], 's.crop_id', 'uuid', 'asc'),
    ('indexed_at:desc', [], 'p.photo_key', 'bigint', 'desc'),
    (
        'taken_at:desc',
        [SortKey('c.taken_local', 'timestamptz', 'desc', nullable=True)],
        'p.photo_key',
        'bigint',
        None,
    ),
    ('file_name:asc', [SortKey('p.storage_key', 'text', 'asc')], 'p.photo_key', 'bigint', None),
    (
        'unlabeled_count:desc',
        [SortKey('n.unlabeled', 'bigint', 'desc')],
        'p.photo_key',
        'bigint',
        None,
    ),
]


def _spec(row) -> SortSpec:
    sort_id, keys, tiebreak, kind, direction = row
    return sort_spec(sort_id, keys, tiebreak=tiebreak, tiebreak_kind=kind, direction=direction)


def _values_for(sort: SortSpec) -> list:
    sample = {
        'timestamptz': dt.datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=dt.UTC),
        'real': 0.25,
        'bigint': 7,
        'uuid': uuid.UUID(int=5),
        'text': 'a',
        'boolean': True,
    }
    return [sample[k.kind] for k in sort.keys]


@pytest.mark.parametrize('row', SECTION_7, ids=[r[0] for r in SECTION_7])
def test_every_sort_of_the_sorts_section_has_a_keyset_form(row) -> None:
    sort = _spec(row)
    values = _values_for(sort)
    nullable = sort.nullable_index
    segments: tuple[Segment, ...] = ('v',) if nullable is None else ('v', 'n')
    for seg in segments:
        after = list(values)
        if seg == 'n' and nullable is not None:
            after[nullable] = None
        clause = keyset_clause(sort, after, seg)
        assert clause.sql
        assert set(clause.params) <= {f'ks{i}' for i in range(len(sort.keys))}
        assert order_by(sort, seg).startswith('ORDER BY ')
    assert before_clause(sort, values).sql
    assert keyset_clause(sort, None).sql == (
        '' if sort.nullable_index is None else f'{sort.keys[sort.nullable_index].expr} IS NOT NULL'
    )


def test_the_tiebreak_takes_the_direction_of_the_last_key() -> None:
    assert [k.direction for k in UPDATED.keys] == ['desc', 'desc']
    desc = keyset_clause(UPDATED, _values_for(UPDATED)).sql
    assert desc == '(s.updated_at, s.crop_id) < (CAST(:ks0 AS timestamptz), CAST(:ks1 AS uuid))'
    ascending = sort_spec(
        'updated_at:asc',
        [SortKey('s.updated_at', 'timestamptz', 'asc')],
        tiebreak='s.crop_id',
        tiebreak_kind='uuid',
    )
    assert keyset_clause(ascending, _values_for(ascending)).sql.count('>') == 1
    assert order_by(UPDATED) == 'ORDER BY s.updated_at DESC, s.crop_id DESC'
    assert order_by(UPDATED, reverse=True) == 'ORDER BY s.updated_at ASC, s.crop_id ASC'


def test_a_sort_of_mixed_directions_uses_one_row_comparison_per_run() -> None:
    values = [1, 0.5, uuid.UUID(int=1)]
    sql = keyset_clause(MIXED, values).sql
    assert sql == (
        's.class_confidence IS NOT NULL AND ((vlm_rank > CAST(:ks0 AS bigint)) OR '
        '(vlm_rank = CAST(:ks0 AS bigint) AND (s.class_confidence, s.crop_id) < '
        '(CAST(:ks1 AS real), CAST(:ks2 AS uuid))))'
    )


def test_timestamps_round_trip_with_their_microseconds() -> None:
    row = {'k0': dt.datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=dt.UTC), 'k1': uuid.UUID(int=9)}
    cursor = cursor_for_row(UPDATED, row)
    state = decode_cursor_state(cursor, UPDATED)
    assert state == CursorState([row['k0'], row['k1']], 'v', None)
    assert state.after[0].microsecond == 123456


def test_a_real_and_a_crop_id_round_trip_typed() -> None:
    row = {'k0': 0.30000001192092896, 'k1': uuid.UUID(int=3)}
    state = decode_cursor_state(cursor_for_row(CONFIDENCE_DESC, row), CONFIDENCE_DESC)
    assert state.after == [0.30000001192092896, uuid.UUID(int=3)]
    assert state.seg == 'v'


def test_the_missing_last_segment_resumes_where_the_values_ran_out() -> None:
    last_with_value = {'k0': 0.1, 'k1': uuid.UUID(int=4)}
    first_without = {'k0': None, 'k1': uuid.UUID(int=8)}
    rows: list[dict[str, Any]] = [
        last_with_value,
        first_without,
        {'k0': None, 'k1': uuid.UUID(int=9)},
    ]
    kept, cursor = split_rows(rows, CONFIDENCE_DESC, 2)
    assert kept == rows[:2]
    assert cursor is not None
    state = decode_cursor_state(cursor, CONFIDENCE_DESC)
    assert state.seg == 'n'
    clause = keyset_clause(CONFIDENCE_DESC, state.after, state.seg)
    assert clause.sql == ('s.class_confidence IS NULL AND s.crop_id < CAST(:ks1 AS uuid)')
    assert clause.params == {'ks1': uuid.UUID(int=8)}
    assert order_by(CONFIDENCE_DESC, 'n') == 'ORDER BY s.crop_id DESC'
    _kept, early = split_rows(rows, CONFIDENCE_DESC, 1)
    assert early is not None
    assert decode_cursor_state(early, CONFIDENCE_DESC).seg == 'v'
    assert keyset_clause(CONFIDENCE_DESC, state.after, 'v').sql.startswith(
        's.class_confidence IS NOT NULL'
    )


def test_a_segment_that_contradicts_its_values_is_refused() -> None:
    bad = encode_cursor('confidence:desc', [None, 'a' * 32], seg='v')
    with pytest.raises(CursorError, match='segment'):
        decode_cursor_state(bad, CONFIDENCE_DESC)


def test_a_cursor_of_another_sort_or_shape_is_refused() -> None:
    cursor = cursor_for_row(
        UPDATED, {'k0': dt.datetime(2026, 1, 1, tzinfo=dt.UTC), 'k1': uuid.UUID(int=1)}
    )
    with pytest.raises(CursorError, match='different sort'):
        decode_cursor_state(cursor, CONFIDENCE_DESC)
    short = encode_cursor('updated_at:desc', ['2026-01-01T00:00:00.000000+00:00'])
    with pytest.raises(CursorError, match='different sort'):
        decode_cursor_state(short, UPDATED)


@pytest.mark.parametrize(
    'after',
    [
        ['not a time', 'a' * 32],
        ['2026-01-01T00:00:00', 'a' * 32],
        ['2026-01-01T00:00:00+00:00', 'zz'],
    ],
)
def test_a_value_of_the_wrong_type_is_refused(after: list) -> None:
    with pytest.raises(CursorError):
        decode_cursor_state(encode_cursor('updated_at:desc', after), UPDATED)


def test_the_path_of_the_first_page_rides_in_the_cursor() -> None:
    row = {'k0': dt.datetime(2026, 1, 1, tzinfo=dt.UTC), 'k1': uuid.UUID(int=1)}
    cursor = cursor_for_row(UPDATED, row, {'total': 5}, path='walk')
    assert decode_cursor_state(cursor, UPDATED).path == 'walk'
    assert cursor_carry(cursor, sort_id='updated_at:desc') == {'total': 5}


def test_split_rows_gives_a_cursor_only_when_more_remain() -> None:
    rows = [
        {'k0': dt.datetime(2026, 1, i, tzinfo=dt.UTC), 'k1': uuid.UUID(int=i)} for i in (3, 2, 1)
    ]
    kept, nxt = split_rows(rows, UPDATED, 2)
    assert kept == rows[:2]
    assert nxt is not None
    assert decode_cursor_state(nxt, UPDATED).after == [rows[1]['k0'], rows[1]['k1']]
    assert split_rows(rows[:2], UPDATED, 2) == (rows[:2], None)
    assert split_rows([], UPDATED, 2) == ([], None)


def test_before_a_present_value_excludes_the_missing_rows() -> None:
    sql = before_clause(CONFIDENCE_DESC, [0.5, uuid.UUID(int=1)]).sql
    assert sql.startswith('s.class_confidence IS NOT NULL AND (s.class_confidence, s.crop_id) > ')


def test_before_a_missing_value_includes_every_present_row() -> None:
    clause = before_clause(CONFIDENCE_DESC, [None, uuid.UUID(int=1)])
    assert clause.sql == (
        '(s.class_confidence IS NOT NULL OR (s.class_confidence IS NULL AND '
        's.crop_id > CAST(:ks1 AS uuid)))'
    )
    assert set(clause.params) == {'ks1'}


def test_a_sort_with_two_nullable_keys_or_a_nullable_tiebreak_is_refused() -> None:
    with pytest.raises(ValueError, match='nullable'):
        sort_spec(
            'x',
            [
                SortKey('a', 'real', 'asc', nullable=True),
                SortKey('b', 'real', 'asc', nullable=True),
            ],
            tiebreak='t',
            tiebreak_kind='bigint',
        )
    with pytest.raises(ValueError, match='direction'):
        sort_spec('y', [], tiebreak='t', tiebreak_kind='bigint')


def test_a_wall_clock_time_round_trips_as_a_timestamp_without_a_zone() -> None:
    taken = sort_spec(
        'taken_at:desc',
        [SortKey('c.taken_local', 'timestamp', 'desc', nullable=True)],
        tiebreak='p.photo_key',
        tiebreak_kind='bigint',
    )
    wall = dt.datetime.fromisoformat('2026-03-04T05:06:07.250000')
    state = decode_cursor_state(cursor_for_row(taken, {'k0': wall, 'k1': 9}), taken)
    assert state.after == [wall, 9]
    assert 'CAST(:ks0 AS timestamp)' in keyset_clause(taken, state.after).sql
    with pytest.raises(CursorError, match='zone'):
        decode_cursor_state(
            encode_cursor('taken_at:desc', ['2026-03-04T05:06:07+00:00', 9], seg='v'), taken
        )
