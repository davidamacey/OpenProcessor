"""The statements of the object list's pages, locate and hidden counts, read as text (15b P1, P4, P5).

Offline: a scripted session answers each statement. The plans (which index each uses) are
``tests/db/test_item_reads.py``, run by the gate."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from sqlalchemy.dialects import postgresql

from src.db.queries.item_filter import FilterScope, item_filter_sql, visibility_clauses
from src.db.queries.keyset import CursorState
from src.db.repos.item_reads import (
    MAX_CLASS_BRANCHES,
    chosen_path,
    hidden_counts_rows,
    ids_to_item_keys,
    locate_rows,
    object_sort,
    read_item_page,
    resolve_scope,
)
from src.domain.item_filter import ItemFilter
from src.domain.list_totals import (
    ESTIMATE_SORT_BELOW,
    ESTIMATE_WALK_ABOVE,
    T_SORT,
    TOTAL_CAP,
    Total,
)
from src.services.curation.crop_browse import CROP_SORT_FIELDS
from src.services.curation.list_counts import list_total
from src.services.curation.list_cursor import CursorError, decode_cursor_state, encode_cursor


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

PROJECT = uuid.UUID(int=1)
EXTRA = visibility_clauses(include_test=False, include_excluded=False)
NOW = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)


class _Result:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = [SimpleNamespace(_mapping=r, **r) for r in rows]

    def __iter__(self) -> Any:
        return iter(self._rows)

    def all(self) -> list[Any]:
        return self._rows

    def scalar_one_or_none(self) -> Any:
        return self._rows[0] if self._rows else None

    def first(self) -> Any:
        return self._rows[0] if self._rows else None

    def scalar_one(self) -> Any:
        return next(iter(self._rows[0]._mapping.values()))


class _Session:
    def __init__(self, *answers: list[dict[str, Any]]) -> None:
        self.sql: list[str] = []
        self.params: list[dict[str, Any]] = []
        self._answers = list(answers)

    def begin_nested(self) -> Any:
        class _Savepoint:
            async def __aenter__(self) -> None:
                return None

            async def __aexit__(self, *exc: Any) -> bool:
                return False

        return _Savepoint()

    async def execute(self, statement: Any, params: Any = None) -> _Result:
        compiled = statement.compile(dialect=postgresql.dialect())
        rendered = ' '.join(str(compiled).split())
        if rendered.startswith('SET LOCAL'):
            return _Result([])
        self.sql.append(rendered)
        self.params.append({**compiled.params, **(params or {})})
        return _Result(self._answers.pop(0) if self._answers else [])


def _run(coro: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coro, 10))


def _page(session: _Session, f: ItemFilter, sort_id: str, **kw: Any):
    scope = kw.pop('scope', FilterScope())
    return _run(
        read_item_page(
            cast('AsyncSession', session),
            PROJECT,
            f,
            scope,
            object_sort(sort_id),
            state=kw.pop('state', None),
            limit=kw.pop('limit', 2),
            total=kw.pop('total', Total.exact(5)),
            extra=EXTRA,
        )
    )


def _row(i: int, **keys: Any) -> dict[str, Any]:
    return {'item_key': i, 'crop_id': uuid.UUID(int=i), 'k0': NOW, 'k1': uuid.UUID(int=i), **keys}


@pytest.mark.parametrize('field', sorted(CROP_SORT_FIELDS))
@pytest.mark.parametrize('direction', ['asc', 'desc'])
def test_every_crop_sort_has_a_keyset_form(field: str, direction: str) -> None:
    sort = object_sort(f'{field}:{direction}')
    assert sort.spec.sort_id == f'{field}:{direction}'
    assert sort.spec.keys[0].direction == direction
    # the tiebreak follows the last key, except where an index runs its last column the other way
    against = field == 'detector_confidence'
    assert sort.spec.keys[-1].direction == (
        {'asc': 'desc', 'desc': 'asc'}[direction] if against else direction
    )


def test_the_cluster_fit_sort_reads_the_membership_score_of_the_serving_partition() -> None:
    session = _Session([{**_row(1), 'k0': 0.9, 'k1': 1}])
    _page(session, ItemFilter(), 'cluster_score:desc')
    sql = session.sql[0]
    assert 'JOIN cluster_memberships m ON m.partition_id = (SELECT a.serving_partition_id' in sql
    assert 'm.subject_key = s.item_key AND m.score IS NOT NULL' in sql
    assert 'ORDER BY m.score DESC, s.item_key DESC' in sql
    assert 'a.project_id = %(flt_project)s' in sql or 'a.project_id = :flt_project' in sql
    assert session.params[0]['flt_project'] == PROJECT


def test_the_probe_entropy_sort_joins_the_probe_row_and_puts_unscored_items_last() -> None:
    session = _Session([])
    _page(session, ItemFilter(), 'probe_entropy:desc')
    sql = session.sql[0]
    assert 'LEFT JOIN probe_predictions pp ON pp.item_key = s.item_key' in sql
    assert 'ORDER BY pp.entropy DESC' in sql
    assert 'pp.entropy IS NOT NULL' in sql


def test_the_vlm_confidence_rank_sort_is_a_state_sort_low_first_then_detector_confidence() -> None:
    sort = object_sort('vlm_confidence_rank:asc')
    assert not sort.walkable
    assert [k.direction for k in sort.spec.keys] == ['asc', 'desc', 'desc']
    assert "WHEN 'low' THEN 1" in sort.spec.keys[0].expr
    assert sort.spec.keys[1].expr == 'coalesce(s.detector_confidence, -1.0)'
    assert not any(k.nullable for k in sort.spec.keys)  # no row is set apart by a missing value
    assert [k.direction for k in object_sort('vlm_confidence_rank:desc').spec.keys] == [
        'desc',
        'asc',
        'asc',
    ]


def test_an_unknown_sort_is_refused() -> None:
    with pytest.raises(ValueError, match='unknown sort'):
        object_sort('nope:asc')
    with pytest.raises(ValueError, match='direction'):
        object_sort('updated_at:sideways')


def test_one_statement_reads_a_page_with_one_more_row_than_asked() -> None:
    session = _Session([_row(3), _row(2), _row(1)])
    page = _page(session, ItemFilter(), 'updated_at:desc')
    assert len(page.rows) == 3
    assert page.path == 'sort'
    assert len(session.sql) == 1
    sql = session.sql[0]
    assert 'FROM item_state s' in sql
    assert 'ORDER BY s.updated_at DESC, s.crop_id DESC' in sql
    assert 'LIMIT %(param_1)s' in sql
    assert session.params[0]['flt_project'] == PROJECT
    assert 'OFFSET' not in sql


def test_a_later_page_resumes_after_the_cursor_values() -> None:
    state = CursorState([NOW, uuid.UUID(int=9)], 'v', 'sort')
    session = _Session([])
    _page(session, ItemFilter(), 'updated_at:desc', state=state)
    assert (
        '(s.updated_at, s.crop_id) < (CAST(%(ks0)s AS timestamptz), CAST(%(ks1)s AS uuid))'
        in (session.sql[0])
    )
    assert session.params[0]['ks0'] == NOW


def test_a_class_filter_of_few_classes_reads_one_branch_per_class_and_validated_value() -> None:
    scope = FilterScope(class_family=(3, 9))
    session = _Session([])
    _page(session, ItemFilter(class_names=['car']), 'updated_at:desc', scope=scope)
    sql = session.sql[0]
    assert sql.count('UNION ALL') == 3
    assert sql.count('s.class_validated = TRUE') == 2
    assert sql.count('s.class_validated = FALSE') == 2
    assert sql.count('LIMIT') == 5  # four branches and the outer page
    assert 's.class_id = ANY' not in sql


def test_many_classes_or_another_sort_read_one_statement() -> None:
    many = FilterScope(class_family=tuple(range(MAX_CLASS_BRANCHES + 1)))
    session = _Session([])
    _page(session, ItemFilter(class_names=['x']), 'updated_at:desc', scope=many)
    assert 'UNION ALL' not in session.sql[0]
    session = _Session([])
    _page(
        session,
        ItemFilter(class_names=['x']),
        'created_at:desc',
        scope=FilterScope(class_family=(1,)),
    )
    assert 'UNION ALL' not in session.sql[0]


def test_a_missing_last_sort_reads_present_values_then_the_missing_ones() -> None:
    present = [{**_row(1), 'k0': 0.4}]
    missing = [{**_row(2), 'k0': None}, {**_row(3), 'k0': None}]
    session = _Session(present, missing)
    page = _page(session, ItemFilter(), 'confidence:desc', limit=2)
    assert [r['item_key'] for r in page.rows] == [1, 2, 3]
    assert 's.class_confidence IS NOT NULL' in session.sql[0]
    assert 's.class_confidence IS NULL' in session.sql[1]
    assert 'ORDER BY s.crop_id DESC' in session.sql[1]
    assert session.params[1]['param_1'] == 2  # the page still lacks two rows


def test_a_cursor_in_the_missing_segment_resumes_there() -> None:
    state = CursorState([None, uuid.UUID(int=7)], 'n', 'sort')
    session = _Session([])
    _page(session, ItemFilter(), 'confidence:desc', state=state)
    assert len(session.sql) == 1
    assert 's.class_confidence IS NULL AND s.crop_id < CAST(%(ks1)s AS uuid)' in session.sql[0]


@pytest.mark.parametrize(
    ('sort_id', 'items_column', 'index_note'),
    [
        ('created_at:desc', 'i.created_at', 'X28'),
        ('crop_area_norm:asc', 'i.sort_area', 'X29'),
        ('crop_rank_in_image:desc', 'i.sort_rank', 'X30'),
    ],
)
def test_the_walk_of_an_items_sort_drives_from_items_and_orders_by_its_columns(
    sort_id: str, items_column: str, index_note: str
) -> None:
    direction = sort_id.partition(':')[2].upper()
    session = _Session([])
    _page(session, ItemFilter(), sort_id, total=Total.exact(T_SORT + 1))
    sql = session.sql[0]
    assert 'FROM items i JOIN item_state s ON s.item_key = i.item_key' in sql, index_note
    assert 'i.project_id = %(flt_project)s' in sql
    assert 's.project_id = %(flt_project)s' in sql
    assert f'ORDER BY {items_column} {direction}, i.crop_id {direction}' in sql
    assert f'{items_column} AS k0, i.crop_id AS k1' in sql


def test_the_sort_path_of_an_items_sort_reads_the_item_state_copies() -> None:
    session = _Session([])
    _page(session, ItemFilter(), 'crop_area_norm:asc', total=Total.exact(500))
    sql = session.sql[0]
    assert 'FROM item_state s' in sql
    assert 'JOIN items' not in sql
    assert 'ORDER BY s.area ASC, s.crop_id ASC' in sql


def test_the_guard_that_trips_rereads_the_page_on_the_items_walk() -> None:
    rows = [{**_row(i), 'k0': 0.5, 'm_n': T_SORT + 1} for i in range(1, 4)]
    session = _Session(rows, [_row(1)])
    _page(session, ItemFilter(), 'crop_area_norm:asc', total=Total.not_counted())
    assert 'count(*) OVER () AS m_n' in session.sql[0]
    assert 'FROM items i JOIN item_state s' in session.sql[1]


@pytest.mark.parametrize(
    ('way', 'present', 'missing'),
    [
        ('desc', 'ORDER BY s.detector_confidence DESC, s.item_key ASC', 'ORDER BY s.item_key ASC'),
        ('asc', 'ORDER BY s.detector_confidence ASC, s.item_key DESC', 'ORDER BY s.item_key DESC'),
    ],
)
def test_the_detector_confidence_sort_follows_the_index_and_breaks_ties_on_the_item_key(
    way: str, present: str, missing: str
) -> None:
    session = _Session([])
    _page(session, ItemFilter(), f'detector_confidence:{way}', limit=1, total=Total.exact(5))
    assert 's.detector_confidence IS NOT NULL' in session.sql[0]
    assert present in session.sql[0]
    assert missing in session.sql[1]
    assert 'crop_id' not in session.sql[1].partition('ORDER BY')[2]


def test_a_detector_confidence_cursor_minted_with_a_crop_id_tiebreak_is_refused() -> None:
    sort = object_sort('detector_confidence:desc').spec
    old = encode_cursor('detector_confidence:desc', [0.5, str(uuid.UUID(int=7))], seg='v')
    with pytest.raises(CursorError):
        decode_cursor_state(old, sort)


def test_a_count_sort_joins_what_it_reads_and_a_class_name_sort_binds_the_order() -> None:
    session = _Session([])
    _page(session, ItemFilter(), 'mistakenness_score:desc')
    assert 'LEFT JOIN item_scores sc' in session.sql[0]
    assert session.params[0]['flt_score_kind'] == 'mistakenness'
    assert 'sc.score IS NOT NULL' in session.sql[0]


@pytest.mark.parametrize(
    ('total', 'sort_id', 'expected'),
    [
        (Total.exact(500), 'updated_at:desc', 'sort'),
        (Total.exact(T_SORT), 'updated_at:desc', 'sort'),
        (Total.exact(T_SORT + 1), 'updated_at:desc', 'walk'),
        (Total.exact(T_SORT + 1), 'created_at:desc', 'walk'),
        (Total.exact(T_SORT + 1), 'validated:desc', 'sort'),
        (Total(TOTAL_CAP, capped=True), 'updated_at:desc', 'guard'),
        (Total(TOTAL_CAP, capped=True), 'validated:desc', 'sort'),
        (Total.not_counted(), 'updated_at:desc', 'guard'),
    ],
)
def test_the_first_page_chooses_its_path(total: Total, sort_id: str, expected: str) -> None:
    assert chosen_path(object_sort(sort_id), total, None) == expected


CAPPED = Total(TOTAL_CAP, capped=True)


@pytest.mark.parametrize(
    ('estimate', 'expected'),
    [
        (ESTIMATE_WALK_ABOVE + 1, 'walk'),
        (ESTIMATE_WALK_ABOVE, 'guard'),
        (T_SORT, 'guard'),
        (ESTIMATE_SORT_BELOW, 'guard'),
        (ESTIMATE_SORT_BELOW - 1, 'sort'),
        (0, 'sort'),
        (None, 'guard'),
    ],
)
def test_a_capped_count_leaves_the_path_to_the_planner_estimate_when_it_is_far_from_t_sort(
    estimate: int | None, expected: str
) -> None:
    assert chosen_path(object_sort('updated_at:desc'), CAPPED, None, estimate) == expected


def test_an_estimate_never_overrules_an_exact_total_a_cursor_or_a_sort_without_a_walk() -> None:
    assert chosen_path(object_sort('updated_at:desc'), Total.exact(5), None, 10**9) == 'sort'
    assert chosen_path(object_sort('updated_at:desc'), Total.not_counted(), None, 10**9) == 'guard'
    assert chosen_path(object_sort('validated:desc'), CAPPED, None, 10**9) == 'sort'
    state = CursorState([NOW, uuid.UUID(int=1)], 'v', 'sort')
    assert chosen_path(object_sort('updated_at:desc'), CAPPED, state, 10**9) == 'sort'


def _plan(rows: int) -> list[dict[str, Any]]:
    return [{'QUERY PLAN': [{'Plan': {'Node Type': 'Seq Scan', 'Plan Rows': rows}}]}]


def test_a_far_above_estimate_walks_at_once_without_the_guard() -> None:
    session = _Session(_plan(ESTIMATE_WALK_ABOVE + 1), [_row(1), _row(2)])
    page = _page(session, ItemFilter(), 'updated_at:desc', total=CAPPED)
    assert page.path == 'walk'
    assert session.sql[0].startswith('EXPLAIN (FORMAT JSON) SELECT 1 FROM item_state s')
    assert not any('count(*) OVER' in s for s in session.sql)
    assert [r['item_key'] for r in page.rows] == [1, 2]


def test_a_far_below_estimate_reads_the_sort_path_without_the_guard() -> None:
    session = _Session(_plan(ESTIMATE_SORT_BELOW - 1), [_row(1), _row(2)])
    page = _page(session, ItemFilter(), 'updated_at:desc', total=CAPPED)
    assert page.path == 'sort'
    assert not any('count(*) OVER' in s for s in session.sql)
    assert 'LIMIT' in session.sql[-1]


def test_a_near_estimate_keeps_the_guard() -> None:
    session = _Session(_plan(T_SORT), [{**_row(1), 'm_n': 40}])
    page = _page(session, ItemFilter(), 'updated_at:desc', total=CAPPED)
    assert page.path == 'sort'
    assert 'count(*) OVER () AS m_n' in session.sql[-1]


def test_an_exact_total_plans_nothing() -> None:
    session = _Session([_row(1)])
    _page(session, ItemFilter(), 'updated_at:desc', total=Total.exact(5))
    assert not any(s.startswith('EXPLAIN') for s in session.sql)


def test_a_cursor_keeps_the_path_the_first_page_chose() -> None:
    state = CursorState([NOW, uuid.UUID(int=1)], 'v', 'walk')
    assert chosen_path(object_sort('updated_at:desc'), Total.exact(5), state) == 'walk'


def test_a_capped_page_reads_inside_a_guard_and_switches_to_the_walk_when_it_trips() -> None:
    tripped = [{**_row(1), 'm_n': T_SORT + 1}]
    walk = [_row(1), _row(2)]
    session = _Session(_plan(T_SORT), tripped, walk)
    page = _page(session, ItemFilter(), 'updated_at:desc', total=CAPPED)
    assert page.path == 'walk'
    assert 'count(*) OVER () AS m_n' in session.sql[1]
    assert session.params[1]['param_1'] == T_SORT + 1
    assert 'count(*) OVER' not in session.sql[2]
    assert [r['item_key'] for r in page.rows] == [1, 2]


def test_a_guard_that_holds_serves_the_sort_path() -> None:
    session = _Session(_plan(T_SORT), [{**_row(1), 'm_n': 40}])
    page = _page(session, ItemFilter(), 'updated_at:desc', total=CAPPED)
    assert page.path == 'sort'
    assert len(session.sql) == 2


def test_names_resolve_to_a_class_family_and_unknown_names_are_proposals() -> None:
    rows = [
        {'class_id': 1, 'name_key': 'car', 'merged_into': None, 'deprecated': False},
        {'class_id': 2, 'name_key': 'automobile', 'merged_into': 1, 'deprecated': True},
        {'class_id': 3, 'name_key': 'bus', 'merged_into': None, 'deprecated': False},
    ]
    session = _Session(rows)
    scope = _run(
        resolve_scope(
            cast('AsyncSession', session),
            PROJECT,
            ItemFilter(class_names=['Car', 'Ghost'], exclude_class_names=['bus'], class_id=1),
        )
    )
    assert scope.class_family == (1, 2)
    assert scope.proposal_names == ('Ghost',)
    assert scope.exclude_family == (3,)
    assert scope.class_id_family == (1, 2)


def test_a_filter_with_no_class_terms_reads_no_registry() -> None:
    session = _Session()
    assert _run(resolve_scope(cast('AsyncSession', session), PROJECT, ItemFilter())) == FilterScope(
        project_id=PROJECT
    )
    assert session.sql == []


def test_locate_reads_the_item_then_the_rows_before_it_then_the_row_before() -> None:
    own = {**_row(5), 'k0': NOW}
    session = _Session([{'one': 1}], [own], [{'count': 3}], [_row(4)])
    found = _run(
        locate_rows(
            cast('AsyncSession', session),
            PROJECT,
            ItemFilter(),
            FilterScope(),
            object_sort('updated_at:desc'),
            uuid.UUID(int=5),
            extra=EXTRA,
        )
    )
    assert found.own is not None
    assert found.before == Total(3)
    assert found.previous is not None
    queries = list(session.sql)
    assert 'FROM items' in queries[0]
    assert '(s.updated_at, s.crop_id) > (' in queries[2]
    assert 'ORDER BY s.updated_at ASC, s.crop_id ASC LIMIT %(param_1)s' in queries[2]
    assert 'ORDER BY s.updated_at ASC, s.crop_id ASC' in queries[3]
    assert 'OFFSET' not in ' '.join(session.sql)


def test_locate_counts_the_rows_before_a_sort_without_an_item_state_index_unordered() -> None:
    session = _Session([{'one': 1}], [{**_row(5), 'k0': 0.5}], [{'count': 3}], [_row(4)])
    _run(
        locate_rows(
            cast('AsyncSession', session), PROJECT, ItemFilter(), FilterScope(),
            object_sort('crop_area_norm:asc'), uuid.UUID(int=5), extra=EXTRA,
        )
    )  # fmt: skip
    assert 'ORDER BY' not in session.sql[2]


def test_locate_of_an_absent_or_filtered_item_says_which() -> None:
    session = _Session([])
    gone = _run(
        locate_rows(
            cast('AsyncSession', session), PROJECT, ItemFilter(), FilterScope(),
            object_sort('updated_at:desc'), uuid.UUID(int=5), extra=EXTRA,
        )
    )  # fmt: skip
    assert not gone.exists
    session = _Session([{'one': 1}], [])
    hidden = _run(
        locate_rows(
            cast('AsyncSession', session), PROJECT, ItemFilter(), FilterScope(),
            object_sort('updated_at:desc'), uuid.UUID(int=5), extra=EXTRA,
        )
    )  # fmt: skip
    assert hidden.exists
    assert hidden.own is None


def test_hidden_counts_use_the_summary_for_summary_filters_and_a_capped_count_otherwise() -> None:
    session = _Session([{'sum': 4}], [{'sum': 2}])
    result = _run(
        hidden_counts_rows(
            cast('AsyncSession', session), PROJECT, ItemFilter(), FilterScope(),
            include_test=False, include_excluded=False,
        )
    )  # fmt: skip
    assert (result.test_holdout, result.excluded, result.capped) == (4, 2, False)
    assert all('sum_items_now' in s for s in session.sql)
    session = _Session([{'count': 7}])
    result = _run(
        hidden_counts_rows(
            cast('AsyncSession', session), PROJECT, ItemFilter(origin=['detector']), FilterScope(),
            include_test=False, include_excluded=True,
        )
    )  # fmt: skip
    assert (result.test_holdout, result.excluded) == (7, 0)
    assert any('s.holdout' in s for s in session.sql)


QUEUE_PREDICATE = "NOT s.excluded AND s.region_status = 'verify_rejected'"


def test_a_list_with_its_own_predicate_is_counted_not_summed() -> None:
    """A queue's predicate beyond the filter fields (the regions queue under ``region_status``) is
    not a summary key: the total counts it, where a summary sum would serve every item."""
    f = ItemFilter()
    where = item_filter_sql(f, FilterScope(), extra=[*EXTRA, QUEUE_PREDICATE])
    session = _Session([{'count': 3}])
    total = _run(
        list_total(
            cast('AsyncSession', session), PROJECT, f, FilterScope(), where,
            include_test=False, include_excluded=False, extra_filter=[QUEUE_PREDICATE],
        )
    )  # fmt: skip
    assert total.n == 3
    assert not any('sum_items_now' in s for s in session.sql)
    assert any("region_status = 'verify_rejected'" in s for s in session.sql)


def test_a_list_without_one_still_reads_the_summary() -> None:
    f = ItemFilter()
    session = _Session([{'sum': 9}])
    total = _run(
        list_total(
            cast('AsyncSession', session), PROJECT, f, FilterScope(),
            item_filter_sql(f, FilterScope(), extra=EXTRA),
            include_test=False, include_excluded=False,
        )
    )  # fmt: skip
    assert total.n == 9
    assert all('sum_items_now' in s for s in session.sql)


def test_hidden_counts_follow_the_lists_own_predicate() -> None:
    session = _Session([{'count': 1}], [{'count': 0}])
    result = _run(
        hidden_counts_rows(
            cast('AsyncSession', session), PROJECT, ItemFilter(), FilterScope(),
            include_test=False, include_excluded=False, extra_filter=[QUEUE_PREDICATE],
        )
    )  # fmt: skip
    assert result.test_holdout == 1
    assert not any('sum_items_now' in s for s in session.sql)
    assert all("region_status = 'verify_rejected'" in s for s in session.sql)


def test_the_filter_text_in_a_page_is_the_filters_own_text() -> None:
    f = ItemFilter(label_source='human')
    where = item_filter_sql(f, FilterScope(), extra=EXTRA)
    session = _Session([])
    _page(session, f, 'updated_at:desc')
    assert 's.label_source = %(flt0)s' in where.where.replace(':flt0', '%(flt0)s')
    assert 's.label_source = %(flt0)s' in session.sql[0]


def test_the_location_policy_is_read_only_for_a_filter_with_a_location_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[uuid.UUID] = []

    async def settings(_session: Any, project_id: uuid.UUID) -> Any:
        asked.append(project_id)
        return SimpleNamespace(location_policy='store_coarse')

    monkeypatch.setattr('src.db.repos.item_reads.settings_repo.get_settings', settings)
    plain = _run(resolve_scope(cast('AsyncSession', _Session()), PROJECT, ItemFilter()))
    assert plain.location_policy is None
    assert asked == []
    scope = _run(
        resolve_scope(cast('AsyncSession', _Session()), PROJECT, ItemFilter(has_location=True))
    )
    assert scope.location_policy == 'store_coarse'
    assert asked == [PROJECT]

    async def no_row(_session: Any, _project_id: uuid.UUID) -> None:
        return None

    monkeypatch.setattr('src.db.repos.item_reads.settings_repo.get_settings', no_row)
    absent = _run(
        resolve_scope(cast('AsyncSession', _Session()), PROJECT, ItemFilter(has_location=False))
    )
    assert absent.location_policy == 'store'


def test_crop_ids_become_keys_by_set_in_the_order_asked_with_missing_ids_dropped() -> None:
    rows = [
        {'item_key': 11, 'crop_id': uuid.UUID(int=1)},
        {'item_key': 22, 'crop_id': uuid.UUID(int=2)},
    ]
    session = _Session(rows)
    keys = _run(
        ids_to_item_keys(
            cast('AsyncSession', session),
            PROJECT,
            [uuid.UUID(int=2), uuid.UUID(int=9), uuid.UUID(int=1)],
        )
    )
    assert keys == [22, 11]
    assert len(session.sql) == 1
    assert '= ANY' in session.sql[0]
