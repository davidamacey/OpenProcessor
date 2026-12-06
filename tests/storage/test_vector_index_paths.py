"""The search path a filter takes and the statements of each path (offline: text and bound values).

The statements run in ``tests/db/test_vector_search.py``.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any, cast

import pytest

from src.db.queries.item_filter import FilterSql
from src.db.repos import vector_search
from src.db.repos.vector_search import Hit
from src.db.vector_ddl import VectorDdlError
from src.domain.embedding_spaces import Target
from src.services.vector_index import paths
from src.services.vector_index.search import best_per_item, search_space


PROJECT = uuid.uuid4()
TABLE = 'vec.v7_i_pe_item_v1'
BOX_TABLE = 'vec.v7_b_pe_box_v1'
FRAME_TABLE = 'vec.v7_f_pe_frame_v1'
FACE_TABLE = 'vec.v7_x_arcface_v1'


class _Result:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def all(self) -> list[Any]:
        return self._rows

    def scalar_one(self) -> int:
        return int(self._rows[0])

    def scalar_one_or_none(self) -> Any:
        return self._rows[0] if self._rows else None


class _Session:
    """Records each statement and its values; ``counts`` answers the two count statements in order."""

    def __init__(
        self, counts: list[int], rows: list[Any] | None = None, lists: int | None = 16
    ) -> None:
        self.counts = list(counts)
        self.rows = rows or []
        self.lists = lists
        self.statements: list[tuple[str, dict[str, Any]]] = []

    async def execute(self, statement: Any, values: dict[str, Any] | None = None) -> _Result:
        sql = str(statement)
        self.statements.append((sql, values or {}))
        if sql.startswith('SELECT count(*)'):
            return _Result([self.counts.pop(0)])
        if sql.startswith('SELECT set_config'):
            return _Result([])
        if sql.startswith('SELECT substring('):
            return _Result([] if self.lists is None else [str(self.lists)])
        return _Result(self.rows)


def _row(item_key: int, d: float, **extra: Any) -> Any:
    return type('Row', (), {'item_key': item_key, 'd': d, **extra})()


def _space(target: Target, table: str) -> Any:
    return type('Space', (), {'target': target, 'vector_table': table})()


def _run(session: _Session, space: Any, **kw: Any) -> Any:
    where = kw.pop('where', FilterSql('s.holdout = FALSE', {}))
    return asyncio.run(
        search_space(cast('Any', session), PROJECT, space, '[1,2]', where, depth=10, **kw)
    )


@pytest.mark.parametrize(
    ('rows', 'path'),
    [
        (0, paths.SearchPath.EXACT),
        (paths.EXACT_MAX_ROWS, paths.SearchPath.EXACT),
        (paths.EXACT_MAX_ROWS + 1, paths.SearchPath.PREFILTER),
        (paths.PLAIN_MIN_ROWS, paths.SearchPath.PREFILTER),
        (paths.PLAIN_MIN_ROWS + 1, paths.SearchPath.PLAIN),
    ],
)
def test_the_filtered_row_count_picks_the_path(rows: int, path: paths.SearchPath) -> None:
    assert paths.choose_path(rows) is path


def test_a_plain_search_reads_the_default_share_of_the_lists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(paths.PROBES_PERCENT_ENV, raising=False)
    plain = paths.scan_settings(paths.SearchPath.PLAIN, 30, kept=10**6, lists=1024)
    assert plain == vector_search.ScanSettings(128, paths.EPSILON, prefilter=False)
    with pytest.raises(ValueError, match='exact'):
        paths.scan_settings(paths.SearchPath.EXACT, 30, kept=10, lists=1024)


def test_a_prefiltered_search_turns_prefilter_on_and_reads_enough_lists_for_its_depth() -> None:
    narrow = paths.scan_settings(
        paths.SearchPath.PREFILTER, 2_000, kept=20_000, lists=1024, percent=12.5
    )
    assert narrow.prefilter
    assert narrow.probes == 410
    wide = paths.scan_settings(
        paths.SearchPath.PREFILTER, 10, kept=150_000, lists=1024, percent=12.5
    )
    assert wide.probes == 128


def test_the_share_of_the_lists_is_the_one_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(paths.PROBES_PERCENT_ENV, '25')
    assert paths.scan_settings(paths.SearchPath.PLAIN, 10, kept=10**6, lists=1024).probes == 256
    monkeypatch.setenv(paths.PROBES_PERCENT_ENV, '0')
    with pytest.raises(ValueError, match=paths.PROBES_PERCENT_ENV):
        paths.probes_percent()


def test_the_settings_are_bound_as_text_for_set_config() -> None:
    values = vector_search.scan_values(vector_search.ScanSettings(40, 1.9, prefilter=True))
    assert values == {'probes': '40', 'epsilon': '1.9', 'prefilter': 'on'}
    assert vector_search.SCAN_SETTINGS_SQL.count('true)') == 3  # each for the transaction only


def test_an_empty_scope_answers_without_a_search() -> None:
    session = _Session(counts=[0, 4])
    out = _run(session, _space(Target.ITEM, TABLE))
    assert out.hits == []
    assert out.path is None
    assert out.unembedded == 4
    assert len(session.statements) == 2


def test_a_small_scope_is_read_exactly_and_sorted_by_distance() -> None:
    session = _Session(counts=[50, 0], rows=[_row(2, 0.1), _row(1, 0.3)])
    out = _run(session, _space(Target.ITEM, TABLE))
    assert out.path is paths.SearchPath.EXACT
    sql, values = session.statements[-1]
    assert 'MATERIALIZED' in sql
    assert 'ORDER BY d, item_key' in sql
    assert f'JOIN {TABLE} v ON v.subject_key = s.item_key' in sql
    assert 's.project_id = :search_project' in sql
    assert values['search_project'] == PROJECT
    assert not any('set_config' in s for s, _ in session.statements)
    assert [h.item_key for h in out.hits] == [2, 1]


def _ten_rows() -> list[Any]:
    return [_row(k, 1.0 - k / 20) for k in range(1, 11)]


def test_a_middle_scope_is_read_by_the_index_with_the_filter_as_a_prefiltered_subplan() -> None:
    session = _Session(counts=[paths.EXACT_MAX_ROWS + 1, 0], rows=_ten_rows())
    out = _run(session, _space(Target.ITEM, TABLE))
    assert out.path is paths.SearchPath.PREFILTER
    lists_sql, lists_values = session.statements[-3]
    assert 'reloptions' in lists_sql
    assert lists_values['index'].startswith('vec.rq_v7_i_pe_item_v1_')
    settings_sql, settings_values = session.statements[-2]
    assert 'vchordrq.probes' in settings_sql
    assert settings_values['prefilter'] == 'on'
    sql, _ = session.statements[-1]
    assert 'MATERIALIZED' not in sql
    assert (
        'EXISTS (SELECT 1 FROM item_state s WHERE s.item_key = v.subject_key '
        'AND s.project_id = :search_project AND s.holdout = FALSE OFFSET 0)'
    ) in sql
    assert 'ORDER BY v.embedding <=> CAST(:search_vector AS halfvec) LIMIT' in sql
    assert [h.item_key for h in out.hits] == list(range(10, 0, -1))  # sorted again by distance


def test_a_large_scope_is_a_plain_index_scan_with_the_filter_on_its_rows() -> None:
    session = _Session(counts=[paths.PLAIN_MIN_ROWS + 1, 0], rows=_ten_rows())
    out = _run(session, _space(Target.ITEM, TABLE))
    assert out.path is paths.SearchPath.PLAIN
    _, settings_values = session.statements[-2]
    assert settings_values == {'probes': '2', 'epsilon': '1.9', 'prefilter': 'off'}
    sql, _ = session.statements[-1]
    assert 'EXISTS' not in sql
    assert 's.holdout = FALSE' in sql


def test_a_space_with_no_index_yet_is_read_exactly() -> None:
    session = _Session(counts=[paths.PLAIN_MIN_ROWS + 1, 0], rows=_ten_rows(), lists=None)
    out = _run(session, _space(Target.ITEM, TABLE))
    assert out.path is paths.SearchPath.EXACT
    assert not any('set_config' in s for s, _ in session.statements)
    assert 'MATERIALIZED' in session.statements[-1][0]


def test_a_short_prefiltered_answer_falls_back_to_the_exact_read() -> None:
    """The probed lists held fewer survivors than wanted: the exact read, bounded by the cap, answers."""
    session = _Session(counts=[paths.EXACT_MAX_ROWS + 1, 0], rows=[_row(1, 0.5), _row(2, 0.2)])
    out = _run(session, _space(Target.ITEM, TABLE))
    assert out.path is paths.SearchPath.EXACT
    assert 'EXISTS (SELECT 1' in session.statements[-2][0]
    assert 'MATERIALIZED' in session.statements[-1][0]
    assert len(out.hits) == 2


def test_the_query_own_subject_is_left_out() -> None:
    session = _Session(counts=[5, 0])
    _run(session, _space(Target.ITEM, TABLE), excluded_key=9)
    sql, values = session.statements[-1]
    assert 's.item_key <> :search_excluded' in sql
    assert values['search_excluded'] == 9


def test_a_box_space_joins_box_state_and_keeps_each_items_best_box() -> None:
    rows = [
        _row(1, 0.1, box_id='b1', stale=False),
        _row(1, 0.2, box_id='b2', stale=True),
        _row(2, 0.3, box_id='b1', stale=True),
    ]
    session = _Session(counts=[5, 0], rows=rows)
    out = _run(session, _space(Target.BOX, BOX_TABLE), excluded_key=77)
    sql, _ = session.statements[-1]
    assert 'box_state bs JOIN item_state s' in sql
    assert f'JOIN {BOX_TABLE} v ON v.subject_key = bs.box_key' in sql
    assert 'v.input_rev <> s.region_revision' in sql
    assert 'bs.box_key <> :search_excluded' in sql
    assert [(h.item_key, h.box_id, h.stale) for h in out.hits] == [
        (1, 'b1', False),
        (2, 'b1', True),
    ]


def test_best_per_item_keeps_the_first_hit_of_each_item_up_to_the_depth() -> None:
    hits = [Hit(1, 0.1), Hit(1, 0.2), Hit(2, 0.3), Hit(3, 0.4)]
    assert [h.item_key for h in best_per_item(hits, 2)] == [1, 2]


def test_the_score_is_one_minus_the_cosine_distance() -> None:
    assert Hit(1, 0.25).score == pytest.approx(0.75)


@pytest.mark.parametrize('name', ['items', 'vec.v7_i_x; DROP TABLE items', 'vec.v7_z_pe_item_v1'])
def test_a_table_name_outside_the_form_never_reaches_a_statement(name: str) -> None:
    session = _Session(counts=[1])
    with pytest.raises(VectorDdlError):
        asyncio.run(
            vector_search.count_filtered(
                cast('Any', session),
                PROJECT,
                target=Target.ITEM,
                table=name,
                where='',
                params={},
                cap=5,
            )
        )
    assert session.statements == []


def test_a_target_that_is_not_an_item_or_box_space_is_refused() -> None:
    with pytest.raises(ValueError, match='not item_text'):
        asyncio.run(
            vector_search.count_filtered(
                cast('Any', _Session([1])),
                PROJECT,
                target=Target.ITEM_TEXT,
                table=TABLE,
                where='',
                params={},
                cap=5,
            )
        )


def test_a_frame_space_is_searched_over_photo_state_by_photo_key() -> None:
    """The library filter (conjuncts over ``photo_state s``) runs inside the vector search."""
    session = _Session(counts=[5, 2], rows=[_row(12, 0.1), _row(11, 0.4)])
    where = FilterSql('s.favourite AND s.photo_key <> :flt7', {'flt7': 3})
    out = _run(session, _space(Target.FRAME, FRAME_TABLE), where=where, excluded_key=9)
    count_sql, _ = session.statements[0]
    assert 'FROM photo_state s WHERE' in count_sql
    assert (
        f'(SELECT true FROM {FRAME_TABLE} v WHERE v.subject_key = s.photo_key) IS NOT NULL'
    ) in count_sql
    missing_sql, _ = session.statements[1]
    assert 'FROM photo_state s WHERE' in missing_sql
    assert 'item_state' not in missing_sql
    sql, values = session.statements[-1]
    assert 'FROM photo_state s JOIN' in sql
    assert f'JOIN {FRAME_TABLE} v ON v.subject_key = s.photo_key' in sql
    assert 's.photo_key AS item_key' in sql
    assert 's.favourite AND s.photo_key <> :flt7' in sql
    assert 's.photo_key <> :search_excluded' in sql
    assert 'item_state' not in sql
    assert values['flt7'] == 3
    assert values['search_excluded'] == 9
    assert [h.item_key for h in out.hits] == [12, 11]
    assert out.unembedded == 2


def test_a_frame_space_reads_depth_hits_and_each_photo_once() -> None:
    session = _Session(counts=[5, 0], rows=[_row(k, k / 100) for k in range(1, 30)])
    out = _run(session, _space(Target.FRAME, FRAME_TABLE))
    assert len(out.hits) == 10
    sql_values = session.statements[-1][1]
    assert sql_values['search_limit'] == 10


def test_a_face_space_is_searched_over_face_state_and_never_reaches_a_trashed_photo() -> None:
    session = _Session(counts=[5, 1], rows=[_row(31, 0.05), _row(30, 0.3)])
    out = _run(session, _space(Target.FACE, FACE_TABLE), where=FilterSql('', {}), excluded_key=9)
    count_sql, _ = session.statements[0]
    assert 'FROM face_state s JOIN faces fc ON fc.face_key = s.face_key' in count_sql
    assert 'ps.trashed_at IS NULL' in count_sql
    assert (
        f'(SELECT true FROM {FACE_TABLE} v WHERE v.subject_key = s.face_key) IS NOT NULL'
    ) in count_sql
    missing_sql, _ = session.statements[1]
    # a filter on the face_state scan, never an anti join the planner would hash against all of faces
    assert (
        f'(SELECT true FROM {FACE_TABLE} v WHERE v.subject_key = s.face_key) IS NULL' in missing_sql
    )
    assert 'NOT EXISTS' not in missing_sql
    sql, values = session.statements[-1]
    assert f'JOIN {FACE_TABLE} v ON v.subject_key = s.face_key' in sql
    assert 's.face_key AS item_key' in sql
    assert 's.face_key <> :search_excluded' in sql
    assert 's.project_id = :search_project' in sql
    assert values['search_excluded'] == 9
    assert [h.item_key for h in out.hits] == [31, 30]
    assert out.unembedded == 1
