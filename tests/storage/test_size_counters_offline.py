"""The statements of the data-size counters (no database): which expression a trigger can name."""

from __future__ import annotations

import pytest

from src.db import size_counters, vector_ddl


def test_a_trigger_names_a_row_size_it_never_carries_sql() -> None:
    statements = size_counters.trigger_statements('items', 'items')
    assert [s.split()[4] for s in statements] == [
        'size_counter_insert',
        'size_counter_update',
        'size_counter_delete',
        'size_counter_truncate',
    ]
    assert "public.project_data_sizes_apply('items')" in statements[0]
    assert 'REFERENCING NEW TABLE AS new_rows' in statements[0]
    assert 'OLD TABLE AS old_rows NEW TABLE AS new_rows' in statements[1]
    assert 'REFERENCING OLD TABLE AS old_rows' in statements[2]
    assert 'REFERENCING' not in statements[3], 'TRUNCATE has no transition tables'
    with pytest.raises(ValueError, match='no row size named'):
        size_counters.trigger_statements('items', "x'); DROP TABLE items; --")


def test_the_apply_function_holds_every_expression_a_trigger_can_name() -> None:
    function = size_counters.FUNCTIONS[0]
    for code, expression in size_counters.ROW_SIZE_BY_CODE.items():
        assert f"WHEN '{code}' THEN '{expression}'" in function
    assert 'SECURITY DEFINER' in function
    assert 'FOR UPDATE SKIP LOCKED' in function


def test_only_the_spaces_the_stats_count_get_size_triggers() -> None:
    counted = [
        t for t in ('frame', 'item', 'face') if vector_ddl.size_statements(7, t, 'some_space')
    ]
    assert counted == ['frame', 'item', 'face']
    assert vector_ddl.size_statements(7, 'box', 'some_space') == ()
    assert vector_ddl.size_statements(7, 'item_text', 'some_space') == ()
