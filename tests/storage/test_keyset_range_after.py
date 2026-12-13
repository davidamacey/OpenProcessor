"""``range_after``: the page after a cursor over an index's own columns, as ``a >= :a AND (a > :a OR b > :b)``
(docs/performance/rls_and_query_plans.md: the first condition is the index range, the rest the exact position)."""

from __future__ import annotations

import pytest

from src.db.queries.keyset import range_after


def test_one_leading_column() -> None:
    assert range_after([('l.position', ':after_position')], ('l.photo_key', ':after_key')) == (
        'l.position >= :after_position AND (l.position > :after_position OR l.photo_key > :after_key)'
    )


def test_a_placeholder_may_be_any_sql_expression() -> None:
    assert range_after([('f.photo_key', ':after_photo')], ('f.t_s', 'CAST(:after_t AS real)')) == (
        'f.photo_key >= :after_photo AND (f.photo_key > :after_photo OR f.t_s > CAST(:after_t AS real))'
    )


def test_several_leading_columns_compare_as_one_row() -> None:
    assert range_after(
        [('f.source_id', ':a_source'), ('f.image_id', ':a_image')], ('f.file_key', ':a_file')
    ) == (
        '(f.source_id, f.image_id) >= (:a_source, :a_image) '
        'AND ((f.source_id, f.image_id) > (:a_source, :a_image) OR f.file_key > :a_file)'
    )


def test_no_leading_column_is_refused() -> None:
    with pytest.raises(ValueError, match='leading'):
        range_after([], ('b', ':b'))
