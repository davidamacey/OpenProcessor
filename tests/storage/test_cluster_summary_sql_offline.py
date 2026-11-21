"""The cluster summaries' SQL builders and the review-tab reading they share, without a database."""

from __future__ import annotations

import pytest

from src.db.repos import sum_cluster_sql as sql, sum_compact
from src.domain import review_tabs, tallies


def test_the_compactor_batch_upserts_every_cluster_kind_and_returns_the_touched_clusters() -> None:
    statement = sum_compact.compact_sql()
    for kind in range(7, 11):
        assert f'k{kind} AS (' in statement, kind
    assert 'touched_partitions' in statement
    assert 'touched_clusters' in statement


def test_one_fill_statement_per_cluster_kind_in_kind_order() -> None:
    statements = sql.fill_statements()
    assert sql.CLUSTER_KINDS == (
        tallies.KIND_CLUSTER, tallies.KIND_CLUSTER_CLASS, tallies.KIND_CLUSTER_REVIEW, tallies.KIND_CLUSTER_DUP,
    )  # fmt: skip
    assert ['VALUES' not in s for s in statements] == [True] * 4
    for kind, statement in zip(sql.CLUSTER_KINDS, statements, strict=True):
        assert f'SELECT :p, {kind},' in statement


def test_the_card_review_array_follows_the_counted_tabs_in_order() -> None:
    assert list(sql.CLUSTER_TABS) == sorted(sql.CLUSTER_TABS)
    assert 'outliers' in sql.CLUSTER_TABS  # reads the membership score
    assert 'model_disagreements' not in sql.CLUSTER_TABS  # reads a result table
    card = sql.partition_cards()
    positions = [card.index(f"r.tab = '{tab}'") for tab in sql.CLUSTER_TABS]
    assert positions == sorted(positions)


def test_a_membership_tab_needs_the_member_alias() -> None:
    with pytest.raises(review_tabs.TabNotCountedError):
        review_tabs.sql_predicate('outliers')
    assert 'm.score' in review_tabs.sql_predicate('outliers', 's', member='m')


def test_the_outlier_tab_reads_the_membership_score_in_sql() -> None:
    predicate = review_tabs.sql_predicate('outliers', 's', member='m')
    assert f'coalesce(m.score <= {review_tabs.OUTLIER_SCORE_MAX!r}, false)' in predicate


def test_a_tab_that_reads_a_result_table_is_not_counted_per_cluster() -> None:
    with pytest.raises(review_tabs.TabNotCountedError):
        review_tabs.sql_predicate('model_disagreements', 's', member='m')
