"""The shape of the residual pool predicate: bound values only, every rule present, no value in the text."""

from __future__ import annotations

import pytest

from src.db.queries.cluster_pool import residual_pool_where
from src.domain.ingest_class_sources import confident_class_sources


def test_the_confident_sources_are_bound_never_written_into_the_text() -> None:
    pool = residual_pool_where(exclude_holdout=False)
    assert pool.params == {'pool_confident': sorted(confident_class_sources())}
    assert ':pool_confident' in pool.where
    for source in confident_class_sources():
        assert source not in pool.where


def test_it_names_each_rule_and_leaves_review_dismissal_out() -> None:
    where = residual_pool_where(exclude_holdout=False).where
    assert 'NOT s.class_validated' in where
    assert 'NOT s.excluded' in where
    assert 's.class_source IS NULL OR' in where
    assert 'review_dismissed' not in where
    assert 'holdout' not in where


@pytest.mark.parametrize('exclude', [True, False])
def test_the_holdout_conjunct_follows_the_flag(exclude: bool) -> None:
    assert ('NOT s.holdout' in residual_pool_where(exclude_holdout=exclude).where) is exclude
