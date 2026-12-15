"""The near-duplicate family of the item filter: SQL text and bound values, offline (15a 2.3, lane S5).

Which rows each clause keeps is ``tests/db/test_near_dup_filter.py``; its plans are read there too.
"""

from __future__ import annotations

import re
import uuid
from typing import TYPE_CHECKING, cast

import pytest

from src.db.queries.item_filter import FAMILIES, PENDING, FilterScope, item_filter_sql
from src.db.queries.item_filter.near_dups import (
    FIELDS,
    hidden_clause,
    photo_clauses,
    split_group_fields,
    view_clause,
)
from src.db.queries.item_filter.scope import Binder
from src.domain.item_filter import ItemFilter


if TYPE_CHECKING:
    from src.domain.image_query import NearDupFilter


PROJECT = uuid.UUID(int=42)


def test_the_family_is_registered_and_no_longer_pending() -> None:
    assert 'near_dups' in FAMILIES
    assert 'near_dups' not in PENDING
    assert FAMILIES['near_dups'].fields == FIELDS == {'near_dup_group'}


def test_a_group_asks_the_current_run_of_both_levels_through_its_lineage() -> None:
    group = uuid.uuid4()
    sql = item_filter_sql(ItemFilter(near_dup_group=group), FilterScope(project_id=PROJECT))
    assert sql.params == {'flt0': group, 'flt1': PROJECT}
    assert set(re.findall(r':(flt\d+)', sql.where)) == {'flt0', 'flt1'}
    assert 'g.lineage_id = CAST(:flt0 AS uuid)' in sql.where
    assert sql.where.count("r.status = 'current'") == 2
    # a bound constant beside row-level security, not a column of the outer row
    assert sql.where.count('r.project_id = CAST(:flt1 AS uuid)') == 2  # one per level
    assert "r.level = 'image'" in sql.where
    assert "r.level = 'item'" in sql.where
    assert 's.photo_key = ANY(ARRAY(' in sql.where
    assert 's.item_key = ANY(ARRAY(' in sql.where
    assert str(group) not in sql.where


def test_the_photo_list_asks_the_image_level_only_on_its_own_photo_key() -> None:
    b = Binder()
    (clause,) = photo_clauses(
        ItemFilter(near_dup_group=uuid.uuid4()), b, key='p.photo_key', project=PROJECT
    )
    assert clause.startswith('p.photo_key = ANY(ARRAY(')
    assert "r.level = 'item'" not in clause
    assert 'r.project_id = CAST(:flt1 AS uuid)' in clause
    assert len(b.params) == 2
    assert photo_clauses(ItemFilter(), Binder(), key='p.photo_key', project=None) == []


def test_a_group_filter_with_no_bound_project_refuses() -> None:
    f = ItemFilter(near_dup_group=uuid.uuid4())
    with pytest.raises(ValueError, match='bound project'):
        item_filter_sql(f, FilterScope())
    with pytest.raises(ValueError, match='bound project'):
        photo_clauses(f, Binder(), key='p.photo_key', project=None)


def test_the_group_fields_split_off_the_rest_of_the_filter() -> None:
    group = uuid.uuid4()
    part, rest = split_group_fields(ItemFilter(near_dup_group=group, source='cam'))
    assert part.near_dup_group == group
    assert part.source is None
    assert rest.near_dup_group is None
    assert rest.source == 'cam'


def test_hiding_keeps_the_representatives_and_every_ungrouped_item() -> None:
    clause = hidden_clause()
    assert clause.startswith('NOT EXISTS (')
    assert "m.purpose = 'dedup'" in clause
    assert 'NOT m.is_representative' in clause
    assert 'm.member_id = s.item_key' in clause
    assert 'r.project_id = s.project_id' in clause
    assert ':' not in clause


@pytest.mark.parametrize(
    ('view', 'negated', 'role'),
    [
        ('member', False, 'NOT m.is_representative'),
        ('representative', False, ' m.is_representative'),
        ('none', True, None),
        ('collapsed', True, 'NOT m.is_representative'),
    ],
)
def test_each_view_of_the_photo_list_is_a_member_test_on_the_photo(
    view: NearDupFilter, negated: bool, role: str | None
) -> None:
    clause = view_clause(view, key='p.photo_key', project='p.project_id')
    assert clause.startswith('NOT EXISTS (') is negated
    assert 'm.member_id = p.photo_key' in clause
    assert 'r.project_id = p.project_id' in clause
    assert "m.purpose = 'dedup'" in clause
    if role is not None:
        assert role in clause
    else:
        assert 'is_representative' not in clause


def test_an_unknown_view_is_refused() -> None:
    with pytest.raises(ValueError, match='near_dup must be one of'):
        view_clause(cast('NearDupFilter', 'all'), key='p.photo_key', project='p.project_id')
