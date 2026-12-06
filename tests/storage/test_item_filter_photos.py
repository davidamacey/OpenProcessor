"""The photo family of the item filter: SQL text and bound values, offline."""

from __future__ import annotations

import datetime as dt
import re
import uuid

import pytest

from src.db.queries.item_filter import FAMILIES, PENDING, FilterScope, item_filter_sql
from src.db.queries.item_filter.photos import FIELDS, PhotoBinder, photo_clauses, split_photo_fields
from src.db.queries.item_filter.scope import Binder
from src.domain.item_filter import ItemFilter


PROJECT = uuid.UUID(int=7)
SCOPE = FilterScope(project_id=PROJECT)

SAMPLES: dict[str, object] = {
    'source': 'camera',
    'dataset_split': 'train',
    'on_negative_frame': True,
    'taken_from': dt.date(2024, 1, 1),
    'taken_to': dt.date(2024, 2, 1),
    'image_ids': ['a' * 32],
    'geo_bbox': {'west': 0.0, 'south': 0.0, 'east': 1.0, 'north': 1.0},
    'geo_polygon': [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
    'has_location': True,
}


def test_the_photo_family_is_registered_and_no_longer_pending() -> None:
    assert 'photos' in FAMILIES
    assert 'photos' not in PENDING
    assert set(SAMPLES) == FIELDS


@pytest.mark.parametrize('name', sorted(SAMPLES))
def test_a_photo_field_gives_bound_clauses(name: str) -> None:
    sql = item_filter_sql(ItemFilter(**{name: SAMPLES[name]}), SCOPE)
    assert sql.where
    assert set(re.findall(r':(flt\d+)', sql.where)) == set(sql.params)


def test_the_public_id_lookup_names_the_project_beside_row_level_security() -> None:
    """``uq_photos_image_id`` leads with ``project_id``: without the project the lookup by public id is
    no index condition under the row policy (docs/performance/rls_and_query_plans.md), and a read must
    not rely on row-level security and global keys alone."""
    sql = item_filter_sql(ItemFilter(image_ids=['a' * 32]), SCOPE)
    assert 'FROM photos WHERE project_id = CAST(:flt' in sql.where
    assert PROJECT in sql.params.values()


def test_the_public_id_lookup_without_a_bound_project_refuses() -> None:
    with pytest.raises(ValueError, match='image_ids filter needs the bound project'):
        item_filter_sql(ItemFilter(image_ids=['a' * 32]), FilterScope())
    with pytest.raises(ValueError, match='image_ids filter needs the bound project'):
        photo_clauses(ItemFilter(image_ids=['a' * 32]), Binder(), key='p.photo_key')


def test_a_box_across_the_antimeridian_is_two_boxes() -> None:
    f = ItemFilter(geo_bbox={'west': 170.0, 'south': 0.0, 'east': -170.0, 'north': 5.0})
    where = ' '.join(photo_clauses(f, Binder(), key='p.photo_key'))
    # two boxes of the one keys subquery (the definer function of the position index, twice)
    assert where.count('public.op_capture_photos_in_box(box(') == 2
    assert 'UNION ALL' in where
    assert 'cap.lat IS NOT NULL' in where


def test_the_policy_drop_matches_no_position() -> None:
    f = ItemFilter(has_location=True, geo_bbox=SAMPLES['geo_bbox'])
    assert photo_clauses(f, Binder(), key='p.photo_key', policy='drop') == [
        'EXISTS (SELECT 1 FROM photo_capture cap WHERE cap.photo_key = p.photo_key AND FALSE AND FALSE)'
    ]


def test_coarse_policy_rounds_the_box_outward() -> None:
    b = Binder()
    f = ItemFilter(geo_bbox={'west': 0.001, 'south': 0.001, 'east': 0.011, 'north': 0.011})
    photo_clauses(f, b, key='p.photo_key', policy='store_coarse')
    assert sorted(b.params.values()) == [0.0, 0.0, 0.02, 0.02]


def test_an_inverted_date_band_and_a_bad_image_id_are_value_errors() -> None:
    with pytest.raises(ValueError, match='taken_from'):
        item_filter_sql(
            ItemFilter(taken_from=dt.date(2024, 2, 1), taken_to=dt.date(2024, 1, 1)), FilterScope()
        )
    with pytest.raises(ValueError, match=r'.'):
        item_filter_sql(ItemFilter(image_ids=['nope']), SCOPE)


def test_the_list_asks_the_source_of_its_own_photo_row() -> None:
    f = ItemFilter(source='camera')
    assert photo_clauses(f, Binder(), key='p.photo_key', photo='p') == ['p.source = :flt0']


def test_the_filter_splits_into_a_photo_part_and_an_item_part() -> None:
    f = ItemFilter(source='camera', label_source='human')
    photo, items = split_photo_fields(f)
    assert photo == ItemFilter(source='camera')
    assert items == ItemFilter(label_source='human')


def test_with_the_callers_capture_row_the_position_is_a_plain_comparison() -> None:
    f = ItemFilter(geo_bbox=SAMPLES['geo_bbox'], taken_from=SAMPLES['taken_from'])
    where = ' AND '.join(photo_clauses(f, PhotoBinder(), key='c.photo_key', capture='c'))
    assert 'EXISTS' not in where
    assert 'c.lat IS NOT NULL' in where
    assert 'c.photo_key IN (SELECT public.op_capture_photos_in_box(box(' in where
    assert 'c.taken_utc >=' in where


def test_photo_values_never_collide_with_the_item_filters_values() -> None:
    f = ItemFilter(class_names=['car'], source='camera')
    photo, items = split_photo_fields(f)
    b = PhotoBinder()
    photo_clauses(photo, b, key='p.photo_key')
    sql = item_filter_sql(items, FilterScope(class_family=(3,)))
    assert set(b.params).isdisjoint(sql.params)
    assert all(name.startswith('pho') for name in b.params)


def test_the_item_filters_photo_fields_follow_the_scopes_location_policy() -> None:
    f = ItemFilter(geo_bbox=SAMPLES['geo_bbox'])
    dropped = item_filter_sql(f, FilterScope(location_policy='drop')).where
    assert 'FALSE' in dropped
    assert 'FALSE' not in item_filter_sql(f, FilterScope(location_policy='store')).where
