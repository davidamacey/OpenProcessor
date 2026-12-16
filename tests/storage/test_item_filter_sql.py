"""Every ``ItemFilter`` field has a SQL form or a ``FilterNotMovedError`` entry (15b P1).

Offline: the translator builds text and bound values; the statements run in the database tests.
"""

from __future__ import annotations

import datetime as dt
import re
import uuid

import pytest

from src.db.queries.item_filter import (
    FAMILIES,
    PENDING,
    PENDING_REVIEW,
    FilterNotMovedError,
    FilterScope,
    item_filter_sql,
    known_fields,
    visibility_clauses,
)
from src.domain.item_filter import ItemFilter


ITEM_SPACE = uuid.uuid4()
SCOPE = FilterScope(
    class_family=(3, 9),
    exclude_family=(4,),
    class_id_family=(5,),
    detector_family=(7, 8),
    excluded_detector_ids=(11,),
    project_id=uuid.UUID(int=1),
    item_vector_table='vec.v7_i_pe_item_v1',
    item_space_id=ITEM_SPACE,
)

CORE_SAMPLES: dict[str, object] = {
    'class_names': ['Car'],
    'exclude_class_names': ['Bus'],
    'conf_min': 0.2,
    'conf_max': 0.9,
    'min_area': 0.01,
    'max_area': 0.5,
    'max_rank': 3,
    'origin': ['detector', 'sam3', 'human', 'import', 'drawn'],
    'review_status': ['pending', 'validated', 'dismissed', 'excluded'],
    'class_id': 5,
    'import_id': str(uuid.uuid4()),
    'label_source': 'human',
    'class_source': 'detector',
    'label_validated': True,
    'proposed_by_import': False,
    'needs_new_class': True,
    'has_pose': True,
    'review_dismissed': False,
    'audit_outcome': ['agree'],
    'min_blur_ratio': 0.5,
    'min_box_sharpness': 40.0,
    'max_box_exposure': 0.25,
    'classifier_conf_lt': 0.4,
    'detector_class_names': ['traffic light'],
    'detector_conf_min': 0.1,
    'detector_conf_max': 0.8,
    'embedding_state': ['embedded'],
    'region_gate_skipped': True,
    'cluster_uids': [uuid.uuid4()],
    'detectors': ['yolo11n@1'],
    'in_training_set': True,
    'excluded_reason': ['left_out_of_training'],
}

PENDING_SAMPLES: dict[str, object] = {
    'source': 'camera',
    'dataset_split': 'train',
    'on_negative_frame': True,
    'taken_from': dt.date(2024, 1, 1),
    'taken_to': dt.date(2024, 2, 1),
    'image_ids': ['a' * 32],
    'geo_bbox': {'west': 0.0, 'south': 0.0, 'east': 1.0, 'north': 1.0},
    'geo_polygon': [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
    'has_location': True,
    'review_tab': 'all',
    'near_dup_group': uuid.uuid4(),
    'viz_box': (0.0, 0.0, 1.0, 1.0),
    'open_vocab_set': 'set-a',
    'source_prompt': 'a car',
}


def _build(**fields: object):
    return item_filter_sql(ItemFilter(**fields), SCOPE)


def test_every_filter_field_has_a_form_or_a_pending_entry() -> None:
    assert known_fields() == set(ItemFilter.model_fields)


def test_no_field_is_answered_twice() -> None:
    answered = [name for family in FAMILIES.values() for name in family.fields]
    pending = [name for fields in PENDING.values() for name in fields]
    assert len(answered + pending) == len(set(answered + pending))


def test_the_samples_cover_every_field() -> None:
    # resolved before they build: tests/storage/test_box_row_statements.py, test_item_text_filter.py; the face fields
    # need a scope that serves faces: tests/storage/test_item_filter_faces.py
    resolved_text = {
        'region_text', 'region_text_match', 'item_text',
        'face_eyes', 'face_smiling', 'min_face_sharpness',
    }  # fmt: skip
    assert set(CORE_SAMPLES) | set(PENDING_SAMPLES) | resolved_text == set(ItemFilter.model_fields)


@pytest.mark.parametrize('name', sorted(CORE_SAMPLES))
def test_a_core_field_gives_one_bound_clause(name: str) -> None:
    sql = _build(**{name: CORE_SAMPLES[name]})
    assert sql.where
    named = set(re.findall(r':(flt\d+)', sql.where))
    assert named == set(sql.params)


@pytest.mark.parametrize(('family', 'name'), [(f, n) for f, ns in PENDING.items() for n in ns])
def test_a_pending_field_is_refused_with_its_family_named(family: str, name: str) -> None:
    with pytest.raises(FilterNotMovedError) as refused:
        _build(**{name: PENDING_SAMPLES[name]})
    assert refused.value.family == family
    assert name in refused.value.fields
    assert family in str(refused.value)


def test_a_cluster_filter_reads_the_memberships_of_the_serving_partition_only() -> None:
    uids = [uuid.uuid4(), uuid.uuid4()]
    sql = _build(cluster_uids=uids)
    assert 'cluster_memberships' in sql.where
    assert 'serving_partition_id' in sql.where
    assert 'a.project_id = :flt_project' in sql.where
    assert [str(u) for u in uids] in sql.params.values()


def test_the_outliers_tab_reads_the_membership_score_of_the_serving_partition() -> None:
    sql = _build(review_tab='outliers')
    assert 'm.score' in sql.where
    assert 'serving_partition_id' in sql.where
    assert 0.65 in sql.params.values()


def test_an_empty_filter_constrains_nothing() -> None:
    sql = _build()
    assert sql.where == ''
    assert sql.params == {}


def test_the_default_of_a_pending_field_is_not_a_use_of_it() -> None:
    assert _build(region_text_match='exact').where == ''


def test_values_are_bound_never_written_into_the_text() -> None:
    sql = _build(class_names=["x'; DROP TABLE items; --"], label_source="y'--")
    assert 'DROP' not in sql.where
    assert "y'--" not in sql.where
    assert "y'--" in sql.params.values()


def test_pending_review_is_a_literal_so_the_partial_index_can_serve_it() -> None:
    sql = _build(review_status=['pending'])
    assert PENDING_REVIEW in sql.where
    assert sql.params == {}


def test_a_name_the_registry_lacks_is_a_proposal_on_items_with_no_class() -> None:
    sql = item_filter_sql(
        ItemFilter(class_names=['Ghost Car']), FilterScope(proposal_names=('Ghost Car',))
    )
    assert 's.class_id IS NULL AND EXISTS' in sql.where
    assert ['ghost car', 'ghost-car', 'ghost_car'] in sql.params.values()
    assert 's.class_id = ANY' not in sql.where


def test_a_name_that_matches_nothing_matches_no_item() -> None:
    assert item_filter_sql(ItemFilter(class_names=['x']), FilterScope()).where == 'FALSE'


@pytest.mark.parametrize(
    'fields',
    [
        {'conf_min': 0.9, 'conf_max': 0.1},
        {'min_area': 0.5, 'max_area': 0.1},
        {'detector_conf_min': 0.5, 'detector_conf_max': 0.5},
        {'import_id': 'not-a-uuid'},
    ],
)
def test_a_malformed_band_or_id_is_a_value_error(fields: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r'conf|area|import_id'):
        _build(**fields)


def test_the_browse_hides_holdout_and_set_aside_items() -> None:
    assert visibility_clauses(include_test=False, include_excluded=False) == [
        'NOT s.holdout',
        'NOT s.excluded',
    ]
    assert visibility_clauses(include_test=True, include_excluded=True) == []


def test_the_extra_conjuncts_join_the_filter() -> None:
    sql = item_filter_sql(
        ItemFilter(label_source='human'),
        SCOPE,
        extra=visibility_clauses(include_test=False, include_excluded=True),
    )
    assert sql.where.endswith('AND NOT s.holdout')


def test_embedded_is_a_row_of_the_item_vector_table() -> None:
    sql = _build(embedding_state=['embedded'])
    assert (
        sql.where == 'EXISTS (SELECT 1 FROM vec.v7_i_pe_item_v1 v WHERE v.subject_key = s.item_key)'
    )
    assert sql.params == {}


def test_a_gap_state_counts_only_while_the_item_has_no_vector() -> None:
    sql = _build(embedding_state=['failed', 'deferred'])
    assert sql.params == {'flt0': ITEM_SPACE}
    assert "g.reason = 'failed'" in sql.where
    probe = '(SELECT 1 FROM vec.v7_i_pe_item_v1 v WHERE v.subject_key = s.item_key) IS NULL'
    assert sql.where.count(probe) == 2  # a probe by key, never an EXISTS the planner can hash
    assert 'EXISTS' not in sql.where
    assert 'g.space_id = CAST(:flt0 AS uuid)' in sql.where


def test_a_filter_of_states_needs_the_primary_item_space() -> None:
    with pytest.raises(ValueError, match='primary item space'):
        item_filter_sql(ItemFilter(embedding_state=['embedded']), FilterScope())


def test_a_table_name_outside_the_form_is_refused_before_it_reaches_a_statement() -> None:
    scope = FilterScope(item_vector_table='vec.v1_i_x; DROP TABLE items', item_space_id=ITEM_SPACE)
    with pytest.raises(ValueError, match='not a vector table name'):
        item_filter_sql(ItemFilter(embedding_state=['embedded']), scope)


@pytest.mark.parametrize('tab', ['primary_low_conf', 'classifier_blind_spots'])
def test_a_primary_subject_tab_keeps_the_two_largest_boxes_unless_a_rank_is_asked(tab: str) -> None:
    default = _build(review_tab=tab)
    assert 's.rank <= ' in default.where
    assert 2 in default.params.values()
    asked = _build(review_tab=tab, max_rank=5)
    assert 5 in asked.params.values()
    assert 2 not in asked.params.values()
    assert asked.where.count('s.rank <= ') == 1


def test_a_tab_without_a_rank_default_leaves_the_rank_alone() -> None:
    assert 's.rank' not in _build(review_tab='to_label').where


def test_has_pose_reads_the_key_points_of_the_items_detections_and_its_negation_is_the_complement() -> (
    None
):
    yes = _build(has_pose=True).where
    no = _build(has_pose=False).where
    assert 'd.keypoints IS NOT NULL' in yes
    assert 'd.item_key = s.item_key' in yes
    assert no == f'NOT {yes}'
    assert not _build(has_pose=None).where


def test_the_box_quality_filters_hide_only_measured_boxes_past_the_limit() -> None:
    sharp = _build(min_box_sharpness=40.0)
    assert 'd.blur_lap_var < :' in sharp.where
    assert sharp.where.startswith('NOT EXISTS')
    assert 40.0 in sharp.params.values()
    dark = _build(max_box_exposure=0.25)
    assert 'greatest(d.exposure_dark, d.exposure_bright) > :' in dark.where
    assert 0.25 in dark.params.values()
