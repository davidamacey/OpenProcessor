"""The face filters of the item filter (card F7a, plan 17 section 3.6): the statement text, offline.

A face belongs to an item when its centre lies inside the item's detection box on the same photo. The statements run in
``tests/db/test_item_filter_faces_plans.py`` (pending the wave run).
"""

from __future__ import annotations

import re
import uuid

import pytest

from src.db.queries.item_filter import FAMILIES, FilterScope, item_filter_sql
from src.domain.face_expressions import EYES_CLOSED_CUT, SMILE_CUT
from src.domain.item_filter import ItemFilter


SCOPE = FilterScope(project_id=uuid.UUID(int=1), faces_served=True)


def _build(**fields: object):
    return item_filter_sql(ItemFilter(**fields), SCOPE)


def test_the_faces_family_answers_exactly_the_three_face_fields() -> None:
    assert FAMILIES['faces'].fields == {'face_eyes', 'face_smiling', 'min_face_sharpness'}


def test_an_unset_face_filter_adds_nothing() -> None:
    assert _build().where == ''


@pytest.mark.parametrize(
    'fields',
    [{'face_eyes': 'closed'}, {'face_smiling': True}, {'min_face_sharpness': 40.0}],
)
def test_a_face_filter_reads_the_faces_of_the_items_photo_with_the_centre_in_the_box(
    fields: dict[str, object],
) -> None:
    sql = _build(**fields)
    where = sql.where
    assert 'FROM faces f' in where
    assert 'f.photo_key = s.photo_key' in where
    assert 'f.project_id = s.project_id' in where
    assert 'detections d' in where
    assert 'd.item_key = s.item_key' in where
    assert '(f.bbox[1] + f.bbox[3]) / 2 BETWEEN d.bbox[1] AND d.bbox[3]' in where
    assert '(f.bbox[2] + f.bbox[4]) / 2 BETWEEN d.bbox[2] AND d.bbox[4]' in where
    assert set(re.findall(r':(flt\d+)', where)) == set(sql.params)


def test_never_an_identity_read() -> None:
    where = _build(face_eyes='closed', face_smiling=True, min_face_sharpness=1.0).where
    assert 'face_state' not in where
    assert 'person' not in where
    assert 'vec.' not in where


def test_closed_eyes_keep_items_with_a_judged_face_at_or_above_the_cut() -> None:
    sql = _build(face_eyes='closed')
    assert sql.where.startswith('EXISTS')
    assert 'f.eyes_closed >=' in sql.where
    assert EYES_CLOSED_CUT in sql.params.values()


def test_open_eyes_keep_every_item_without_a_closed_eyed_face_inside_its_box() -> None:
    sql = _build(face_eyes='open')
    assert sql.where.startswith('NOT EXISTS')
    assert 'f.eyes_closed >=' in sql.where
    assert EYES_CLOSED_CUT in sql.params.values()


def test_smiling_true_keeps_items_with_a_smiling_face_and_false_every_other() -> None:
    yes = _build(face_smiling=True)
    no = _build(face_smiling=False)
    assert yes.where.startswith('EXISTS')
    assert no.where.startswith('NOT EXISTS')
    assert 'f.smile >=' in yes.where
    assert SMILE_CUT in yes.params.values()


def test_a_soft_face_drops_its_item_and_a_face_never_measured_stays() -> None:
    sql = _build(min_face_sharpness=40.0)
    assert sql.where.startswith('NOT EXISTS')
    assert 'f.sharpness <' in sql.where
    assert 40.0 in sql.params.values()


def test_the_three_filters_are_anded() -> None:
    sql = _build(face_eyes='open', face_smiling=True, min_face_sharpness=10.0)
    assert sql.where.count(' AND NOT EXISTS') + sql.where.count(' AND EXISTS') >= 2


def test_a_bad_eyes_value_is_refused_by_the_model() -> None:
    with pytest.raises(ValueError, match='face_eyes'):
        ItemFilter(face_eyes='squinting')


def test_a_negative_face_sharpness_is_refused_by_the_model() -> None:
    with pytest.raises(ValueError, match='min_face_sharpness'):
        ItemFilter(min_face_sharpness=-1.0)


@pytest.mark.parametrize(
    'fields',
    [{'face_eyes': 'closed'}, {'face_smiling': False}, {'min_face_sharpness': 1.0}],
)
def test_a_scope_that_does_not_serve_faces_refuses_every_face_filter(
    fields: dict[str, object],
) -> None:
    """A library, or a deployment with faces off, reads no face through this filter (plan 17 section 3.7: with faces
    off nothing is served); the route answers 400 for the refusal."""
    with pytest.raises(ValueError, match='faces'):
        item_filter_sql(ItemFilter(**fields), FilterScope(project_id=uuid.UUID(int=1)))
