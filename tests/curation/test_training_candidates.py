"""The five training-cohort modes as predicates (the statements and their rows run in
``tests/db/test_training_candidates.py``)."""

from __future__ import annotations

import pytest

from src.config import DetectionProfile
from src.db.queries.item_filter import FilterScope
from src.domain.item_filter import ItemFilter
from src.services.curation.training_candidates import (
    UnknownCandidateModeError,
    candidate_mode,
    candidate_where,
)
from src.services.curation.training_cohorts import REGION_LOW_SCORE_MAX, TRAINING_CANDIDATE_MODES


PROFILE = DetectionProfile(name='primary', detector_model='det_x', segmenter_name='seg_y')


def _where(mode: str, **kw: bool) -> tuple[str, dict[str, object]]:
    w = candidate_where(
        candidate_mode(mode, PROFILE), FilterScope(), ItemFilter(), **({'with_boxes': False} | kw)
    )
    return w.where, w.params


def test_every_catalog_mode_has_a_predicate_and_the_reason_is_its_description() -> None:
    for mode, cohort in TRAINING_CANDIDATE_MODES.items():
        assert candidate_mode(mode, PROFILE).reason == cohort.description


def test_an_unknown_mode_is_refused_naming_the_modes() -> None:
    with pytest.raises(UnknownCandidateModeError, match='detector_blind_spots'):
        candidate_mode('nope', PROFILE)


def test_blind_spots_are_the_segmenters_accepted_box_of_a_verified_item_the_detector_missed() -> (
    None
):
    spec = candidate_mode('detector_blind_spots', PROFILE)
    sql, params = _where('detector_blind_spots')

    assert (spec.boxes.states, spec.boxes.detector) == (('accepted',), 'seg_y')
    assert not spec.item_level
    assert 'r.verified' in sql
    assert ['det_x:miss'] in params.values()


def test_low_conf_correct_is_the_detectors_accepted_box_strictly_below_the_cutoff() -> None:
    spec = candidate_mode('low_conf_correct', PROFILE)

    assert (spec.boxes.states, spec.boxes.detector) == (('accepted',), 'det_x')
    assert spec.boxes.below_score == REGION_LOW_SCORE_MAX
    assert spec.boxes.max_score is None
    assert spec.verified


def test_disagreement_needs_both_hits_and_an_accepted_box_and_is_one_row_per_item() -> None:
    spec = candidate_mode('disagreement', PROFILE)
    sql, params = _where('disagreement')

    assert spec.item_level
    assert not spec.boxes.has_box_filter()
    assert spec.chain == ('det_x:hit', 'seg_y:hit')
    assert ['det_x:hit', 'seg_y:hit'] in params.values()
    assert 'FROM box_state b' in sql  # the item has an accepted box


def test_human_corrected_is_a_human_region_over_a_detector_chain() -> None:
    spec = candidate_mode('human_corrected', PROFILE)
    sql, _ = _where('human_corrected')

    assert spec.item_level
    assert 's.region_label_source IS NOT NULL' in sql
    assert 'cardinality(r.detector_chain) > 0' in sql


def test_false_positives_are_the_kept_boxes_whatever_the_item() -> None:
    spec = candidate_mode('false_positives', PROFILE)
    sql, _ = _where('false_positives')

    assert spec.boxes.states == ('false_positive',)
    assert 'item_region_results' not in sql


@pytest.mark.parametrize('mode', list(TRAINING_CANDIDATE_MODES))
def test_the_holdout_is_hidden_and_a_set_aside_item_is_not(mode: str) -> None:
    sql, _ = _where(mode)

    assert 'NOT s.holdout' in sql
    assert 'excluded' not in sql


def test_a_count_over_a_box_mode_requires_a_matching_box_and_a_page_does_not() -> None:
    page, _ = _where('low_conf_correct', with_boxes=False)
    count, params = _where('low_conf_correct', with_boxes=True)

    assert 'FROM box_state b' not in page
    assert 'FROM box_state b' in count
    assert 'b.score <' in count
    assert REGION_LOW_SCORE_MAX in params.values()


def test_the_class_of_the_filter_is_folded_into_the_conjuncts() -> None:
    scope = FilterScope(class_id_family=(4,))
    w = candidate_where(
        candidate_mode('false_positives', PROFILE),
        scope,
        ItemFilter(class_id=4),
        with_boxes=False,
    )

    assert 's.class_id' in w.where
    assert (4,) in [tuple(v) for v in w.params.values() if isinstance(v, list)]
