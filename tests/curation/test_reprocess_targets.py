"""The shape rules of a reprocess request and the region scope's refusals, before any statement runs.

Offline: the checks run on the request models and the pure cohort builder; what each target form
reads from the record is ``tests/db/test_rerun_restores_state.py`` and ``tests/db/test_rerun_plans.py``.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.config import RegionStatus
from src.config.region_state import RegionStatus as Status
from src.services.curation.reprocess_models import (
    ReprocessFilter,
    ReprocessRequest,
    ReprocessTargets,
)
from src.services.curation.reprocess_region import region_cohorts
from src.services.curation.reprocess_targets import (
    ReprocessTargetsError,
    region_only_fields,
    validate_targets,
)


FAILED = Status.DETECTION_FAILED.value


@pytest.mark.parametrize(
    'targets',
    [
        ReprocessTargets(),
        ReprocessTargets(crop_ids=['a'], image_ids=['b']),
        ReprocessTargets(crop_ids=[]),
        ReprocessTargets(image_ids=['x'] * 5001),
        ReprocessTargets(filter=ReprocessFilter()),
        ReprocessTargets(crop_ids=['a'], filter=ReprocessFilter(source='s')),
    ],
)
def test_malformed_targets_are_rejected(targets: ReprocessTargets) -> None:
    with pytest.raises(ReprocessTargetsError):
        validate_targets(targets)


def test_each_valid_target_form_names_itself() -> None:
    assert validate_targets(ReprocessTargets(crop_ids=['a'])) == 'crop_ids'
    assert validate_targets(ReprocessTargets(image_ids=['a'])) == 'image_ids'
    assert validate_targets(ReprocessTargets(filter=ReprocessFilter(source='s'))) == 'filter'


def test_limit_and_sample_belong_to_a_filter() -> None:
    with pytest.raises(ReprocessTargetsError, match='filter'):
        validate_targets(ReprocessTargets(crop_ids=['a'], limit=5))
    with pytest.raises(ReprocessTargetsError, match='limit'):
        validate_targets(ReprocessTargets(filter=ReprocessFilter(source='s'), sample='random'))


def test_request_models_forbid_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        ReprocessRequest.model_validate(
            {'targets': {'crop_ids': ['a']}, 'scopes': ['region'], 'clear_detection': True}
        )
    with pytest.raises(ValidationError):
        ReprocessFilter.model_validate({'status': 'detected'})


@pytest.mark.parametrize(
    'filt',
    [
        ReprocessFilter(source='x'),  # no status / profile selector for the region scope
        ReprocessFilter(region_status=['detected']),  # not requeueable
        ReprocessFilter(region_status=['bogus']),
        ReprocessFilter(include_detected=True, region_status=[FAILED]),  # no profile selector
        ReprocessFilter(missing_status=True, region_status=[FAILED]),
    ],
)
def test_region_scope_refuses_a_filter_that_selects_nothing_specific(
    filt: ReprocessFilter,
) -> None:
    with pytest.raises(ReprocessTargetsError):
        region_cohorts(filt, 'redetect')


def test_detected_cannot_be_reverified() -> None:
    filt = ReprocessFilter(profile_not='p', include_detected=True)
    with pytest.raises(ReprocessTargetsError, match='detected'):
        region_cohorts(filt, 'reverify')


def test_a_profile_selector_alone_names_every_requeueable_status() -> None:
    cohorts = region_cohorts(ReprocessFilter(profile_not='p'), 'redetect')
    assert {c.status for c in cohorts} == {
        Status.DETECTION_FAILED,
        Status.VERIFY_REJECTED,
        Status.NO_REGION_BOX,
        Status.NO_REGION_VISIBLE,
    }
    assert {c.target for c in cohorts} == {Status.PENDING_DETECTION}
    assert {c.profile_not for c in cohorts} == {'p'}


def test_a_reverify_targets_pending_verification() -> None:
    [cohort] = region_cohorts(ReprocessFilter(region_status=[FAILED]), 'reverify')
    assert cohort.target is RegionStatus.PENDING_VERIFICATION


def test_missing_status_selects_the_unseeded_items_of_the_active_profiles_classes() -> None:
    [cohort] = region_cohorts(ReprocessFilter(missing_status=True), 'redetect')
    assert cohort.status is None


def test_a_region_selector_is_named_so_another_scope_can_refuse_it() -> None:
    assert region_only_fields(ReprocessFilter(source='s')) == []
    assert region_only_fields(
        ReprocessFilter(region_status=[FAILED], profile_not='p', detector=['d'])
    ) == ['region_status', 'detector', 'profile_not']
