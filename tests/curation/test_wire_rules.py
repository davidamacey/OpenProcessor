"""The pure rules behind the wire item: the probe's actionable flag, the one display name, the
clarity and rank labels, and the keys that stay retired. (They were proved through the document
serializer; the record serializer calls the same functions.)"""

from __future__ import annotations

from typing import Any

import pytest

from curation.test_wire_record import _record, _state
from src.domain.item_labels import clarity_label, exposure_label, rank_label
from src.routers.curation._item_models import ItemDoc
from src.services.curation.wire import (
    REVIEW_EXTRA_KEYS,
    display_name_of,
    probe_actionable,
    serialize_record,
)


def _actionable(**over: Any) -> bool | None:
    args: dict[str, Any] = {
        'probe_pred_class': 'suv',
        'probe_in_scope': True,
        'probe_disagreement': True,
        'probe_pred_confidence': 0.9,
        'min_confidence': 0.5,
    }
    return probe_actionable(**(args | over))


def test_probe_actionable_is_null_when_the_probe_has_not_scored() -> None:
    assert _actionable(probe_pred_class=None) is None


def test_probe_actionable_is_true_when_in_scope_disagreeing_and_confident() -> None:
    assert _actionable() is True


def test_probe_actionable_is_false_when_disagreeing_but_unsure() -> None:
    assert _actionable(probe_pred_confidence=0.2) is False


def test_probe_actionable_is_false_when_in_scope_and_agreeing() -> None:
    assert _actionable(probe_disagreement=False) is False


def test_probe_actionable_is_false_when_out_of_scope() -> None:
    assert _actionable(probe_in_scope=False, probe_disagreement=None) is False


def test_probe_actionable_is_false_when_the_confidence_is_missing() -> None:
    assert _actionable(probe_pred_confidence=None) is False


def test_probe_actionable_is_true_exactly_at_the_threshold() -> None:
    assert _actionable(probe_pred_confidence=0.5) is True
    assert _actionable(probe_pred_confidence=0.4999) is False


def test_probe_actionable_reads_the_configured_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.config.curation_accessors as curation_config_mod

    monkeypatch.setenv('OP_PROBE_ACTIONABLE_MIN_CONFIDENCE', '0.95')
    curation_config_mod.base_curation_config.cache_clear()
    assert _actionable(min_confidence=None) is False  # 0.9 clears 0.5 but not 0.95


@pytest.mark.parametrize(
    ('src', 'proposed', 'expected'),
    [
        ({'class_name': 'person', 'proposal_name': 'man'}, '', ('person', 'class')),
        ({}, 'mystery', ('mystery', 'proposed')),
        ({'proposal_name': 'stop sign'}, '', ('stop sign', 'detector')),
        ({'detector_class_name': 'truck'}, '', ('truck', 'detector')),
        ({}, '', ('', 'none')),
    ],
)
def test_the_display_name_is_the_class_then_the_proposal_then_the_detector(
    src: dict[str, Any], proposed: str, expected: tuple[str, str]
) -> None:
    named = display_name_of(src, proposed)
    assert (named['display_name'], named['display_name_kind']) == expected


def test_clarity_and_rank_labels() -> None:
    assert clarity_label(0.5) == 'soft'
    assert clarity_label(1.2) == 'clear'
    assert clarity_label(1.8) == 'sharp'
    assert clarity_label(None) is None
    ranks = {r: rank_label(r) for r in (1, 2, 3, 4, 11, 12, 22)}
    assert ranks == {1: 'largest', 2: '2nd', 3: '3rd', 4: '4th', 11: '11th', 12: '12th', 22: '22nd'}
    assert rank_label(None) is None


def test_the_retired_cluster_keys_are_not_served() -> None:
    retired = {
        'cluster_id',
        'cluster_kind',
        'cluster_subid',
        'cluster_nearest_id',
        'cluster_distance',
        'cluster_similarity',
        'cluster_is_core',
    }
    assert not retired & set(ItemDoc.model_fields)
    assert not retired & set(serialize_record(_record(), api_prefix=''))


def test_proposed_class_is_not_a_review_only_extra() -> None:
    assert {'proposed_class_id', 'proposed_class_name'} <= set(ItemDoc.model_fields)
    assert frozenset({'reason'}) == REVIEW_EXTRA_KEYS


def test_the_pass_through_defaults() -> None:
    wired = serialize_record(_record(), api_prefix='')
    assert wired['needs_new_class'] is False
    assert wired['class_excluded'] is False
    assert wired['probe_pred_class_id'] is None
    assert wired['probe_actionable'] is None
    assert wired['probe_in_scope'] is None


def test_the_new_class_and_exclusion_flags_are_served() -> None:
    state = _state(
        needs_new_class=True,
        excluded=True,
        excluded_reason='blurry',
    )
    wired = serialize_record(_record(state=state), api_prefix='')
    assert wired['needs_new_class'] is True
    assert wired['class_excluded'] is True
    assert wired['excluded_reason'] == 'blurry'


@pytest.mark.parametrize(
    ('dark', 'bright', 'word'),
    [
        (0.0, 0.0, 'Well exposed'),
        (0.25, 0.1, 'Well exposed'),
        (0.3, 0.1, 'Dark'),
        (0.1, 0.6, 'Bright'),
        (0.5, 0.5, 'Dark'),
        (None, 0.4, None),
        (0.4, None, None),
    ],
)
def test_the_exposure_label_names_the_larger_share_past_the_cut(
    dark: float | None, bright: float | None, word: str | None
) -> None:
    assert exposure_label(dark, bright) == word
