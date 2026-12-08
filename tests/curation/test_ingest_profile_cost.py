"""The sentences served about an ingest profile body: cost, main-detector change, heading."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.schemas.curation.ingest_profile import IngestProfileBody
from src.services.curation import ingest_profile_cost as cost
from src.services.curation.ingest_detector import IngestProfileUnresolvedError


def _body(*models: str) -> IngestProfileBody:
    return IngestProfileBody.model_validate({'detectors': [{'model': m} for m in models]})


def _active(monkeypatch: pytest.MonkeyPatch, model: str, version: str = '1') -> None:
    first = SimpleNamespace(detector_model=model, detector_version=version)
    monkeypatch.setattr(
        cost, 'project_ingest_profiles', lambda: SimpleNamespace(detectors=(first,))
    )


def test_the_heading_follows_the_count() -> None:
    assert cost.detectors_heading(1) == 'Detector'
    assert cost.detectors_heading(2) == 'Detectors'


def test_one_detector_costs_one_call_and_more_say_so() -> None:
    assert 'one model call' in cost.cost_sentence(1)
    assert '3 detectors' in cost.cost_sentence(3)
    assert '3 model calls' in cost.cost_sentence(3)


def test_the_same_main_detector_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    _active(monkeypatch, 'yolo_a')
    assert cost.main_change_sentence(_body('yolo_a', 'yolo_b')) is None


def test_no_active_detector_model_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    _active(monkeypatch, '')
    assert cost.main_change_sentence(_body('yolo_b')) is None


def test_another_main_detector_warns_with_the_old_id(monkeypatch: pytest.MonkeyPatch) -> None:
    _active(monkeypatch, 'yolo_a')
    sentence = cost.main_change_sentence(_body('yolo_b'))
    assert sentence is not None
    assert 'yolo_a' in sentence
    assert 'another detector' in sentence


def test_the_cost_fields_carry_the_count_and_both_sentences(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _active(monkeypatch, 'yolo_a')
    got: dict[str, Any] = cost.ingest_profile_cost(_body('yolo_a', 'yolo_b'))
    assert got['model_calls_per_photo'] == 2
    assert got['cost_sentence'] == cost.cost_sentence(2)
    assert got['main_change_sentence'] is None


def test_an_unconfirmed_active_profile_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse() -> None:
        raise IngestProfileUnresolvedError('the config store has not loaded')

    monkeypatch.setattr(cost, 'project_ingest_profiles', refuse)
    with pytest.raises(IngestProfileUnresolvedError):
        cost.main_change_sentence(_body('yolo_a'))
