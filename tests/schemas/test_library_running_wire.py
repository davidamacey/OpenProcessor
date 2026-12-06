"""Chapter 9 wire models of the running-the-server screens: health, queues, statistics, outbound."""

from __future__ import annotations

from typing import Any, get_args

import pytest
from pydantic import BaseModel, ValidationError

from src.schemas.curation import library_running as wire
from src.schemas.curation.library_organise import CountedPage, LibraryResponse, sample
from src.schemas.curation.library_running import WIRE_MODELS


MODELS = pytest.mark.parametrize('model', WIRE_MODELS, ids=lambda m: m.__name__)
EXPECTED = {
    'VideoBacklog',
    'HealthQuery',
    'HealthReport',
    'HealthFinding',
    'Queues',
    'QueueState',
    'GpuHold',
    'QueueStage',
    'StageRunRequest',
    'ClearFailedRequest',
    'HealthDismissRequest',
    'LibraryStatistics',
    'StatisticsDay',
    'Outbound',
    'OutboundEntry',
}


def _example(model: type[BaseModel]) -> dict[str, Any]:
    return sample(model)


@MODELS
def test_every_model_has_an_example_that_validates(model: type[BaseModel]) -> None:
    model.model_validate(_example(model))


@MODELS
def test_an_unknown_field_is_refused(model: type[BaseModel]) -> None:
    with pytest.raises(ValidationError, match='extra_forbidden'):
        model.model_validate({**_example(model), 'not_a_field': 1})


@pytest.mark.parametrize(
    'model', [m for m in WIRE_MODELS if issubclass(m, LibraryResponse)], ids=lambda m: m.__name__
)
def test_an_answer_example_names_every_field_and_round_trips(model: type[BaseModel]) -> None:
    body = _example(model)
    assert set(body) == {f.alias or n for n, f in model.model_fields.items()}
    assert model.model_validate(body).model_dump(mode='json', exclude_unset=True) == body


def test_the_models_are_the_interface_set() -> None:
    assert {m.__name__ for m in WIRE_MODELS} == EXPECTED


def test_no_field_holds_an_integer_key() -> None:
    for model in WIRE_MODELS:
        assert not [n for n in model.model_fields if n.endswith('_key')], model.__name__


def test_the_health_report_is_a_counted_page_of_findings() -> None:
    assert issubclass(wire.HealthReport, CountedPage)


def test_a_finding_has_the_stored_kinds_and_the_three_states() -> None:
    kinds = get_args(wire.HealthFinding.model_fields['kind'].annotation)
    assert set(kinds) == {
        'unknown_file',
        'missing_original',
        'checksum_mismatch',
        'orphan_derived',
        'root_unmounted',
    }
    states = get_args(wire.HealthFinding.model_fields['state'].annotation)
    assert set(states) == {'open', 'dismissed', 'resolved'}
    assert 'finding_id' in wire.HealthFinding.model_fields


def test_a_queue_carries_its_name_label_pause_and_counts_by_state() -> None:
    assert {'queue', 'paused', 'counts', 'label'} <= set(wire.QueueState.model_fields)
    assert 'stages' in wire.Queues.model_fields
    assert {'stage', 'job_kind'} <= set(wire.QueueStage.model_fields)


def test_running_a_stage_for_all_needs_the_count_the_person_saw() -> None:
    assert wire.StageRunRequest.model_validate({'scope': 'missing'}).confirm_count is None
    assert wire.StageRunRequest.model_validate({'scope': 'all', 'confirm_count': 7})
    for bad in ({'scope': 'all'}, {'scope': 'some'}, {'scope': 'all', 'confirm_count': -1}):
        with pytest.raises(ValidationError):
            wire.StageRunRequest.model_validate(bad)


def test_statistics_serve_days_and_the_not_computed_state() -> None:
    row = _example(wire.LibraryStatistics)
    assert wire.LibraryStatistics.model_validate({**row, 'computed_at': None})
    with pytest.raises(ValidationError):
        wire.LibraryStatistics.model_validate({**row, 'bytes_videos': -1})
    with pytest.raises(ValidationError):
        wire.LibraryStatistics.model_validate({**row, 'days': [{'day': 'x', 'photos': -1}]})


def test_an_outbound_entry_is_on_off_or_not_configured() -> None:
    row = _example(wire.OutboundEntry)
    for state in ('on', 'off', 'not_configured'):
        assert wire.OutboundEntry.model_validate({**row, 'state': state}).state == state
    with pytest.raises(ValidationError):
        wire.OutboundEntry.model_validate({**row, 'state': 'maybe'})
