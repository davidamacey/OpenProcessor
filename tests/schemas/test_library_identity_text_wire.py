"""Text on an object: wire model examples, refusals, the mode rules, the export."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from scripts.codegen import export_api_contracts as export
from src.schemas.curation import library_identity_text as wire
from src.schemas.curation.library_identity_text import (
    MAX_RETENTION_DAYS,
    WIRE_MODELS,
    IdentityTextGroups,
    IdentityTextPolicy,
    IdentityTextPolicyUpdate,
    RegionTextRereadRequest,
    RegionTextRuns,
    RegionTextVoteRequest,
)
from src.schemas.curation.library_organise import CountedPage, LibraryResponse, sample


MODELS = pytest.mark.parametrize('model', WIRE_MODELS, ids=lambda m: m.__name__)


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
def test_an_answer_example_names_every_field(model: type[BaseModel]) -> None:
    names = {f.alias or n for n, f in model.model_fields.items()}
    assert set(_example(model)) == names


def test_every_list_answer_carries_a_cursor_and_the_totals() -> None:
    pages = [m for m in WIRE_MODELS if issubclass(m, CountedPage)]
    assert {m.__name__ for m in pages} == {'IdentityTextGroups', 'RegionTextRuns'}
    for model in pages:
        assert {'next_cursor', 'total', 'total_capped', 'total_unknown'} <= set(model.model_fields)


# --- the policy -------------------------------------------------------------


def test_the_policy_examples_show_raw_and_off() -> None:
    extra: Any = IdentityTextPolicy.model_config['json_schema_extra']
    shown = [IdentityTextPolicy.model_validate(e) for e in extra['examples']]
    assert {p.effective_mode for p in shown} == {'raw', 'off'}


def test_the_policy_offers_off_and_raw_only() -> None:
    assert wire.MODES_OFFERED == ('off', 'raw')
    assert set(wire.IdentityTextMode.__args__) == set(wire.MODES_OFFERED)  # type: ignore[attr-defined]
    keyed = {**_example(IdentityTextPolicy), 'mode': 'keyed'}
    with pytest.raises(ValidationError):
        IdentityTextPolicy.model_validate(keyed)
    assert not {'key_version', 'salt'} & set(IdentityTextPolicy.model_fields)


@pytest.mark.parametrize(
    ('mode', 'ceiling', 'effective', 'ok'),
    [
        ('raw', 'raw', 'raw', True),
        ('raw', 'off', 'off', True),
        ('off', 'raw', 'off', True),
        ('raw', 'off', 'raw', False),
        ('off', 'raw', 'raw', False),
        ('raw', 'raw', 'off', False),
    ],
)
def test_the_effective_mode_is_the_lower_of_the_two(
    mode: str, ceiling: str, effective: str, ok: bool
) -> None:
    body = {
        **_example(IdentityTextPolicy),
        'mode': mode,
        'ceiling': ceiling,
        'effective_mode': effective,
    }
    if ok:
        IdentityTextPolicy.model_validate(body)
    else:
        with pytest.raises(ValidationError, match='lower of mode and ceiling'):
            IdentityTextPolicy.model_validate(body)


def test_a_policy_write_needs_expected_revision_and_bounds_the_retention() -> None:
    IdentityTextPolicyUpdate.model_validate({'mode': 'off', 'expected_revision': 0})
    for bad in (
        {'mode': 'raw'},
        {'mode': 'raw', 'expected_revision': -1},
        {'mode': 'raw', 'expected_revision': 1, 'raw_retention_days': 0},
        {'mode': 'raw', 'expected_revision': 1, 'raw_retention_days': MAX_RETENTION_DAYS + 1},
        {'mode': 'keyed', 'expected_revision': 1},
    ):
        with pytest.raises(ValidationError):
            IdentityTextPolicyUpdate.model_validate(bad)


# --- groups and runs --------------------------------------------------------


def test_the_groups_wire_carries_groups_under_any_mode() -> None:
    """Whether ``off`` empties the page is the marking rule of the service (a library holds no group, a
    workspace whose regions are ordinary text keeps its groups: ``identity_text_groups.list_groups`` and
    ``tests/library/test_library_text_marking_paths.py``); the wire cannot know the marking, so it refuses
    neither (c8802a77a)."""
    body = _example(IdentityTextGroups)
    assert IdentityTextGroups.model_validate(body).effective_mode == 'raw'
    off = IdentityTextGroups.model_validate({**body, 'effective_mode': 'off'})
    assert len(off.groups) == len(body['groups'])
    empty = IdentityTextGroups.model_validate({**body, 'effective_mode': 'off', 'groups': []})
    assert empty.groups == []


def test_a_group_names_its_representative_box_and_how_to_open_the_group() -> None:
    group = IdentityTextGroups.model_validate(_example(IdentityTextGroups)).groups[0]
    box = group.representative
    assert box.same_text_as == f'{box.crop_id}:{box.box_id}'
    with pytest.raises(ValidationError):
        type(box).model_validate({**box.model_dump(), 'bbox_norm': [0.1, 0.2, 0.3]})


def test_a_run_carries_codes_and_counts_only() -> None:
    run = RegionTextRuns.model_validate(_example(RegionTextRuns)).runs[0]
    assert run.trigger == 'reread'
    assert all(isinstance(v, int) for v in run.counts.values())
    with pytest.raises(ValidationError):
        type(run).model_validate({**run.model_dump(), 'counts': {'read': 'AB 12'}})
    with pytest.raises(ValidationError):
        type(run).model_validate({**run.model_dump(), 'trigger': 'consensus'})
    assert not any('text' in name for name in type(run).model_fields)


# --- the job routes ---------------------------------------------------------


def test_a_reread_names_no_reader_the_profile_decides() -> None:
    with pytest.raises(ValidationError):
        RegionTextRereadRequest.model_validate({'reader': 'ocr'})


def test_reread_and_vote_take_an_optional_item_filter() -> None:
    assert RegionTextRereadRequest().filter is None
    assert RegionTextVoteRequest().filter is None
    kept = RegionTextVoteRequest.model_validate({'filter': {'class_names': ['car']}})
    assert kept.filter is not None
    assert kept.filter.class_names == ['car']
    with pytest.raises(ValidationError):
        RegionTextVoteRequest.model_validate({'filter': {'no_such_term': 1}})


def test_the_job_routes_answer_the_shared_job_reference_so_no_model_is_added() -> None:
    assert not {m.__name__ for m in WIRE_MODELS if m.__name__.endswith(('Accepted', 'JobRef'))}


# --- the export ---------------------------------------------------


def test_the_library_document_holds_every_model_of_this_file() -> None:
    schemas = json.loads(export.render_library_models_json())['components']['schemas']
    assert {m.__name__ for m in WIRE_MODELS} <= set(schemas)
    assert 'expected_revision' in schemas['IdentityTextPolicyUpdate']['required']
    assert 'effective_mode' in schemas['IdentityTextPolicy']['required']
    assert 'src.schemas.curation.library_identity_text' in export.LIBRARY_MODEL_MODULES
