"""The gallery's curate-phase wire models: examples, refusals, the interface rules, the export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from scripts.codegen import export_api_contracts as export
from src.schemas.curation import library_curate as wire
from src.schemas.curation.library_curate import (
    SUBJECT_MODELS,
    WIRE_MODELS,
    AnnualDateSubject,
    CullingApplyRequest,
    DateRangeSubject,
    ExclusionCandidatePhoto,
    ExclusionPreviewRequest,
    ExclusionResetRequest,
    ExclusionRule,
    ExclusionRuleCreate,
    ExclusionRulePatch,
    PlaceSubject,
    StackMakeRequest,
    StackMember,
    StacksQuery,
)
from src.schemas.curation.library_organise import (
    CountedPage,
    ExclusionLevel,
    LibraryResponse,
    PhotoTile,
    sample,
)


MODELS = pytest.mark.parametrize('model', WIRE_MODELS, ids=lambda m: m.__name__)
PERSON = {'person_id': 'p1'}


def _example(model: type[BaseModel]) -> dict[str, Any]:
    return sample(model)


def _rule(kind: str, subject: dict[str, Any], **more: Any) -> dict[str, Any]:
    return {'subject_kind': kind, 'subject': subject, 'level': 'hide', **more}


@MODELS
def test_every_model_has_an_example_that_validates(
    model: type[BaseModel],
) -> None:  # smoke: the model's own validation raises on an example it does not take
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


def test_every_model_of_the_file_is_exported() -> None:
    defined = {
        v
        for v in vars(wire).values()
        if isinstance(v, type) and issubclass(v, BaseModel) and v.__module__ == wire.__name__
    }
    assert set(WIRE_MODELS) == defined


def test_every_list_answer_carries_a_cursor_and_the_totals() -> None:
    pages = [m for m in WIRE_MODELS if issubclass(m, CountedPage)]
    assert {m.__name__ for m in pages} == {
        'ExclusionCandidates',
        'Stacks',
        'CullingSuggestions',
    }
    for model in pages:
        assert {'next_cursor', 'total', 'total_capped', 'total_unknown'} <= set(model.model_fields)


def test_no_integer_key_is_served_and_no_wire_id_is_a_number() -> None:
    for model in WIRE_MODELS:
        for name, field in model.model_fields.items():
            assert not name.endswith('_key'), f'{model.__name__}.{name}'
            if name.endswith('_id'):
                assert field.annotation in (str, str | None), f'{model.__name__}.{name}'


# --- exclusion rules --------------------------------------------------------


def test_the_levels_and_subject_kinds_are_the_interface_vocabulary() -> None:
    assert set(ExclusionLevel.__args__) == {'show_less', 'block', 'hide'}  # type: ignore[attr-defined]
    assert set(wire.ExclusionSubjectKind.__args__) == {  # type: ignore[attr-defined]
        'person',
        'class',
        'text',
        'date_range',
        'annual_date',
        'place',
        'album',
    }
    assert set(SUBJECT_MODELS) == set(wire.ExclusionSubjectKind.__args__)  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ('kind', 'subject'),
    [
        ('person', PERSON),
        ('class', {'class_name': 'car'}),
        ('text', {'text': 'invoice'}),
        ('date_range', {'from': '2019-06-01', 'to': '2019-06-30'}),
        ('annual_date', {'month': 12, 'day': 24, 'span_days': 1}),
        ('annual_date', {'holiday': 'christmas'}),
        ('place', {'country_code': 'PT', 'admin1': '14'}),
        ('place', {'bbox': [-10, 36, -6, 42]}),
        ('album', {'album_id': 'a1'}),
    ],
)
def test_a_subject_is_the_typed_model_of_its_kind(kind: str, subject: dict[str, Any]) -> None:
    rule = ExclusionPreviewRequest.model_validate(_rule(kind, subject))
    assert type(rule.subject) is SUBJECT_MODELS[kind]


@pytest.mark.parametrize(
    ('kind', 'subject'),
    [
        ('class', PERSON),
        ('person', {'class_name': 'car'}),
        ('album', {'album_id': 'a1', 'person_id': 'p1'}),
        ('person', {}),
        ('text', {'text': ''}),
        ('person', 'p1'),
    ],
)
def test_a_subject_of_another_kind_or_free_json_is_refused(
    kind: str, subject: dict[str, Any]
) -> None:
    with pytest.raises(ValidationError):
        ExclusionPreviewRequest.model_validate(_rule(kind, subject))


def test_a_class_is_named_by_its_name_never_an_index() -> None:
    assert set(wire.ClassSubject.model_fields) == {'class_name'}
    with pytest.raises(ValidationError):
        ExclusionPreviewRequest.model_validate(_rule('class', {'class_name': 3}))


def test_a_date_range_runs_forward_and_names_its_ends_from_and_to() -> None:
    ok = DateRangeSubject.model_validate({'from': '2019-06-01', 'to': '2019-06-01'})
    assert ok.model_dump(by_alias=True, mode='json') == {'from': '2019-06-01', 'to': '2019-06-01'}
    with pytest.raises(ValidationError, match='to is before from'):
        DateRangeSubject.model_validate({'from': '2019-06-02', 'to': '2019-06-01'})
    with pytest.raises(ValidationError):
        DateRangeSubject.model_validate({'from': '2019-13-01', 'to': '2019-13-02'})


def test_an_annual_date_is_a_date_or_a_holiday_never_both_or_neither() -> None:
    AnnualDateSubject.model_validate({'month': 1, 'day': 1})
    AnnualDateSubject.model_validate({'holiday': 'easter'})
    for bad in (
        {},
        {'month': 1},
        {'month': 1, 'day': 1, 'holiday': 'easter'},
        {'month': 13, 'day': 1},
    ):
        with pytest.raises(ValidationError):
            AnnualDateSubject.model_validate(bad)


def test_a_place_is_named_or_a_box_never_both_or_neither() -> None:
    PlaceSubject.model_validate({'locality': '2267057'})
    for bad in (
        {},
        {'country_code': 'PT', 'bbox': [0, 0, 1, 1]},
        {'bbox': [0, 0, 1]},
        {'country_code': 'pt'},
    ):
        with pytest.raises(ValidationError):
            PlaceSubject.model_validate(bad)


def test_a_rule_has_a_level_and_an_optional_bounded_note() -> None:
    ExclusionRuleCreate.model_validate(_rule('person', PERSON, note='why'))
    with pytest.raises(ValidationError):
        ExclusionRuleCreate.model_validate({**_rule('person', PERSON), 'level': 'loud'})
    with pytest.raises(ValidationError):
        ExclusionRuleCreate.model_validate(_rule('person', PERSON, note='x' * 501))
    assert 'note' not in ExclusionPreviewRequest.model_fields


def test_a_rule_edit_keeps_expected_revision_and_changes_something() -> None:
    assert (
        ExclusionRulePatch.model_validate({'level': 'block', 'expected_revision': 1}).level
        == 'block'
    )
    cleared = ExclusionRulePatch.model_validate({'note': None, 'expected_revision': 1})
    assert 'note' in cleared.model_fields_set
    with pytest.raises(ValidationError, match='give level, enabled or note'):
        ExclusionRulePatch.model_validate({'expected_revision': 1})
    with pytest.raises(ValidationError):
        ExclusionRulePatch.model_validate({'level': 'block'})


def test_a_rule_answer_serves_the_subject_label_and_the_counts() -> None:
    names = set(ExclusionRule.model_fields)
    assert {
        'subject_label',
        'cover_url',
        'n_excluded',
        'n_candidates',
        'n_waiting',
        'revision',
    } <= names
    created = wire.ExclusionCreated.model_validate(_example(wire.ExclusionCreated))
    assert created.sweep_job_id is not None


def test_a_decision_is_forced_or_released_for_named_photos() -> None:
    wire.ExclusionDecisionRequest.model_validate({'image_ids': ['a'], 'decision': 'released'})
    for bad in ({'image_ids': [], 'decision': 'forced'}, {'image_ids': ['a'], 'decision': 'both'}):
        with pytest.raises(ValidationError):
            wire.ExclusionDecisionRequest.model_validate(bad)


def test_a_candidate_is_a_photo_tile_with_its_evidence() -> None:
    assert issubclass(ExclusionCandidatePhoto, PhotoTile)
    assert set(ExclusionCandidatePhoto.model_fields) == set(PhotoTile.model_fields) | {'evidence'}
    kinds = set(wire.CandidateEvidence.model_fields['kind'].annotation.__args__)  # type: ignore[union-attr]
    assert kinds == {'face', 'context', 'body'}


def test_resetting_the_rules_needs_the_count_seen_unless_a_dry_run() -> None:
    assert ExclusionResetRequest.model_validate({'dry_run': True}).confirm_count is None
    assert ExclusionResetRequest.model_validate({'confirm_count': 4}).dry_run is False
    with pytest.raises(ValidationError, match='confirm_count is required'):
        ExclusionResetRequest.model_validate({})


# --- no review of faces -----------------------------------------------------


def test_no_screen_reads_a_review_of_faces_so_the_wire_holds_none() -> None:
    """The exclusion screens review a rule's candidates (``ExclusionCandidates``); nothing calls a
    ``GET {L}/review/faces``, so its models are not on the wire (no dead route)."""
    assert {'ReviewFaces', 'ReviewFaceCard', 'ReviewFacesQuery'}.isdisjoint(vars(wire))
    assert 'FaceCard' not in Path(wire.__file__).read_text(encoding='utf-8')


# --- stacks -----------------------------------------------------------------


def test_the_stack_list_takes_the_library_filter_and_the_page() -> None:
    q = StacksQuery.model_validate({'collapse_stacks': True, 'quality': 'low', 'limit': 10})
    assert (q.collapse_stacks, q.limit) == (True, 10)


def test_a_stack_serves_its_revision_and_the_reasons_of_each_member() -> None:
    assert 'revision' in wire.Stack.model_fields
    assert issubclass(StackMember, PhotoTile)
    assert {'rank', 'score', 'contributions', 'reasons'} <= set(StackMember.model_fields)
    wire.StackTopRequest.model_validate({'image_id': 'a', 'expected_revision': 1})
    with pytest.raises(ValidationError):
        wire.StackTopRequest.model_validate({'image_id': 'a'})


def test_a_stack_by_hand_needs_two_photos_and_keep_top_defaults_to_acting() -> None:
    StackMakeRequest.model_validate({'image_ids': ['a', 'b']})
    with pytest.raises(ValidationError):
        StackMakeRequest.model_validate({'image_ids': ['a']})
    assert wire.StackKeepTopRequest.model_validate({}).dry_run is False
    assert wire.StackKeepTopRequest.model_validate({}).image_id is None
    assert wire.StackKeepTopRequest.model_validate({'image_id': 'b'}).image_id == 'b'


# --- culling ----------------------------------------------------------------


def test_a_profile_edit_names_the_revision_it_was_made_against() -> None:
    body = {'thresholds': {'blur_max': 0.3, 'duplicate_of_top': True}, 'weights': {'a': 1}}
    wire.CullingProfilePut.model_validate({**body, 'expected_revision': 2})
    with pytest.raises(ValidationError):
        wire.CullingProfilePut.model_validate(body)


def test_a_suggestion_is_pick_reject_or_none_with_served_reasons_and_counts() -> None:
    suggestions = wire.CullingSuggestions.model_validate(_example(wire.CullingSuggestions))
    assert suggestions.photos[0].suggest in {'pick', 'reject', 'none'}
    assert set(wire.CullingCounts.model_fields) == {
        'pick',
        'reject',
        'none',
        'pick_capped',
        'reject_capped',
    }
    assert {'label', 'text', 'value', 'threshold'} == set(wire.CullingReason.model_fields)
    with pytest.raises(ValidationError):
        wire.CullingSuggestion.model_validate({**_example(wire.CullingSuggestion), 'suggest': 'x'})


def test_applying_culling_takes_a_selection_and_never_applies_without_one() -> None:
    body = {'selection': {'image_ids': ['a']}, 'accept': 'both'}
    assert CullingApplyRequest.model_validate(body).dry_run is False
    with pytest.raises(ValidationError):
        CullingApplyRequest.model_validate({'accept': 'both'})
    with pytest.raises(ValidationError):
        CullingApplyRequest.model_validate({**body, 'accept': 'all'})


# --- the export -------------------------------------------------------------


def test_the_library_document_holds_every_model_of_this_phase() -> None:
    schemas = json.loads(export.render_library_models_json())['components']['schemas']
    assert {m.__name__ for m in WIRE_MODELS} <= set(schemas)
    assert {
        r['$ref'].rsplit('/', 1)[1]
        for r in schemas['ExclusionRule']['properties']['subject']['anyOf']
    } == {m.__name__ for m in SUBJECT_MODELS.values()}
    assert 'excluded_by' in schemas['PhotoDetail']['required']
    assert 'stack_size' in schemas['PhotoTile']['required']


def test_the_curate_module_is_listed_for_the_export() -> None:
    assert 'src.schemas.curation.library_curate' in export.LIBRARY_MODEL_MODULES


def test_the_evidence_serves_its_plain_meaning_and_the_face_picture() -> None:
    assert 'help' in wire.EvidenceWord.model_fields
    assert 'face_url' in wire.CandidateEvidence.model_fields
