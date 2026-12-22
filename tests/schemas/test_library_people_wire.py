"""The gallery's people-phase wire models: examples, refusals, the interface rules, the export."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, get_args

import pytest
from pydantic import BaseModel, ValidationError

from scripts.codegen import export_api_contracts as export
from src.db.models.gallery import PERSON_STATES
from src.schemas.curation import library_people as wire
from src.schemas.curation.library_organise import CountedPage, LibraryResponse, ObjectCount, sample
from src.schemas.curation.library_people import (
    WIRE_MODELS,
    FaceActRequest,
    FaceMoveRequest,
    FaceSelect,
    ForgetRequest,
    ForgetResponse,
    GroupingRunRequest,
    PeopleMergeRequest,
    Person,
    PersonPatch,
    SendToProjectJobResult,
    SendToProjectRequest,
    SendToProjectResponse,
    SplitRequest,
)
from src.schemas.curation.library_trash import KeptForModels


MODELS = pytest.mark.parametrize('model', WIRE_MODELS, ids=lambda m: m.__name__)
SCHEMA_DIR = Path(__file__).resolve().parents[2] / 'src' / 'schemas' / 'curation'
SEL = {'image_ids': ['a']}


def _example(model: type[BaseModel]) -> dict[str, Any]:
    return sample(model)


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


def test_every_list_answer_carries_a_cursor_and_the_totals() -> None:
    pages = [m for m in WIRE_MODELS if issubclass(m, CountedPage)]
    assert {m.__name__ for m in pages} == {'People', 'Faces'}
    for model in pages:
        assert {'next_cursor', 'total', 'total_capped', 'total_unknown'} <= set(model.model_fields)


def test_the_face_states_are_the_stored_person_states() -> None:
    assert set(get_args(wire.FaceState)) == set(PERSON_STATES)


# --- writes -----------------------------------------------------------------


def test_a_person_edit_keeps_expected_revision_and_changes_something() -> None:
    PersonPatch.model_validate({'hidden': True, 'expected_revision': 4})
    with pytest.raises(ValidationError):
        PersonPatch.model_validate({'name': 'Ana'})
    with pytest.raises(ValidationError):
        PersonPatch.model_validate({'expected_revision': 4})


def test_a_merge_names_a_revision_for_every_person_and_no_other() -> None:
    ok = {
        'person_ids': ['a', 'b'],
        'into_person_id': 'c',
        'expected_revisions': {'a': 1, 'b': 2, 'c': 3},
    }
    PeopleMergeRequest.model_validate(ok)
    for revisions in ({'a': 1, 'b': 2}, {'a': 1, 'b': 2, 'c': 3, 'd': 4}):
        with pytest.raises(ValidationError):
            PeopleMergeRequest.model_validate({**ok, 'expected_revisions': revisions})
    with pytest.raises(ValidationError):
        PeopleMergeRequest.model_validate({**ok, 'person_ids': []})


def test_confirm_reject_and_split_need_faces_and_are_bounded() -> None:
    FaceActRequest(face_ids=['f'])
    SplitRequest(face_ids=['f'], new_name='Ana')
    for model in (FaceActRequest, SplitRequest):
        with pytest.raises(ValidationError):
            model(face_ids=[])
        with pytest.raises(ValidationError):
            model(face_ids=[str(i) for i in range(5_001)])


def test_a_bulk_act_names_its_faces_by_id_or_by_list_and_a_list_write_needs_the_count_seen() -> (
    None
):
    whole = FaceSelect(source='suggestions')
    FaceActRequest(select=whole, dry_run=True)
    FaceActRequest(select=whole, expected_count=40)
    FaceActRequest(face_ids=['f'], dry_run=True)
    for bad in (
        {},  # neither
        {'face_ids': ['f'], 'select': whole},  # both
        {'select': whole},  # a write over a list without the count seen
        {'face_ids': ['f'], 'expected_count': 1},  # a count belongs to a list
    ):
        with pytest.raises(ValidationError):
            FaceActRequest.model_validate(bad)


def test_a_list_names_a_state_only_for_the_faces_of_a_person() -> None:
    FaceSelect(source='faces', state='confirmed')
    with pytest.raises(ValidationError):
        FaceSelect(source='suggestions', state='confirmed')
    with pytest.raises(ValidationError):
        FaceSelect(source='faces', except_face_ids=[str(i) for i in range(5_001)])


def test_a_move_names_the_person_it_goes_to() -> None:
    FaceMoveRequest(face_ids=['f'], into_person_id='p')
    with pytest.raises(ValidationError):
        FaceMoveRequest.model_validate({'face_ids': ['f']})


def test_forgetting_a_person_needs_the_count_seen_unless_a_dry_run() -> None:
    ForgetRequest(dry_run=True)
    ForgetRequest(confirm_count=455)
    with pytest.raises(ValidationError):
        ForgetRequest()


def test_a_grouping_run_is_incremental_unless_asked() -> None:
    assert GroupingRunRequest().mode == 'incremental'
    with pytest.raises(ValidationError):
        GroupingRunRequest.model_validate({'mode': 'sometimes'})


# --- kept for models --------------------------------------------------------


def test_forget_carries_the_kept_for_models_of_organise_not_a_copy() -> None:
    assert ForgetResponse.model_fields['kept_for_models'].annotation is KeptForModels
    assert not any(m.__name__ in ('KeptForModels', 'KeptProject') for m in WIRE_MODELS)
    hits = [
        p.name
        for p in SCHEMA_DIR.glob('*.py')
        if re.search(r'^class KeptForModels\b', p.read_text(), re.M)
    ]
    assert hits == ['library_trash.py']
    assert ForgetResponse.model_validate({**_example(ForgetResponse)}).kept_for_models.n_photos == 0


# --- send to project --------------------------------------------------------


def test_send_to_project_takes_a_slug_or_a_new_project() -> None:
    base = {'selection': SEL}
    existing = SendToProjectRequest.model_validate({**base, 'target': {'slug': 'cars'}})
    new = SendToProjectRequest.model_validate(
        {**base, 'target': {'new': {'slug': 'cars', 'display_name': 'Cars'}}}
    )
    assert existing.include_items is True
    assert new.dry_run is False
    for bad in (
        {},
        {'slug': 'cars', 'new': {'slug': 'x', 'display_name': 'X'}},
        {'new': {'slug': 'x'}},
    ):
        with pytest.raises(ValidationError):
            SendToProjectRequest.model_validate({**base, 'target': bad})


def test_the_send_answer_carries_n_left_out_by_rules_as_an_integer_defaulting_to_zero() -> None:
    field = SendToProjectResponse.model_fields['n_left_out_by_rules']
    assert field.annotation is int
    assert field.default == 0
    assert SendToProjectResponse.model_fields['classes'].annotation == list[ObjectCount]


def test_the_send_job_result_has_the_counts_of_the_photos_and_of_the_video_stills() -> None:
    assert set(SendToProjectJobResult.model_fields) == {
        'n_photos_copied',
        'n_items_copied',
        'n_classes_copied',
        'n_left_out_by_rules',
        'n_video_stills_copied',
        'n_still_items_copied',
        'n_video_stills_failed',
        'n_photos_failed',
    }
    assert all(f.annotation is int for f in SendToProjectJobResult.model_fields.values())


def test_n_left_out_by_rules_is_defined_in_the_people_file_only() -> None:
    hits = [
        p.name for p in SCHEMA_DIR.glob('library_*.py') if 'n_left_out_by_rules' in p.read_text()
    ]
    assert hits == ['library_people.py']


# --- the export -------------------------------------------------------------


def test_the_library_document_holds_every_model_of_this_phase() -> None:
    schemas = json.loads(export.render_library_models_json())['components']['schemas']
    assert {m.__name__ for m in WIRE_MODELS} <= set(schemas)
    assert 'n_left_out_by_rules' in schemas['SendToProjectResponse']['properties']
    assert 'n_left_out_by_rules' in schemas['SendToProjectResponse']['required']
    assert schemas['ForgetResponse']['properties']['kept_for_models'] == {
        '$ref': '#/components/schemas/KeptForModels'
    }


# --- chapter 8: the birth date and the age ------------------------------------------------------


def test_a_person_answer_without_a_birth_date_still_validates() -> None:
    row = {k: v for k, v in _example(Person).items() if k not in {'birth_date', 'age_years'}}
    person = Person.model_validate(row)
    assert (person.birth_date, person.age_years) == (None, None)
    assert {'birth_date', 'age_years'} <= set(_example(Person))
    assert 'age_years' not in PersonPatch.model_fields


def test_a_person_edit_can_set_or_clear_the_birth_date_alone() -> None:
    date = {'month': 2, 'day': 29, 'year': None}
    assert PersonPatch.model_validate({'birth_date': date, 'expected_revision': 1}).birth_date
    cleared = PersonPatch.model_validate({'birth_date': None, 'expected_revision': 1})
    assert 'birth_date' in cleared.model_fields_set
    with pytest.raises(ValidationError):
        PersonPatch.model_validate({'birth_date': {**date, 'day': 30}, 'expected_revision': 1})
    with pytest.raises(ValidationError):
        PersonPatch.model_validate({'name': None, 'expected_revision': 1})


# --- chapter 9: pinned people, the review counts, a drawn face ---------------------------------


def test_a_person_answer_without_pinned_validates_as_not_pinned() -> None:
    for model in (wire.PersonCard, Person):
        row = {k: v for k, v in _example(model).items() if k != 'pinned'}
        assert model.model_validate(row).pinned is False
        assert 'pinned' in _example(model)


def test_a_person_edit_can_pin_alone_and_still_needs_its_revision() -> None:
    assert PersonPatch.model_validate({'pinned': True, 'expected_revision': 4}).pinned is True
    assert PersonPatch.model_validate({'pinned': False, 'expected_revision': 4}).pinned is False
    with pytest.raises(ValidationError):
        PersonPatch.model_validate({'pinned': True})
    with pytest.raises(ValidationError):
        PersonPatch.model_validate({'expected_revision': 4})


def test_the_review_counts_carry_the_capped_flags_of_the_lists_they_open() -> None:
    names = set(wire.ReviewCounts.model_fields)
    for count in ('unnamed_people', 'review_faces', 'unassigned_faces'):
        assert {count, f'{count}_capped', f'{count}_unknown'} <= names
    bad = {**_example(wire.ReviewCounts), 'review_faces': -1}
    with pytest.raises(ValidationError):
        wire.ReviewCounts.model_validate(bad)


def test_a_drawn_face_is_a_box_inside_the_photo_and_one_of_a_person_or_a_name() -> None:
    row = _example(wire.PhotoFaceDrawRequest)
    assert wire.PhotoFaceDrawRequest.model_validate(row)
    named = {k: v for k, v in row.items() if k != 'person_id'} | {'name': 'Ana'}
    assert wire.PhotoFaceDrawRequest.model_validate(named).name == 'Ana'
    bad_bodies: list[dict[str, Any]] = [
        {'box': [0.1, 0.2, 0.3]},
        {'box': [0.5, 0.1, 0.4, 0.2]},
        {'box': [0.1, 0.1, 1.2, 0.5]},
        {'box': [-0.1, 0.1, 0.5, 0.5]},
        {'name': 'Ana'},
        {'person_id': None},
    ]
    for bad in bad_bodies:
        with pytest.raises(ValidationError):
            wire.PhotoFaceDrawRequest.model_validate({**row, **bad})


def test_a_drawn_face_answer_says_whether_it_has_a_vector() -> None:
    assert {'face', 'person', 'has_vector', 'op_id'} <= set(wire.PhotoFaceDrawn.model_fields)


def test_an_object_count_serves_a_display_name_next_to_the_class_name() -> None:
    wire = ObjectCount(class_name='dining_table', count=2).model_dump(mode='json')
    assert wire == {'class_name': 'dining_table', 'count': 2, 'display_name': 'Dining table'}
    typed = ObjectCount(class_name='Toyota Corolla', count=1).model_dump(mode='json')
    assert typed['display_name'] == 'Toyota Corolla'
