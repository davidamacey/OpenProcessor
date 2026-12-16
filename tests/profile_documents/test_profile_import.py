"""The upgrade's import of the 0.7.0 region profile, item text and prompt pack values (plan 25 card E9a): the values
become one profile body (named as 0.7.0 stamped its results), the item text values that were set and one document per
pack file; a value or file that cannot be read stops everything naming the variable (never the value); every project
is read before anything is written. The database is replaced by a recorder; what each project takes is in
``test_project_documents.py`` and the write itself in ``tests/db/test_profile_import_write.py``."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.services.settings_import import importer, profile_documents as pd, project_documents as pjd
from src.services.settings_import.registry import ProfileDocument, handlers as registered


ROOT = Path(__file__).resolve().parents[2]
PLATE = str(ROOT / 'examples' / 'region_profiles' / 'license_plate.json')
PACK = str(ROOT / 'data' / 'prompt_pack.example.json')
WHEEL = str(ROOT / 'examples' / 'prompt_packs' / 'vehicle_wheel.json')
NO_SESSION: Any = None
SECRET = 'private-value-xyz'


def test_the_registry_names_the_moved_profile_and_pack_variables() -> None:
    kinds = {n: h.kind for n, h in registered().items() if isinstance(h, ProfileDocument)}
    assert kinds == {
        'OP_REGION_PROFILE': 'region_profile',
        'OP_REGION_PROFILE_PATH': 'region_profile',
        'OP_ITEM_TEXT_ENABLED': 'region_profile',
        'OP_ITEM_TEXT_MIN_CONFIDENCE': 'region_profile',
        'OP_PROMPT_PACK_PATH': 'prompt_pack',
        'OP_PROMPT_PACK_PATHS': 'prompt_pack',
    }


def test_a_profile_file_with_field_overrides_and_item_text_is_one_document() -> None:
    documents = pd.documents_of(
        {
            'OP_REGION_PROFILE_PATH': PLATE,
            'OP_REGION_DETECTION_SEGMENTER_TEXT_PROMPT': 'a custom prompt',
            'OP_REGION_DETECTION_SECONDARY_SHAPE_GROUPS': 'group_a, group_b',
            'OP_ITEM_TEXT_ENABLED': 'false',
            'OP_ITEM_TEXT_MIN_CONFIDENCE': '0.7',
        }
    )
    body = documents.profile
    assert body is not None
    assert 'name' not in body
    assert documents.document_names == ('license_plate', 'deployment-default')
    assert documents.item_text == {'item_text_enabled': False, 'item_text_min_confidence': 0.7}
    assert body['segmenter_text_prompt'] == 'a custom prompt'
    assert body['secondary_shape_groups'] == ['group_a', 'group_b']
    assert (body['item_text_enabled'], body['item_text_min_confidence']) == (False, 0.7)
    assert body['detector_model'] == json.loads(Path(PLATE).read_text())['detector_model']
    assert documents.profile_names == (
        'OP_ITEM_TEXT_ENABLED',
        'OP_ITEM_TEXT_MIN_CONFIDENCE',
        'OP_REGION_DETECTION_SECONDARY_SHAPE_GROUPS',
        'OP_REGION_DETECTION_SEGMENTER_TEXT_PROMPT',
        'OP_REGION_PROFILE_PATH',
    )


def test_field_overrides_alone_build_a_profile_over_the_defaults() -> None:
    documents = pd.documents_of({'OP_REGION_DETECTION_DETECTOR_MODEL': 'label_detector'})
    assert documents.profile is not None
    assert documents.profile['detector_model'] == 'label_detector'
    assert documents.profile['item_text_enabled'] is True
    assert documents.item_text == {}
    assert documents.document_names == ('region', 'deployment-default')


def test_the_profile_name_of_the_values_is_the_name_0_7_0_stamped(tmp_path: Path) -> None:
    named = pd.documents_of(
        {'OP_REGION_DETECTION_NAME': 'wheel_finder', 'OP_REGION_DETECTION_DETECTOR_MODEL': 'm'}
    )
    assert named.document_names == ('wheel_finder', 'deployment-default')
    assert named.profile_name == 'wheel_finder'
    unusable = pd.documents_of(
        {'OP_REGION_DETECTION_NAME': 'Bad Name', 'OP_REGION_DETECTION_DETECTOR_MODEL': 'm'}
    )
    assert unusable.document_names == ('deployment-default',)


def test_a_value_a_profile_document_refuses_is_refused_at_import_naming_the_variable() -> None:
    with pytest.raises(pd.DocumentsRefusedError) as caught:
        pd.documents_of({'OP_REGION_DETECTION_CONFIDENCE_FLOOR': '7'})
    assert [names for names, _ in caught.value.problems] == [
        ('OP_REGION_DETECTION_CONFIDENCE_FLOOR',)
    ]
    with pytest.raises(pd.DocumentsRefusedError) as from_file:
        pd.documents_of(
            {'OP_REGION_PROFILE_PATH': PLATE, 'OP_REGION_DETECTION_INPUT_SIZE': '999999'}
        )
    assert [names for names, _ in from_file.value.problems] == [('OP_REGION_DETECTION_INPUT_SIZE',)]


def test_nothing_set_asks_for_nothing_and_a_blank_value_is_an_unset_one() -> None:
    assert pd.documents_of({}).profile is None
    blank = pd.documents_of({'OP_REGION_PROFILE_PATH': ' ', 'OP_PROMPT_PACK_PATH': ''})
    assert blank.profile is None
    assert blank.packs == []


def test_item_text_with_no_profile_is_kept_apart_for_the_projects_that_have_one() -> None:
    documents = pd.documents_of({'OP_ITEM_TEXT_ENABLED': 'false'})
    assert documents.profile is None
    assert documents.item_text == {'item_text_enabled': False}
    assert documents.item_text_names == ('OP_ITEM_TEXT_ENABLED',)


def test_a_name_under_the_prefix_that_is_no_field_is_set_aside() -> None:
    documents = pd.documents_of(
        {'OP_REGION_DETECTION_NAME': 'x', 'OP_REGION_DETECTION_ASPECT_MIN': '0.5'}
    )
    assert documents.unknown == ('OP_REGION_DETECTION_ASPECT_MIN',)
    assert 'OP_REGION_DETECTION_ASPECT_MIN' not in documents.profile_names


def test_a_profile_selected_by_name_alone_is_refused_as_startup_code_registered_it() -> None:
    with pytest.raises(pd.DocumentsRefusedError) as caught:
        pd.documents_of({'OP_REGION_PROFILE': 'shipping_label'})
    assert caught.value.problems[0][0] == ('OP_REGION_PROFILE',)


@pytest.mark.parametrize(
    ('values', 'name'),
    [
        (
            {'OP_REGION_DETECTION_TEXT_MIN_CONFIDENCE': SECRET},
            'OP_REGION_DETECTION_TEXT_MIN_CONFIDENCE',
        ),
        ({'OP_ITEM_TEXT_ENABLED': 'ture', 'OP_REGION_DETECTION_NAME': 'x'}, 'OP_ITEM_TEXT_ENABLED'),
        (
            {'OP_ITEM_TEXT_MIN_CONFIDENCE': '7', 'OP_REGION_DETECTION_NAME': 'x'},
            'OP_ITEM_TEXT_MIN_CONFIDENCE',
        ),
        ({'OP_REGION_PROFILE_PATH': f'/nowhere/{SECRET}.json'}, 'OP_REGION_PROFILE_PATH'),
        ({'OP_PROMPT_PACK_PATH': f'/nowhere/{SECRET}.json'}, 'OP_PROMPT_PACK_PATH'),
    ],
)
def test_a_value_or_file_that_cannot_be_read_names_the_variable_and_never_the_value(
    values: dict[str, str], name: str
) -> None:
    with pytest.raises(pd.DocumentsRefusedError) as caught:
        pd.documents_of(values)
    assert [names for names, _ in caught.value.problems] == [(name,)]
    assert SECRET not in str(caught.value)


def test_the_default_pack_and_the_listed_packs_each_become_a_document_once() -> None:
    documents = pd.documents_of(
        {'OP_PROMPT_PACK_PATH': PACK, 'OP_PROMPT_PACK_PATHS': f'{WHEEL}, {PACK}, '}
    )
    assert [(p.name, p.default) for p in documents.packs] == [
        ('warehouse_pallet_v1', True),
        ('vehicle_wheel', False),
    ]
    assert 'name' not in documents.packs[0].body
    assert documents.pack_names == ('OP_PROMPT_PACK_PATH', 'OP_PROMPT_PACK_PATHS')


def test_a_pack_named_like_a_built_in_pack_is_refused(tmp_path: Path) -> None:
    clash = tmp_path / 'clash.json'
    pack = json.loads(Path(PACK).read_text())
    pack['name'] = 'generic_item_v1'
    clash.write_text(json.dumps(pack))
    with pytest.raises(pd.DocumentsRefusedError) as caught:
        pd.documents_of({'OP_PROMPT_PACK_PATHS': str(clash)})
    assert caught.value.problems[0][0] == ('OP_PROMPT_PACK_PATHS',)


class Recorder:
    def __init__(self) -> None:
        self.projects = [uuid.uuid4(), uuid.uuid4()]
        self.events: list[str] = []
        self.planned: list[tuple[list[uuid.UUID], pd.Documents]] = []
        self.wrote = True
        self.refuse: pd.Problems = []
        self.holds = True

    def list_projects_sync(self, _session: Any) -> list[Any]:
        return [SimpleNamespace(id=i) for i in self.projects]

    def plan_projects(
        self, projects: list[uuid.UUID], documents: pd.Documents
    ) -> tuple[list[tuple[uuid.UUID, pjd.Plan]], pd.Problems]:
        self.events.append('plan')
        self.planned.append((projects, documents))
        plan = pjd.Plan(None, (), holds_profile=self.holds)
        return [(p, plan) for p in projects], self.refuse

    def write_plans(self, _plans: Any) -> bool:
        self.events.append('write')
        return self.wrote


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    fake = Recorder()
    monkeypatch.setattr(importer.projects_repo, 'list_projects_sync', fake.list_projects_sync)
    monkeypatch.setattr(importer.project_documents, 'plan_projects', fake.plan_projects)
    monkeypatch.setattr(importer.project_documents, 'write_plans', fake.write_plans)
    monkeypatch.setattr(importer.repo, 'read_sync', lambda _s: None)
    return fake


def test_the_importer_plans_every_project_then_writes_and_reports_the_names(
    recorder: Recorder,
) -> None:
    report = importer.import_values(
        NO_SESSION,
        {
            'OP_REGION_PROFILE_PATH': PLATE,
            'OP_REGION_DETECTION_TEXT_FORMAT': '[A-Z]{3}',
            'OP_PROMPT_PACK_PATH': PACK,
            'OP_REGION_DETECTION_ASPECT_MIN': '0.5',
            'OP_THING': 'x',
        },
    )
    [(projects, documents)] = recorder.planned
    assert projects == recorder.projects
    assert documents.profile is not None
    assert documents.profile['text_format'] == '[A-Z]{3}'
    assert recorder.events == ['plan', 'write']
    assert report.imported == [
        'OP_REGION_DETECTION_TEXT_FORMAT',
        'OP_REGION_PROFILE_PATH',
        'OP_PROMPT_PACK_PATH',
    ]
    assert report.unhandled == ['OP_REGION_DETECTION_ASPECT_MIN', 'OP_THING']


def test_a_run_that_changed_nothing_says_the_values_were_kept(recorder: Recorder) -> None:
    recorder.wrote = False
    report = importer.import_values(NO_SESSION, {'OP_PROMPT_PACK_PATH': PACK})
    assert (report.imported, report.kept) == ([], ['OP_PROMPT_PACK_PATH'])


def test_item_text_no_project_holds_goes_on_the_report(recorder: Recorder) -> None:
    recorder.holds = False
    recorder.wrote = False
    report = importer.import_values(NO_SESSION, {'OP_ITEM_TEXT_MIN_CONFIDENCE': '0.5'})
    assert report.no_profile == ['OP_ITEM_TEXT_MIN_CONFIDENCE']
    assert (report.imported, report.kept) == ([], [])


def test_item_text_alone_reaches_the_projects_that_hold_a_profile(recorder: Recorder) -> None:
    report = importer.import_values(NO_SESSION, {'OP_ITEM_TEXT_ENABLED': 'false'})
    assert recorder.events == ['plan', 'write']
    assert report.imported == ['OP_ITEM_TEXT_ENABLED']
    assert report.no_profile == []


def test_a_refused_value_reads_no_project_and_writes_nothing(recorder: Recorder) -> None:
    with pytest.raises(importer.ImportRefusedError) as caught:
        importer.import_values(
            NO_SESSION,
            {'OP_PROMPT_PACK_PATH': PACK, 'OP_REGION_DETECTION_TEXT_MIN_CONFIDENCE': SECRET},
        )
    assert recorder.events == []
    assert SECRET not in str(caught.value)


def test_a_refusal_found_while_reading_the_projects_writes_nothing(recorder: Recorder) -> None:
    recorder.refuse = [(('OP_PROMPT_PACK_PATH',), 'taken')]
    with pytest.raises(importer.ImportRefusedError):
        importer.import_values(NO_SESSION, {'OP_PROMPT_PACK_PATH': PACK})
    assert recorder.events == ['plan']


def test_strict_refuses_before_any_project_is_written(recorder: Recorder) -> None:
    values = {
        'OP_PROMPT_PACK_PATH': PACK,
        'OP_REGION_PROFILE_PATH': PLATE,
        'OP_REGION_DETECTION_NOT_A_FIELD': '1',
    }
    with pytest.raises(importer.ImportRefusedError) as caught:
        importer.import_values(NO_SESSION, values, strict=True)
    assert 'OP_REGION_DETECTION_NOT_A_FIELD' in str(caught.value)
    assert 'write' not in recorder.events
    recorder.events.clear()
    importer.import_values(NO_SESSION, values)
    assert recorder.events == ['plan', 'write']
