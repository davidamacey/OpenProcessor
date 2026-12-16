"""The upgrade's import of the 0.7.0 environment values of the curation features: ``OP_SCORES_ENABLED`` and
``OP_SCORES_SHADOW`` make one ``scores`` choice, a value the reader or the model refuses stops everything with the
variable named (never the value), every project that has no features takes the values and one that has them is left
alone. The database is replaced by an in-memory set of projects."""

from __future__ import annotations

import uuid
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.services.settings_import import importer, project_features as pf
from src.services.settings_import.registry import ProjectField, handlers as registered


HANDLERS = registered()
SECRET_TERM = 'private-term-xyz'
# the importer reaches its projects through patched repository functions, so no session is ever used
NO_SESSION: Any = None


def test_the_registry_names_the_eight_moved_variables() -> None:
    assert {n for n, h in HANDLERS.items() if isinstance(h, ProjectField)} == {
        'OP_SCORES_ENABLED',
        'OP_SCORES_SHADOW',
        'OP_SEMANTIC_SEARCH_ENABLED',
        'OP_VIZ_PROJECTION_ENABLED',
        'OP_SELECT_DIVERSE_ENABLED',
        'OP_NEW_CLASS_GENERIC_TERMS',
        'OP_NEW_CLASS_NON_OBJECT_TERMS',
        'OP_PROBE_ACTIONABLE_MIN_CONFIDENCE',
    }


@pytest.mark.parametrize(
    ('values', 'scores'),
    [
        ({'OP_SCORES_ENABLED': '1'}, 'on'),
        ({'OP_SCORES_ENABLED': 'true', 'OP_SCORES_SHADOW': 'yes'}, 'shadow'),
        ({'OP_SCORES_ENABLED': '0', 'OP_SCORES_SHADOW': '1'}, 'off'),
        ({'OP_SCORES_SHADOW': '1'}, 'off'),
    ],
)
def test_the_two_score_switches_make_one_choice_as_the_old_reader_did(
    values: dict[str, str], scores: str
) -> None:
    document = pf.document_of(values, HANDLERS)
    assert document is not None
    assert document['scores'] == scores


def test_every_value_is_read_as_the_start_read_it_and_the_rest_keeps_its_default() -> None:
    document = pf.document_of(
        {
            'OP_SEMANTIC_SEARCH_ENABLED': 'off',
            'OP_VIZ_PROJECTION_ENABLED': '1',
            'OP_NEW_CLASS_GENERIC_TERMS': 'motorcycle, vehicle,',
            'OP_PROBE_ACTIONABLE_MIN_CONFIDENCE': '0.8',
        },
        HANDLERS,
    )
    assert document == {
        'scores': 'off',
        'semantic_search': False,
        'viz_projection': True,
        'select_diverse': False,
        'generic_terms': ['motorcycle', 'vehicle'],
        'non_object_terms': [],
        'probe_actionable_min_confidence': 0.8,
    }


def test_nothing_set_is_nothing_to_import_and_a_blank_value_is_an_unset_one() -> None:
    assert pf.document_of({}, HANDLERS) is None
    assert pf.document_of({'OP_SCORES_ENABLED': '  '}, HANDLERS) is None


@pytest.mark.parametrize(
    ('values', 'named'),
    [
        ({'OP_VIZ_PROJECTION_ENABLED': 'ture'}, 'OP_VIZ_PROJECTION_ENABLED'),
        ({'OP_PROBE_ACTIONABLE_MIN_CONFIDENCE': 'high'}, 'OP_PROBE_ACTIONABLE_MIN_CONFIDENCE'),
        ({'OP_PROBE_ACTIONABLE_MIN_CONFIDENCE': '7'}, 'OP_PROBE_ACTIONABLE_MIN_CONFIDENCE'),
        ({'OP_SCORES_ENABLED': 'perhaps'}, 'OP_SCORES_ENABLED'),
    ],
)
def test_a_refused_value_names_the_variable_and_never_the_value(
    values: dict[str, str], named: str
) -> None:
    with pytest.raises(pf.FeaturesRefusedError) as refused:
        pf.document_of(values, HANDLERS)
    assert refused.value.problems[0][0] == (named,)
    assert not any(v in str(refused.value) for v in values.values() if len(v) > 3)


def test_too_many_terms_name_the_variable_and_not_a_term() -> None:
    values = {'OP_NEW_CLASS_NON_OBJECT_TERMS': ','.join(f'{SECRET_TERM}{i}' for i in range(300))}
    with pytest.raises(pf.FeaturesRefusedError) as refused:
        pf.document_of(values, HANDLERS)
    assert refused.value.problems[0][0] == ('OP_NEW_CLASS_NON_OBJECT_TERMS',)
    assert SECRET_TERM not in str(refused.value)


class Projects:
    """Three projects, one of which already saved its features."""

    def __init__(self) -> None:
        self.ids = [uuid.uuid4() for _ in range(3)]
        self.saved: dict[uuid.UUID, dict[str, Any]] = {self.ids[1]: {'scores': 'on'}}
        self.written: list[uuid.UUID] = []

    def list_projects_sync(self, _session: Any) -> list[Any]:
        return [SimpleNamespace(id=i) for i in self.ids]

    def put_features_if_unset_sync(
        self, _session: Any, project_id: uuid.UUID, features: dict[str, Any], *, by: str
    ) -> bool:
        assert by == 'settings_import'
        if project_id in self.saved:
            return False
        self.saved[project_id] = dict(features)
        self.written.append(project_id)
        return True


@pytest.fixture
def projects(monkeypatch: pytest.MonkeyPatch) -> Projects:
    fake = Projects()

    @contextmanager
    def project_tx(_session: Any, _project: Any):
        yield

    monkeypatch.setattr(pf.projects_repo, 'list_projects_sync', fake.list_projects_sync)
    monkeypatch.setattr(
        pf.settings_repo, 'put_features_if_unset_sync', fake.put_features_if_unset_sync
    )
    monkeypatch.setattr(pf, 'sync_project_tx', project_tx)
    monkeypatch.setattr(pf, 'sync_session_factory', _Factory)
    monkeypatch.setattr(importer.repo, 'read_sync', lambda _s: None)
    return fake


class _Factory:
    def __call__(self) -> Any:
        return self

    def __enter__(self) -> Any:
        return None

    def __exit__(self, *_exc: object) -> None:
        return None


def test_the_values_go_to_every_project_without_features_and_a_project_with_features_is_left_alone(
    projects: Projects,
) -> None:
    report = importer.import_values(
        NO_SESSION,
        {'OP_SCORES_ENABLED': '1', 'OP_SELECT_DIVERSE_ENABLED': '1', 'OP_THING': 'x'},
    )
    assert projects.written == [projects.ids[0], projects.ids[2]]
    assert projects.saved[projects.ids[1]] == {'scores': 'on'}
    assert projects.saved[projects.ids[0]]['select_diverse'] is True
    assert report.imported == ['OP_SCORES_ENABLED', 'OP_SELECT_DIVERSE_ENABLED']
    assert report.unhandled == ['OP_THING']


def test_a_second_run_changes_nothing_and_says_the_values_were_kept(projects: Projects) -> None:
    values = {'OP_VIZ_PROJECTION_ENABLED': '1'}
    importer.import_values(NO_SESSION, values)
    again = importer.import_values(NO_SESSION, values)
    assert again.imported == []
    assert again.kept == ['OP_VIZ_PROJECTION_ENABLED']


def test_a_refused_value_writes_nothing(projects: Projects) -> None:
    with pytest.raises(importer.ImportRefusedError):
        importer.import_values(
            NO_SESSION,
            {'OP_SELECT_DIVERSE_ENABLED': '1', 'OP_VIZ_PROJECTION_ENABLED': 'ture'},
        )
    assert projects.written == []
