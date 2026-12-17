"""A project's curation features: the defaults are the old environment defaults, a ``PATCH`` merges per field and is
validated whole, a stale revision is 409, a stored document that no longer validates is refused (never the defaults),
and one project's features do not reach another's. The repository is replaced by an in-memory row per project."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from src.core.exceptions import RequestRejectedError
from src.db.repos.config_base import RevisionConflictError
from src.schemas.curation.project_features import ProjectFeatures, ProjectFeaturesPatch
from src.services.curation import project_features
from src.services.curation.strategy_builders import _overlay_strategies, _score_strategies
from src.services.curation.strategy_flags import effective_scorer_status


# The service's own reader, taken at import: the root conftest serves the defaults through a stand-in for every
# offline test, and these tests check the reader itself.
_READ_LOADED = project_features.read_loaded


A, B = uuid.uuid4(), uuid.uuid4()
# the service reaches its rows through patched repository functions, so no session is ever used
NO_SESSION: Any = None


class Rows:
    """``project_settings`` in memory: the repository functions the service calls."""

    def __init__(self, **docs: Any) -> None:
        self.rows: dict[Any, dict[str, Any]] = {
            p: {'features': d, 'revision': 3} for p, d in docs.items()
        }
        self.puts: list[dict[str, Any]] = []

    async def get_settings(self, _session: Any, project_id: uuid.UUID, **_kw: Any) -> Any:
        row = self.rows.get(project_id)
        return None if row is None else SimpleNamespace(**row)

    async def put_settings(
        self,
        _session: Any,
        project_id: uuid.UUID,
        *,
        expected_revision: int,
        changes: dict,
        **_kw: Any,
    ) -> Any:
        current = self.rows.get(project_id, {'revision': 0})['revision']
        if expected_revision != current:
            raise RevisionConflictError(current)
        self.puts.append(changes)
        self.rows[project_id] = {'features': changes['features'], 'revision': current + 1}
        return SimpleNamespace(**self.rows[project_id])


@pytest.fixture
def rows(monkeypatch: pytest.MonkeyPatch) -> Rows:
    fake = Rows()
    fake.rows = {
        A: {'features': {'scores': 'on', 'probe_actionable_min_confidence': 0.8}, 'revision': 3}
    }
    monkeypatch.setattr(project_features.repo, 'get_settings', fake.get_settings)
    monkeypatch.setattr(project_features.repo, 'put_settings', fake.put_settings)

    @asynccontextmanager
    async def project_tx(_session: Any, _project: Any):
        yield

    monkeypatch.setattr(project_features, 'project_tx', project_tx)
    monkeypatch.setattr(project_features, 'read_loaded', _READ_LOADED)
    return fake


def test_the_defaults_are_the_old_environment_defaults() -> None:
    f = ProjectFeatures()
    assert (f.scores, f.semantic_search, f.viz_projection, f.select_diverse) == (
        'off',
        True,
        False,
        False,
    )
    assert (f.generic_terms, f.non_object_terms, f.probe_actionable_min_confidence) == ([], [], 0.5)


@pytest.mark.parametrize(
    'bad',
    [{'scores': 'maybe'}, {'probe_actionable_min_confidence': 1.5}, {'generic_terms': ['x'] * 201}],
)
def test_a_value_outside_its_bounds_is_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ProjectFeaturesPatch(expected_revision=1, **bad)


def test_a_field_sent_as_null_is_refused_and_a_field_left_out_is_not_a_change() -> None:
    with pytest.raises(ValidationError, match='scores: cannot be null'):
        ProjectFeaturesPatch(expected_revision=1, scores=None)
    assert ProjectFeaturesPatch(expected_revision=1, viz_projection=True).changes() == {
        'viz_projection': True
    }


@pytest.mark.asyncio
async def test_one_project_reads_its_own_features_and_another_reads_the_defaults(
    rows: Rows,
) -> None:
    mine = await project_features.read_loaded(NO_SESSION, A)
    other = await project_features.read_loaded(NO_SESSION, B)
    assert (mine.features.scores, mine.stored, mine.revision) == ('on', True, 3)
    assert (other.features.scores, other.stored, other.revision) == ('off', False, 0)
    on = [e['status'] for e in _score_strategies(mine.features)]
    off = [e['status'] for e in _score_strategies(other.features)]
    assert on
    assert set(on) <= {'experimental', 'shadow'}
    assert set(off) == {'disabled'}
    assert effective_scorer_status('uniqueness', mine.features) == 'experimental'
    assert effective_scorer_status('uniqueness', other.features) == 'disabled'


@pytest.mark.asyncio
async def test_the_overlays_follow_the_features_of_the_project(rows: Rows) -> None:
    mine = (await project_features.read_loaded(NO_SESSION, A)).features
    by_id = {e['id']: e['status'] for e in _overlay_strategies('v', mine)}
    assert by_id['diverse'] == 'disabled'
    assert by_id['semantic_search'] == 'experimental'


@pytest.mark.asyncio
async def test_a_patch_changes_the_fields_it_sends_and_keeps_the_others(rows: Rows) -> None:
    saved = await project_features.save(
        NO_SESSION,
        A,
        ProjectFeaturesPatch(expected_revision=3, generic_terms=['vehicle'], semantic_search=False),
    )
    assert saved.revision == 4
    assert saved.features.generic_terms == ['vehicle']
    assert saved.features.scores == 'on', 'a field left out keeps its stored value'
    assert saved.features.probe_actionable_min_confidence == 0.8
    assert saved.features.semantic_search is False
    assert rows.puts[0]['features']['scores'] == 'on'


@pytest.mark.asyncio
async def test_a_stale_patch_is_a_409_naming_the_current_revision(rows: Rows) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        await project_features.save(
            NO_SESSION,
            A,
            ProjectFeaturesPatch(expected_revision=2, scores='off'),
        )
    assert refused.value.status_code == 409
    assert refused.value.detail['error'] == 'revision_conflict'
    assert refused.value.detail['current_revision'] == 3
    assert not rows.puts


@pytest.mark.asyncio
async def test_a_stored_document_that_no_longer_validates_is_refused_naming_fields_only(
    rows: Rows,
) -> None:
    rows.rows[A] = {'features': {'scores': 'maybe-secret-word'}, 'revision': 5}
    with pytest.raises(project_features.UnreadableProjectFeaturesError) as unreadable:
        await project_features.read_loaded(NO_SESSION, A)
    assert unreadable.value.fields == ['scores']
    assert unreadable.value.revision == 5
    assert 'maybe-secret-word' not in str(unreadable.value)
