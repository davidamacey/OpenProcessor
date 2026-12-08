"""The hook every stored reading of text on an object passes: the lower of the project's row and the
ceiling, no row reads as raw, and nothing is admitted while the mode is off for identity text."""

from __future__ import annotations

import dataclasses
import uuid
from typing import Any

import pytest
from _region_profile_fixture import NEUTRAL_REGION_PROFILE

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import ProjectKind, new_project_record
from src.db.repos.identity_text_policies import PolicyRow
from src.services.curation import identity_text_mode as hook


PROJECT = uuid.UUID(int=5)
MARKED = dataclasses.replace(NEUTRAL_REGION_PROFILE, identity_text=True)


@pytest.fixture(autouse=True)
def _ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_IDENTITY_TEXT_MAX_MODE', raising=False)


def _policy(monkeypatch: pytest.MonkeyPatch, mode: str | None) -> None:
    async def read_policy(_session: Any, _project: uuid.UUID) -> PolicyRow | None:
        return None if mode is None else PolicyRow(mode, None, 1)

    monkeypatch.setattr(hook, 'read_policy', read_policy)


@pytest.mark.asyncio
@pytest.mark.parametrize(('row', 'expected'), [(None, 'raw'), ('off', 'off'), ('raw', 'raw')])
async def test_the_project_mode_is_read_from_its_policy_row(
    monkeypatch: pytest.MonkeyPatch, row: str | None, expected: str
) -> None:
    _policy(monkeypatch, row)
    assert await hook.project_mode(object(), PROJECT) == expected  # type: ignore[arg-type]


@pytest.mark.asyncio
@pytest.mark.parametrize('row', [None, 'raw'])
async def test_the_ceiling_off_forces_off_with_a_raw_row_or_none(
    monkeypatch: pytest.MonkeyPatch, row: str | None
) -> None:
    _policy(monkeypatch, row)
    monkeypatch.setenv('OP_IDENTITY_TEXT_MAX_MODE', 'off')
    assert await hook.project_mode(object(), PROJECT) == 'off'  # type: ignore[arg-type]


def test_the_hook_refuses_to_store_while_the_mode_is_off_for_identity_text() -> None:
    rows = [{'text': 'AB-12'}, {'text': 'CD-34'}]
    assert hook.admitted_readings('off', rows, marked=True) == []
    assert hook.admitted_readings('raw', rows, marked=True) == rows


def test_a_profile_that_is_not_identity_text_is_not_gated() -> None:
    rows = [{'text': 'PART-42'}]
    assert hook.admitted_readings('off', rows, marked=False) == rows
    assert hook.marks_identity_text(NEUTRAL_REGION_PROFILE) is False
    assert hook.marks_identity_text(MARKED) is True
    assert hook.marks_identity_text(None) is False


def test_a_search_while_off_is_refused_with_its_code() -> None:
    with pytest.raises(hook.IdentityTextOffError) as caught:
        hook.require_text_admitted('off', marked=True)
    assert caught.value.code == 'identity_text_off'
    hook.require_text_admitted('raw', marked=True)
    hook.require_text_admitted('off', marked=False)


def _record(kind: ProjectKind, project: uuid.UUID | None = PROJECT) -> Any:
    return dataclasses.replace(
        new_project_record('marked', base_curation_config()), kind=kind, id=project
    )


def _profile(monkeypatch: pytest.MonkeyPatch, profile: Any) -> list[uuid.UUID]:
    asked: list[uuid.UUID] = []

    async def active(_session: Any, project: uuid.UUID) -> Any:
        asked.append(project)
        return profile

    monkeypatch.setattr('src.services.record.context.active_region_profile', active)
    return asked


def _kind_read(monkeypatch: pytest.MonkeyPatch, library: bool) -> list[uuid.UUID]:
    asked: list[uuid.UUID] = []

    async def is_library(_session: Any, project: uuid.UUID) -> bool:
        asked.append(project)
        return library

    monkeypatch.setattr(hook, 'is_library', is_library)
    return asked


@pytest.mark.asyncio
async def test_a_bound_library_is_marked_by_its_kind_with_no_profile_or_kind_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profiles = _profile(monkeypatch, None)
    kinds = _kind_read(monkeypatch, library=False)
    with bind_project(_record('library')):
        assert await hook.region_text_marked(object(), PROJECT) is True  # type: ignore[arg-type]
    assert (profiles, kinds) == ([], [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('profile', 'expected'), [(None, False), (NEUTRAL_REGION_PROFILE, False), (MARKED, True)]
)
async def test_a_bound_workspace_is_marked_by_its_active_profile_only(
    monkeypatch: pytest.MonkeyPatch, profile: Any, expected: bool
) -> None:
    profiles = _profile(monkeypatch, profile)
    kinds = _kind_read(monkeypatch, library=True)
    with bind_project(_record('workspace')):
        assert await hook.region_text_marked(object(), PROJECT) is expected  # type: ignore[arg-type]
    assert (profiles, kinds) == ([PROJECT], [])


@pytest.mark.asyncio
@pytest.mark.parametrize('library', [True, False])
async def test_a_project_that_is_not_the_bound_one_has_its_kind_read_by_id(
    monkeypatch: pytest.MonkeyPatch, library: bool
) -> None:
    other = uuid.UUID(int=6)
    profiles = _profile(monkeypatch, None)
    kinds = _kind_read(monkeypatch, library=library)
    with bind_project(_record('workspace')):
        assert await hook.region_text_marked(object(), other) is library  # type: ignore[arg-type]
    assert kinds == [other]
    assert profiles == ([] if library else [other])
