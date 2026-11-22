"""An export is named by ``{profile_name, export_name}``; the server resolves the folder under the
bound project's exports folder and refuses everything that is not an export version there."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from _default_record import DEFAULT_RECORD
from pydantic import ValidationError

from src.schemas.curation.exports import ExportRef, ExportSourceRef
from src.services.curation.export_support import (
    ExportNotFoundError,
    export_path,
    export_ref_of,
    exports_key,
    resolve_export,
)


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.usefixtures('export_store')


def _version(*parts: str, project_key: int | None = None, manifest: bool = True) -> Path:
    folder = export_path(exports_key(*parts, project_key=project_key), write=True)
    folder.mkdir(parents=True)
    if manifest:
        (folder / 'manifest.json').write_text(json.dumps({}), encoding='utf-8')
    return folder


def test_a_multi_class_ref_resolves_to_its_version_folder() -> None:
    folder = _version('20260924T211523Z')

    assert resolve_export(ExportRef(export_name='20260924T211523Z')) == folder


def test_the_same_version_name_under_two_profiles_resolves_to_two_folders() -> None:
    a = _version('plates', '20260924T211523Z')
    b = _version('cars', '20260924T211523Z')

    assert resolve_export(ExportRef(profile_name='plates', export_name='20260924T211523Z')) == a
    assert resolve_export(ExportRef(profile_name='cars', export_name='20260924T211523Z')) == b
    assert a != b


@pytest.mark.parametrize(
    'name', ['current', '../x', '/abs', 'a/b', 'a\\b', '', '.', '..', 'x' * 101]
)
def test_a_name_that_is_not_one_folder_name_is_refused_at_the_schema(name: str) -> None:
    _version('v1')
    with pytest.raises(ValidationError):
        ExportRef(export_name=name)
    with pytest.raises(ValidationError):
        ExportRef(profile_name=name, export_name='v1')


def test_the_ref_takes_no_other_field() -> None:
    with pytest.raises(ValidationError):
        ExportRef.model_validate({'export_name': 'v1', 'export_dir': '/etc'})


def test_a_missing_folder_is_not_found() -> None:
    with pytest.raises(ExportNotFoundError):
        resolve_export(ExportRef(export_name='nope'))


def test_a_folder_without_a_manifest_is_not_found() -> None:
    _version('half', manifest=False)

    with pytest.raises(ExportNotFoundError):
        resolve_export(ExportRef(export_name='half'))


def test_a_profile_folder_is_not_a_multi_class_export() -> None:
    _version('plates', 'v1')

    with pytest.raises(ExportNotFoundError):
        resolve_export(ExportRef(export_name='plates'))


@pytest.mark.parametrize('inside', [True, False])
def test_a_symlinked_version_folder_is_not_found(tmp_path: Path, inside: bool) -> None:
    real = _version('real')
    target = real if inside else tmp_path / 'outside'
    target.mkdir(exist_ok=True)
    (target / 'manifest.json').write_text('{}', encoding='utf-8')
    (real.parent / 'linked').symlink_to(target)

    with pytest.raises(ExportNotFoundError):
        resolve_export(ExportRef(export_name='linked'))


@pytest.mark.parametrize('inside', [True, False])
def test_a_symlinked_profile_folder_is_not_found(tmp_path: Path, inside: bool) -> None:
    real = _version('realprofile', 'v1')
    target = real.parent if inside else tmp_path / 'outside_profile'
    (target / 'v1').mkdir(parents=True, exist_ok=True)
    (target / 'v1' / 'manifest.json').write_text('{}', encoding='utf-8')
    (real.parent.parent / 'sneaky').symlink_to(target, target_is_directory=True)

    with pytest.raises(ExportNotFoundError):
        resolve_export(ExportRef(profile_name='sneaky', export_name='v1'))


def test_the_current_link_is_not_a_name() -> None:
    target = _version('v1')
    (target.parent / 'current').symlink_to(target)

    with pytest.raises(ValidationError):
        ExportRef(export_name='current')


def test_a_ref_of_another_project_is_not_found_while_this_one_is_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _version('theirs', project_key=2)

    with pytest.raises(ExportNotFoundError):
        resolve_export(ExportRef(export_name='theirs'))
    assert resolve_export(ExportRef(export_name='theirs'), project_key=2).name == 'theirs'

    monkeypatch.setattr(DEFAULT_RECORD, 'lock_key', 2)
    assert resolve_export(ExportRef(export_name='theirs')).name == 'theirs'
    with pytest.raises(ExportNotFoundError):
        resolve_export(ExportRef(export_name='theirs'), project_key=1)


@pytest.mark.parametrize(
    'ref',
    [
        ExportRef(export_name='20260924T211523Z'),
        ExportRef(profile_name='plates', export_name='20260924T211523Z'),
    ],
)
def test_export_ref_of_inverts_resolve_export(ref: ExportRef) -> None:
    _version(*([ref.profile_name] if ref.profile_name else []), ref.export_name)

    assert export_ref_of(resolve_export(ref)) == ref


def test_export_ref_of_refuses_a_folder_that_is_not_a_version_depth() -> None:
    deep = _version('a', 'b', 'c')

    with pytest.raises(ValueError, match='not an export folder'):
        export_ref_of(deep)


def test_a_source_ref_names_its_owner_project() -> None:
    ref = ExportSourceRef(project='alpha', export_name='v1')

    assert ref.profile_name is None
    with pytest.raises(ValidationError):
        ExportSourceRef.model_validate({'export_name': 'v1'})
