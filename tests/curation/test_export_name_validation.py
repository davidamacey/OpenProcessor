"""The request ``export_name`` of both export routes is a plain folder name."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.routers.curation._export_models import ExportSingleClassRequest, ExportYoloRequest


@pytest.mark.parametrize('model', [ExportYoloRequest, ExportSingleClassRequest])
@pytest.mark.parametrize('bad', ['../x', '/abs/path', 'a/b', '..', '', 'x' * 101, 'current'])
def test_a_path_or_a_reserved_name_is_refused(model: type, bad: str) -> None:
    kwargs: dict[str, object] = {'export_name': bad}
    if model is ExportSingleClassRequest:
        kwargs['class_ids'] = [0]
    with pytest.raises(ValidationError):
        model(**kwargs)


@pytest.mark.parametrize('model', [ExportYoloRequest, ExportSingleClassRequest])
def test_a_plain_name_is_kept(model: type) -> None:
    kwargs: dict[str, object] = {'export_name': 'v1_final'}
    if model is ExportSingleClassRequest:
        kwargs['class_ids'] = [0]
    assert model(**kwargs).export_name == 'v1_final'


@pytest.mark.parametrize('bad', ['../x', '/abs/path', 'a/b', '..', '', 'x' * 101, 'current'])
def test_a_profile_name_is_one_folder_name_too(bad: str) -> None:
    with pytest.raises(ValidationError):
        ExportSingleClassRequest(profile_name=bad, class_ids=[0])


@pytest.mark.parametrize('model', [ExportYoloRequest, ExportSingleClassRequest])
def test_the_old_path_key_is_an_unknown_field(model: type) -> None:
    with pytest.raises(ValidationError):
        model(export_dir='v1')
