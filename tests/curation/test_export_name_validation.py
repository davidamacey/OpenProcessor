"""The request ``export_dir`` of both export routes is a plain folder name."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.routers.curation._export_models import ExportSingleClassRequest, ExportYoloRequest


@pytest.mark.parametrize('model', [ExportYoloRequest, ExportSingleClassRequest])
@pytest.mark.parametrize('bad', ['../x', '/abs/path', 'a/b', '..', '', 'x' * 101, 'current'])
def test_a_path_or_a_reserved_name_is_refused(model: type, bad: str) -> None:
    kwargs: dict[str, object] = {'export_dir': bad}
    if model is ExportSingleClassRequest:
        kwargs['class_ids'] = [0]
    with pytest.raises(ValidationError):
        model(**kwargs)


@pytest.mark.parametrize('model', [ExportYoloRequest, ExportSingleClassRequest])
def test_a_plain_name_is_kept(model: type) -> None:
    kwargs: dict[str, object] = {'export_dir': 'v1_final'}
    if model is ExportSingleClassRequest:
        kwargs['class_ids'] = [0]
    assert model(**kwargs).export_dir == 'v1_final'
