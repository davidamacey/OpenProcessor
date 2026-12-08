"""``GET /models/{name}/class_mapping`` answers for every model the models list shows this project.

The list shows the deployment's base (core) models to every project, so a project whose models
carry a prefix must still read a base model's mapping; a model of another project that is not
shared stays a 404.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from fastapi import HTTPException

from src.domain.class_registry import ClassRegistryFile
from src.routers.curation import _models_class_mapping as route


if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.asyncio

BASE = 'yolov11_small_trt_end2end'


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A model repository holding the base model and another project's model; the bound project
    owns neither by name, and nothing is shared."""
    monkeypatch.setenv('OP_TRITON_MODEL_REPO', str(tmp_path))
    for name in (BASE, 'alpha__model'):
        (tmp_path / name).mkdir()

    async def _no(_name: str, *_a: Any, **_k: Any) -> bool:
        return False

    async def _registry() -> ClassRegistryFile:
        return ClassRegistryFile(classes=[])

    async def _mapping(name: str, _classes: Any, *, project: str) -> Any:
        return SimpleNamespace(
            model=name, model_project=None, project=project, entries=[], unmapped=[], not_covered=[]
        )

    monkeypatch.setattr('src.services.training.promoted_models.project_owns_model', _no)
    monkeypatch.setattr(route, '_is_foreign_shared', _no)
    monkeypatch.setattr(route, 'bound_registry', _registry)
    monkeypatch.setattr(route, 'model_class_mapping', _mapping)
    monkeypatch.setattr(
        'src.services.training.promoted_models._core_models',
        lambda: ((BASE, 'Base detector', 'role', 'type'),),
    )
    return tmp_path


async def test_a_base_model_the_list_shows_has_a_class_mapping(world: Path) -> None:
    answer = await route.get_model_class_mapping(BASE)
    assert answer.model == BASE


async def test_another_projects_unshared_model_is_still_refused(world: Path) -> None:
    with pytest.raises(HTTPException) as refused:
        await route.get_model_class_mapping('alpha__model')
    assert refused.value.status_code == 404
    detail = refused.value.detail
    assert isinstance(detail, dict)
    assert detail['error'] == 'model_not_found'


async def test_a_name_with_no_model_directory_is_refused(world: Path) -> None:
    with pytest.raises(HTTPException) as refused:
        await route.get_model_class_mapping('never_installed')
    assert refused.value.status_code == 404
