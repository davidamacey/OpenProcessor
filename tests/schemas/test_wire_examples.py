"""Every wire-model example is a valid instance of its model and agrees with itself.

The examples are exported into the OpenAPI contract and the phone core's contract tests replay them, so a
wrong one misleads every client generated from it.
"""

from __future__ import annotations

import base64
import importlib
import pkgutil
from typing import Any

import pytest
from pydantic import BaseModel

import src.schemas as schemas_pkg


# A ThumbHash stores the long side as 7 steps (no alpha) and the short side as a rounded share of
# them, so a 3:2 image decodes as 7:5 = 1.4. One step of the long side is the honest tolerance.
ASPECT_TOLERANCE = 0.15


def _all_models() -> list[type[BaseModel]]:
    found: dict[str, type[BaseModel]] = {}
    for info in pkgutil.walk_packages(schemas_pkg.__path__, 'src.schemas.'):
        module = importlib.import_module(info.name)
        for value in vars(module).values():
            if (
                isinstance(value, type)
                and issubclass(value, BaseModel)
                and value.__module__.startswith('src.schemas')
            ):
                found[f'{value.__module__}.{value.__qualname__}'] = value
    return list(found.values())


def _examples(model: type[BaseModel]) -> list[dict[str, Any]]:
    extra = model.model_config.get('json_schema_extra')
    if not isinstance(extra, dict):
        return []
    found = extra.get('examples') or []
    if not isinstance(found, list):
        return []
    return [item for item in found if isinstance(item, dict)]


_CASES = [
    pytest.param(model, index, id=f'{model.__module__}.{model.__qualname__}[{index}]')
    for model in _all_models()
    for index in range(len(_examples(model)))
]


def _thumbhash_aspect(encoded: str) -> float:
    """The width over height a ThumbHash decodes to (header of the reference decoder)."""
    raw = base64.b64decode(encoded)
    header24 = raw[0] | raw[1] << 8 | raw[2] << 16
    header16 = raw[3] | raw[4] << 8
    has_alpha = bool(header24 >> 23)
    landscape = bool(header16 >> 15)
    long_side = 5 if has_alpha else 7
    lx = max(3, long_side if landscape else header16 & 7)
    ly = max(3, header16 & 7 if landscape else long_side)
    return lx / ly


def _walk(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, dict):
        return [value, *(d for v in value.values() for d in _walk(v))]
    if isinstance(value, list):
        return [d for v in value for d in _walk(v)]
    return []


def test_examples_are_collected() -> None:
    assert len(_CASES) > 100


_COMPUTED = {name for model in _all_models() for name in model.model_computed_fields}


def _missing(dumped: Any, given: Any, path: str = '') -> list[str]:
    """The computed fields the model answers with that the example leaves out. Validation cannot catch them:
    an answer model refuses them as input, yet the schema lists them as required. (A field with a default
    that an example omits is a partial example, not a wrong one.)"""
    if isinstance(dumped, dict) and isinstance(given, dict):
        out = [f'{path}.{key}' for key in dumped if key in _COMPUTED and key not in given]
        for key in dumped.keys() & given.keys():
            out += _missing(dumped[key], given[key], f'{path}.{key}')
        return out
    if isinstance(dumped, list) and isinstance(given, list):
        return [m for d, g in zip(dumped, given, strict=False) for m in _missing(d, g, f'{path}[]')]
    return []


_COMPLETE_CASES = [
    pytest.param(model, index, id=f'{model.__module__}.{model.__qualname__}[{index}]')
    for model in _all_models()
    if model.model_config.get('json_schema_serialization_defaults_required')
    for index in range(len(_examples(model)))
]


@pytest.mark.parametrize(('model', 'index'), _CASES)
def test_example_validates(model: type[BaseModel], index: int) -> None:
    assert isinstance(model.model_validate(_examples(model)[index]), model)


@pytest.mark.parametrize(('model', 'index'), _COMPLETE_CASES)
def test_example_is_complete(model: type[BaseModel], index: int) -> None:
    example = _examples(model)[index]
    instance = model.model_validate(example)
    assert _missing(instance.model_dump(mode='json', by_alias=True), example) == []


@pytest.mark.parametrize(('model', 'index'), _CASES)
def test_thumbhash_example_matches_its_aspect(model: type[BaseModel], index: int) -> None:
    for node in _walk(_examples(model)[index]):
        if isinstance(node.get('thumbhash'), str) and isinstance(node.get('aspect'), int | float):
            assert abs(_thumbhash_aspect(node['thumbhash']) - node['aspect']) <= ASPECT_TOLERANCE
