"""What the kit reads from the served OpenAPI contract: operations, real path values, photo lists (lane EK13)."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from pathlib import Path

HTTP_METHODS = ('get', 'put', 'post', 'delete', 'patch')
UNSAFE = ('POST', 'PUT', 'PATCH', 'DELETE')
_PHOTO_TILE = 'PhotoTile'
_LIBRARY = '/library/'
_PARAM = re.compile(r'\{([^}]+)\}')

Op = tuple[str, str]


def load_specs(directory: Path) -> list[dict[str, Any]]:
    """Every ``contracts/openapi/*.json`` of the checkout, parsed."""
    return [json.loads(p.read_text()) for p in sorted(directory.glob('*.json'))]


def operations(spec: Mapping[str, Any]) -> list[Op]:
    """``(METHOD, path template)`` of every operation of one document, in the document's order."""
    return [
        (method.upper(), path)
        for path, item in spec['paths'].items()
        for method in HTTP_METHODS
        if method in item
    ]


def all_operations(specs: Sequence[Mapping[str, Any]]) -> list[Op]:
    seen: dict[Op, None] = {}
    for spec in specs:
        seen.update(dict.fromkeys(operations(spec)))
    return list(seen)


def fill_path(
    path: str, values: Mapping[str, str], fresh: Callable[[], str]
) -> tuple[str, list[str]]:
    """The path with each ``{name}`` replaced by a real value, or by ``fresh()``; the second answer names the latter."""
    placeholders: list[str] = []

    def sub(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in values:
            return values[name]
        placeholders.append(name)
        return fresh()

    return _PARAM.sub(sub, path), placeholders


def _refs(node: Any) -> Iterator[str]:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == '$ref' and isinstance(value, str):
                yield value.rsplit('/', 1)[-1]
            else:
                yield from _refs(value)
    elif isinstance(node, list):
        for value in node:
            yield from _refs(value)


def _reaches(schemas: Mapping[str, Any], name: str, target: str, seen: set[str]) -> bool:
    if name == target:
        return True
    if name in seen or name not in schemas:
        return False
    seen.add(name)
    return any(_reaches(schemas, ref, target, seen) for ref in _refs(schemas[name]))


def photo_list_ops(spec: Mapping[str, Any]) -> list[Op]:
    """The GET operations under a library whose 200 answer reaches a ``PhotoTile`` (the route walk of ``tests/library/_route_walk.py``, read from the contract)."""
    schemas = spec.get('components', {}).get('schemas', {})
    found: list[Op] = []
    for path, item in spec['paths'].items():
        if _LIBRARY not in path or 'get' not in item:
            continue
        answer = item['get'].get('responses', {}).get('200', {})
        if any(_reaches(schemas, ref, _PHOTO_TILE, set()) for ref in _refs(answer)):
            found.append(('GET', path))
    return found


def missing_fields(spec: Mapping[str, Any], wanted: Mapping[str, Sequence[str]]) -> list[str]:
    """Names of ``wanted`` (``Model.field``) the document does not carry; a model it lacks is named once."""
    schemas = spec.get('components', {}).get('schemas', {})
    out: list[str] = []
    for model, fields in wanted.items():
        if model not in schemas:
            out.append(f'{model} (no such schema)')
            continue
        props = schemas[model].get('properties', {})
        out += [f'{model}.{f}' for f in fields if f not in props]
    return out


def sample_unsafe(ops: Sequence[Op], n: int) -> list[Op]:
    """``n`` unsafe operations evenly spaced over the sorted list (the same sample on every run)."""
    unsafe = sorted(op for op in ops if op[0] in UNSAFE)
    if len(unsafe) <= n:
        return unsafe
    return [unsafe[i * len(unsafe) // n] for i in range(n)]
