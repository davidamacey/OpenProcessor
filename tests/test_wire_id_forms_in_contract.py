"""Every served ``image_id`` (and ``*_image_id``) is the 32-hex wire form its consuming route parses.

An ``image_id`` is 32 lowercase hex digits; an entity id (person, album, job, ...) is a dashed uuid
(``src/domain/wire_ids.py``). The generated OpenAPI documents carry an example per response model, and the
example is built from the same constants a route's tests use, so a model whose example serves the dashed form
of an image id (or a URL naming one) is caught here. The services' own forms are pinned by
``tests/library/test_video_detail.py`` and its neighbours.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest


CONTRACTS = Path(__file__).resolve().parent.parent / 'contracts' / 'openapi'
WIRE = re.compile(r'^[0-9a-f]{32}$')
DASHED = re.compile(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}')
IMAGE_URL = re.compile(r'/(photos|videos|images)/(?P<id>[^/?]+)')


def _walk(node: Any, path: str = '') -> Any:
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _walk(value, f'{path}/{key}')
    elif isinstance(node, list):
        for no, value in enumerate(node):
            yield from _walk(value, f'{path}/{no}')
    else:
        yield path, node


def _examples(name: str) -> list[tuple[str, Any]]:
    doc = json.loads((CONTRACTS / name).read_text())
    found: list[tuple[str, Any]] = []
    for model, schema in doc.get('components', {}).get('schemas', {}).items():
        for path, value in _walk(schema.get('examples', []), model):
            found.append((path, value))
    return found


@pytest.mark.parametrize('name', ['core.json', 'curation.json', 'library_models.json'])
def test_every_example_image_id_is_32_hex(name: str) -> None:
    bad = [
        (path, value)
        for path, value in _examples(name)
        if path.rsplit('/', 1)[-1].endswith('image_id')
        and isinstance(value, str)
        and not WIRE.fullmatch(value)
    ]
    assert not bad, f'image ids served in a form no route parses: {bad}'


@pytest.mark.parametrize('name', ['core.json', 'curation.json', 'library_models.json'])
def test_every_example_url_names_an_image_by_its_32_hex_id(name: str) -> None:
    bad = []
    for path, value in _examples(name):
        match = IMAGE_URL.search(value) if isinstance(value, str) else None
        if match and DASHED.fullmatch(match['id']):
            bad.append((path, value))
    assert not bad, f'urls that name an image by a dashed id: {bad}'
