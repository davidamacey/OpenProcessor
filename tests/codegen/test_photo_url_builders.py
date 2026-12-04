"""Every served url of a photo, face, crop or share picture is built in ``image_facts.py``.

A photo edited in place keeps its ``image_id``, so its picture urls carry ``c=<content cache key>``
(``cache_key`` in ``src/domain/derived_keys.py``); a browser holding the old picture then fetches
the new one. The key is added in exactly one module, ``src/services/curation/image_facts.py``. This
ratchet fails on any other string in ``src/`` that builds a url ending in ``/thumbnail``,
``/preview`` or ``/file`` (a literal tail, with or without a query) from an f-string,
a concatenation, ``.format`` or ``%``.

Not photo pictures, so not checked (the whole list, each with its reason):

- ``src/schemas/``: OpenAPI example payloads, never served.
- ``src/routers/_access.py`` and ``src/domain/share_roles.py``: route patterns (what a request path
  must match), not urls handed out.
- urls of other files by the path they name: a video (``/videos/``), a render (``/renders/``), a
  print (``/prints/``), an export or a share zip (``/exports/``, ``/zip/``). A video is refreshed by the
  metadata scan, so its id still names its bytes.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from src.services.curation import image_facts


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'

BUILDER_MODULE = 'src/services/curation/image_facts.py'
ROUTE_PATTERN_MODULES = frozenset({'src/routers/_access.py', 'src/domain/share_roles.py'})
NOT_PHOTO_PATHS = ('/videos/', '/renders/', '/prints/', '/exports/', '/zip/')
# A url that names a picture: it ends in the route's last segment (with or without a query), or in a
# segment that is itself a variable under a photo, image, crop or face (``.../photos/{id}/{kind}``).
PICTURE = re.compile(
    r'/(thumbnail|region_thumbnail|preview|file|full|download)(\?.*)?$'
    r'|/(photos|images|crops|faces)/\{\}/\{\}$'
)


def _text(node: ast.AST) -> str:
    """The string a node assembles, every part that is not a literal written as ``{}``."""
    if isinstance(node, ast.JoinedStr):
        return ''.join(
            p.value if isinstance(p, ast.Constant) and isinstance(p.value, str) else '{}'
            for p in node.values
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _text(node.left) + _text(node.right)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return _text(node.left)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return '{}'


def _built_urls(tree: ast.AST) -> list[ast.expr]:
    """Nodes that assemble a string: an f-string, a ``+`` or ``%`` with a literal, a ``.format`` call."""
    found: list[ast.expr] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            found.append(node)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add | ast.Mod):
            if any(
                isinstance(side, ast.Constant) and isinstance(side.value, str)
                for side in (node.left, node.right)
            ):
                found.append(node)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == 'format'
            and isinstance(node.func.value, ast.Constant)
            and isinstance(node.func.value.value, str)
        ):
            found.append(node.func.value)
    return found


def _is_photo_picture_url(text: str) -> bool:
    if any(piece in text for piece in NOT_PHOTO_PATHS):
        return False
    return PICTURE.search(text) is not None


def offenders(source: str, relative: str) -> list[int]:
    """The line numbers in ``source`` (the module at ``relative``) that build a photo picture url."""
    if relative == BUILDER_MODULE or relative in ROUTE_PATTERN_MODULES:
        return []
    if relative.startswith('src/schemas/'):
        return []
    tree = ast.parse(source)
    return sorted({n.lineno for n in _built_urls(tree) if _is_photo_picture_url(_text(n))})


def test_no_module_but_image_facts_builds_a_photo_picture_url() -> None:
    bad: list[str] = []
    for path in sorted(SRC.rglob('*.py')):
        relative = path.relative_to(ROOT).as_posix()
        bad.extend(f'{relative}:{line}' for line in offenders(path.read_text(), relative))
    assert not bad, (
        'build the url in src/services/curation/image_facts.py (with c=<cache key>):\n'
        + '\n'.join(bad)
    )


@pytest.mark.parametrize(
    'source',
    [
        "x = f'{p}/images/{i}/thumbnail'",
        "x = f'{p}/images/{i}/thumbnail?v={r}'",
        "x = p + '/library/photos/' + i + '/preview'",
        "x = '%s/images/%s/file' % (p, i)",
        "x = '{}/crops/{}/thumbnail'.format(p, i)",
        "x = f'{p}/{kind}/{member}/thumbnail'",
        "x = f'{p}/crops/{c}/region_thumbnail?box_id={b}'",
        "x = f'{p}/photos/{i}/{kind}'",
    ],
)
def test_the_ratchet_sees_every_way_to_build_a_url(source: str) -> None:
    assert offenders(source, 'src/services/x.py') == [1]


@pytest.mark.parametrize(
    ('source', 'relative'),
    [
        ("x = f'{p}/library/videos/{i}/file'", 'src/services/x.py'),
        ("x = f'{p}/library/renders/{i}/file'", 'src/services/x.py'),
        ("x = f'{p}/images/{i}/thumbnail'", 'src/services/curation/image_facts.py'),
        ("x = f'{p}/thumbnail'", 'src/routers/_access.py'),
        ("x = f'{p}/images/{i}/thumbnail'", 'src/schemas/curation/images.py'),
    ],
)
def test_the_ratchet_lets_the_allowed_pass(source: str, relative: str) -> None:
    assert offenders(source, relative) == []


def test_every_builder_carries_the_cache_key() -> None:
    key = 'aaaaaaaaaaaa'
    image, other = 'a' * 32, 'b' * 32
    urls = {
        'thumbnail': image_facts.thumbnail_url('/api', image, key),
        'preview': image_facts.preview_url('/api', image, key),
        'file': image_facts.file_url('/api', image, key),
        'face': image_facts.face_thumbnail_url('/api', other, key),
        'crop': image_facts.crop_thumbnail_url('/api', other, key, 7),
        'region': image_facts.region_thumbnail_url('/api', other, 'f' * 16, key),
        'image member': image_facts.member_thumbnail_url('/api', 'image', image, key),
        'item member': image_facts.member_thumbnail_url('/api', 'item', other, key),
        'share': image_facts.shared_picture_url('/api/shared/links/x', image, 'thumbnail', key),
    }
    assert {name: url.endswith(f'c={key}') for name, url in urls.items()} == dict.fromkeys(
        urls, True
    )
    assert urls['crop'] == f'/api/crops/{other}/thumbnail?v=7&c={key}'
    assert urls['share'] == f'/api/shared/links/x/photos/{image}/thumbnail?c={key}'
