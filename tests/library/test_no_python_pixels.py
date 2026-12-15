"""No module under ``src/services/library`` or ``src/domain`` opens or decodes a photo or a video frame.

Rust does every step that touches a photo's bytes. These two trees may draw on an empty canvas
(``Image.new``, ``ImageDraw``, ``ImageFont``: the cards of a render) and nothing else of an imaging
library: no ``Image.open``, no ``cv2.imread`` or ``cv2.imdecode``, no ``Image.frombytes`` or
``frombuffer``, and no import of a decoder. The check reads the syntax tree, so a docstring that names
one does not count.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from _scan import sources, text


ROOT = Path(__file__).resolve().parents[2]
TREES = ('src/services/library', 'src/domain')
DECODER_MODULES = frozenset(
    {
        'cv2',
        'imageio',
        'skimage',
        'pyvips',
        'rawpy',
        'pillow_heif',
        'simplejpeg',
        'turbojpeg',
        'wand',
        'av',
        'decord',
        'PIL.ImageFile',
        'PIL.JpegImagePlugin',
        'PIL.PngImagePlugin',
        'torchvision.io',
    }
)
FORBIDDEN_CALLS = frozenset(
    {
        'Image.open',
        'Image.frombytes',
        'Image.frombuffer',
        'Image.fromarray',
        'cv2.imread',
        'cv2.imdecode',
        'imageio.imread',
        'cv2.VideoCapture',
    }
)
ALLOWED_PIL_NAMES = frozenset({'Image', 'ImageDraw', 'ImageFont'})


#: What a finding spells: a decoder module, PIL, or a forbidden dotted call.
_SPELLINGS = (*DECODER_MODULES, 'PIL', *FORBIDDEN_CALLS)


def _sources() -> list[Path]:
    return list(sources(*TREES))


def _dotted(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f'{_dotted(node.value)}.{node.attr}'
    return ''


def findings(source: str) -> list[str]:
    """What in ``source`` opens or decodes a picture."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [
                f'import {a.name}'
                for a in node.names
                if a.name.split('.')[0] in DECODER_MODULES or a.name in DECODER_MODULES
            ]
        elif isinstance(node, ast.ImportFrom) and node.module:
            module = node.module
            if module.split('.')[0] in DECODER_MODULES or module in DECODER_MODULES:
                found.append(f'from {module} import ...')
            elif module == 'PIL':
                found += [
                    f'from PIL import {a.name}'
                    for a in node.names
                    if a.name not in ALLOWED_PIL_NAMES
                ]
        elif isinstance(node, ast.Call) and _dotted(node.func) in FORBIDDEN_CALLS:
            found.append(f'{_dotted(node.func)}(...)')
    return found


def test_the_two_trees_open_no_picture() -> None:
    sources = _sources()
    assert len(sources) > 100, 'the trees were not found'
    bad = {
        str(path.relative_to(ROOT)): hits
        for path in sources
        if any(word in text(path) for word in _SPELLINGS) and (hits := findings(text(path)))
    }
    assert bad == {}


@pytest.mark.parametrize(
    'source',
    [
        'from PIL import Image\nImage.open(p)',
        'import cv2\ncv2.imread(p)',
        'from PIL import Image\nImage.frombytes("RGB", (1, 1), b"abc")',
        'from PIL import ImageOps',
        'import imageio.v3',
        'from PIL.ImageFile import ImageFile',
        # a video frame is a picture too: the video engine decodes, Python never does
        'import av',
        'import decord',
        'import cv2',
        'from torchvision.io import read_video',
    ],
)
def test_the_scan_sees_each_way_of_opening_a_picture(source: str) -> None:
    assert findings(source)


@pytest.mark.parametrize(
    'source',
    [
        'from PIL import Image, ImageDraw, ImageFont\nImage.new("RGB", (1, 1))',
        '"""Image.open and cv2.imread named in a docstring."""\nx = 1',
    ],
)
def test_drawing_on_an_empty_canvas_and_a_docstring_are_allowed(source: str) -> None:
    assert findings(source) == []
