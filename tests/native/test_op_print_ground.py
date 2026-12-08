"""``op-print ground`` reads the same ground under a caption as the Pillow path it replaces.

Both measure the relative luminance of a part of a crop file as a grid of cells: Pillow's ``crop`` and BOX
``resize`` on libjpeg's decode (``tests/fakes/pil_ground.py``, what ``src`` did before Python stopped opening
photos), and the program's decode (zune-jpeg), exact area average and WCAG linearisation. Two things differ, so
two tolerances:

* the decoders are not bit-equal (their inverse DCTs and 4:2:0 chroma upsampling differ by a level or two on a
  pixel, most at a hard colour edge): ``DECODER_TOLERANCE``, held on every region against an exact area average of
  Pillow's own pixels (computed here with numpy, independent of the program's code);
* Pillow's BOX filter averages the whole pixels whose centres fall in a cell, which is the exact area average only
  when the cell covers a whole number of pixels: on a region whose width or height is not a multiple of its grid the
  two differ at an edge by up to a fraction of a pixel, so ``FRACTIONAL_TOLERANCE`` applies to Pillow's grid there.

Run it with::

    .venv/bin/python -m pytest tests/native/test_op_print_ground.py -m native
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from fakes import pil_ground
from PIL import Image, ImageDraw

from src.clients.print_engine import GroundAsk, write_ground_request
from src.domain.print_contrast import linear

from .engines import build_binary


if TYPE_CHECKING:
    from collections.abc import Sequence


pytestmark = pytest.mark.native

CROPS = (
    Path(__file__).resolve().parents[2] / 'engine' / 'crates' / 'op_print' / 'tests' / 'fixtures'
)
TIMEOUT_S = 120
#: The largest gap, in relative luminance (0 to 1), accepted between a cell of the program and a reference that
#: shares its algorithm. A decoder difference of 2 levels on a channel moves a mid-tone's luminance by about 0.01
#: at most; measured on these regions the gap is at most 0.0064. A break of the area average, the
#: rounding or the linearisation moves cells by 0.02 or more.
DECODER_TOLERANCE = 0.01
#: The same against Pillow's BOX grid where a cell does not cover whole pixels. A cell of s pixels weighs an edge
#: pixel by its overlap in the program and by 0 or 1 in Pillow, so the grids differ by up to 1/s of the contrast
#: between neighbouring pixels: 0.0189 on a hard black/white edge, 0.0744 on a detailed photo at 2.4 pixels a cell
#: (the largest measured). The exact-area check above is the one that proves those cells right.
FRACTIONAL_TOLERANCE = 0.1


@pytest.fixture(scope='module')
def program() -> Path:
    binary = os.environ.get('OP_PRINT_BIN')
    if not binary:
        return build_binary('op_print', 'op-print')
    path = Path(binary)
    assert path.is_file(), f'OP_PRINT_BIN {path} is not a file'
    return path


def _edge(path: Path) -> None:
    """A hard edge: black and white halves, a red band across the black half and a blue block in the white one."""
    image = Image.new('RGB', (640, 400), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 319, 399), fill=(0, 0, 0))
    draw.rectangle((0, 250, 319, 320), fill=(220, 20, 20))
    draw.rectangle((400, 100, 520, 300), fill=(20, 40, 230))
    image.save(path, quality=90)


def _flat(path: Path) -> None:
    Image.new('RGB', (480, 320), (122, 130, 140)).save(path, quality=90)


ASKS = [
    # the strip under a caption across the edge, a grid finer than a stroke, and coarser
    ('edge.jpg', 0.30, 0.55, 0.70, 0.75, 46, 12),
    ('edge.jpg', 0.0, 0.0, 1.0, 1.0, 160, 40),
    ('edge.jpg', 0.10, 0.60, 0.45, 0.85, 9, 4),
    ('flat.jpg', 0.05, 0.80, 0.60, 0.97, 60, 12),
    ('flat.jpg', 0.0, 0.0, 1.0, 1.0, 1, 1),
    ('crop_landscape.jpg', 0.1, 0.7, 0.9, 1.0, 80, 14),
    ('crop_portrait.jpg', 0.0, 0.85, 0.6, 1.0, 40, 8),
    ('crop_square.jpg', 0.2, 0.2, 0.8, 0.8, 100, 30),
]


def _run(program: Path, folder: Path, asks: Sequence[GroundAsk]) -> list[list[float]]:
    request = folder / 'ground.json'
    write_ground_request(request, asks)
    done = subprocess.run(  # fixed argument list, no shell
        [str(program), 'ground', '--request', str(request), '--input', str(folder)],
        capture_output=True, text=True, timeout=TIMEOUT_S, check=False, env={},
    )  # fmt: skip
    assert done.returncode == 0, done.stdout
    return json.loads(done.stdout)['cells']


def _exact_area(file: Path, ask: GroundAsk) -> list[float]:
    """The exact area average of Pillow's pixels, by matrix products, as luminances."""
    pixels = np.asarray(Image.open(file).convert('RGB'), dtype=float)
    height, width = pixels.shape[:2]
    left, top = round(ask.left * width), round(ask.top * height)
    region = pixels[
        top : max(round(ask.bottom * height), top + 1),
        left : max(round(ask.right * width), left + 1),
    ]

    def weights(n: int, cells: int) -> np.ndarray:
        step, out = n / cells, np.zeros((cells, n))
        for i in range(cells):
            for p in range(int(i * step), min(math.ceil((i + 1) * step), n)):
                out[i, p] = (min(p + 1, (i + 1) * step) - max(p, i * step)) / step
        return out

    mean = np.einsum(
        'ik,kjc,lj->ilc',
        weights(region.shape[0], ask.rows),
        region,
        weights(region.shape[1], ask.cols),
    )
    rgb = np.floor(mean + 0.5).clip(0, 255).astype(int)
    table = np.array([linear(c) for c in range(256)])
    return (
        (0.2126 * table[rgb[..., 0]] + 0.7152 * table[rgb[..., 1]] + 0.0722 * table[rgb[..., 2]])
        .ravel()
        .tolist()
    )


def _whole_pixels(file: Path, ask: GroundAsk) -> bool:
    """Whether every cell of ``ask`` covers a whole number of the file's pixels (Pillow's BOX is then exact)."""
    with Image.open(file) as image:
        width, height = image.size
    across = max(round(ask.right * width), round(ask.left * width) + 1) - round(ask.left * width)
    down = max(round(ask.bottom * height), round(ask.top * height) + 1) - round(ask.top * height)
    return across % ask.cols == 0 and down % ask.rows == 0


def _gap(a: Sequence[float], b: Sequence[float]) -> float:
    assert len(a) == len(b)
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def test_the_program_reads_the_ground_pillow_read_within_the_tolerances(
    program: Path, tmp_path: Path
) -> None:
    _edge(tmp_path / 'edge.jpg')
    _flat(tmp_path / 'flat.jpg')
    for name in ('crop_landscape.jpg', 'crop_portrait.jpg', 'crop_square.jpg'):
        (tmp_path / name).write_bytes((CROPS / name).read_bytes())
    asks = [GroundAsk(*a) for a in ASKS]
    worst = {'decoder': 0.0, 'fractional': 0.0}
    for ask, cells in zip(asks, _run(program, tmp_path, asks), strict=True):
        file = tmp_path / ask.file
        assert len(cells) == ask.cols * ask.rows
        exact = _gap(cells, _exact_area(file, ask))
        assert exact <= DECODER_TOLERANCE, f'{ask}: {exact} from the exact area average'
        worst['decoder'] = max(worst['decoder'], exact)
        pillow = _gap(cells, pil_ground.cells(file, ask))
        if _whole_pixels(file, ask):
            assert pillow <= DECODER_TOLERANCE, f'{ask}: {pillow} from Pillow'
            worst['decoder'] = max(worst['decoder'], pillow)
        else:
            assert pillow <= FRACTIONAL_TOLERANCE, f'{ask}: {pillow} from Pillow'
            worst['fractional'] = max(worst['fractional'], pillow)
    print(f'largest gaps over {len(asks)} regions: {worst}')


def test_a_flat_crop_reads_as_one_luminance_in_every_cell(program: Path, tmp_path: Path) -> None:
    _flat(tmp_path / 'flat.jpg')
    [cells] = _run(program, tmp_path, [GroundAsk('flat.jpg', 0.1, 0.1, 0.9, 0.9, 20, 10)])
    assert max(cells) - min(cells) < 1e-3
    assert 0.2 < cells[0] < 0.25  # (122, 130, 140) in linear light, weighted
