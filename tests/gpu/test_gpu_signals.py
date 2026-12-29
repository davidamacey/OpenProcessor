"""The engine's quality sums (branch ``signals``) against numpy and against run R5's script.

Run like ``test_gpu_renditions.py`` (GPU tier; ``OP_TEST_FRAME_ENGINE_GRPC`` names the engine).
Exact part: PNG pictures with a long edge of at most 1024 px are decoded losslessly and need no
resize, so the five integers equal numpy's (``scripts/codegen/frame_engine_signals_goldens.sums``,
R5's definitions). Measured part: real photos larger than that are resampled by the engine
(Lanczos on the card) and by R5's script (PIL ``draft`` and LANCZOS); the median relative
difference of the Laplacian variance is reported, not held to a bar. The photos are the JPEG files
of the folder ``OP_TEST_PHOTO_DIR``.
"""

from __future__ import annotations

import io
import os
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from scripts.codegen import frame_engine_colour_goldens as colour_twin
from scripts.codegen.frame_engine_signals_goldens import laplacian, pattern, r5, sums
from src.config.engine_client import engine_headers
from src.domain import (
    colours as colour_domain,
    frame_engine_outputs as engine_out,
    frame_engine_wire as wire,
)
from tests._sharpness_grid import grid_rects, grid_shape


pytestmark = pytest.mark.gpu

SAMPLE = Path(__file__).resolve().parents[1] / 'fixtures' / 'sample_image.jpg'
LARGER_PHOTOS = 20
#: PNG pictures: the sample photo, and seeded patterns up to the long edge, one of each exposure.
SIZES = ((1024, 96), (641, 7), (64, 48), (33, 17), (3, 2))


@pytest.fixture(scope='module')
def engine() -> Any:
    from tritonclient.grpc import InferenceServerClient

    url = os.environ.get('OP_TEST_FRAME_ENGINE_GRPC')
    if not url:
        pytest.fail('GPU tier needs the frame engine gRPC address in OP_TEST_FRAME_ENGINE_GRPC')
    e = InferenceServerClient(url=url)
    try:
        ready = e.is_model_ready(wire.MODEL_NAME, headers=engine_headers())
    except Exception as exc:
        pytest.fail(f'GPU tier needs a frame engine at {url}: {exc}')
    assert ready, f'the frame engine at {url} is not ready'
    return e


def _ask(
    engine: Any, data: bytes, *, colours: bool = False, output: str | None = None
) -> tuple[str, dict[str, Any], np.ndarray | None]:
    import json

    from tritonclient.grpc import InferInput

    plan = wire.EnginePlan(branches=('signals',))
    inputs = []
    for name, value in ((wire.IMAGE, data), (wire.PLAN, plan.to_json().encode())):
        inp = InferInput(name, [1], 'BYTES')
        inp.set_data_from_numpy(np.array([value], dtype=np.object_))
        inputs.append(inp)
    r = engine.infer(wire.MODEL_NAME, inputs, client_timeout=120, headers=engine_headers())
    status = bytes(r.as_numpy('status')[0]).decode()
    branches = json.loads(r.as_numpy('branch_status')[0])
    return (
        status,
        branches,
        r.as_numpy(output or (engine_out.COLOUR_COUNTS if colours else engine_out.QUALITY_SUMS)),
    )


def _png(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, 'PNG')
    return buf.getvalue()


def _pictures() -> list[Any]:
    sample = np.asarray(Image.open(SAMPLE).convert('RGB'))
    out = [pytest.param(sample, id='sample_image')]
    out += [
        pytest.param(pattern(w, h, mode), id=f'{mode}_{w}x{h}')
        for w, h in SIZES
        for mode in ('noise', 'dark', 'bright')
    ]
    return out


@pytest.mark.parametrize('rgb', _pictures())
def test_the_five_sums_equal_numpys_integers_on_a_lossless_picture(
    engine: Any, rgb: np.ndarray
) -> None:
    assert max(rgb.shape[:2]) <= r5.LONG_EDGE
    status, branches, got = _ask(engine, _png(rgb))
    assert status == 'ok'
    assert branches['signals'] == {'status': 'ok'}
    assert got is not None
    assert got.shape == (1, 5)
    assert got[0].tolist() == sums(rgb)


@pytest.mark.parametrize('rgb', _pictures())
def test_the_colour_counts_equal_numpys_integers_on_a_lossless_picture(
    engine: Any, rgb: np.ndarray
) -> None:
    status, branches, got = _ask(engine, _png(rgb), colours=True)
    assert status == 'ok'
    assert branches['signals'] == {'status': 'ok'}
    assert got is not None
    assert got.shape == (2, colour_domain.CLASSES)
    assert got.tolist() == colour_twin.counts_of(rgb, colour_twin.class_table())


@pytest.mark.parametrize('rgb', _pictures())
def test_each_grid_cell_equals_numpys_sums_of_its_own_rectangle(
    engine: Any, rgb: np.ndarray
) -> None:
    """Exact: each cell is ``lap_sums`` of its rectangle, the Laplacian mirrored at the cell's edge,
    so it equals numpy's sums of the cut-out cell (plan 17 section 6, "Exactness test")."""
    status, branches, got = _ask(engine, _png(rgb), output=engine_out.SHARPNESS_GRID)
    assert status == 'ok'
    assert branches['signals'] == {'status': 'ok'}
    assert got is not None
    h, w = rgb.shape[:2]
    rows, cols = grid_shape(w, h)
    assert got.shape == (rows, cols, 3)
    want = [_cell(rgb[y1:y2, x1:x2]) for x1, y1, x2, y2 in grid_rects(w, h)]
    assert got.reshape(-1, 3).tolist() == want


def _cell(rgb: np.ndarray) -> list[int]:
    """``[pixels, sum, sum of squares]`` of one cut-out cell (``sums`` without R5's variance check,
    which scores a cell under 2 pixels on a side as 0.0)."""
    lap = laplacian(r5.grey_bt601(rgb))
    return [lap.size, int(lap.sum()), int((lap * lap).sum())]


def _variance(row: np.ndarray) -> float:
    n, total, squares = (int(v) for v in row[:3])
    return (n * squares - total * total) / (n * n)


def test_the_sharpness_of_larger_photos_against_r5s_script_is_measured(
    engine: Any, record_property: Any
) -> None:
    folder = os.environ.get('OP_TEST_PHOTO_DIR')
    if not folder:
        pytest.fail('the measurement needs a folder of photos in OP_TEST_PHOTO_DIR')
    photos = [p for p in sorted(Path(folder).iterdir()) if p.suffix.lower() in {'.jpg', '.jpeg'}]
    larger: list[Path] = []
    for path in photos:
        with Image.open(path) as img:
            if max(img.size) > r5.LONG_EDGE:
                larger.append(path)
        if len(larger) == LARGER_PHOTOS:
            break
    assert len(larger) == LARGER_PHOTOS, f'{len(larger)} photos above {r5.LONG_EDGE} px in {folder}'
    differences = []
    for path in larger:
        status, _, got = _ask(engine, path.read_bytes())
        assert status == 'ok', path.name
        assert got is not None
        rgb, _ = r5.load_rgb(path)
        reference = float(r5.photo_signals(rgb)['lap_var'])
        differences.append(abs(_variance(got[0]) - reference) / reference if reference else 0.0)
    median = statistics.median(differences)
    record_property('median_relative_difference_of_the_laplacian_variance', median)
    print(f'median relative difference to R5 over {len(differences)} photos: {median:.4f}')
