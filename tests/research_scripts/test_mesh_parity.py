"""scripts/research/photo_quality/mesh_parity.py: rows A-R3, A-R4 and A-C1 of plan 17 section 3.3 on hand-built files.

What is checked: the crop port gives the values of ``align.rs``'s own tests (level eyes, a quarter turn, swapped
eyes, an empty box), the warp reads the straight crop's pixel at the turned index with 0 outside the frame, the
scores are reduced by name, A-C1 normalises by MediaPipe's inter-ocular distance and judges the engine's decision,
A-R3 reads BI-1 from the bytes, and every bar comes from the ``expressions`` profile.
"""

from __future__ import annotations

import argparse
import json
import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

from scripts.research.photo_quality import mesh_parity as mp


if TYPE_CHECKING:
    from pathlib import Path


EYES_LEVEL = [120.0, 230.0, 144.0, 230.0, 0, 0, 0, 0, 0, 0]
BOX = [100.0, 200.0, 164.0, 280.0]


def test_the_crop_port_gives_align_rs_values() -> None:
    crop = mp.landmark_crop(BOX, EYES_LEVEL)
    assert crop is not None
    assert crop == ([132.0, 240.0], [96.0, 120.0], 0.0)
    m = mp.straight(*crop)
    np.testing.assert_allclose(m, [[96 / 256, 0, 84], [0, 120 / 256, 180]], atol=1e-12)
    np.testing.assert_allclose(
        mp.turned(m), [[-96 / 256, 0, 84 + 255 * 96 / 256], [0, -120 / 256, 180 + 255 * 120 / 256]]
    )
    turn = mp.landmark_crop(BOX, [130.0, 200.0, 130.0, 240.0, 0, 0, 0, 0, 0, 0])
    assert turn is not None
    quarter = mp.straight(*turn)
    np.testing.assert_allclose(quarter @ [0, 0, 1], [192, 192], atol=1e-9)
    np.testing.assert_allclose(quarter @ [256, 0, 1], [192, 288], atol=1e-9)
    np.testing.assert_allclose(quarter @ [0, 256, 1], [72, 192], atol=1e-9)
    swapped = mp.landmark_crop(BOX, [144.0, 230.0, 120.0, 230.0, 0, 0, 0, 0, 0, 0])
    assert swapped is not None
    assert swapped[2] == pytest.approx(-math.pi)
    assert mp.landmark_crop([100.0, 200.0, 100.0, 280.0], EYES_LEVEL) is None
    assert mp.landmark_crop(BOX, [120.0, math.inf, 144.0, 230.0, 0, 0, 0, 0, 0, 0]) is None


def test_the_warp_reads_the_turned_index_and_zero_outside() -> None:
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, size=(300, 300, 3), dtype=np.uint8)
    # a straight map of whole pixels: index (u, v) is image (u + 10, v + 20)
    m = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 20.0]])
    crop = mp.warp(rgb, mp.turned(m))
    assert crop.shape == (3, mp.SIDE, mp.SIDE)
    # turned output (0, 0) is straight index (255, 255), image (265, 275)
    assert list(crop[:, 0, 0]) == list(rgb[275, 265])
    assert list(crop[:, 255, 255]) == list(rgb[20, 10])
    outside = mp.warp(rgb, mp.turned(np.array([[1.0, 0.0, 200.0], [0.0, 1.0, 0.0]])))
    # straight index u >= 100 reads x >= 300: outside the frame, 0
    assert not outside[:, :, : mp.SIDE - 100].any()


def test_scores_are_reduced_by_name() -> None:
    names = mp._landmarker_module().BLENDSHAPE_NAMES
    s = np.zeros((1, 56), dtype=np.float32)
    s[0, names.index('eyeBlinkLeft')], s[0, names.index('eyeBlinkRight')] = 0.8, 0.4
    s[0, names.index('mouthSmileLeft')], s[0, names.index('mouthSmileRight')] = 0.2, 0.6
    np.testing.assert_allclose(mp.reduce_scores(s), [[0.4, 0.4]], atol=1e-7)


def _write_crops(prefix: Path, maps: list[list[list[float]]]) -> None:
    index = [{'id': f'f{k}', 'straight': m} for k, m in enumerate(maps)]
    prefix.with_suffix('.json').write_text(json.dumps({'set': 'cew', 'crops': index}))


def test_a_c1_normalises_by_mediapipes_inter_ocular_distance(tmp_path: Path) -> None:
    theirs = np.zeros((mp.POINTS, 2))
    theirs[mp.EYE_CORNERS[1]] = [100.0, 0.0]
    prefix = tmp_path / 'crops'
    _write_crops(prefix, [[[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]])  # straight map: x + 1 px
    mesh = np.zeros((1, mp.MESH_VALUES + 1), dtype='<f4')
    mesh[0, : mp.MESH_VALUES] = np.c_[theirs, np.zeros(mp.POINTS)].ravel()
    mesh[0, mp.MESH_VALUES] = 10.0  # presence logit
    (tmp_path / 'mesh.f32').write_bytes(mesh.tobytes())
    (tmp_path / 'scores.f32').write_bytes(np.zeros((1, 56), dtype='<f4').tobytes())
    row = {'id': 'f0', 'found': True, 'judged': True, 'eyes_closed': 0.1,
           'mediapipe': {'points': theirs.tolist(), 'closed': 0.2}}  # fmt: skip
    (tmp_path / 'rows.json').write_text(json.dumps([row]))
    args = argparse.Namespace(
        rows=tmp_path / 'rows.json',
        prefix=prefix,
        mesh=tmp_path / 'mesh.f32',
        scores=tmp_path / 'scores.f32',
    )
    result = mp.c1(args)
    assert result['checks']['A-C1-nme-median']['value'] == pytest.approx(0.01)
    assert result['checks']['A-C1-decision']['value'] == 1.0
    assert result['passes']
    (tmp_path / 'rows.json').write_text(json.dumps([{**row, 'eyes_closed': 0.9}]))
    assert not mp.c1(args)['passes']  # the engine says closed, MediaPipe open


def test_a_r3_reads_batch_invariance_from_the_bytes(tmp_path: Path) -> None:
    prefix = tmp_path / 'crops'
    _write_crops(prefix, [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    mesh = np.ones((1, mp.MESH_VALUES + 1), dtype='<f4')
    scores = np.full((1, mp.SCORES), 0.5, dtype='<f4')
    native = tmp_path / 'native'
    native.mkdir()
    for name, values in (('mesh', mesh), ('scores', scores)):
        for tail in ('.b8.f32', '.b1.f32', '_again.b8.f32'):
            (native / f'{name}{tail}').write_bytes(values.tobytes())
    np.savez(tmp_path / 'ref.npz', mesh=mesh + 5e-4, scores=scores)
    args = argparse.Namespace(prefix=prefix, ref=tmp_path / 'ref.npz', native=native)
    assert mp.r3(args)['passes']
    (native / 'scores.b1.f32').write_bytes((scores + 1e-7).tobytes())
    result = mp.r3(args)
    assert result['checks']['A-R3-bi1-batch']['value'] == 0.0
    assert not result['passes']


def test_every_bar_comes_from_the_expressions_profile() -> None:
    checks = mp.bars()
    assert checks['A-R3-landmarks']['value'] == 0.001
    assert checks['A-R4-eyes-decision']['value'] == 0.995
    assert checks['A-C1-nme-p95']['value'] == 0.05
    assert checks['A-C1-decision']['value'] == 0.98
