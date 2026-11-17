"""CPU tests of the parts of the gpu:PR-0..PR-2 research scripts (``scripts/research/gpu_pipeline``) that
do not need the Python engine's modules: the tensor gate, the CPU references, the set P sampler, the
fixture generator and the nsys kernel-busy statistics.
"""

from __future__ import annotations

import io
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


_HARNESS = Path(__file__).resolve().parents[2] / 'scripts' / 'research' / 'gpu_pipeline'
sys.path.insert(0, str(_HARNESS))

# ruff: noqa: E402
import cpu_reference as reference
import exif_fixtures
import nsys_stats
import set_p_sample


def _photo(path: Path, w: int = 96, h: int = 64, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (h // 8, w // 8, 3), dtype=np.uint8)
    img = Image.fromarray(base).resize((w, h), Image.Resampling.BICUBIC)
    img.save(path, 'JPEG', quality=90)
    return path


def test_tensor_gate_passes_small_noise_and_fails_a_shift_or_shape() -> None:
    a = np.full((3, 16, 16), 100, np.uint8)
    assert reference.tensor_gate(a, a).passed
    b = a.copy()
    b[0, 0, 0] = 109  # max abs 9 > 8
    assert not reference.tensor_gate(a, b).passed
    assert not reference.tensor_gate(a, a + 1).passed  # mean abs 1.0 >= 0.5
    assert not reference.tensor_gate(a, a[:, :8]).passed


def test_references_have_the_registered_shapes(tmp_path: Path) -> None:
    frame = reference.pillow_frame(_photo(tmp_path / 'p.jpg', 200, 120))
    assert reference.letterbox_ref(frame).shape == (3, 640, 640)
    assert reference.whole_square_ref(frame).shape == (3, 336, 336)
    assert reference.crop_square_ref(frame, (10, 10, 100, 80)).shape == (3, 336, 336)
    lb = reference.letterbox_ref(frame)
    assert lb[0, 0, 0] == 114  # grey fill above the pasted image


def test_set_p_sample_is_seeded_hashed_and_verified(tmp_path: Path) -> None:
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    (src / 'sub').mkdir(parents=True)
    for i in range(6):
        _photo(src / 'sub' / f'{i}.jpg', seed=i)
    rel = set_p_sample.list_jpegs(src)
    assert set_p_sample.choose(rel, 3, 7) == set_p_sample.choose(rel, 3, 7)
    assert set_p_sample.choose(rel, 3, 7) != set_p_sample.choose(rel, 3, 8)
    rows = set_p_sample.copy_sample(src, dst, set_p_sample.choose(rel, 3, 7))
    assert len(rows) == 3
    for row in rows:
        name = str(row['name'])
        assert name == f'{str(row["sha256"])[:16]}.jpg'
        assert set_p_sample.sha256_file(dst / name) == row['sha256']


def test_exif_fixtures_cover_every_registered_kind(tmp_path: Path) -> None:
    img = Image.new('RGB', (64, 48), (200, 30, 30))
    fixtures = exif_fixtures.make_fixtures(img)
    assert {f'orient{t}' for t in range(1, 9)} <= set(fixtures)
    assert {
        'progressive',
        'truncated',
        'cmyk',
        'grey',
        'chroma444',
        'chroma422',
        'chroma420',
        'restart',
    } <= set(fixtures)
    with Image.open(io.BytesIO(fixtures['orient6'])) as o:
        assert o.getexif()[0x0112] == 6
    with Image.open(io.BytesIO(fixtures['progressive'])) as p:
        assert p.info.get('progressive') or p.info.get('progression')
    assert len(fixtures['truncated']) < len(fixtures['baseline'])


def test_kernel_busy_takes_the_union_of_overlapping_kernels(tmp_path: Path) -> None:
    db = tmp_path / 'trace.sqlite'
    con = sqlite3.connect(db)
    con.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER)')
    con.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER)')
    # two overlapping kernels (0-4 ms, 2-6 ms) and one later (8-10 ms): union 8 ms of a 10 ms window
    con.executemany(
        'INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?)',
        [(0, 4_000_000), (2_000_000, 6_000_000), (8_000_000, 10_000_000)],
    )
    con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (1000000, 2000000)')
    con.commit()
    con.close()
    out = nsys_stats.kernel_busy(db)
    assert out['kernel_ms'] == pytest.approx(10.0)
    assert out['memcpy_ms'] == pytest.approx(1.0)
    assert out['window_ms'] == pytest.approx(10.0)
    assert out['busy_share'] == pytest.approx(0.8)
