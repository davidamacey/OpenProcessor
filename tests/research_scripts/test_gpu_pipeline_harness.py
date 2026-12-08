"""CPU tests of the set P sampler and the EXIF fixture generator of the gpu:PR-0..PR-2 research
scripts (``scripts/research/gpu_pipeline``)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image


_HARNESS = Path(__file__).resolve().parents[2] / 'scripts' / 'research' / 'gpu_pipeline'
sys.path.insert(0, str(_HARNESS))

# ruff: noqa: E402
import exif_fixtures
import set_p_sample

from src.utils.http_download import sha256_file


def _photo(path: Path, w: int = 96, h: int = 64, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (h // 8, w // 8, 3), dtype=np.uint8)
    img = Image.fromarray(base).resize((w, h), Image.Resampling.BICUBIC)
    img.save(path, 'JPEG', quality=90)
    return path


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
        assert sha256_file(dst / name) == row['sha256']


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
