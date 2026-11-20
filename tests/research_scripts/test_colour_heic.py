"""Run R6 helpers (scripts/research/colour_heic): the metric, the twin arms and the no-silent-skip rule."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

from scripts.research.colour_heic import heic_decode, make_twins, score_colour


if TYPE_CHECKING:
    from pathlib import Path


def test_cosine_of_identical_and_orthogonal_vectors():
    a = np.array([[1.0, 2.0, 3.0], [1.0, 0.0, 0.0]])
    b = np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 0.0]])
    assert score_colour.cosine_rows(a, b).tolist() == pytest.approx([1.0, 0.0])


def test_cosine_refuses_mismatched_shapes():
    with pytest.raises(ValueError, match='shapes differ'):
        score_colour.cosine_rows(np.ones((2, 3)), np.ones((3, 3)))


def _p3_profile() -> bytes:
    from PIL import ImageCms

    return ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()


def test_on_twin_has_an_icc_chunk_and_off_twin_does_not():
    img = Image.new('RGB', (32, 32), (200, 40, 40))
    on = make_twins.to_display_p3(img, _p3_profile())
    off = make_twins.strip_icc(on)
    assert make_twins.has_icc(on)
    assert not make_twins.has_icc(off)
    a = np.asarray(Image.open(io.BytesIO(on)))
    b = np.asarray(Image.open(io.BytesIO(off)))
    assert (a == b).all()  # the same pixels: only the profile differs


def test_sample_is_seeded_and_sorted():
    names = [f'{i}.jpg' for i in range(100)]
    assert make_twins.sample(names, 10) == make_twins.sample(list(reversed(names)), 10)
    assert make_twins.sample(names, 10) == sorted(make_twins.sample(names, 10))


def test_missing_heic_file_is_an_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        heic_decode.decode(tmp_path / 'absent.heic')
    with pytest.raises(FileNotFoundError):
        heic_decode.list_heic(tmp_path / 'no-folder')
