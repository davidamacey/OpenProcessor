"""Embedded colour profiles to sRGB (``scripts/bench/icc_srgb.py``): the rule and the table the frame
engine's colour step is built from.

Ground truth: littleCMS through Pillow (``ImageCms.profileToProfile``). The engine's half of the
agreement is the table of ``icc_srgb.classify`` applied per pixel, emulated here on the host
exactly as the engine's colour tables (``engine/crates/frame_engine/src/colour/``) index it.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageCms

from scripts.bench import icc_srgb


ICC = Path(__file__).resolve().parent / 'fixtures' / 'icc'
P3 = (ICC / 'DisplayP3-v4.icc').read_bytes()
ADOBE = (ICC / 'AdobeCompat-v4.icc').read_bytes()
COLORD_SRGB = (ICC / 'colord-sRGB.icc').read_bytes()
SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB'))


class TestRule:
    def test_untagged_and_srgb_profiles_are_left_alone(self) -> None:
        assert icc_srgb.profile_kind(None) == 'srgb'
        # colord's sRGB moves some inputs by one level through littleCMS (tone-curve rounding)
        assert icc_srgb.profile_kind(COLORD_SRGB) == 'srgb'

    @pytest.mark.parametrize('icc', [P3, ADOBE])
    def test_wide_gamut_profiles_are_converted(self, icc: bytes) -> None:
        assert icc_srgb.profile_kind(icc) == 'convert'

    def test_a_profile_littlecms_cannot_open_is_ignored(self) -> None:
        assert icc_srgb.profile_kind(b'not a profile' * 20) == 'other'

    def test_the_table_is_littlecms_at_every_input_it_is_asked(self) -> None:
        kind, table = icc_srgb.classify(P3)
        assert kind == 'convert'
        assert table is not None
        assert table.shape == (1 << 24, 3)
        rng = np.random.default_rng(3)
        px = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        px[0, :8] = [[0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255],
                     [255, 255, 0], [0, 255, 255], [255, 0, 255]]  # fmt: skip
        ref = np.asarray(ImageCms.profileToProfile(
            Image.fromarray(px), ImageCms.ImageCmsProfile(io.BytesIO(P3)), SRGB, outputMode='RGB'
        ))  # fmt: skip
        idx = px[..., 0].astype(np.int64) * 65536 + px[..., 1].astype(np.int64) * 256 + px[..., 2]
        assert np.array_equal(table[idx], ref)
