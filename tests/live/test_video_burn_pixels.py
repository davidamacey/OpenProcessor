"""The video burn-in, pixels: the burned copy covers what it must and leaves the rest as it was (plan 15 section 4.11).

Pending the coordinator's GPU window (``tests/live/_burn.py``). Every clip of the burn-in's checks, each with a moving
blurred face and a moving covered plate: in every frame inside a covered span, a cover equals the fill (Y 16, within
YUV rounding) and a blur differs from the source and keeps at most 20% of the source's Laplacian variance; outside
the boxes, re-encoded frames are at least 35 dB PSNR from the source; copied frames decode bit-equal; the frame
count is the source's. Run on every clip, so each fallback's output is checked too.
"""

from __future__ import annotations

import pytest

from tests.live._burn import report


pytestmark = pytest.mark.live

CLIPS = (
    'dashcam_h264', 'phone_h264', 'phone_hevc', 'rot90', 'fps60', 'open_gop_h264', 'vfr_h264',
)  # fmt: skip
COVER_FILL_Y = 16
COVER_ROUNDING = 3
BLUR_KEPT_MAX = 0.20
PSNR_MIN_DB = 35.0


@pytest.mark.parametrize(('kind', 'style'), [('face', 'blur'), ('plate', 'cover')])
@pytest.mark.parametrize('op', CLIPS)
def test_the_burned_pixels_hold_the_bars(op: str, kind: str, style: str) -> None:
    found = report(op, kind=kind, style=style)
    pixels = found['pixels']
    assert pixels is not None, 'the synthetic span put no box on any frame'
    assert found['frames'][0] == found['frames'][1], 'the copy lost or gained frames'
    first, second, _ = pixels['frames']
    assert first == second
    if style == 'cover':
        assert pixels['cover_max_dev'] <= COVER_ROUNDING, (op, pixels)
    else:
        assert pixels['blur_unchanged'] == 0, (op, pixels)
        assert pixels['blur_kept_max'] <= BLUR_KEPT_MAX, (op, pixels)
    if pixels['psnr_min'] is not None:
        assert pixels['psnr_min'] >= PSNR_MIN_DB, (op, pixels)
    assert pixels['copied_unequal'] == 0, (op, pixels)
    assert found['copied_md5_unequal'] == 0, (op, found['method'], found['fallback'])
