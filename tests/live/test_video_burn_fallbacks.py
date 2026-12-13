"""The video burn-in, fallbacks: each source the segment path cannot match takes the full path with its reason (plan 15 section
4.11).

Pending the coordinator's GPU window (``tests/live/_burn.py``). ``phone_hevc`` gives ``full``/``codec_not_h264``,
``rot90`` ``rotated``, ``vfr_h264`` ``variable_frame_rate``, ``open_gop_h264`` ``open_gop``; ``dashcam_h264`` gives
``segments``; ``phone_h264`` gives ``segments`` or ``full``/``join_check_failed`` and the outcome is recorded.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.live._burn import report


if TYPE_CHECKING:
    from collections.abc import Callable


pytestmark = pytest.mark.live


@pytest.mark.parametrize(
    ('op', 'method', 'fallback'),
    [
        ('phone_hevc', 'full', 'codec_not_h264'),
        ('rot90', 'full', 'rotated'),
        ('vfr_h264', 'full', 'variable_frame_rate'),
        ('open_gop_h264', 'full', 'open_gop'),
        ('dashcam_h264', 'segments', None),
    ],
)
def test_each_source_takes_the_path_its_facts_allow(
    op: str, method: str, fallback: str | None
) -> None:
    found = report(op)
    assert (found['method'], found['fallback']) == (method, fallback)


def test_the_phone_clip_is_joined_or_falls_back_after_its_check(
    record_property: Callable[[str, object], None],
) -> None:
    found = report('phone_h264')
    record_property('phone_h264_method', f'{found["method"]}/{found["fallback"]}')
    assert (found['method'], found['fallback']) in {
        ('segments', None),
        ('full', 'join_check_failed'),
    }
