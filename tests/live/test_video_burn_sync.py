"""The video burn-in, sync: the burned copy keeps the source's sound and its timing (plan 15 section 4.11).

Pending the coordinator's GPU window (``tests/live/_burn.py``). The video and audio durations equal the source's
within one frame and one audio frame; the first ``pts`` of each stream keeps the source's offset between them; copied
audio packets keep their hashes.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import pytest

from tests.live._burn import report, seconds


pytestmark = pytest.mark.live

CLIPS_WITH_SOUND = ('dashcam_h264', 'phone_h264', 'fps60')


def _span(rows: list[list[int]], time_base: str) -> Fraction:
    starts = seconds([r[0] for r in rows], time_base)
    ends = seconds([r[0] + r[2] for r in rows], time_base)
    return max(ends) - min(starts)


@pytest.mark.parametrize('op', CLIPS_WITH_SOUND)
def test_sound_and_picture_stay_together(op: str) -> None:
    found = report(op)
    src, out = found['source'], found['output']
    assert src['audio'], f'{op} has no sound to check'
    frame = Fraction(src['video'][0][2]) * Fraction(src['video_tb'])
    audio_frame = Fraction(src['audio'][0][2]) * Fraction(src['audio_tb'])
    assert abs(_span(out['video'], out['video_tb']) - _span(src['video'], src['video_tb'])) <= frame
    assert (
        abs(_span(out['audio'], out['audio_tb']) - _span(src['audio'], src['audio_tb']))
        <= audio_frame
    )

    def offset(side: dict[str, Any]) -> Fraction:
        video = min(seconds([r[0] for r in side['video']], side['video_tb']))
        audio = min(seconds([r[0] for r in side['audio']], side['audio_tb']))
        return video - audio

    assert abs(offset(out) - offset(src)) <= audio_frame
    assert [r[4] for r in out['audio']] == [r[4] for r in src['audio']], (
        'a copied audio packet changed'
    )
