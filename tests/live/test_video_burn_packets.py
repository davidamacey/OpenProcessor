"""The video burn-in, packets: a copied GOP reaches the joined file unchanged (plan 15 section 4.11).

Pending the coordinator's GPU window (``tests/live/_burn.py``). ffprobe with ``-show_data_hash sha256`` on both
files: every non-key packet of a copied GOP has the source packet's hash, ``pts`` and ``dts`` after one constant
shift; every key packet of a copied GOP holds the source's slices and SEI once its in-band SPS and PPS, which must be
the source's own ``avcC`` sets, are set aside.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from tests.live._burn import copied_indexes, one_shift, report, seconds


pytestmark = pytest.mark.live

#: The clips that take the segment path (``phone_h264`` only when its plan does: its method is recorded).
SEGMENT_CLIPS = ('dashcam_h264', 'phone_h264')


@pytest.mark.parametrize('op', SEGMENT_CLIPS)
def test_copied_packets_keep_their_payload_and_times(op: str) -> None:
    found = report(op)
    if op == 'phone_h264' and found['method'] != 'segments':
        assert (found['method'], found['fallback']) == ('full', 'join_check_failed'), found[
            'fallback'
        ]
        return
    assert found['method'] == 'segments', (found['method'], found['fallback'])
    src, out = found['source'], found['output']
    copied = copied_indexes(found)
    assert copied, 'the plan copied no GOP'
    tick = Fraction(src['video_tb'])
    for column in (0, 1):  # pts, dts
        assert one_shift(
            seconds([src['video'][i][column] for i in copied], src['video_tb']),
            seconds([out['video'][i][column] for i in copied], out['video_tb']),
            tick / 2,
        ), ('pts' if column == 0 else 'dts', op)
    allowed = set(src['config_sets'])
    for i in copied:
        s, o = src['video'][i], out['video'][i]
        if s[3]:  # a key packet: its slices and SEI, and only the source's parameter sets in band
            assert o[5] == s[5], i
            assert set(out['sets'][i]) <= allowed | set(src['sets'][i]), i
        else:
            assert o[4] == s[4], i
