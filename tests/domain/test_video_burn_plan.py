"""Which way a video is burned: the segment path, a pure copy, or the full re-encode with its reason (plan 15
section 4.11, ``video_burn.decide``).

The packets are synthetic: 30 frames per second in a 1/15360 time base (512 ticks a frame), a keyframe every 60
frames. A GOP runs from one keyframe to the next in decode order; a GOP holding a dirty frame is burned, adjacent
dirty GOPs are one run, every other GOP is copied.
"""

from __future__ import annotations

import dataclasses
from fractions import Fraction

import pytest

from src.domain.h264_nal import AvcConfig
from src.domain.video_burn import (
    BURN_FALLBACKS,
    BurnFallback,
    CopyPlan,
    Edits,
    FullPlan,
    Packet,
    Part,
    SegmentPlan,
    StreamFacts,
    decide,
)


TICK = 512
SPS, PPS = b'\x67\x4d\x00\x28', b'\x68\xee\x3c\x80'
CONFIG = AvcConfig(77, 40, 4, (SPS,), (PPS,))
FACTS = StreamFacts(
    codec='h264', tag='avc1', profile='Main', level=40, pix_fmt='yuv420p', field_order='progressive',
    width=1920, height=1080, time_base=Fraction(1, 15360), has_b_frames=0, rotation=0, nvdec=True,
    config=CONFIG,
)  # fmt: skip
EDITS = Edits(start_offset_s=0.0)


def _packets(frames: int = 300, gop: int = 60) -> list[Packet]:
    return [
        Packet(pts=i * TICK, dts=i * TICK, duration=TICK, key=i % gop == 0, idr=i % gop == 0)
        for i in range(frames)
    ]


def test_a_stream_with_no_dirty_frame_is_copied() -> None:
    assert decide(FACTS, _packets(), EDITS, frozenset()) == CopyPlan()


def test_the_dirty_gop_is_burned_and_the_others_copied() -> None:
    plan = decide(FACTS, _packets(), EDITS, frozenset(range(70, 81)))
    assert plan == SegmentPlan(
        (
            Part(burn=False, first=0, end=60, frames=60, start_pts=0),
            Part(burn=True, first=60, end=120, frames=60, start_pts=60 * TICK),
            Part(burn=False, first=120, end=300, frames=180, start_pts=120 * TICK),
        )
    )


def test_adjacent_dirty_gops_make_one_run_and_a_dirty_first_gop_starts_the_plan() -> None:
    plan = decide(FACTS, _packets(), EDITS, frozenset({5, 70, 130}))
    assert isinstance(plan, SegmentPlan)
    assert [(p.burn, p.first, p.end) for p in plan.parts] == [(True, 0, 180), (False, 180, 300)]


def test_a_closed_gop_with_b_frames_is_cut_at_its_idr() -> None:
    packets = []
    for gop in range(5):
        base = gop * 60
        order = [0, *[i for k in range(1, 59, 2) for i in (k + 1, k)], 59]
        for n, frame in enumerate(order):
            packets.append(
                Packet(
                    pts=(base + frame) * TICK + TICK,
                    dts=(base + n) * TICK,
                    duration=TICK,
                    key=frame == 0,
                    idr=frame == 0,
                )
            )
    facts = dataclasses.replace(FACTS, has_b_frames=1)
    plan = decide(facts, packets, EDITS, frozenset({100}))
    assert isinstance(plan, SegmentPlan)
    assert [(p.burn, p.first, p.end) for p in plan.parts] == [
        (False, 0, 60),
        (True, 60, 120),
        (False, 120, 300),
    ]


def _all_wrong() -> tuple[StreamFacts, list[Packet], Edits, frozenset[int]]:
    facts = dataclasses.replace(
        FACTS, codec='hevc', tag='hvc1', profile='High 10', field_order='tt', rotation=90
    )
    packets = _packets()
    packets[7] = dataclasses.replace(packets[7], duration=TICK + 40)  # an uneven frame
    packets[60] = dataclasses.replace(
        packets[60], idr=False
    )  # a cut at a keyframe that is not an IDR
    packets[200] = dataclasses.replace(
        packets[200], new_extradata=True
    )  # a second sample description
    # 230 of 300 frames dirty, in two runs: the cut after the first run is the keyframe that is not an IDR
    return (
        facts,
        packets,
        Edits(start_offset_s=0.5),
        frozenset(range(60)) | frozenset(range(130, 300)),
    )


def test_each_row_of_the_fallback_table_gives_its_reason_in_the_table_s_order() -> None:
    facts, packets, edits, dirty = _all_wrong()
    fixes = [
        lambda: dataclasses.replace(facts, codec='h264', tag='avc1'),
        lambda: dataclasses.replace(facts, profile='Main'),
        lambda: dataclasses.replace(facts, field_order='progressive'),
        None,  # the uneven frame
        lambda: dataclasses.replace(facts, rotation=0),
        None,  # the edit list
        None,  # the second sample description
        None,  # the open cut
        None,  # the dirty majority
    ]
    seen = []
    for reason, fix in zip(BURN_FALLBACKS[:-1], fixes, strict=True):
        plan = decide(facts, packets, edits, dirty)
        assert plan == FullPlan(reason), (reason, plan)
        seen.append(reason)
        if fix is not None:
            facts = fix()
        elif reason == 'variable_frame_rate':
            packets[7] = dataclasses.replace(packets[7], duration=TICK)
        elif reason == 'edit_list':
            edits = Edits(start_offset_s=0.0)
        elif reason == 'parameter_change':
            packets[200] = dataclasses.replace(packets[200], new_extradata=False)
        elif reason == 'open_gop':
            packets[60] = dataclasses.replace(packets[60], idr=True)
        elif reason == 'dirty_majority':
            dirty = frozenset(range(60, 120))
    assert seen == list(BURN_FALLBACKS[:-1])
    assert BURN_FALLBACKS[-1] == 'join_check_failed'
    assert isinstance(decide(facts, packets, edits, dirty), SegmentPlan)


def test_a_frame_rate_within_one_tick_is_constant() -> None:
    packets = _packets()
    packets[9] = dataclasses.replace(packets[9], duration=TICK + 1)
    assert isinstance(decide(FACTS, packets, EDITS, frozenset({70})), SegmentPlan)


@pytest.mark.parametrize(
    ('facts', 'reason'),
    [
        (dataclasses.replace(FACTS, tag='hvc1'), 'codec_not_h264'),
        (dataclasses.replace(FACTS, profile='Baseline'), 'profile_unsupported'),
        (dataclasses.replace(FACTS, pix_fmt='yuv422p'), 'profile_unsupported'),
        (dataclasses.replace(FACTS, nvdec=False), 'profile_unsupported'),
        (dataclasses.replace(FACTS, field_order='unknown'), 'interlaced'),
        (dataclasses.replace(FACTS, config=None), 'parameter_change'),
    ],
)
def test_one_failing_condition_names_its_reason(facts: StreamFacts, reason: BurnFallback) -> None:
    assert decide(facts, _packets(), EDITS, frozenset({70})) == FullPlan(reason)


def test_an_unknown_edit_list_and_a_discarded_packet_are_edit_lists() -> None:
    assert decide(FACTS, _packets(), Edits(None), frozenset({70})) == FullPlan('edit_list')
    packets = _packets()
    packets[0] = dataclasses.replace(packets[0], discard=True)
    assert decide(FACTS, packets, EDITS, frozenset({70})) == FullPlan('edit_list')


def test_in_band_parameter_sets_other_than_the_sample_description_s_are_a_change() -> None:
    packets = _packets()
    packets[120] = dataclasses.replace(packets[120], sets=(SPS, PPS))
    assert isinstance(decide(FACTS, packets, EDITS, frozenset({70})), SegmentPlan)
    packets[120] = dataclasses.replace(packets[120], sets=(b'\x67\x64\x00\x33', PPS))
    assert decide(FACTS, packets, EDITS, frozenset({70})) == FullPlan('parameter_change')


def test_a_leading_picture_after_a_cut_is_an_open_gop() -> None:
    packets = _packets()
    # the packet after the cut keyframe in decode order shows before it
    packets[120] = dataclasses.replace(packets[120], pts=121 * TICK)
    packets[121] = dataclasses.replace(packets[121], pts=120 * TICK)
    assert decide(FACTS, packets, EDITS, frozenset({70})) == FullPlan('open_gop')


def test_a_stream_that_cannot_be_matched_is_re_encoded_even_with_no_box() -> None:
    facts = dataclasses.replace(FACTS, rotation=90)
    assert decide(facts, _packets(), EDITS, frozenset()) == FullPlan('rotated')


def test_frames_shown_unevenly_are_a_variable_frame_rate_even_with_even_durations() -> None:
    packets = _packets()
    packets[150] = dataclasses.replace(packets[150], pts=packets[150].pts + TICK // 3)
    assert decide(FACTS, packets, EDITS, frozenset({70})) == FullPlan('variable_frame_rate')
