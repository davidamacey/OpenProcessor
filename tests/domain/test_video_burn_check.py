"""The check a joined file passes before anything is committed (plan 15 section 4.11, ``video_burn.check_join``).

The same frame count and every video ``pts`` equal to the source's after one constant shift; ``dts`` strictly
increasing; each packet of a copied GOP keeps the source packet's slices and SEI (a key packet may carry in band only
the source's own parameter sets); copied audio packets equal the source's; both durations within a frame.
"""

from __future__ import annotations

import dataclasses
from fractions import Fraction

import pytest

from src.domain.video_burn import Packet, Part, Probed, SegmentPlan, check_join


TICK, AAC = 512, 1024
SPS, PPS = b'\x67\x4d\x00\x28', b'\x68\xee\x3c\x80'
PLAN = SegmentPlan(
    (
        Part(burn=False, first=0, end=60, frames=60, start_pts=0),
        Part(burn=True, first=60, end=120, frames=60, start_pts=60 * TICK),
        Part(burn=False, first=120, end=180, frames=60, start_pts=120 * TICK),
    )
)


def _video(shift: int, *, burned: bool) -> tuple[Packet, ...]:
    out = []
    for i in range(180):
        key = i % 60 == 0
        mine = burned and 60 <= i < 120
        out.append(
            Packet(
                pts=i * TICK + shift,
                dts=i * TICK + shift,
                duration=TICK,
                key=key,
                hash=f'new{i}' if mine else f'src{i}',
                units=(f'idr{i}',) if key and not mine else (),
                sets=(SPS, PPS) if key and burned else (),
            )
        )
    return tuple(out)


def _audio(shift: int) -> tuple[Packet, ...]:
    return tuple(
        Packet(pts=i * AAC + shift, dts=i * AAC + shift, duration=AAC, key=True, hash=f'a{i}')
        for i in range(260)
    )


def _probed(video: tuple[Packet, ...], audio: tuple[Packet, ...]) -> Probed:
    return Probed(
        video=video,
        video_tb=Fraction(1, 15360),
        audio=audio,
        audio_tb=Fraction(1, 48000),
        parameter_sets=frozenset({SPS, PPS}),
    )


SOURCE = _probed(_video(0, burned=False), _audio(0))


def _output(**changes: object) -> Probed:
    return dataclasses.replace(_probed(_video(0, burned=True), _audio(0)), **changes)  # type: ignore[arg-type]


def test_a_join_that_kept_the_source_passes() -> None:
    assert check_join(SOURCE, _output(), PLAN, audio_copied=True) == []


def test_one_constant_shift_of_both_streams_passes() -> None:
    shifted = _output(video=_video(300, burned=True), audio=_audio(1000))
    assert check_join(SOURCE, shifted, PLAN, audio_copied=True) == []


def test_a_shifted_pts_fails() -> None:
    video = list(_video(0, burned=True))
    video[30] = dataclasses.replace(video[30], pts=video[30].pts + TICK // 2)
    assert 'pts_shift' in check_join(SOURCE, _output(video=tuple(video)), PLAN, audio_copied=True)


def test_a_backwards_dts_fails() -> None:
    video = list(_video(0, burned=True))
    video[140] = dataclasses.replace(video[140], dts=video[139].dts - 1)
    assert 'dts_order' in check_join(SOURCE, _output(video=tuple(video)), PLAN, audio_copied=True)


@pytest.mark.parametrize('index', [10, 150])
def test_a_changed_copied_packet_fails(index: int) -> None:
    video = list(_video(0, burned=True))
    video[index] = dataclasses.replace(video[index], hash='other')
    assert 'copied_packet' in check_join(
        SOURCE, _output(video=tuple(video)), PLAN, audio_copied=True
    )


def test_a_copied_keyframe_with_other_slices_fails() -> None:
    video = list(_video(0, burned=True))
    video[120] = dataclasses.replace(video[120], units=('changed',))
    assert 'copied_packet' in check_join(
        SOURCE, _output(video=tuple(video)), PLAN, audio_copied=True
    )


def test_a_copied_keyframe_with_foreign_parameter_sets_fails() -> None:
    video = list(_video(0, burned=True))
    video[120] = dataclasses.replace(video[120], sets=(b'\x67\x64\x00\x33', PPS))
    assert 'parameter_set' in check_join(
        SOURCE, _output(video=tuple(video)), PLAN, audio_copied=True
    )


def test_a_burned_packet_may_differ() -> None:
    video = list(_video(0, burned=True))
    video[90] = dataclasses.replace(video[90], hash='anything')
    assert check_join(SOURCE, _output(video=tuple(video)), PLAN, audio_copied=True) == []


def test_a_lost_audio_packet_fails() -> None:
    audio = _audio(0)
    lost = audio[:100] + audio[101:]
    assert 'audio_packets' in check_join(SOURCE, _output(audio=lost), PLAN, audio_copied=True)


def test_a_lost_frame_fails() -> None:
    video = _video(0, burned=True)
    assert 'frame_count' in check_join(SOURCE, _output(video=video[:-1]), PLAN, audio_copied=True)


def test_an_encoded_audio_track_is_held_to_its_duration_only() -> None:
    audio = tuple(dataclasses.replace(p, hash='aac') for p in _audio(0))
    assert check_join(SOURCE, _output(audio=audio), PLAN, audio_copied=False) == []
    short = audio[:-3]
    assert 'audio_duration' in check_join(SOURCE, _output(audio=short), PLAN, audio_copied=False)
