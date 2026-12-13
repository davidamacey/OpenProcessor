"""The rules of the video burn-in: which pixels of which frame, which way the file is made, and the check before it is
kept (plan 15 section 4.11).

A video sent outside the account while a redaction applies is a server-made copy with the faces and plates blurred or
covered in its pixels. Only the GOPs that hold a covered box are decoded, drawn on and encoded again with the source's
own codec parameters; every other GOP is copied as it is and the parts are joined. Where the source makes that
impossible the whole video is encoded once, with the first reason of :data:`BURN_FALLBACKS`. Pure: the probe, the
ffmpeg runs and the job are in :mod:`src.services.privacy.video_burn`.

* :func:`frame_boxes`: the rectangles of each frame, from the samples the analysis stored
  (:func:`src.domain.redaction_track.track_samples`): interpolated between two samples of a track at most two
  intervals apart, the union over :data:`BURN_PAD_S` either side of the frame, grown by the margin of the kind; the
  end boxes of a track held one interval longer and grown by :data:`BURN_EDGE_GROW` first, because the subject may
  have been in view for up to one interval without being sampled.
* :func:`decide`: the segment plan, a pure copy (nothing to cover) or the full re-encode with its reason, from the
  stream's facts and its packets (ffprobe ``-show_packets``) in decode order.
* :func:`check_join`: what the joined file must have kept of the source before it is committed.
* :func:`video_box_digest`: the box revision of a video copy's key (plan 15 section 4.10).

Standards: ITU-T H.264 sections 7.3.1 and 7.4.1.2 (a coded video sequence starts at an IDR picture; a cut is legal only
there, with no leading picture after it); ISO/IEC 14496-15 (``avc1`` keeps the parameter sets in the sample
description, ``avc3`` allows them in band); FFmpeg 8.1 ffmpeg-formats, "concat" ("All files must have the same streams
(same codecs, same time base, etc.)"; "The duration of each file is used to adjust the timestamps of the next file"),
which is why the parts must share codec, frame size and time base and every frame must be evenly spaced.
"""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Final, Literal, get_args

from src.domain.redaction import BOX_DECIMALS, Covered, PixelRect, pixel_rects
from src.domain.redaction_track import SAMPLE_TOLERANCE_S, grown, union
from src.domain.region_boxes import expand_box


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
    from fractions import Fraction

    from src.domain.h264_nal import AvcConfig
    from src.domain.redaction_track import Box, Kind, Sample, Style, TrackSamples

BURN_PAD_S: Final = 0.5
"""A frame's box is the union of the track's boxes this many seconds either side of it."""
BURN_EDGE_GROW: Final = 1.5
"""Before a track's first sample and after its last, its end box is held one interval and grown to this many times
its size (25% each side) before the margin of its kind."""
BURN_SEGMENT_MAX_DIRTY: Final = 0.6
"""Above this share of frames with a box, the whole video is encoded once instead of in segments."""
BURN_RECIPE: Final = 1
"""The recipe of a video copy: raised with any change of what a copy holds (the boxes per frame, the blur, the
fill, the encode)."""
INTERPOLATE_INTERVALS: Final = 2
"""Two samples of a track further apart than this many sampling intervals are not joined by interpolation."""
FRAME_RATE_TICKS: Final = 1
"""Every packet's duration within this many time-base ticks of the first is a constant frame rate."""

BurnFallback = Literal[
    'codec_not_h264',
    'profile_unsupported',
    'interlaced',
    'variable_frame_rate',
    'rotated',
    'edit_list',
    'parameter_change',
    'open_gop',
    'dirty_majority',
    'join_check_failed',
]
BURN_FALLBACKS: Final[tuple[BurnFallback, ...]] = get_args(BurnFallback)
"""Why a video copy was encoded whole, in the order the conditions are checked (the ``outbound_copies.fallback``
check holds the same list)."""

H264_TAGS: Final = frozenset({'avc1', 'avc3'})
SEGMENT_PROFILES: Final = frozenset({'Constrained Baseline', 'Main', 'High'})
"""The H.264 profiles (ffprobe's names) NVENC can encode a matching part of: 8-bit 4:2:0 only."""
SEGMENT_PIXEL_FORMAT: Final = 'yuv420p'
NVENC_MAX_SIDE: Final = 4096
"""H.264 NVENC encodes at most 4096 pixels on a side: a larger source cannot be matched, and the full path scales
the picture down to fit."""


# --- the rectangles of each frame ------------------------------------------------------------------------------


@dataclass(frozen=True)
class TrackRect:
    """One rectangle of one frame and the track it covers (``TrackSamples.key``)."""

    track: str
    rect: PixelRect


def _box_between(a: Sample, b: Sample, t: float) -> Box:
    span = b.t_s - a.t_s
    f = 0.0 if span <= 0 else min(1.0, max(0.0, (t - a.t_s) / span))
    return (
        a.box[0] + (b.box[0] - a.box[0]) * f,
        a.box[1] + (b.box[1] - a.box[1]) * f,
        a.box[2] + (b.box[2] - a.box[2]) * f,
        a.box[3] + (b.box[3] - a.box[3]) * f,
    )


class _Run:
    """Samples of one track no more than :data:`INTERPOLATE_INTERVALS` intervals apart, with its held ends."""

    def __init__(self, samples: Sequence[Sample], interval_s: float) -> None:
        self.samples = tuple(samples)
        self.times = [s.t_s for s in self.samples]
        self.first, self.last = self.times[0], self.times[-1]
        self.lo, self.hi = self.first - interval_s, self.last + interval_s
        self.head = expand_box(self.samples[0].box, BURN_EDGE_GROW)
        self.tail = expand_box(self.samples[-1].box, BURN_EDGE_GROW)

    def _at(self, t: float) -> Box:
        i = bisect_right(self.times, t)
        if i == 0:
            return self.samples[0].box
        if i >= len(self.samples):
            return self.samples[-1].box
        return _box_between(self.samples[i - 1], self.samples[i], t)

    def over(self, t0: float, t1: float) -> Box | None:
        """The union of the run's boxes over ``[t0, t1]``: linear pieces reach their extremes at the window's ends
        and at the samples inside it, and the held ends are constant."""
        if t1 < self.lo or t0 > self.hi:
            return None
        boxes: list[Box] = []
        if t0 < self.first:
            boxes.append(self.head)
        if t1 > self.last:
            boxes.append(self.tail)
        a, b = max(t0, self.first), min(t1, self.last)
        if a <= b:
            boxes += [self._at(a), self._at(b)]
            inside = self.samples[bisect_right(self.times, a) : bisect_left(self.times, b)]
            boxes += [s.box for s in inside]
        if not boxes:
            return None
        out = boxes[0]
        for box in boxes[1:]:
            out = union(out, box)
        return out


def _runs(track: TrackSamples, interval_s: float) -> list[_Run]:
    samples = sorted(track.samples, key=lambda s: s.t_s)
    gap = INTERPOLATE_INTERVALS * interval_s + SAMPLE_TOLERANCE_S
    runs: list[list[Sample]] = []
    for sample in samples:
        if runs and sample.t_s - runs[-1][-1].t_s <= gap:
            runs[-1].append(sample)
        else:
            runs.append([sample])
    return [_Run(r, interval_s) for r in runs]


def frame_boxes(
    tracks: Iterable[TrackSamples],
    styles: Mapping[Kind, Style],
    interval_s: float,
    frame_times: Sequence[float],
    width: int,
    height: int,
) -> dict[int, list[TrackRect]]:
    """The rectangles to blur or cover on each frame of a ``width`` x ``height`` video, by frame index (the order
    of ``frame_times``, in seconds from the video's start as every stored time, ascending); a frame with none has no
    entry. Only the frames within a track's reach are visited."""
    out: dict[int, list[TrackRect]] = {}
    for track in tracks:
        style = styles.get(track.kind)
        if style is None or not track.samples:
            continue
        runs = _runs(track, interval_s)
        reach = sorted(
            {
                i
                for r in runs
                for i in range(
                    bisect_left(frame_times, r.lo - BURN_PAD_S),
                    bisect_right(frame_times, r.hi + BURN_PAD_S),
                )
            }
        )
        for index in reach:
            t = frame_times[index]
            window = [r.over(t - BURN_PAD_S, t + BURN_PAD_S) for r in runs]
            found = [b for b in window if b is not None]
            if not found:
                continue
            box = found[0]
            for other in found[1:]:
                box = union(box, other)
            held = grown(box, track.margin)
            if held is None:
                continue
            for rect in pixel_rects([Covered(track.kind, style, held)], width, height):
                out.setdefault(index, []).append(TrackRect(track.key, rect))
    return out


def video_box_digest(
    content: str,
    styles_text: str,
    styles: Mapping[Kind, Style],
    interval_s: float,
    tracks: Iterable[TrackSamples],
) -> str:
    """The box revision of a video copy's key: SHA-256 (lower-case hex) of the canonical JSON of the video's content
    identity, the styles' canonical text, :data:`BURN_RECIPE`, the sampling interval and the samples of every covered
    track in time order (the tracks sorted by key)."""
    covered = sorted(
        [
            t.kind,
            t.key,
            t.whole_vehicle,
            [
                [round(s.t_s, BOX_DECIMALS), *(round(v, BOX_DECIMALS) for v in s.box)]
                for s in sorted(t.samples, key=lambda s: s.t_s)
            ],
        ]
        for t in tracks
        if t.kind in styles
    )
    canonical = json.dumps(
        {
            'content': content,
            'styles': styles_text,
            'recipe': BURN_RECIPE,
            'interval_s': round(interval_s, BOX_DECIMALS),
            'tracks': covered,
        },
        sort_keys=True,
        separators=(',', ':'),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def ledger_stamp(rows: Iterable[tuple[str, int, str, dt.datetime]]) -> str:
    """The digest of a video's analysis ledger rows ``(kind, analyser id, state, updated at)`` (Q18): every pass that
    can add a box to a video is a ledger row, so a copy whose stamp still matches covers every box stored now."""
    canonical = json.dumps(
        [[kind, analyser, state, at.isoformat()] for kind, analyser, state, at in sorted(rows)],
        separators=(',', ':'),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


# --- the plan ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StreamFacts:
    """The video stream as ffprobe reads it (``-show_streams``), with whether NVDEC takes it and its ``avcC``."""

    codec: str
    tag: str
    profile: str
    level: int
    pix_fmt: str
    field_order: str
    width: int
    height: int
    time_base: Fraction
    has_b_frames: int
    rotation: int
    nvdec: bool
    config: AvcConfig | None


@dataclass(frozen=True)
class Packet:
    """One packet as ffprobe reads it (``-show_packets``; times in the stream's time-base ticks). A key packet of an
    H.264 stream also carries what its sample holds: an IDR slice, its in-band parameter sets and the hashes of its
    slices and SEI (:mod:`src.domain.h264_nal`)."""

    pts: int
    dts: int
    duration: int
    key: bool
    hash: str = ''
    pos: int = -1
    size: int = 0
    discard: bool = False
    new_extradata: bool = False
    idr: bool = False
    sets: tuple[bytes, ...] = ()
    units: tuple[str, ...] = ()


@dataclass(frozen=True)
class Edits:
    """What is known of the edit lists: the seconds the presentation starts late on the movie timeline (the tracks
    reader's ``library_videos.start_offset_s``; ``None`` when it was not read)."""

    start_offset_s: float | None


@dataclass(frozen=True)
class Part:
    """Packets ``[first, end)`` in decode order, burned or copied; ``start_pts`` is its keyframe's ``pts``."""

    burn: bool
    first: int
    end: int
    frames: int
    start_pts: int


@dataclass(frozen=True)
class SegmentPlan:
    parts: tuple[Part, ...]


@dataclass(frozen=True)
class CopyPlan:
    """Nothing to cover: the stream copied whole into a metadata-free file."""


@dataclass(frozen=True)
class FullPlan:
    fallback: BurnFallback


Plan = SegmentPlan | CopyPlan | FullPlan


def output_size(facts: StreamFacts) -> tuple[int, int]:
    """The picture size of a full-path copy: the display orientation of the source, scaled down to fit
    :data:`NVENC_MAX_SIDE` on its long side, both sides even."""
    width, height = (
        (facts.height, facts.width) if facts.rotation in (90, 270) else (facts.width, facts.height)
    )
    scale = min(1.0, NVENC_MAX_SIDE / max(width, height, 1))
    return max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2)


def frame_order(packets: Sequence[Packet]) -> list[int]:
    """The decode index of each frame in presentation order: frame ``i`` is packet ``frame_order(...)[i]``."""
    return sorted(range(len(packets)), key=lambda i: (packets[i].pts, i))


def frame_times(packets: Sequence[Packet], time_base: Fraction, start_s: float) -> list[float]:
    """Each frame's time in seconds from the video's start (``start_s``, ffprobe's ``start_time``), in presentation
    order: the clock every stored sample time counts on."""
    return [float(packets[i].pts * time_base) - start_s for i in frame_order(packets)]


def _uneven(packets: Sequence[Packet]) -> bool:
    """A packet duration, or a gap between two frames in presentation order, off the first duration by more than
    :data:`FRAME_RATE_TICKS`."""
    step = packets[0].duration
    shown = sorted(p.pts for p in packets)
    return (
        step <= 0
        or any(abs(p.duration - step) > FRAME_RATE_TICKS for p in packets)
        or any(abs(b - a - step) > FRAME_RATE_TICKS for a, b in pairwise(shown))
    )


def _parameters_change(facts: StreamFacts, packets: Sequence[Packet]) -> bool:
    if facts.config is None or any(p.new_extradata for p in packets):
        return True
    known = facts.config.parameter_sets
    return any(s not in known for p in packets for s in p.sets)


def _stream_fallback(
    facts: StreamFacts, packets: Sequence[Packet], edits: Edits
) -> BurnFallback | None:
    """The first condition of the table the source fails, before any cut is looked at."""
    checks: tuple[tuple[BurnFallback, Callable[[], bool]], ...] = (
        ('codec_not_h264', lambda: facts.codec != 'h264' or facts.tag not in H264_TAGS),
        (
            'profile_unsupported',
            lambda: (
                facts.pix_fmt != SEGMENT_PIXEL_FORMAT
                or facts.profile not in SEGMENT_PROFILES
                or not facts.nvdec
                or max(facts.width, facts.height) > NVENC_MAX_SIDE
            ),
        ),
        ('interlaced', lambda: facts.field_order != 'progressive'),
        ('variable_frame_rate', lambda: _uneven(packets)),
        ('rotated', lambda: facts.rotation % 360 != 0),
        (
            'edit_list',
            lambda: (
                edits.start_offset_s is None
                or abs(edits.start_offset_s) > SAMPLE_TOLERANCE_S
                or any(p.discard for p in packets)
            ),
        ),
        ('parameter_change', lambda: _parameters_change(facts, packets)),
    )
    return next((reason for reason, failed in checks if failed()), None)


def _parts(packets: Sequence[Packet], dirty_packets: set[int]) -> list[Part]:
    starts = sorted({0, *(i for i, p in enumerate(packets) if p.key)})
    bounds = [*starts, len(packets)]
    parts: list[Part] = []
    for first, end in pairwise(bounds):
        burn = any(i in dirty_packets for i in range(first, end))
        if parts and parts[-1].burn == burn:
            last = parts[-1]
            parts[-1] = Part(burn, last.first, end, end - last.first, last.start_pts)
        else:
            parts.append(Part(burn, first, end, end - first, packets[first].pts))
    return parts


def _clean_cut(
    packets: Sequence[Packet], cut: int, after_min: list[int], before_max: list[int]
) -> bool:
    """A cut at ``cut`` is an IDR with no packet after it in decode order shown before it, and none before it shown
    after it (no picture reordered across the cut)."""
    key = packets[cut]
    later = after_min[cut + 1] if cut + 1 < len(packets) else key.pts
    return key.idr and later >= key.pts and before_max[cut - 1] < key.pts


def decide(
    facts: StreamFacts, packets: Sequence[Packet], edits: Edits, dirty_frames: Collection[int]
) -> Plan:
    """The way the copy is made: :class:`SegmentPlan` only when every condition holds, :class:`CopyPlan` for a
    matchable stream with no dirty frame, else :class:`FullPlan` with the first failing reason.

    Raises:
        ValueError: the stream has no packet.
    """
    if not packets:
        raise ValueError('a video stream with no packet')
    reason = _stream_fallback(facts, packets, edits)
    if reason is not None:
        return FullPlan(reason)
    order = frame_order(packets)
    dirty = {order[f] for f in dirty_frames if 0 <= f < len(order)}
    if not dirty:
        return CopyPlan()
    parts = _parts(packets, dirty)
    after_min = [0] * len(packets)
    low = packets[-1].pts
    for i in range(len(packets) - 1, -1, -1):
        low = min(low, packets[i].pts)
        after_min[i] = low
    before_max = [0] * len(packets)
    high = packets[0].pts
    for i, packet in enumerate(packets):
        high = max(high, packet.pts)
        before_max[i] = high
    if not all(_clean_cut(packets, p.first, after_min, before_max) for p in parts[1:]):
        return FullPlan('open_gop')
    if len(dirty) > BURN_SEGMENT_MAX_DIRTY * len(packets):
        return FullPlan('dirty_majority')
    return SegmentPlan(tuple(parts))


# --- the check of the joined file ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Probed:
    """What the check reads of one file: its video and first audio packets in decode order, their time bases, and
    the parameter sets of the video's sample description."""

    video: tuple[Packet, ...]
    video_tb: Fraction
    audio: tuple[Packet, ...]
    audio_tb: Fraction | None
    parameter_sets: frozenset[bytes]


def _span(packets: Sequence[Packet], tb: Fraction) -> Fraction:
    return (max(p.pts + p.duration for p in packets) - min(p.pts for p in packets)) * tb


def _constant_shift(
    source: Sequence[int], stb: Fraction, output: Sequence[int], otb: Fraction
) -> bool:
    shift = output[0] * otb - source[0] * stb
    tolerance = max(stb, otb) / 2
    return all(
        abs(o * otb - s * stb - shift) <= tolerance for s, o in zip(source, output, strict=True)
    )


def _copied_ok(source: Probed, output: Probed, plan: SegmentPlan) -> tuple[bool, bool]:
    """``(packets, parameter sets)``: every copied packet kept its payload, ``pts`` and ``dts`` after one shift;
    every copied key packet carries in band only the source's own parameter sets."""
    pairs = [
        (source.video[i], output.video[i])
        for part in plan.parts
        if not part.burn
        for i in range(part.first, part.end)
    ]
    if not pairs:
        return True, True
    stb, otb = source.video_tb, output.video_tb
    same = _constant_shift(
        [s.pts for s, _ in pairs], stb, [o.pts for _, o in pairs], otb
    ) and _constant_shift([s.dts for s, _ in pairs], stb, [o.dts for _, o in pairs], otb)
    sets_ok = True
    for s, o in pairs:
        if s.key:
            same = same and o.units == s.units
            allowed = source.parameter_sets | set(s.sets)
            sets_ok = sets_ok and all(x in allowed for x in o.sets)
        else:
            same = same and o.hash == s.hash
    return same, sets_ok


def _audio_failures(source: Probed, output: Probed, *, audio_copied: bool) -> list[str]:
    if not source.audio:
        return []
    if not output.audio or source.audio_tb is None or output.audio_tb is None:
        return ['audio_packets']
    failures: list[str] = []
    stb, otb = source.audio_tb, output.audio_tb
    if audio_copied and (
        len(output.audio) != len(source.audio)
        or any(o.hash != s.hash for s, o in zip(source.audio, output.audio, strict=True))
        or not _constant_shift(
            [p.pts for p in source.audio], stb, [p.pts for p in output.audio], otb
        )
    ):
        failures.append('audio_packets')
    frame = source.audio[0].duration * stb
    if abs(_span(output.audio, otb) - _span(source.audio, stb)) > frame:
        failures.append('audio_duration')
    if audio_copied and source.video and output.video:
        s_gap = (
            min(p.pts for p in source.video) * source.video_tb
            - min(p.pts for p in source.audio) * stb
        )
        o_gap = (
            min(p.pts for p in output.video) * output.video_tb
            - min(p.pts for p in output.audio) * otb
        )
        if abs(o_gap - s_gap) > frame:
            failures.append('av_offset')
    return failures


def check_join(
    source: Probed, output: Probed, plan: SegmentPlan, *, audio_copied: bool
) -> list[str]:
    """What the joined ``output`` lost of ``source`` (closed codes for the job log); empty when it kept everything.

    ``frame_count``, ``pts_shift`` (the frames' presentation times are not the source's after one constant shift),
    ``dts_order`` (a decode time that does not increase), ``copied_packet``, ``parameter_set``, ``video_duration``,
    ``audio_packets``, ``audio_duration``, ``av_offset``.
    """
    failures: list[str] = []
    if len(output.video) != len(source.video) or not source.video:
        return ['frame_count']
    stb, otb = source.video_tb, output.video_tb
    if not _constant_shift(
        sorted(p.pts for p in source.video), stb, sorted(p.pts for p in output.video), otb
    ):
        failures.append('pts_shift')
    if any(b.dts <= a.dts for a, b in pairwise(output.video)):
        failures.append('dts_order')
    packets_ok, sets_ok = _copied_ok(source, output, plan)
    if not packets_ok:
        failures.append('copied_packet')
    if not sets_ok:
        failures.append('parameter_set')
    frame = source.video[0].duration * stb
    if abs(_span(output.video, otb) - _span(source.video, stb)) > frame:
        failures.append('video_duration')
    return failures + _audio_failures(source, output, audio_copied=audio_copied)
