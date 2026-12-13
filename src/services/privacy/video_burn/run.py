"""The ffmpeg runs of the video burn-in: split, burn, join, the full re-encode and the copy (plan 15 section 4.11).

* **Split** (:func:`split_argv`): the source's video stream copied into parts at each run boundary by the segment
  muxer (FFmpeg 8.1 ffmpeg-formats, "segment": "Every segment starts with a keyframe of the selected reference
  stream"; a split time half a frame before a keyframe starts the part at that keyframe), with
  ``h264_mp4toannexb`` (ffmpeg-bitstream-filters) and the ``avc3`` tag, so the source's SPS and PPS are in band at the
  first IDR of every part (ISO/IEC 14496-15: the ``avc3`` sample entry allows parameter sets in the samples).
* **Burn** (:func:`burn_argv`): a run of dirty GOPs decoded from its keyframe (``-ss`` before the input, exact at a
  keyframe; ffmpeg, "-ss position"), drawn on by the filter graph of :func:`filter_graph` and encoded by
  ``gpu_media.burn_args`` with the source's parameters, one IDR at its start, its own SPS and PPS in band.
* **Join** (:func:`join_argv`): the concat demuxer over the job's own part files (``ffmpeg.concat_input_args``),
  stream copy, the source's audio copied when a browser plays it or encoded once to AAC for the whole track.
* **Full** (:func:`full_argv`) and **copy** (:func:`copy_argv`): one NVENC encode of every frame with the same graph,
  or a pure stream copy when there is nothing to cover.

Every output drops the metadata, the chapters and every data and subtitle stream (``-map_metadata -1
-map_chapters -1 -dn -sn``): no GPS track and no embedded metadata leave with a copy.

The blur and the cover move by a ``sendcmd`` schedule (ffmpeg-filters, "sendcmd", and the commands ``crop`` ``x``/``y``,
``overlay`` ``x``/``y``, ``drawbox`` ``x``/``y``/``w``/``h`` and the timeline ``enable`` of "Timeline editing"): one
slot per covered track, switched on while the track has a rectangle on the frame. A blur slot is the documented
region blur (``crop``, ``gblur``, ``overlay`` back) over a window of fixed size that holds the track's largest
rectangle; a cover slot is a ``drawbox`` filled black of the frame's exact rectangle.
"""

from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Final

from src.domain.redaction import BLUR_MIN_RADIUS, BLUR_RADIUS_SHARE
from src.domain.video_burn import output_size
from src.domain.video_codec import BROWSER_AUDIO
from src.services.library.render.ffmpeg_graph import AUDIO_BITRATE
from src.services.library.video import ffmpeg, gpu_media, transcode
from src.services.privacy.video_burn.probe import BurnRunError, Probe, probe_file


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from fractions import Fraction
    from pathlib import Path

    from src.domain.redaction_track import Style
    from src.domain.video_burn import StreamFacts, TrackRect
    from src.domain.video_codec import VideoFacts

logger = logging.getLogger(__name__)

PART_PATTERN: Final = 'part_%05d.mp4'
LIST_NAME: Final = 'parts.txt'
JOINED: Final = 'joined.mp4'
_SAFE_PATH: Final = re.compile(r'^[A-Za-z0-9/_.-]+$')
_NO_METADATA: Final = ('-map_metadata', '-1', '-map_chapters', '-1', '-sn', '-dn')
_DEFAULT_GAP_S: Final = 1 / 30


# --- the schedule and the graph ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Slot:
    """One covered track: its style, the filter instances that draw it, and a blur window's fixed size."""

    style: Style
    crop: str
    place: str
    w: int
    h: int
    sigma: float


@dataclass(frozen=True)
class Command:
    """``sendcmd``'s ``[enter] <target> <param> <value>`` at ``t`` seconds of the frames' clock."""

    t: float
    target: str
    param: str
    value: str


@dataclass(frozen=True)
class Schedule:
    slots: tuple[Slot, ...]
    commands: tuple[Command, ...]


def _down_even(value: int) -> int:
    return value - value % 2


def _up_even(value: int) -> int:
    return value + value % 2


def _blur_values(slot: Slot, rect: TrackRect, width: int, height: int) -> dict[str, str]:
    r = rect.rect
    x = min(max(_down_even(r.x1), 0), width - slot.w)
    y = min(max(_down_even(r.y1), 0), height - slot.h)
    return {'x': str(x), 'y': str(y), 'enable': '1'}


def _cover_values(rect: TrackRect, width: int, height: int) -> dict[str, str]:
    r = rect.rect
    x, y = _down_even(r.x1), _down_even(r.y1)
    w, h = min(width, _up_even(r.x2)) - x, min(height, _up_even(r.y2)) - y
    return {'x': str(x), 'y': str(y), 'w': str(w), 'h': str(h), 'enable': '1'}


def _slot(style: Style, n: int, rects: Sequence[TrackRect], width: int, height: int) -> Slot:
    if style == 'cover':
        return Slot(style, '', f'drawbox@c{n}', 0, 0, 0.0)
    w = min(_down_even(width), max(_up_even(r.rect.x2 - r.rect.x1) + 2 for r in rects))
    h = min(_down_even(height), max(_up_even(r.rect.y2 - r.rect.y1) + 2 for r in rects))
    sigma = max(BLUR_MIN_RADIUS, BLUR_RADIUS_SHARE * min(w, h))
    return Slot(style, f'crop@b{n}', f'overlay@b{n}', w, h, sigma)


def schedule(
    boxes: Mapping[int, Sequence[TrackRect]], times: Sequence[float], width: int, height: int
) -> Schedule:
    """The slots and the commands that draw ``boxes`` (frame index -> rectangles) on frames at ``times`` (seconds of
    the frames' own clock, in order). A command lands half the shortest frame gap before its frame, so a timestamp
    rounded by the encoder still meets it; a slot changes only what differs from the frame before."""
    by_track: dict[tuple[str, Style], dict[int, TrackRect]] = {}
    for index, rects in boxes.items():
        for rect in rects:
            by_track.setdefault((rect.track, rect.rect.style), {})[index] = rect
    gaps = [b - a for a, b in pairwise(times) if b > a]
    half = (min(gaps) if gaps else _DEFAULT_GAP_S) / 2
    slots: list[Slot] = []
    commands: list[Command] = []
    for n, ((_, style), frames) in enumerate(sorted(by_track.items())):
        slot = _slot(style, n, list(frames.values()), width, height)
        slots.append(slot)
        current: dict[str, str] = {'enable': '0'}
        for index, t in enumerate(times):
            drawn = frames.get(index)
            if drawn is None:
                wanted = {'enable': '0'}
            elif style == 'blur':
                wanted = _blur_values(slot, drawn, width, height)
            else:
                wanted = _cover_values(drawn, width, height)
            at = max(0.0, t - half)
            for param, value in wanted.items():
                if current.get(param) == value:
                    continue
                current[param] = value
                if style == 'blur' and param in ('x', 'y'):
                    commands.append(Command(at, slot.crop, param, value))
                commands.append(Command(at, slot.place, param, value))
    commands.sort(key=lambda c: c.t)
    return Schedule(tuple(slots), tuple(commands))


def sendcmd_text(plan: Schedule) -> str:
    """The commands file: one interval per time, ``<t> [enter] <target> <param> <value>, ...;``."""
    lines: list[str] = []
    by_time: dict[str, list[Command]] = {}
    for command in plan.commands:
        by_time.setdefault(f'{command.t:.6f}', []).append(command)
    for at, commands in by_time.items():
        joined = ', '.join(f'[enter] {c.target} {c.param} {c.value}' for c in commands)
        lines.append(f'{at} {joined};')
    return '\n'.join(lines) + '\n'


def filter_graph(plan: Schedule, commands_path: Path, *, head: str) -> str:
    """The ``-filter_complex`` graph: ``head`` (pixel format, tone map, scale), the ``sendcmd`` reading
    ``commands_path``, the blur slots (split, ``crop``, ``gblur``, ``overlay``) and the cover slots (``drawbox``
    ``t=fill``), every slot off until its first command; the output is ``[v]``.

    Raises:
        ValueError: the commands file path holds a character the graph would have to escape.
    """
    if not _SAFE_PATH.match(str(commands_path)):
        raise ValueError('the commands file path must hold only letters, digits and / _ . -')
    blur = [s for s in plan.slots if s.style == 'blur']
    cover = [s for s in plan.slots if s.style == 'cover']
    chain = f"[0:v]{head},sendcmd=f='{commands_path}'"
    parts: list[str] = []
    current = 'base'
    if blur:
        outs = ''.join(f'[in{n}]' for n in range(len(blur)))
        parts.append(f'{chain},split={len(blur) + 1}[base]{outs}')
        for n, slot in enumerate(blur):
            parts.append(
                f'[in{n}]{slot.crop}=w={slot.w}:h={slot.h}:x=0:y=0,gblur=sigma={slot.sigma:.2f}[bl{n}]'
            )
            parts.append(f'[{current}][bl{n}]{slot.place}=x=0:y=0:eval=frame:enable=0[m{n}]')
            current = f'm{n}'
    else:
        parts.append(f'{chain}[base]')
    boxes = ','.join(f'{s.place}=x=0:y=0:w=2:h=2:color=black:t=fill:enable=0' for s in cover)
    parts.append(f'[{current}]{boxes or "null"}[v]')
    return ';'.join(parts)


# --- the argument lists --------------------------------------------------------------------------------------------


def concat_list(names: Sequence[str]) -> str:
    """The concat demuxer's list of part files, by name relative to the list (``-safe 1``).

    Raises:
        ValueError: a name is not a plain part file name.
    """
    for name in names:
        if not ffmpeg.PART_NAME.match(name):
            raise ValueError(f'{name!r} is not a part file name')
    return ''.join(f"file '{name}'\n" for name in names)


def audio_copied(video: VideoFacts) -> bool:
    """Whether the source's audio is copied (a codec every browser plays, or no audio) rather than encoded once."""
    return video.audio_codec is None or video.audio_codec in BROWSER_AUDIO


def _audio(copy: bool) -> list[str]:
    return ['-c:a', 'copy'] if copy else ['-c:a', 'aac', '-b:a', AUDIO_BITRATE]


def _timescale(time_base: Fraction) -> str:
    return str(time_base.denominator if time_base.numerator == 1 else round(1 / time_base))


def split_argv(
    container: str | None, src: Path, cut_times: Sequence[float], pattern: Path
) -> list[str]:
    """Copy the video stream into parts starting at the keyframes just after ``cut_times`` (seconds)."""
    return [
        '-y', *ffmpeg.input_args(container, src),
        '-map', '0:v:0', '-c', 'copy', '-bsf:v', 'h264_mp4toannexb', '-tag:v', 'avc3', '-an', *_NO_METADATA,
        '-f', 'segment', '-segment_times', ','.join(f'{t:.6f}' for t in cut_times),
        '-segment_format', 'mp4', '-reset_timestamps', '1', str(pattern),
    ]  # fmt: skip


def burn_argv(
    video: VideoFacts,
    stream: StreamFacts,
    src: Path,
    decode: gpu_media.Decode,
    *,
    start_s: float,
    frames: int,
    graph: str,
    out: Path,
) -> list[str]:
    """Decode ``frames`` frames from the keyframe at ``start_s`` (floored to the microsecond, so the keyframe is never
    seeked past), draw on them and encode them as one part matched to ``stream``."""
    seek = math.floor(start_s * 1_000_000) / 1_000_000
    return [
        '-y', *decode.options, '-ss', f'{seek:.6f}', *ffmpeg.input_args(video.container, src),
        '-filter_complex', graph, '-map', '[v]', '-an', '-frames:v', str(frames),
        *gpu_media.burn_args(
            profile=stream.profile, level=stream.level, b_frames=stream.has_b_frames, frames=frames
        ),
        '-fps_mode', 'passthrough', '-video_track_timescale', _timescale(stream.time_base),
        '-tag:v', 'avc3', *_NO_METADATA, '-f', 'mp4', str(out),
    ]  # fmt: skip


def join_argv(
    video: VideoFacts,
    stream: StreamFacts,
    src: Path,
    list_path: Path,
    scratch: Path,
    *,
    audio_copy: bool,
    out: Path,
) -> list[str]:
    """Join the parts ``list_path`` names, with the source's first audio stream."""
    return [
        '-y', *ffmpeg.concat_input_args(list_path, scratch), *ffmpeg.input_args(video.container, src),
        '-map', '0:v:0', '-map', '1:a:0?', '-c:v', 'copy', *_audio(audio_copy),
        '-tag:v', 'avc3', '-video_track_timescale', _timescale(stream.time_base), *_NO_METADATA,
        '-movflags', '+faststart', '-f', 'mp4', str(out),
    ]  # fmt: skip


def full_argv(
    video: VideoFacts,
    src: Path,
    decode: gpu_media.Decode,
    graph: str,
    *,
    audio_copy: bool,
    out: Path,
) -> list[str]:
    """Decode every frame, draw on it and encode the whole video once (frame times kept as they are)."""
    return [
        '-y', *decode.options, *ffmpeg.input_args(video.container, src),
        '-filter_complex', graph, '-map', '[v]', '-map', '0:a:0?',
        *gpu_media.burn_args(profile=None, level=None, b_frames=0, frames=None), *_audio(audio_copy),
        '-fps_mode', 'passthrough', *_NO_METADATA, '-movflags', '+faststart', '-f', 'mp4', str(out),
    ]  # fmt: skip


def copy_argv(video: VideoFacts, src: Path, *, audio_copy: bool, out: Path) -> list[str]:
    """Copy the video stream (and the audio, or encode it once) into a metadata-free MP4."""
    return [
        '-y', *ffmpeg.input_args(video.container, src), '-map', '0:v:0', '-map', '0:a:0?',
        '-c:v', 'copy', *_audio(audio_copy), *_NO_METADATA, '-movflags', '+faststart', '-f', 'mp4', str(out),
    ]  # fmt: skip


def full_head(video: VideoFacts, stream: StreamFacts) -> str:
    """The full path's filters before the drawing: HDR tone-mapped to SDR (as every transcode), 8-bit 4:2:0, and
    the picture scaled down to NVENC's largest side when it is above it."""
    hdr = transcode.hdr_params(video)
    chain = [
        f'{hdr},tonemapx=format=yuv420p:{transcode.TONEMAP_OPTIONS}' if hdr else 'format=yuv420p'
    ]
    width, height = output_size(stream)
    shown = (
        (stream.height, stream.width)
        if stream.rotation in (90, 270)
        else (stream.width, stream.height)
    )
    if (width, height) != shown:
        chain.append(f'scale={width}:{height}')
    return ','.join(chain)


# --- the engine ----------------------------------------------------------------------------------------------------


class FfmpegEngine:
    """The burn-in's runs on this worker: each blocking, bounded by the job's remaining time, ended with the job.

    Every failure raises :class:`BurnRunError` with ffmpeg's closed reason (its words go to the log only).
    """

    def __init__(
        self,
        *,
        nvdec: bool,
        deadline: float,
        cancelled: Callable[[], bool],
        run_ffmpeg: Callable[..., ffmpeg.RunResult] = ffmpeg.run,
    ) -> None:
        self._nvdec = nvdec
        self._deadline = deadline
        self._cancelled = cancelled
        self._run_ffmpeg = run_ffmpeg

    def _left_s(self) -> float:
        return max(1.0, self._deadline - time.monotonic())

    def _ffmpeg(self, step: str, argv: list[str]) -> None:
        result = self._run_ffmpeg(argv, timeout_s=self._left_s(), cancelled=self._cancelled)
        if result.ok:
            return
        logger.warning(
            'video_burn_failed step=%s returncode=%s stderr=%s',
            step,
            result.returncode,
            result.stderr_tail[-500:],
        )
        raise BurnRunError(
            ffmpeg.classify(
                result.returncode, result.stderr_tail, result.timed_out, result.cancelled
            )
        )

    def decode(self, video: VideoFacts) -> gpu_media.Decode:
        """NVDEC where this worker proved it and the card takes the stream, frames handed to the CPU graph."""
        return gpu_media.plan_decode(video, self._nvdec, frames='system')

    def probe(self, src: Path, video: VideoFacts) -> Probe:
        return probe_file(
            src,
            video.container,
            nvdec=self._nvdec and gpu_media.hardware_decodable(video),
            timeout_s=self._left_s(),
            cancelled=self._cancelled,
        )

    def split(
        self, src: Path, video: VideoFacts, cut_times: Sequence[float], folder: Path
    ) -> list[Path]:
        """The copied parts, one per run boundary plus one, in order.

        Raises:
            BurnRunError: ffmpeg failed, or the segment muxer wrote another number of parts.
        """
        self._ffmpeg('split', split_argv(video.container, src, cut_times, folder / PART_PATTERN))
        parts = sorted(folder.glob('part_*.mp4'))
        if len(parts) != len(cut_times) + 1:
            raise BurnRunError('unsupported_input')
        return parts

    def _graph(self, boxes: Mapping[int, Sequence[TrackRect]], times: Sequence[float], stream: StreamFacts,
               folder: Path, name: str, head: str) -> str:  # fmt: skip
        width, height = output_size(stream)
        plan = schedule(boxes, times, width, height)
        commands = folder / f'{name}.cmd'
        commands.write_text(sendcmd_text(plan), encoding='utf-8')
        return filter_graph(plan, commands, head=head)

    def burn(
        self,
        src: Path,
        video: VideoFacts,
        stream: StreamFacts,
        *,
        start_s: float,
        boxes: Mapping[int, Sequence[TrackRect]],
        times: Sequence[float],
        folder: Path,
        name: str,
    ) -> Path:
        """One burned part over the frames at ``times`` (seconds from the part's first frame)."""
        out = folder / f'{name}.mp4'
        graph = self._graph(boxes, times, stream, folder, name, 'format=yuv420p')
        argv = burn_argv(
            video,
            stream,
            src,
            self.decode(video),
            start_s=start_s,
            frames=len(times),
            graph=graph,
            out=out,
        )
        self._ffmpeg('burn', argv)
        return out

    def join(
        self, parts: Sequence[Path], src: Path, video: VideoFacts, stream: StreamFacts, folder: Path
    ) -> Path:
        listing = folder / LIST_NAME
        listing.write_text(concat_list([p.name for p in parts]), encoding='utf-8')
        out = folder / JOINED
        self._ffmpeg(
            'join',
            join_argv(video, stream, src, listing, folder, audio_copy=audio_copied(video), out=out),
        )
        return out

    def full(
        self,
        src: Path,
        video: VideoFacts,
        stream: StreamFacts,
        *,
        boxes: Mapping[int, Sequence[TrackRect]],
        times: Sequence[float],
        folder: Path,
    ) -> Path:
        out = folder / 'full.mp4'
        graph = self._graph(boxes, times, stream, folder, 'full', full_head(video, stream))
        argv = full_argv(
            video, src, self.decode(video), graph, audio_copy=audio_copied(video), out=out
        )
        self._ffmpeg('full', argv)
        return out

    def copy(self, src: Path, video: VideoFacts, folder: Path) -> Path:
        out = folder / 'copy.mp4'
        self._ffmpeg('copy', copy_argv(video, src, audio_copy=audio_copied(video), out=out))
        return out
