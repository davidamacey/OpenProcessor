"""What the burn-in reads of a video file: its stream, its packets and its keyframes (plan 15 section 4.11).

Two ffprobe runs through the hardened runner (:func:`src.services.library.video.ffmpeg.probe`): the streams, with the
video's ``avcC`` as a hexdump (``-show_data``) and the file's ``start_time``; then every packet of every stream with
``pts``, ``dts``, ``duration``, ``flags``, ``pos``, ``size`` and the SHA-256 of its payload (``-show_data_hash
sha256``; ffprobe documentation, "-show_packets", "-show_data_hash"). Each key packet of an H.264 stream is then read
from the file at ``pos`` and walked by :mod:`src.domain.h264_nal` with the ``avcC`` length size: whether it is an IDR,
which parameter sets it carries in band, and the hashes of its slices and SEI.

The parsers are pure; only :func:`probe_file` runs and reads.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Final

from src.domain import h264_nal
from src.domain.video_burn import Packet, Probed, StreamFacts, frame_times
from src.services.library.video import ffmpeg


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from src.domain.h264_nal import AvcConfig

#: ffprobe's hexdump line: an 8-digit offset and ``: ``, then at most 16 bytes as hex pairs in columns 10 to 50.
_HEX_COLUMNS: Final = slice(10, 51)
#: ffprobe's packet flag letters (``K`` key, ``D`` discard) and the side data of a new sample description.
_NEW_EXTRADATA: Final = 'New Extradata'


class BurnRunError(Exception):
    """A step of the burn-in could not run; ``reason`` is the closed failure (:data:`ffmpeg.FailureReason`)."""

    def __init__(self, reason: ffmpeg.FailureReason) -> None:
        super().__init__(reason)
        self.reason: ffmpeg.FailureReason = reason


@dataclass(frozen=True)
class Probe:
    """One file as the burn-in reads it; packets in decode order, times in their stream's time base."""

    facts: StreamFacts
    video: tuple[Packet, ...]
    audio: tuple[Packet, ...]
    audio_tb: Fraction | None
    start_s: float

    @property
    def times(self) -> list[float]:
        """Every frame's time in seconds from the start, in presentation order."""
        return frame_times(self.video, self.facts.time_base, self.start_s)

    def probed(self, parameter_sets: frozenset[bytes]) -> Probed:
        return Probed(self.video, self.facts.time_base, self.audio, self.audio_tb, parameter_sets)


def parse_hexdump(text: str) -> bytes:
    """The bytes of ffprobe's ``-show_data`` hexdump (``writer_print_data``: offset, hex pairs, printable text)."""
    hexes = ''.join(
        line[_HEX_COLUMNS].replace(' ', '') for line in text.splitlines() if line.strip()
    )
    return bytes.fromhex(hexes)


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _rotation(stream: Mapping[str, Any]) -> int:
    for side in stream.get('side_data_list') or ():
        if 'rotation' in side:
            return abs(_int(side['rotation'])) % 360
    return 0


def _config(stream: Mapping[str, Any]) -> AvcConfig | None:
    text = stream.get('extradata')
    if not text or stream.get('codec_name') != 'h264':
        return None
    try:
        return h264_nal.parse_avcc(parse_hexdump(str(text)))
    except (ValueError, h264_nal.MalformedSampleError):
        return None


@dataclass(frozen=True)
class Streams:
    """The parsed ``-show_streams`` answer: the video facts and the indexes of the video and first audio stream."""

    facts: StreamFacts
    video_index: int
    audio_index: int | None
    audio_tb: Fraction | None
    start_s: float


def parse_streams(doc: Mapping[str, Any], *, nvdec: bool) -> Streams:
    """The first video stream's facts and the first audio stream of ffprobe's stream answer.

    Raises:
        BurnRunError: ``unsupported_input`` when the file has no video stream.
    """
    streams = doc.get('streams') or []
    video = next((s for s in streams if s.get('codec_type') == 'video'), None)
    if video is None:
        raise BurnRunError('unsupported_input')
    audio = next((s for s in streams if s.get('codec_type') == 'audio'), None)
    facts = StreamFacts(
        codec=str(video.get('codec_name', '')),
        tag=str(video.get('codec_tag_string', '')),
        profile=str(video.get('profile', '')),
        level=_int(video.get('level')),
        pix_fmt=str(video.get('pix_fmt', '')),
        field_order=str(video.get('field_order', 'unknown')),
        width=_int(video.get('width')),
        height=_int(video.get('height')),
        time_base=Fraction(str(video.get('time_base', '1/1'))),
        has_b_frames=_int(video.get('has_b_frames')),
        rotation=_rotation(video),
        nvdec=nvdec,
        config=_config(video),
    )
    start = (doc.get('format') or {}).get('start_time')
    return Streams(
        facts,
        _int(video.get('index')),
        None if audio is None else _int(audio.get('index')),
        None if audio is None else Fraction(str(audio.get('time_base', '1/1'))),
        float(start) if start not in (None, 'N/A') else 0.0,
    )


def _packet(raw: Mapping[str, Any]) -> Packet:
    flags = str(raw.get('flags', ''))
    sides = {str(s.get('side_data_type')) for s in raw.get('side_data_list') or ()}
    pts = _int(raw.get('pts'), _int(raw.get('dts')))
    return Packet(
        pts=pts,
        dts=_int(raw.get('dts'), pts),
        duration=_int(raw.get('duration')),
        key='K' in flags,
        hash=str(raw.get('data_hash', '')),
        pos=_int(raw.get('pos'), -1),
        size=_int(raw.get('size')),
        discard='D' in flags,
        new_extradata=_NEW_EXTRADATA in sides,
    )


def parse_packets(
    doc: Mapping[str, Any], video_index: int, audio_index: int | None
) -> tuple[tuple[Packet, ...], tuple[Packet, ...]]:
    """The video and audio packets of ffprobe's packet answer, each in decode order."""
    video: list[Packet] = []
    audio: list[Packet] = []
    for raw in doc.get('packets') or []:
        index = _int(raw.get('stream_index'), -1)
        if index == video_index:
            video.append(_packet(raw))
        elif audio_index is not None and index == audio_index:
            audio.append(_packet(raw))
    return tuple(video), tuple(audio)


def with_keyframes(
    packets: Sequence[Packet], config: AvcConfig, read: Callable[[int, int], bytes]
) -> tuple[Packet, ...]:
    """The packets with what each key packet's sample holds (``read(pos, size)`` gives its bytes).

    Raises:
        MalformedSampleError: a key packet's sample does not walk.
    """
    out: list[Packet] = []
    for packet in packets:
        if not packet.key:
            out.append(packet)
            continue
        units = h264_nal.nal_units(read(packet.pos, packet.size), config.length_size)
        out.append(
            replace(
                packet,
                idr=h264_nal.is_idr(units),
                sets=tuple(h264_nal.parameter_sets(units)),
                units=h264_nal.compared_units(h264_nal.strip_parameter_sets(units)),
            )
        )
    return tuple(out)


def _run(argv: list[str], *, timeout_s: float, cancelled: Callable[[], bool]) -> dict[str, Any]:
    result = ffmpeg.probe(argv, timeout_s=timeout_s, cancelled=cancelled)
    if not result.ok:
        raise BurnRunError(
            ffmpeg.classify(
                result.returncode, result.stderr_tail, result.timed_out, result.cancelled
            )
        )
    if result.stdout_truncated:
        raise BurnRunError('unsupported_input')
    try:
        found = json.loads(result.stdout)
    except ValueError:
        raise BurnRunError('unsupported_input') from None
    if not isinstance(found, dict):
        raise BurnRunError('unsupported_input')
    return found


def _reader(src: Path) -> Callable[[int, int], bytes]:
    def read(pos: int, size: int) -> bytes:
        if pos < 0 or size <= 0:
            raise h264_nal.MalformedSampleError('a key packet with no position in the file')
        with src.open('rb') as handle:
            handle.seek(pos)
            return handle.read(size)

    return read


def probe_file(
    src: Path,
    container: str | None,
    *,
    nvdec: bool,
    timeout_s: float,
    cancelled: Callable[[], bool],
) -> Probe:
    """Read ``src`` for the burn-in (blocking). An H.264 key packet that does not walk leaves the stream with no
    known parameter sets, so the plan takes the full path (``parameter_change``) rather than cut it.

    Raises:
        BurnRunError: ffprobe failed (its closed reason) or printed what is not a probe of a video.
        InputRefusedError: the input cannot be built (no container, a relative path).
        FfmpegUnavailableError: ffprobe cannot be executed.
    """
    streams = parse_streams(
        _run(ffmpeg.probe_stream_args(container, src), timeout_s=timeout_s, cancelled=cancelled),
        nvdec=nvdec,
    )
    video, audio = parse_packets(
        _run(ffmpeg.probe_packet_args(container, src), timeout_s=timeout_s, cancelled=cancelled),
        streams.video_index,
        streams.audio_index,
    )
    if not video:
        raise BurnRunError('unsupported_input')
    facts = streams.facts
    if facts.config is not None:
        try:
            video = with_keyframes(video, facts.config, _reader(src))
        except (OSError, h264_nal.MalformedSampleError):
            facts = replace(facts, config=None)
    return Probe(facts, video, audio, streams.audio_tb, streams.start_s)
