"""What a browser is asked about a video, decided once: labels, display size, which files need a
remux, and the probe types the player tests.

Pure rules over the columns the scan stores (``VideoFacts``); the wire models of
``src/schemas/curation/library_video.py`` are built from the dataclasses here by one mapping in
the route lane (the domain imports no schema).

Standards: RFC 6381 section 3 (codec strings; ISO/IEC 14496-15 Annex E, where ``hev1`` and
``hvc1`` differ only in the sample entry) and W3C Media Capabilities (``VideoConfiguration``:
``contentType`` with one codec, ``width``, ``height``, ``bitrate``, ``framerate``;
``TransferFunction``). A codec string that is not stored is never guessed.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Final, Literal


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.domain.gps_track import StreamFacts


ProbeKey = Literal['original', 'remux', 'transcode']
DecodingType = Literal['file', 'media-source']
CodecFamily = Literal['h264', 'hevc', 'av1', 'vp9', 'prores']

H264_FOURCCS = frozenset({'avc1', 'avc3'})
HEVC_FOURCCS = frozenset({'hvc1', 'hev1'})
AV1_FOURCCS = frozenset({'av01'})
VP9_FOURCCS = frozenset({'vp09'})
PRORES_FOURCCS = frozenset({'apch', 'apcn', 'apcs', 'apco', 'ap4h', 'ap4x'})
_COPYABLE_FOURCCS = H264_FOURCCS | HEVC_FOURCCS | AV1_FOURCCS | VP9_FOURCCS

# MP4 audio codec strings every browser decodes (the forms the scan writes).
BROWSER_AUDIO = frozenset(
    {'mp4a.40.2', 'mp4a.40.5', 'mp4a.40.29', 'mp4a.6B', 'mp4a.69', 'opus', 'flac'}
)
REMUX_AUDIO = 'mp4a.40.2'  # what a remux encodes audio a browser cannot decode to

#: The only codec this server encodes (INTERFACE fact 4): the RTX A6000 and the RTX 3080 Ti decode AV1 and HEVC but have
#: no AV1 encoder, and every browser plays H.264, so every transcode, preview and clip is H.264.
TRANSCODE_TARGET_FAMILY: Final[CodecFamily] = 'h264'
TRANSCODE_VIDEO_STRING = 'avc1.640028'
TRANSCODE_MIME = f'video/mp4; codecs="{TRANSCODE_VIDEO_STRING}, {REMUX_AUDIO}"'
HLS_MIME = 'application/vnd.apple.mpegurl'
TRANSCODE_BITRATE = 12_000_000
TRANSCODE_MAX_LINES = 1080  # the shorter side: 1080p, portrait or landscape
DEFAULT_FRAME_RATE = 30.0
#: The hover preview (INTERFACE D9): a silent H.264 clip of this many seconds, at most this many pixels on the long
#: side, at this bit rate (the cache bound's estimate of its size).
PREVIEW_SECONDS: Final = 6
PREVIEW_LONG_SIDE_PX: Final = 480
PREVIEW_BITRATE: Final = 1_500_000

_TRANSFER_FUNCTIONS: dict[str, Literal['srgb', 'pq', 'hlg']] = {
    'sdr': 'srgb',
    'hlg': 'hlg',
    'pq': 'pq',
}
_LABELS = {'av01': 'AV1', 'vp09': 'VP9'}


@dataclass(frozen=True)
class VideoFacts:
    """The stream columns of a scanned video; ``codec`` is the video fourcc, ``audio_codec`` the
    audio codec string, else its fourcc; ``width`` and ``height`` are the coded size."""

    container: str | None
    codec: str | None
    codec_string: str | None
    audio_codec: str | None
    bit_depth: int | None
    transfer: str | None
    width: int | None
    height: int | None
    rotation_deg: int | None
    frame_rate: float | None
    size_bytes: int | None
    duration_s: float | None


FACT_COLUMNS: Final = tuple(f.name for f in fields(VideoFacts))
"""The names of the stream columns of ``library_videos`` and ``motion_clips`` (their model mixin has the same)."""


def facts_of_row(row: Mapping[Any, Any]) -> VideoFacts:
    """The stream columns of a ``library_videos`` or ``motion_clips`` row (or any mapping that holds them)."""
    return VideoFacts(**{name: row[name] for name in FACT_COLUMNS})


def facts_of_streams(streams: StreamFacts, size_bytes: int) -> VideoFacts:
    """The facts the codec rules read, from what the ``tracks`` read found in a file: the one mapping the scan
    stores for a video and a Live clip's member row stores (the audio codec string, else its fourcc)."""
    video, audio = streams.video, streams.audio
    return VideoFacts(
        container=streams.container,
        codec=None if video is None else video.fourcc,
        codec_string=None if video is None else video.codec_string,
        audio_codec=None if audio is None else audio.codec_string or audio.fourcc,
        bit_depth=None if video is None else video.bit_depth,
        transfer=None if video is None else video.transfer,
        width=streams.width,
        height=streams.height,
        rotation_deg=streams.rotation_deg,
        frame_rate=streams.frame_rate,
        size_bytes=size_bytes,
        duration_s=streams.duration_s,
    )


@dataclass(frozen=True)
class ProbeVideoSpec:
    content_type: str
    width: int
    height: int
    bitrate: int
    framerate: float
    transfer_function: Literal['srgb', 'pq', 'hlg'] | None


@dataclass(frozen=True)
class ProbeAudioSpec:
    content_type: str


@dataclass(frozen=True)
class ProbeSpec:
    key: ProbeKey
    mime: str
    alt_mime: str | None
    decoding_type: DecodingType
    video: ProbeVideoSpec | None
    audio: ProbeAudioSpec | None


def codec_family(facts: VideoFacts) -> CodecFamily | None:
    """The decode class of the video stream: the family a browser's capability list names (H.264, HEVC, AV1,
    VP9, ProRes); ``None`` for a codec the scan did not read or no browser profile names."""
    code = facts.codec
    if code in H264_FOURCCS:
        return 'h264'
    if code in HEVC_FOURCCS:
        return 'hevc'
    if code in AV1_FOURCCS:
        return 'av1'
    if code in VP9_FOURCCS:
        return 'vp9'
    return 'prores' if code in PRORES_FOURCCS else None


def codec_label(facts: VideoFacts) -> str | None:
    """Served words for the video codec; the code as read when it is not a known one."""
    code = facts.codec
    if code is None:
        return None
    if code in H264_FOURCCS:
        base = 'H.264'
    elif code in HEVC_FOURCCS:
        base = 'HEVC (H.265)'
    elif code in PRORES_FOURCCS:
        base = 'Apple ProRes'
    elif code in _LABELS:
        base = _LABELS[code]
    else:
        return code
    deep = facts.bit_depth is not None and facts.bit_depth >= 10
    hdr = facts.transfer in ('hlg', 'pq')
    if deep and hdr:
        return f'{base}, 10-bit HDR'
    if hdr:
        return f'{base}, HDR'
    return f'{base}, 10-bit' if deep else base


def display_size(facts: VideoFacts) -> tuple[int, int] | None:
    """The coded size with the rotation applied: a portrait clip is taller than wide."""
    if facts.width is None or facts.height is None:
        return None
    if facts.rotation_deg in (90, 270):
        return facts.height, facts.width
    return facts.width, facts.height


def readable_size(facts: VideoFacts) -> tuple[int, int] | None:
    """The displayed size when the facts give one above zero on both sides; ``None`` for a file that cannot
    say how big its picture is (no video track, an empty or damaged container): such a file is unreadable as
    a video."""
    size = display_size(facts)
    return size if size is not None and min(size) > 0 else None


def _is_hev1(facts: VideoFacts) -> bool:
    return facts.codec == 'hev1' or bool(
        facts.codec_string and facts.codec_string.startswith('hev1.')
    )


def needs_remux(facts: VideoFacts) -> bool:
    """A copyable video stream in a wrapper or with sound a browser may refuse: ``hev1`` (retag to
    ``hvc1``), audio outside ``BROWSER_AUDIO``, or a ``mov`` container. Never ProRes."""
    if facts.codec not in _COPYABLE_FOURCCS:
        return False
    odd_audio = facts.audio_codec is not None and facts.audio_codec not in BROWSER_AUDIO
    return _is_hev1(facts) or odd_audio or facts.container == 'mov'


def _container_mime(facts: VideoFacts) -> str:
    return 'video/3gpp' if facts.container == '3gp' else 'video/mp4'


def _mime(base: str, video: str, audio: str | None) -> str:
    return f'{base}; codecs="{video}, {audio}"' if audio else f'{base}; codecs="{video}"'


def _bitrate(facts: VideoFacts) -> int | None:
    if facts.size_bytes is None or facts.duration_s is None or facts.duration_s <= 0:
        return None
    return round(facts.size_bytes * 8 / facts.duration_s)


def _audio_spec(audio: str | None) -> ProbeAudioSpec | None:
    return None if audio is None else ProbeAudioSpec(f'audio/mp4; codecs="{audio}"')


def _video_spec(
    facts: VideoFacts, base: str, video: str, bitrate: int | None
) -> ProbeVideoSpec | None:
    if facts.width is None or facts.height is None or facts.frame_rate is None or bitrate is None:
        return None
    return ProbeVideoSpec(
        content_type=f'{base}; codecs="{video}"',
        width=facts.width,
        height=facts.height,
        bitrate=bitrate,
        framerate=facts.frame_rate,
        transfer_function=_TRANSFER_FUNCTIONS.get(facts.transfer or ''),
    )


def _original(facts: VideoFacts) -> ProbeSpec:
    base = _container_mime(facts)
    if facts.codec_string is None:
        return ProbeSpec('original', base, None, 'file', None, _audio_spec(facts.audio_codec))
    video = _video_spec(facts, base, facts.codec_string, _bitrate(facts))
    mime = _mime(base, facts.codec_string, facts.audio_codec)
    return ProbeSpec('original', mime, None, 'file', video, _audio_spec(facts.audio_codec))


def _remux(facts: VideoFacts) -> ProbeSpec | None:
    if not needs_remux(facts) or facts.codec_string is None:
        return None
    video_string = facts.codec_string
    if video_string.startswith('hev1.'):
        video_string = 'hvc1.' + video_string.removeprefix('hev1.')
    audio = facts.audio_codec
    if audio is not None and audio not in BROWSER_AUDIO:
        audio = REMUX_AUDIO
    video = _video_spec(facts, 'video/mp4', video_string, _bitrate(facts))
    return ProbeSpec(
        'remux', _mime('video/mp4', video_string, audio), None, 'file', video, _audio_spec(audio)
    )


def _even(value: float) -> int:
    return max(2, 2 * round(value / 2))


def transcode_size(facts: VideoFacts) -> tuple[int, int] | None:
    """The size the transcode writes, and the probe asks about: the display size with the shorter
    side at most :data:`TRANSCODE_MAX_LINES`, even-rounded; ``None`` when the size is unknown."""
    size = display_size(facts)
    if size is None:
        return None
    width, height = size
    short = min(width, height)
    if short <= TRANSCODE_MAX_LINES:
        return width, height
    scale = TRANSCODE_MAX_LINES / short
    return _even(width * scale), _even(height * scale)


def preview_size(facts: VideoFacts) -> tuple[int, int] | None:
    """The size of the hover preview: the display size with the longer side at most
    :data:`PREVIEW_LONG_SIDE_PX` (never enlarged), even-rounded; ``None`` when the size is unknown."""
    size = display_size(facts)
    if size is None:
        return None
    width, height = size
    long = max(width, height)
    if long <= PREVIEW_LONG_SIDE_PX:
        return _even(width), _even(height)
    scale = PREVIEW_LONG_SIDE_PX / long
    return _even(width * scale), _even(height * scale)


def _transcode(facts: VideoFacts) -> ProbeSpec:
    size = transcode_size(facts)
    video = None
    if size is not None:
        video = ProbeVideoSpec(
            content_type=f'video/mp4; codecs="{TRANSCODE_VIDEO_STRING}"',
            width=size[0],
            height=size[1],
            bitrate=TRANSCODE_BITRATE,
            framerate=facts.frame_rate or DEFAULT_FRAME_RATE,
            transfer_function='srgb',
        )
    audio = _audio_spec(REMUX_AUDIO) if facts.audio_codec is not None else None
    return ProbeSpec('transcode', TRANSCODE_MIME, HLS_MIME, 'media-source', video, audio)


def probe_specs(facts: VideoFacts, transcode_on: bool) -> list[ProbeSpec]:
    """What the player tests, in preference order: the original always, the remux when the file
    needs one and its video string is known, the transcode when the server offers it."""
    specs = [_original(facts)]
    remux = _remux(facts)
    if remux is not None:
        specs.append(remux)
    if transcode_on:
        specs.append(_transcode(facts))
    return specs
