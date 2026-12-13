"""The one place that decides how the product decodes and encodes video: on the card, and why not when it cannot.

Owner rule: every video decode uses NVDEC and every video encode uses NVENC. A CPU path (software decode,
``libx264``) is a fallback for what the card genuinely cannot do, and it is never silent: each run records the
``encoder`` and ``decoder`` that ran (``hardware`` or ``cpu``) and, for a ``cpu``, the closed reason, in the job's
result (:func:`record`); the fallback also writes one log line and counts in ``op_media_cpu_fallback_total``.

What lives here, and nowhere else (``tests/library/test_gpu_media_guard.py`` fails otherwise):

* the NVENC argument family (:func:`nvenc_args`: preset ``p5``, ``-rc vbr`` with a ``-cq`` target and a bounded
  ``-maxrate``/``-bufsize``) and the only CPU encoder arguments (:data:`CPU_ENCODE`, ``libx264``);
* the burn-in's encoder arguments (:func:`burn_args`): a re-encoded part matched to the source's profile, level,
  entropy mode and B-frames with a single IDR at its start, or the whole video for the full path;
* the decode arguments (:func:`plan_decode`): ``-hwaccel cuda`` for a stream NVDEC takes, with the frames kept on
  the card (``-hwaccel_output_format cuda``, for GPU filters such as ``scale_cuda``) or handed back to system memory
  (a CPU filter graph, the memory render's clips);
* which streams NVDEC takes (:func:`hardware_decodable`) and the fallback reasons.

References: NVIDIA, "Using FFmpeg with NVIDIA GPU Hardware Acceleration"
(https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/ffmpeg-with-nvidia-gpu/index.html: ``-hwaccel cuda``,
``-hwaccel_output_format cuda``, ``scale_cuda``, ``-rc vbr -cq``, presets ``p1`` to ``p7``); FFmpeg, "Hardware
Acceleration" (https://trac.ffmpeg.org/wiki/HWAccelIntro#NVDEC) and ffmpeg-codecs, "NVENC"; NVIDIA, "Video Encode and
Decode GPU Support Matrix" (https://developer.nvidia.com/video-encode-decode-support-matrix: the Ampere NVDEC has no
4:2:2 and no ProRes; the RTX A6000 has no AV1 NVENC).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from prometheus_client import Counter

from src.core.logging import get_logger
from src.domain.video_codec import H264_FOURCCS, HEVC_FOURCCS, TRANSCODE_BITRATE


if TYPE_CHECKING:
    from collections.abc import Iterable

    from src.domain.video_codec import VideoFacts

logger = get_logger(__name__)

#: ``hardware``: the card (NVDEC or NVENC). ``cpu``: a recorded fallback.
Encoder = Literal['hardware', 'cpu']
#: Why a decode ran on the CPU: this worker proved no NVDEC; the stream is one the card cannot decode; the card
#: refused a stream it should decode (the run was repeated in software).
DecodeReason = Literal['no_nvdec', 'codec_not_decodable', 'nvdec_failed']
#: Why an encode ran on the CPU: this worker proved no NVENC; NVENC could not open a session.
EncodeReason = Literal['no_nvenc', 'nvenc_open_failed']

_FALLBACKS = Counter(
    'op_media_cpu_fallback_total',
    'Video decodes and encodes that ran on the CPU because the card could not do them.',
    ['stage', 'reason'],
)

_NVDEC_FOURCCS: Final = frozenset({'vp09', 'av01'}) | H264_FOURCCS | HEVC_FOURCCS
#: The H.264 profile_idc values NVDEC decodes (8-bit 4:2:0): Baseline, Main, Extended, High.
_NVDEC_H264_PROFILES: Final = frozenset({66, 77, 88, 100})
#: HEVC general_profile_idc: Main and Main 10 (4:2:0). Range extensions (4) carry 4:2:2 and 4:4:4.
_NVDEC_HEVC_PROFILES: Final = frozenset({1, 2})

#: ``libx264``: the only CPU encoder the product runs, for a render or a clip that the card could not encode.
CPU_ENCODE: Final = ('-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20')


def nvenc_args(*, cq: int, maxrate: int | str, bufsize: int | str) -> list[str]:
    """``h264_nvenc`` at constant quality ``cq`` under a bounded rate (``-maxrate``, ``-bufsize``).

    ``-b:v 0`` with no rate bound is left out: a render with it failed to open the encoder ("Could not open encoder
    before EOF") where these arguments opened (``ffmpeg -h encoder=h264_nvenc``; NVIDIA's guide gives ``-rc vbr -cq``).
    """
    return [
        '-c:v', 'h264_nvenc', '-preset', 'p5', '-profile:v', 'high',
        '-rc', 'vbr', '-cq', str(cq), '-maxrate', str(maxrate), '-bufsize', str(bufsize),
    ]  # fmt: skip


def encode_args(encoder: Encoder, *, cq: int, maxrate: int | str, bufsize: int | str) -> list[str]:
    """The video encoder arguments of ``encoder``: NVENC's family, or the CPU's for a recorded fallback."""
    return (
        nvenc_args(cq=cq, maxrate=maxrate, bufsize=bufsize)
        if encoder == 'hardware'
        else [*CPU_ENCODE]
    )


def render_args(encoder: Encoder) -> list[str]:
    """The encoder arguments of the memory render and of a saved clip copy: constant quality at 1080p (``cq 21``,
    ``-maxrate 20M``). ``video.encoder_check`` encodes with the NVENC form at start-up, so a combination the card
    refuses fails there and not in every render."""
    return encode_args(encoder, cq=21, maxrate='20M', bufsize='40M')


#: ffprobe's H.264 profile name -> ``h264_nvenc``'s ``-profile:v`` (``ffmpeg -h encoder=h264_nvenc``); NVENC encodes
#: 8-bit 4:2:0 only, so these three are all a burned part can match.
_BURN_PROFILES: Final = {'Constrained Baseline': 'baseline', 'Main': 'main', 'High': 'high'}
#: The quality of a burned part or a burned whole video (``-rc vbr -cq``), under the transcode's rate bound.
BURN_CQ: Final = 19


def _level_text(level: int) -> str:
    """``level_idc`` as NVENC's ``-level`` names it (``31`` is ``3.1``; ``9`` is level 1b of Baseline)."""
    return '1b' if level == 9 else f'{level // 10}.{level % 10}'


def burn_args(
    *, profile: str | None, level: int | None, b_frames: int, frames: int | None
) -> list[str]:
    """The ``h264_nvenc`` arguments of the video burn-in (plan 15 section 4.11).

    ``frames`` set: a part that replaces a run of the source's GOPs and is joined between copied ones. It takes the
    source's ``profile`` and ``level``, the entropy coder its profile allows (``cavlc`` for Baseline, else
    ``cabac``), the source's B-frames without B-frames as references (``-b_ref_mode disabled``), and one IDR at its
    start and no other (``-g`` of the part's frames, ``-forced-idr 1``, ``-no-scenecut 1``). ``frames`` ``None``: the
    whole video encoded once, High profile and NVENC's own GOP. Both at ``-cq`` :data:`BURN_CQ` under the transcode's
    rate bound (ffmpeg-codecs, "NVENC"; NVIDIA, "Using FFmpeg with NVIDIA GPU Hardware Acceleration", Video Codec SDK
    13.0).

    Raises:
        ValueError: ``profile`` is not one NVENC can match, or ``level`` is missing for a part.
    """
    common = ['-c:v', 'h264_nvenc', '-preset', 'p5', '-pix_fmt', 'yuv420p']
    rate = [
        '-rc', 'vbr', '-cq', str(BURN_CQ),
        '-maxrate', str(TRANSCODE_BITRATE), '-bufsize', str(2 * TRANSCODE_BITRATE),
    ]  # fmt: skip
    if frames is None:
        return [*common, '-profile:v', 'high', *rate]
    if profile not in _BURN_PROFILES or level is None:
        raise ValueError(f'NVENC cannot match a part of profile {profile!r} at level {level!r}')
    named = _BURN_PROFILES[profile]
    coder = 'cavlc' if named == 'baseline' else 'cabac'
    b = ['-bf', '0'] if b_frames <= 0 else ['-bf', str(b_frames), '-b_ref_mode', 'disabled']
    return [
        *common, '-profile:v', named, '-level', _level_text(level), '-coder', coder, *b,
        '-g', str(frames), '-forced-idr', '1', '-no-scenecut', '1', *rate,
    ]  # fmt: skip


def _hex(text: str) -> int:
    try:
        return int(text, 16)
    except ValueError:
        return -1


def hardware_decodable(facts: VideoFacts) -> bool:
    """Whether NVDEC takes this stream: H.264 8-bit 4:2:0, HEVC Main and Main 10, VP9 profile 0 and 2,
    AV1 Main. Never ProRes and never 4:2:2 (the Ampere NVDEC has neither: NVIDIA's video
    encode and decode support matrix). The codec string stores the profile; no string means no."""
    if facts.codec not in _NVDEC_FOURCCS or not facts.codec_string:
        return False
    parts = facts.codec_string.split('.')
    profile = parts[1] if len(parts) > 1 else ''
    if facts.codec in H264_FOURCCS:
        # avc1.PPCCLL: the profile_idc is the first hex byte
        return (
            facts.bit_depth in (None, 8)
            and len(profile) >= 2
            and _hex(profile[:2]) in _NVDEC_H264_PROFILES
        )
    if facts.codec in HEVC_FOURCCS:
        return profile.isdigit() and int(profile) in _NVDEC_HEVC_PROFILES
    if facts.codec == 'vp09':
        return profile.isdigit() and int(profile) in (0, 2)
    return profile == '0'  # av01.0.<level><tier>.<depth>


@dataclass(frozen=True)
class Decode:
    """How one input is decoded: the options before its ``-i``, who decodes and, on the CPU, why."""

    decoder: Encoder
    reason: DecodeReason | None
    options: tuple[str, ...]

    @property
    def hardware(self) -> bool:
        return self.decoder == 'hardware'


def plan_decode(
    facts: VideoFacts, nvdec: bool, *, frames: Literal['cuda', 'system'] = 'cuda'
) -> Decode:
    """NVDEC when this worker proved it (``nvdec``) and the stream is one the card decodes, else the CPU with the
    reason. ``frames='cuda'`` keeps the decoded frames on the card for GPU filters (``-hwaccel_output_format
    cuda``); ``'system'`` lets ffmpeg copy each frame back for a CPU filter graph (``-hwaccel cuda`` alone)."""
    if not nvdec:
        return Decode('cpu', 'no_nvdec', ())
    if not hardware_decodable(facts):
        return Decode('cpu', 'codec_not_decodable', ())
    output = ('-hwaccel_output_format', 'cuda') if frames == 'cuda' else ()
    return Decode('hardware', None, ('-hwaccel', 'cuda', *output))


#: The same run once more with software decode, after the card refused a stream it should decode.
DECODE_REFUSED: Final = Decode('cpu', 'nvdec_failed', ())


@dataclass(frozen=True)
class Choice:
    """The encoder of one run and, on the CPU, why."""

    encoder: Encoder
    reason: EncodeReason | None


#: The encoder of a job that has no CPU encoder (the HLS version, the hover preview, the analysis copy): a worker
#: without NVENC is not offered the job (``video_playback``), and a run that cannot open the encoder fails with
#: ``encoder_unavailable``.
NVENC_ONLY: Final = Choice('hardware', None)


def summarise(decodes: Iterable[Decode | None]) -> Decode | None:
    """One decode for a job with several inputs: ``None`` when none is a video, the first software decode when any
    input was decoded on the CPU, else NVDEC."""
    found = [d for d in decodes if d is not None]
    return next((d for d in found if not d.hardware), found[0] if found else None)


def encoder_used(first: Encoder, used: Encoder) -> Choice:
    """The :class:`Choice` of a run that started on ``first`` and ended on ``used`` (a hardware run repeated on the
    CPU after NVENC could not open a session)."""
    if used == 'hardware':
        return NVENC_ONLY
    return Choice('cpu', 'no_nvenc' if first == 'cpu' else 'nvenc_open_failed')


def record(
    stage: str,
    *,
    encoder: Choice | None = None,
    decode: Decode | None = None,
) -> dict[str, str | None]:
    """The fields a job result carries: ``encoder`` and ``decoder`` (``hardware`` or ``cpu``; ``None`` for a stage
    the job has none of) and the reasons of a ``cpu`` (``encoder_fallback``, ``decoder_fallback``).

    A fallback writes one log line and counts in ``op_media_cpu_fallback_total``, so it shows in the logs and on
    the metrics page; a run on the card writes neither.
    """
    found: dict[str, str | None] = {
        'encoder': None if encoder is None else encoder.encoder,
        'decoder': None if decode is None else decode.decoder,
        'encoder_fallback': None if encoder is None else encoder.reason,
        'decoder_fallback': None if decode is None else decode.reason,
    }
    for kind, reason in (
        ('encode', found['encoder_fallback']),
        ('decode', found['decoder_fallback']),
    ):
        if reason is not None:
            logger.warning('media_cpu_fallback', job=stage, stage=kind, reason=reason)
            _FALLBACKS.labels(stage=kind, reason=reason).inc()
    return found
