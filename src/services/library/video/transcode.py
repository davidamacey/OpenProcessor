"""The transcode job (Jellyfin's "transcode"): one whole video to HLS with fMP4 segments, on the GPU.

The browser cannot play the original or a remux of it (an HEVC clip on a browser without a hardware
HEVC decoder), so the server writes a version it can play once, for every viewer: H.264 from
``h264_nvenc``, AAC stereo, HDR tone-mapped to SDR, at most 1080 lines on the shorter side. The
output is a VOD playlist (RFC 8216, <https://www.rfc-editor.org/rfc/rfc8216>) with every segment
listed from the first second, written by this job before ffmpeg starts, so hls.js plays it from 0
with its true duration; a segment ffmpeg has not written yet answers 503 and hls.js retries. ffmpeg
writes its own ``ffmpeg.m3u8`` (``-hls_playlist_type event``, ``temp_file``: ffmpeg-formats, "hls"),
which only this job reads, to learn how much is playable (``ready_s``). When ffmpeg ends, ``index.m3u8``
is replaced by ffmpeg's final segment list under the same header.

With the store on a bucket ffmpeg writes the folder in the scratch root and ``hls_publish`` uploads each
file when it is whole; the VOD playlist goes up with the first segment, and the scratch folder and the
fetched original are removed when the job ends.

The filter chain and the NVIDIA options follow Jellyfin's ``EncodingHelper.cs`` (release 10.11:
``GetNvidiaVidFiltersPrefered``, ``GetHwTonemapFilter``, ``GetHwScaleFilter``,
``GetVideoTransposeDirection``, ``GetInputHdrParam``, and the ``-hwaccel cuda`` argument of
``GetHwDecoderName``/``GetInputVideoHwaccelArgs``).
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from src.config.queue import TaskQueues
from src.db.repos import worker_liveness
from src.domain import video_keys
from src.domain.storage_keys import STORE_ROOT
from src.domain.video_codec import (
    DEFAULT_FRAME_RATE,
    H264_FOURCCS,
    HEVC_FOURCCS,
    PREVIEW_BITRATE,
    PREVIEW_SECONDS,
    TRANSCODE_BITRATE,
    VideoFacts,
    preview_size,
    transcode_size,
)
from src.services.library.video import ffmpeg, job_common
from src.services.library.video.hls_publish import (
    INDEX_NAME,
    INIT_NAME,
    HlsPublisher,
    listed_segments,
    read_text,
)


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from src.db.repos import video_playables as repo
    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)

MODE: Final = 'transcode'
SOFT_LIMIT_S: Final = 7_200
LIMIT_MARGIN_S: Final = 120
SEGMENT_S: Final = 6
_NVDEC_FOURCCS: Final = frozenset({'vp09', 'av01'}) | H264_FOURCCS | HEVC_FOURCCS
#: The H.264 profile_idc values NVDEC decodes (8-bit 4:2:0): Baseline, Main, Extended, High.
_NVDEC_H264_PROFILES: Final = frozenset({66, 77, 88, 100})
#: HEVC general_profile_idc: Main and Main 10 (4:2:0). Range extensions (4) carry 4:2:2 and 4:4:4.
_NVDEC_HEVC_PROFILES: Final = frozenset({1, 2})
#: ``-force_key_frames`` expression: an IDR at every segment boundary on a constant frame rate.
_KEYFRAMES: Final = f'expr:gte(t,n_forced*{SEGMENT_S})'
#: transpose_cuda ``dir`` for the clockwise rotation a display matrix asks for (Jellyfin's
#: ``GetVideoTransposeDirection`` is written for ffprobe's counter-clockwise sign).
_TRANSPOSE: Final = {90: 'clock', 180: 'reversal', 270: 'cclock'}
_HDR_PARAMS: Final = {
    'hlg': 'setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc',
    'pq': 'setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc',
}
_SDR_PARAMS: Final = 'setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709'
TONEMAP_OPTIONS: Final = 'p=bt709:t=bt709:m=bt709:tonemap=bt2390:peak=100:desat=0'
"""The tone map to BT.709 SDR, shared by the card's ``tonemap_cuda`` here and the storyboard's CPU ``tonemapx``
(jellyfin-ffmpeg's filter takes the same option names: ``-h filter=tonemapx``)."""
_TONEMAP: Final = f'tonemap_cuda=format=yuv420p:{TONEMAP_OPTIONS}'


# --- the pure parts --------------------------------------------------------------------------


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


def _hex(text: str) -> int:
    try:
        return int(text, 16)
    except ValueError:
        return -1


def hdr_params(facts: VideoFacts) -> str | None:
    """The ``setparams`` filter that tags an HDR stream's colour (HLG or PQ), ``None`` for an SDR stream."""
    return _HDR_PARAMS.get(facts.transfer or '')


def _frame_rate(facts: VideoFacts) -> str:
    return f'{round(facts.frame_rate or DEFAULT_FRAME_RATE, 3):g}'


def video_filter(
    facts: VideoFacts,
    *,
    hardware_decode: bool,
    size_of: Callable[[VideoFacts], tuple[int, int] | None] = transcode_size,
) -> str:
    """The ``-vf`` chain: colour tags, (upload), rotation, tone map, scale to 8-bit 4:2:0 on the card.

    A software-decoded stream is uploaded first (``format=p010le|nv12`` then ``hwupload_cuda``), so
    every later step runs on the card as it does for a hardware-decoded one. ``size_of`` names the size
    written (the transcode's by default, the preview's for the hover clip): HDR is tone-mapped and tagged
    BT.709 whatever the size.
    """
    hdr = hdr_params(facts)
    chain = [hdr or _SDR_PARAMS]
    if not hardware_decode:
        deep = hdr is not None or (facts.bit_depth or 8) >= 10
        chain += [f'format={"p010le" if deep else "nv12"}', 'hwupload_cuda']
    direction = _TRANSPOSE.get(facts.rotation_deg or 0)
    if direction:
        chain.append(f'transpose_cuda=dir={direction}')
    if hdr:
        chain.append(_TONEMAP)
    size = size_of(facts)
    sized = f'w={size[0]}:h={size[1]}:' if size else ''
    chain.append(f'scale_cuda={sized}format=yuv420p')
    return ','.join(chain)


def source_options(facts: VideoFacts, nvdec: bool) -> tuple[bool, list[str]]:
    """``(hardware, options)``: whether NVDEC decodes this stream, and the input options before ``-i``.

    The display matrix is neutralised on input (``-noautorotate``, ``-display_rotation 0``) because
    ``transpose_cuda`` rotates the pixels: leaving the matrix in the output would rotate the picture twice.
    """
    hardware = nvdec and hardware_decodable(facts)
    decode = ['-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda'] if hardware else []
    rotated = (facts.rotation_deg or 0) in _TRANSPOSE
    orient = ['-noautorotate', *(['-display_rotation', '0'] if rotated else [])]
    return hardware, [*decode, *orient]


def hls_argv(facts: VideoFacts, src: Path, out_dir: Path, nvdec: bool) -> list[str]:
    """The ffmpeg argv that writes ``out_dir``'s ``ffmpeg.m3u8``, ``init.mp4`` and ``seg_NNNNN.m4s``.

    ``nvdec`` is the worker's proven hardware decode; it applies only to streams
    :func:`hardware_decodable` takes. The output starts at the original's time 0 (no ``-ss``), so a
    GPS marker's ``t_s`` and the player's ``currentTime`` agree. The display matrix is neutralised
    on input (``-noautorotate``, ``-display_rotation 0``) because ``transpose_cuda`` rotates the
    pixels: leaving the matrix in the fMP4 header would rotate the picture twice.

    Raises:
        ffmpeg.InputRefusedError: the scan stored no container, or ``src`` is not absolute.
    """
    hardware, source = source_options(facts, nvdec)
    return [
        '-y',
        *source,
        *ffmpeg.input_args(facts.container, src),
        '-map', '0:v:0', '-map', '0:a:0?',
        '-fps_mode', 'cfr', '-r', _frame_rate(facts),
        *(['-noautoscale'] if hardware else []),
        '-vf', video_filter(facts, hardware_decode=hardware),
        '-c:v', 'h264_nvenc', '-preset', 'p5', '-profile:v', 'high',
        '-rc', 'vbr', '-cq', '23',
        '-maxrate', str(TRANSCODE_BITRATE), '-bufsize', str(2 * TRANSCODE_BITRATE),
        '-force_key_frames', _KEYFRAMES, '-forced-idr', '1',
        '-c:a', 'aac', '-b:a', '160k', '-ac', '2',
        '-f', 'hls', '-hls_time', str(SEGMENT_S), '-hls_playlist_type', 'event',
        '-hls_segment_type', 'fmp4', '-hls_fmp4_init_filename', INIT_NAME,
        '-hls_segment_filename', str(out_dir / 'seg_%05d.m4s'),
        '-hls_flags', 'independent_segments+temp_file',
        str(out_dir / video_keys.FFMPEG_PLAYLIST),
    ]  # fmt: skip


def preview_argv(
    facts: VideoFacts, src: Path, dst: Path, *, nvdec: bool, start_s: float
) -> list[str]:
    """The ffmpeg argv that writes the hover preview: ``PREVIEW_SECONDS`` of video from ``start_s``, silent,
    at most ``PREVIEW_LONG_SIDE_PX`` on the long side, H.264 from ``h264_nvenc``, HDR tone-mapped to SDR.

    ``-ss`` before the input seeks to the key frame before ``start_s`` and decodes to it (ffmpeg's "-ss
    position (input/output)": accurate when transcoding); ``-t`` on the output stops after the preview's length.

    Raises:
        ffmpeg.InputRefusedError: the scan stored no container, or ``src`` is not absolute.
    """
    hardware, source = source_options(facts, nvdec)
    return [
        '-y',
        *source,
        '-ss', f'{max(0.0, start_s):.3f}',
        *ffmpeg.input_args(facts.container, src),
        '-map', '0:v:0', '-an', '-sn', '-dn',
        '-t', str(PREVIEW_SECONDS),
        *(['-noautoscale'] if hardware else []),
        '-vf', video_filter(facts, hardware_decode=hardware, size_of=preview_size),
        '-c:v', 'h264_nvenc', '-preset', 'p5', '-profile:v', 'high',
        '-rc', 'vbr', '-cq', '30',
        '-maxrate', str(PREVIEW_BITRATE), '-bufsize', str(2 * PREVIEW_BITRATE),
        '-movflags', '+faststart', '-f', 'mp4', str(dst),
    ]  # fmt: skip


def _header(target_s: int) -> list[str]:
    return [
        '#EXTM3U',
        '#EXT-X-VERSION:7',
        f'#EXT-X-TARGETDURATION:{target_s}',
        '#EXT-X-PLAYLIST-TYPE:VOD',
        '#EXT-X-INDEPENDENT-SEGMENTS',
        f'#EXT-X-MAP:URI="{INIT_NAME}"',
    ]


def _entry(index: int, seconds: float) -> list[str]:
    return [f'#EXTINF:{seconds:.3f},', f'seg_{index:05d}.m4s']


def vod_playlist(duration_s: float) -> str:
    """The complete VOD playlist written before ffmpeg starts: ``ceil(duration / 6)`` segments of
    6 s (the last one the remainder) and ``#EXT-X-ENDLIST``.

    Raises:
        ValueError: ``duration_s`` is not above 0.
    """
    if not duration_s > 0:
        raise ValueError('a video with no duration has no playlist')
    count = math.ceil(duration_s / SEGMENT_S)
    lines = _header(SEGMENT_S)
    for index in range(count):
        lines += _entry(index, min(SEGMENT_S, duration_s - index * SEGMENT_S))
    return '\n'.join([*lines, '#EXT-X-ENDLIST']) + '\n'


def _segments(playlist_text: str) -> list[float]:
    """The durations of the segments a playlist lists: an ``#EXTINF`` counts only when its segment
    line follows."""
    return [entry.seconds for entry in listed_segments(playlist_text)]


def ready_seconds(ffmpeg_playlist_text: str) -> float:
    """The playable seconds: the sum of the listed ``#EXTINF`` of ffmpeg's own playlist."""
    return sum(_segments(ffmpeg_playlist_text))


def final_playlist(ffmpeg_playlist_text: str) -> str:
    """ffmpeg's final segment list (true durations) under the VOD header.

    Raises:
        ValueError: ffmpeg listed no segment.
    """
    durations = _segments(ffmpeg_playlist_text)
    if not durations:
        raise ValueError('ffmpeg wrote no segment')
    target = max(SEGMENT_S, round(max(durations)))
    lines = _header(target)
    for index, seconds in enumerate(durations):
        lines += _entry(index, seconds)
    return '\n'.join([*lines, '#EXT-X-ENDLIST']) + '\n'


# --- the job ---------------------------------------------------------------------------------


def _measure(progress_path: Path, out_dir: Path) -> job_common.Measure:
    """What a progress write records: the seconds ffmpeg's playlist lists and the folder's bytes."""

    def measure(_encoded_s: float) -> tuple[float, int]:
        return ready_seconds(read_text(progress_path)), job_common.path_bytes(out_dir)

    return measure


@dataclass(frozen=True)
class _Attempt:
    """The output of one ffmpeg run: ffmpeg's playlist, its folder and, for a bucket store, the
    publisher that uploads the folder's files as they are finished."""

    progress_path: Path
    out_dir: Path
    publisher: HlsPublisher | None

    def started(self) -> bool:
        """Whether a segment was written (a bucket's published ones are already gone from the folder)."""
        if self.publisher is not None:
            return self.publisher.count > 0
        return (self.out_dir / 'seg_00000.m4s').exists()

    def progress_text(self) -> str:
        return read_text(self.progress_path)


def _attempt(store: job_common.Store, folder: str, playlist: bytes) -> _Attempt:
    progress_path = store.reserve_path(video_keys.hls_file(folder, video_keys.FFMPEG_PLAYLIST))
    out_dir = progress_path.parent
    remote = store.remote(STORE_ROOT)
    return _Attempt(
        progress_path, out_dir, HlsPublisher(store, folder, out_dir, playlist) if remote else None
    )


async def nvdec_proven(ctx: JobContext) -> bool:
    async with ctx.session() as session:
        return await worker_liveness.live_capable(session, TaskQueues.MEDIA_TRANSCODE, 'nvdec')


def _timeout_s(started: float) -> float:
    return max(1.0, SOFT_LIMIT_S - LIMIT_MARGIN_S - (time.monotonic() - started))


def _log_failure(ctx: JobContext, result: ffmpeg.RunResult) -> None:
    logger.warning(
        'transcode_failed job_id=%s returncode=%s stderr=%s',
        ctx.job_id,
        result.returncode,
        result.stderr_tail[-500:],
    )


async def _convert(
    ctx: JobContext,
    playable: repo.JobPlayable,
    folder: str,
    store: job_common.Store,
    run_ffmpeg: Callable[..., ffmpeg.RunResult],
    nvdec: bool | None,
) -> dict[str, Any]:
    async with job_common.source_file(store, playable.path, playable.source_state) as src:
        return await _hls(ctx, playable, folder, store, run_ffmpeg, nvdec, src)


def _publishing(publisher: HlsPublisher, progress: job_common.Progress) -> Callable[[float], None]:
    """Every progress line uploads the segments ffmpeg has finished; the row's write is throttled."""

    def on_progress(seconds: float) -> None:
        publisher(seconds)
        progress(seconds)

    return on_progress


async def _run_attempt(
    ctx: JobContext,
    playable: repo.JobPlayable,
    run_ffmpeg: Callable[..., ffmpeg.RunResult],
    src: Path,
    attempt: _Attempt,
    *,
    hardware: bool,
    started: float,
) -> ffmpeg.RunResult:
    argv = hls_argv(playable.facts, src, attempt.out_dir, hardware)
    publisher = attempt.publisher
    measure = (
        _measure(attempt.progress_path, attempt.out_dir) if publisher is None else publisher.measure
    )
    progress = job_common.Progress(ctx, playable.playable_key, measure)
    if not await progress.write(0.0, 0):  # the row was replaced while the job waited
        raise job_common.failure('cancelled')
    # the job runs now: the plan stops saying "waiting"
    return await asyncio.to_thread(
        run_ffmpeg,
        argv,
        timeout_s=_timeout_s(started),
        on_progress=progress if publisher is None else _publishing(publisher, progress),
        cancelled=progress.stop_requested,
    )


async def _complete(store: job_common.Store, index_key: str, attempt: _Attempt) -> dict[str, Any]:
    """After a good run: upload what is left, replace the VOD playlist by ffmpeg's final list and
    answer the row's numbers."""
    if attempt.publisher is not None:
        await asyncio.to_thread(attempt.publisher.publish, final=True)
    text = attempt.progress_text()
    final = final_playlist(text).encode()
    await asyncio.to_thread(store.write_atomic, index_key, final)
    size = (
        job_common.path_bytes(attempt.out_dir)
        if attempt.publisher is None
        else attempt.publisher.size_bytes + len(final)
    )
    return {'bytes': size, 'ready_s': ready_seconds(text)}


async def _hls(
    ctx: JobContext,
    playable: repo.JobPlayable,
    folder: str,
    store: job_common.Store,
    run_ffmpeg: Callable[..., ffmpeg.RunResult],
    nvdec: bool | None,
    src: Path,
) -> dict[str, Any]:
    duration = playable.facts.duration_s
    if not duration or duration <= 0:
        raise ffmpeg.InputRefusedError('the scan stored no duration for this video')
    index_key = video_keys.hls_file(folder, INDEX_NAME)
    playlist = vod_playlist(duration).encode()
    started = time.monotonic()
    hardware = await nvdec_proven(ctx) if nvdec is None else nvdec
    attempt: _Attempt | None = None
    try:
        while True:
            if not store.remote(STORE_ROOT):
                # a folder store shows the whole VOD list from the start; a bucket gets it with the first segment
                await asyncio.to_thread(store.write_atomic, index_key, playlist)
            attempt = _attempt(store, folder, playlist)
            result = await _run_attempt(
                ctx, playable, run_ffmpeg, src, attempt, hardware=hardware, started=started
            )
            if result.ok:
                return await _complete(store, index_key, attempt)
            _log_failure(ctx, result)
            reason = ffmpeg.classify(
                result.returncode, result.stderr_tail, result.timed_out, result.cancelled
            )
            if hardware and reason == 'unsupported_input' and not attempt.started():
                hardware = False  # a decode error before any output: once more with software decode
                await asyncio.to_thread(store.delete_prefix, folder)
                await asyncio.to_thread(job_common.drop_scratch_file, store, attempt.out_dir)
                continue
            raise job_common.failure(reason)
    finally:
        if attempt is not None:
            await asyncio.to_thread(job_common.drop_scratch_file, store, attempt.out_dir)


async def execute(
    ctx: JobContext,
    *,
    project_key: int,
    store: job_common.Store,
    run_ffmpeg: Callable[..., ffmpeg.RunResult] = ffmpeg.run,
    nvdec: bool | None = None,
) -> dict[str, Any]:
    """Prepare the HLS version the job was started for and store the row's outcome.

    ``nvdec`` is the worker's proven hardware decode; ``None`` reads it from the worker's
    capability row.
    """
    return await job_common.execute(
        ctx,
        mode=MODE,
        project_key=project_key,
        store=store,
        convert=lambda ctx, playable, folder, store: _convert(
            ctx, playable, folder, store, run_ffmpeg, nvdec
        ),
    )


async def run(ctx: JobContext) -> dict[str, Any]:
    """The body of job kind ``library_video_transcode``."""
    return await job_common.run_bound(
        ctx,
        mode=MODE,
        convert=lambda ctx, playable, folder, store: _convert(
            ctx, playable, folder, store, ffmpeg.run, None
        ),
    )
