"""Does a GPU transcode work on this worker? One real encode and one real decode, run once.

``ffmpeg -encoders`` lists what was compiled in, not whether the driver and the card can open an
encoder session, so the check runs both: three frames of a generated 1080p picture through
``h264_nvenc`` with the render's own arguments (``gpu_media.render_args``) into a temporary MP4, then that file decoded
with ``-hwaccel cuda``. The result is stored in ``worker_capabilities.capabilities`` by the queue liveness thread
(``src/tasks/queue_liveness.py``), and the playback plan offers a transcode only while a fresh row
says ``nvenc`` is true. The generated input is the only argv of the product not built through
:func:`src.services.library.video.ffmpeg.input_args`. A proven encoder is followed by a warm-up of
the CUDA filter chain (see :func:`_warm_filters`) that never changes the result.
"""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path
from typing import Final

from src.core.logging import get_logger
from src.domain.video_codec import VideoFacts
from src.services.library.render.ffmpeg_graph import PRESET_SIZE
from src.services.library.video import ffmpeg, gpu_media, transcode


logger = get_logger(__name__)

STEP_TIMEOUT_S: Final = 20.0
#: A cold driver compile of the filter kernels took 4 to 12 s under host load, so it gets more room.
WARM_TIMEOUT_S: Final = 60.0
_WARM_WIDTH: Final = 256
_WARM_HEIGHT: Final = 144
_LOG_CHARS: Final = 500

_PROBE_FPS: Final = 30
_width, _height = PRESET_SIZE['landscape_1080p']
# The render's own encoder arguments at the render's own size: a combination the card refuses must fail
# here, at start-up, not in every render (which then falls back to the CPU encoder).
_ENCODE: Final = (
    '-y',
    '-f',
    'lavfi',
    '-i',
    f'testsrc2=size={_width}x{_height}:rate={_PROBE_FPS}',
    '-frames:v',
    '3',
    *gpu_media.render_args('hardware'),
    '-pix_fmt',
    'yuv420p',
    '-r',
    str(_PROBE_FPS),
    '-f',
    'mp4',
)


def _warm_facts(*, transfer: str | None, bit_depth: int, rotation_deg: int | None) -> VideoFacts:
    return VideoFacts(
        container='mov',
        codec='hvc1',
        codec_string=None,
        audio_codec=None,
        bit_depth=bit_depth,
        transfer=transfer,
        width=_WARM_WIDTH,
        height=_WARM_HEIGHT,
        rotation_deg=rotation_deg,
        frame_rate=1.0,
        size_bytes=None,
        duration_s=1.0,
    )


#: What the probe file is as the product's rules see it: H.264 High, 8-bit (``h264_nvenc`` wrote it).
_PROBE_FACTS: Final = dataclasses.replace(
    _warm_facts(transfer=None, bit_depth=8, rotation_deg=None),
    codec='avc1',
    codec_string='avc1.640028',
)
#: Streams whose real chains (from ``transcode.video_filter``) load every CUDA filter kernel the
#: transcode uses: 10-bit HLG with a rotation (``p010le`` upload, ``transpose_cuda``,
#: ``tonemap_cuda``, ``scale_cuda``) and 8-bit SDR (``nv12`` upload, ``scale_cuda``).
_WARM_STREAMS: Final = (
    _warm_facts(transfer='hlg', bit_depth=10, rotation_deg=90),
    _warm_facts(transfer=None, bit_depth=8, rotation_deg=None),
)


def _warm_argv(facts: VideoFacts) -> list[str]:
    chain = transcode.video_filter(facts, hardware_decode=False)
    source = f'testsrc2=size={_WARM_WIDTH}x{_WARM_HEIGHT}:rate=1'
    return ['-y', '-f', 'lavfi', '-i', source, '-frames:v', '1', '-vf', chain]


def _warm_filters() -> None:
    """Compile the CUDA filter kernels before the worker says it can transcode.

    The Jellyfin ffmpeg ships the kernels as PTX; the driver compiles them to the card's code on
    first load and keeps the result in the compute cache (``CUDA_CACHE_PATH``). Without this the
    first HDR clip a person plays after a deploy waits for that compile. A failure is logged and
    leaves the capability as proven: the transcode still works, only the first one is slower.
    """
    for facts in _WARM_STREAMS:
        argv = [*_warm_argv(facts), *gpu_media.render_args('hardware'), '-f', 'null', '-']
        _logged('warm', ffmpeg.run(argv, timeout_s=WARM_TIMEOUT_S))


def _logged(step: str, result: ffmpeg.RunResult) -> bool:
    if not result.ok:
        logger.warning(
            'encoder_self_test_failed',
            step=step,
            returncode=result.returncode,
            timed_out=result.timed_out,
            stderr=result.stderr_tail[-_LOG_CHARS:],
        )
    return result.ok


def self_test() -> dict[str, bool | str]:
    """``{'ffmpeg': <version line>, 'nvenc': bool, 'nvdec': bool}``; every step is bounded.

    A missing ffmpeg or ``setpriv`` gives an empty version and both flags false: a worker that
    cannot prove an encoder never offers one.
    """
    found: dict[str, bool | str] = {'ffmpeg': '', 'nvenc': False, 'nvdec': False}
    try:
        version = ffmpeg.run(['-version'], timeout_s=STEP_TIMEOUT_S)
        if _logged('version', version):
            found['ffmpeg'] = version.first_line
        with tempfile.TemporaryDirectory(prefix='op-encoder-check-') as folder:
            probe = Path(folder) / 'probe.mp4'
            encoded = ffmpeg.run([*_ENCODE, str(probe)], timeout_s=STEP_TIMEOUT_S)
            found['nvenc'] = _logged('encode', encoded) and probe.is_file()
            if found['nvenc']:
                # the transcode's own decode: NVDEC with the frames kept on the card, through a CUDA filter
                options = gpu_media.plan_decode(_PROBE_FACTS, True).options
                decode = [
                    *options,
                    *ffmpeg.input_args('mov', probe),
                    '-vf',
                    'scale_cuda=format=yuv420p',
                    '-f',
                    'null',
                    '-',
                ]
                found['nvdec'] = _logged('decode', ffmpeg.run(decode, timeout_s=STEP_TIMEOUT_S))
                _warm_filters()
    except ffmpeg.FfmpegUnavailableError as exc:
        logger.warning('encoder_self_test_unavailable', error=str(exc))
    return found
