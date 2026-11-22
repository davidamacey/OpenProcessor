"""Does a GPU transcode work on this worker? One real encode and one real decode, run once.

``ffmpeg -encoders`` lists what was compiled in, not whether the driver and the card can open an
encoder session, so the check runs both: one frame of a generated test picture through
``h264_nvenc`` into a temporary MP4, then that file decoded with ``-hwaccel cuda``. The result is
stored in ``worker_capabilities.capabilities`` by the queue liveness thread
(``src/tasks/queue_liveness.py``), and the playback plan offers a transcode only while a fresh row
says ``nvenc`` is true. The generated input is the only argv of the product not built through
:func:`src.services.library.video.ffmpeg.input_args`.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Final

from src.core.logging import get_logger
from src.services.library.video import ffmpeg


logger = get_logger(__name__)

STEP_TIMEOUT_S: Final = 20.0
_LOG_CHARS: Final = 500

_ENCODE: Final = (
    '-y',
    '-f',
    'lavfi',
    '-i',
    'testsrc2=size=256x144:rate=1',
    '-frames:v',
    '1',
    '-c:v',
    'h264_nvenc',
    '-f',
    'mp4',
)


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
                decode = ['-hwaccel', 'cuda', *ffmpeg.input_args('mov', probe), '-f', 'null', '-']
                found['nvdec'] = _logged('decode', ffmpeg.run(decode, timeout_s=STEP_TIMEOUT_S))
    except ffmpeg.FfmpegUnavailableError as exc:
        logger.warning('encoder_self_test_unavailable', error=str(exc))
    return found
