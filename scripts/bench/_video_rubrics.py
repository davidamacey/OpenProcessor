"""The ffmpeg-side checks and the vision rubrics of the video evaluation kit (``library_eval_video.py``).

Python opens no picture and decodes no frame: a frame, a similarity or a loudness comes from the ffmpeg CLI
of the product (jellyfin-ffmpeg; the kit's ``--ffmpeg``) through its own filters, read from a file the
filter writes (https://ffmpeg.org/ffmpeg-filters.html):

* ``ssim`` with ``stats_file`` (one ``n:<frame> Y:.. U:.. V:.. All:<mean> (<db>)`` line per frame pair);
* ``signalstats`` then ``metadata=mode=print:key=lavfi.signalstats.YAVG:file=`` (mean luma, 0 to 255);
* ``ebur128=metadata=1`` then ``ametadata=mode=print:file=`` (``lavfi.r128.M`` momentary loudness per
  ``pts_time``), never ffmpeg's stderr: the product's runner keeps only a 64 KiB stderr tail.

This module builds the argument lists and parses those files. The one place that runs a child program is
``run_ffmpeg`` (fixed argument list, no shell, bounded by a timeout).
"""

from __future__ import annotations

import re
import subprocess  # nosec B404  fixed argument lists, no shell
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from pathlib import Path

POSTER_WIDTH_PX = 360  # "the poster's 360 px rendition"
FFMPEG_TIMEOUT_S = 300.0
_BASE = ('-hide_banner', '-loglevel', 'error', '-y', '-nostdin')
_SSIM_ALL = re.compile(r'\bAll:(?P<all>-?\d+(?:\.\d+)?)')
_YAVG = re.compile(r'lavfi\.signalstats\.YAVG=(?P<v>-?\d+(?:\.\d+)?)')
_R128_M = re.compile(r'lavfi\.r128\.M=(?P<v>-?\d+(?:\.\d+)?|-?inf)')
_PTS_TIME = re.compile(r'pts_time:(?P<t>\d+(?:\.\d+)?)')


class FfmpegError(RuntimeError):
    """ffmpeg exited non-zero, timed out or could not start; the message carries its last stderr line."""


def run_ffmpeg(ffmpeg: str, argv: list[str], timeout_s: float = FFMPEG_TIMEOUT_S) -> None:
    """Run ``ffmpeg <base flags> <argv>`` and wait at most ``timeout_s``; a failure raises ``FfmpegError``."""
    try:
        done = subprocess.run(  # nosec B603  fixed argument list, no shell, paths made by the kit
            [ffmpeg, *_BASE, *argv], capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise FfmpegError(f'ffmpeg could not finish: {type(exc).__name__}') from exc
    if done.returncode != 0:
        last = (done.stderr.strip().splitlines() or ['no message'])[-1]
        raise FfmpegError(f'ffmpeg exited {done.returncode}: {last}')


# --- poster ---------------------------------------------------------------------------------------


def reference_frame_argv(src: Path, t_s: float, out: Path) -> list[str]:
    """One frame of the original at ``t_s``, scaled to ``POSTER_WIDTH_PX`` wide (the poster's source frame)."""
    return [
        '-ss', f'{t_s:.3f}', '-i', str(src), '-frames:v', '1',
        '-vf', f'scale={POSTER_WIDTH_PX}:-2', str(out),
    ]  # fmt: skip


def ssim_argv(a: Path, b: Path, stats_file: Path) -> list[str]:
    """SSIM of two pictures, both scaled to the poster width first so the sizes agree."""
    graph = (
        f'[0:v]scale={POSTER_WIDTH_PX}:-2[a];[1:v]scale={POSTER_WIDTH_PX}:-2[b];'
        f'[a][b]ssim=stats_file={stats_file}'
    )
    return ['-i', str(a), '-i', str(b), '-lavfi', graph, '-f', 'null', '-']


def luma_argv(picture: Path, out_file: Path) -> list[str]:
    """Mean luma (``YAVG``) of a picture, written to ``out_file`` by ``metadata=mode=print``."""
    graph = f'signalstats,metadata=mode=print:key=lavfi.signalstats.YAVG:file={out_file}'
    return ['-i', str(picture), '-vf', graph, '-f', 'null', '-']


def parse_ssim_all(stats_text: str) -> float | None:
    """The mean of the ``All:`` values of an ssim stats file; ``None`` when it holds no frame."""
    values = [float(m.group('all')) for m in _SSIM_ALL.finditer(stats_text)]
    return sum(values) / len(values) if values else None


def parse_luma(metadata_text: str) -> float | None:
    """The mean of the ``YAVG`` values of a ``metadata=mode=print`` file; ``None`` when it holds none."""
    values = [float(m.group('v')) for m in _YAVG.finditer(metadata_text)]
    return sum(values) / len(values) if values else None
